"""Prompt-lookup decoding: guess the next tokens by finding the current phrase
earlier in the context, then let the model check all the guesses in one pass.

Every token it emits is the model's own choice at that position, given the tokens
before it (the guesses only decide how many positions one forward pass covers),
so greedy output matches plain decoding up to floating-point differences between
batched and one-token attention, as with any speculative decoding. It needs no
second model. It pays off when the answer repeats text from the context (names,
quotes, code, lists), and costs almost nothing when it does not: a pass that
covers a few positions reads the same K/V as a pass that covers one, which is
what bounds decoding speed, especially once the K/V is on the SSD.
"""

from __future__ import annotations

import time

import mlx.core as mx

NGRAMS = (4, 3, 2)  # phrase lengths tried, longest first
MAX_GUESSES = 7  # 8 queries per pass: MLX's fast decode attention kernel takes at most 8


class NgramIndex:
    """For each n-gram of the token history: where its last earlier occurrence was
    followed by more tokens. The current end of the history is never indexed, so
    a lookup always points into the past."""

    def __init__(self, tokens):
        self.hist = []
        self.idx = {n: {} for n in NGRAMS}
        self.extend(tokens)

    def extend(self, tokens):
        h = self.hist
        for t in tokens:
            h.append(int(t))
            p = len(h) - 1  # index of the token just added: the n-grams ending before it now have a follower
            for n in NGRAMS:
                if p >= n:
                    self.idx[n][tuple(h[p - n : p])] = p

    def draft(self, k):
        """Up to k tokens that followed the longest earlier match of the current end."""
        h = self.hist
        if k <= 0:
            return []
        for n in NGRAMS:
            if len(h) < n:
                continue
            p = self.idx[n].get(tuple(h[-n:]))
            if p is not None:
                return h[p : p + k]
        return []


def lookup_generate_step(prompt, model, cache, *, history, num_draft_tokens, max_tokens, sampler,
                         prefill_step_size, stream, prompt_progress_callback=None):
    """Yields (token, logprobs, from_draft) like mlx-lm's speculative_generate_step.
    ``history`` is every token already in the cache followed by ``prompt``."""
    from mlx_lm.models.cache import trim_prompt_cache

    index = NgramIndex(history)
    y = prompt.astype(mx.uint32)
    total = int(y.size)
    with mx.stream(stream):
        while y.size > 1:  # prefill all but the last prompt token
            n = min(prefill_step_size, y.size - 1)
            model(y[:n][None], cache=cache)
            mx.eval([c.state for c in cache])
            y = y[n:]
            mx.clear_cache()
            if prompt_progress_callback:
                prompt_progress_callback(total - int(y.size), total)
        ntoks = 0
        while ntoks < max_tokens:
            draft = index.draft(min(num_draft_tokens, MAX_GUESSES, max_tokens - ntoks - 1))
            inp = mx.concatenate([y, mx.array(draft, mx.uint32)]) if draft else y
            logits = model(inp[None], cache=cache)[0, -inp.size :, :]
            logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            toks = sampler(logprobs)
            mx.eval(toks, logprobs)
            toks = toks.tolist()
            n = 0
            while n < len(draft) and toks[n] == draft[n]:
                n += 1
            out = toks[: n + 1]
            if len(draft) > n:
                if trim_prompt_cache(cache, len(draft) - n) != len(draft) - n:  # forget the rejected guesses
                    from .diskkv import AnyKVError

                    raise AnyKVError("internal: the cache could not drop rejected --lookup guesses "
                                     "(output would be wrong); run without --lookup")
            for i, t in enumerate(out):
                ntoks += 1
                yield t, logprobs[i], i < n
                if ntoks >= max_tokens:
                    return
            index.extend(out)
            y = mx.array(out[-1:], mx.uint32)


def stream_lookup(model, tokenizer, prompt, *, history, max_tokens, sampler, prompt_cache, prefill_step_size,
                  num_draft_tokens, prompt_progress_callback=None):
    """mlx-lm's stream_generate, with prompt-lookup decoding as the token source."""
    from mlx_lm.generate import GenerationResponse, generation_stream, wired_limit
    from mlx_lm.tokenizer_utils import TokenizerWrapper

    if not isinstance(tokenizer, TokenizerWrapper):
        tokenizer = TokenizerWrapper(tokenizer)
    prompt = mx.array(prompt)
    detokenizer = tokenizer.detokenizer
    gen = lookup_generate_step(prompt, model, prompt_cache, history=history, num_draft_tokens=num_draft_tokens,
                               max_tokens=max_tokens, sampler=sampler, prefill_step_size=prefill_step_size,
                               stream=generation_stream, prompt_progress_callback=prompt_progress_callback)
    with wired_limit(model, [generation_stream]):
        tic = time.perf_counter()
        token = logprobs = from_draft = None
        n = -1
        for n, (token, logprobs, from_draft) in enumerate(gen):
            if n == 0:
                prompt_tps = prompt.size / (time.perf_counter() - tic)
                tic = time.perf_counter()
            if token in tokenizer.eos_token_ids:
                break
            detokenizer.add_token(token)
            if n + 1 == max_tokens:
                break
            yield GenerationResponse(
                text=detokenizer.last_segment, token=token, logprobs=logprobs, from_draft=from_draft,
                prompt_tokens=prompt.size, prompt_tps=prompt_tps, generation_tokens=n + 1,
                generation_tps=(n + 1) / (time.perf_counter() - tic), peak_memory=mx.get_peak_memory() / 1e9,
                finish_reason=None)
        if n < 0:
            return
        detokenizer.finalize()
        yield GenerationResponse(
            text=detokenizer.last_segment, token=token, logprobs=logprobs, from_draft=from_draft,
            prompt_tokens=prompt.size, prompt_tps=prompt_tps, generation_tokens=n + 1,
            generation_tps=(n + 1) / (time.perf_counter() - tic), peak_memory=mx.get_peak_memory() / 1e9,
            finish_reason="stop" if token in tokenizer.eos_token_ids else "length")
