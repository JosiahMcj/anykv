"""Prompt-lookup decoding: the guesses come from the past, and the tokens are the
model's own greedy choices, with stock caches and with the SSD cache."""

import tempfile

import mlx.core as mx
import pytest

from anykv import runtime
from anykv.diskkv import DiskKVConfig
from anykv.lookup import NgramIndex, lookup_generate_step


@pytest.fixture(autouse=True)
def setup():
    runtime.install()
    old = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(0)
    yield
    mx.set_default_device(old)


def test_draft_continues_the_last_earlier_match():
    idx = NgramIndex([1, 2, 3, 4, 5, 9, 1, 2, 3])
    assert idx.draft(3) == [4, 5, 9]
    idx.extend([4])
    assert idx.draft(2) == [5, 9]


def test_draft_never_points_at_itself():
    assert NgramIndex([7, 8]).draft(4) == []
    assert NgramIndex([5, 5]).draft(4) == []  # the only "5 5" is the end itself
    idx = NgramIndex([5, 5, 5])
    assert idx.draft(4) == [5]  # "5 5" occurred at 0..1 and was followed by one 5


def test_longest_match_wins():
    # "2 3" is followed by 9 the last time, but "1 2 3" by 4
    idx = NgramIndex([1, 2, 3, 4, 8, 2, 3, 9, 1, 2, 3])
    assert idx.draft(1) == [4]


def _llama(seed=0, scale=1.0):
    """Tiny llama. Scaled-up random weights make its greedy output depend on the
    context, so guesses are both accepted and rejected (unscaled, it repeats one token)."""
    from mlx.utils import tree_map
    from mlx_lm.models import llama as L

    mx.random.seed(seed)
    m = L.Model(L.ModelArgs(model_type="llama", hidden_size=64, num_hidden_layers=3, intermediate_size=128,
                            num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-5, vocab_size=50))
    if scale != 1.0:
        m.update(tree_map(lambda a: a * scale if a.ndim == 2 else a, m.parameters()))
    mx.eval(m.parameters())
    return m


PROMPT_A = [3, 14, 15, 9, 26, 5, 35, 8, 9, 7] * 6
PROMPT_B = [(i * 7 + (i // 10) * 3) % 50 for i in range(60)]


def _plain_greedy(model, cache, prompt, n):
    from mlx_lm.generate import generate_step

    return [t for t, _ in generate_step(mx.array(prompt), model, prompt_cache=cache, max_tokens=n,
                                        prefill_step_size=16)]


@pytest.mark.parametrize("ssd", [False, True])
@pytest.mark.parametrize("seed,scale,prompt", [(1, 2.0, PROMPT_B), (2, 4.0, PROMPT_A)], ids=["varied", "more-varied"])
def test_lookup_gives_the_plain_greedy_tokens(ssd, seed, scale, prompt):
    from mlx_lm.generate import generation_stream
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.sample_utils import make_sampler

    import mlx_lm.models.cache as C

    model = _llama(seed, scale)
    rejected = []
    real_trim = C.trim_prompt_cache

    def counting_trim(cache, n):
        rejected.append(n)
        return real_trim(cache, n)

    with tempfile.TemporaryDirectory() as d:
        def cache():
            if ssd:
                return runtime.make_cache(model, DiskKVConfig(kv_dir=d, block=4, tail=4))
            return make_prompt_cache(model)

        ref = _plain_greedy(model, cache(), prompt, 40)
        c = cache()
        got, from_draft = [], 0
        C.trim_prompt_cache = counting_trim
        try:
            for t, _, fd in lookup_generate_step(mx.array(prompt), model, c, history=prompt, num_draft_tokens=6,
                                                 max_tokens=40, sampler=make_sampler(temp=0.0), prefill_step_size=16,
                                                 stream=generation_stream):
                got.append(t)
                from_draft += fd
        finally:
            C.trim_prompt_cache = real_trim
        assert got == ref
        assert from_draft > 0, "no guess was ever accepted"
        # The count depends on the GPU: the random model's greedy path differs a little between
        # Apple chips (this case sees 4 rewinds on an M5 and 2 on the GitHub runner).
        assert sum(n > 0 for n in rejected) >= 2, f"too few rejected guesses to test the rewind: {rejected}"
        # every layer holds the prompt and the accepted tokens it processed, nothing rejected
        layers = runtime.disk_caches(c) if ssd else c
        offsets = [x.offset for x in layers]
        assert len(set(offsets)) == 1, f"layers disagree after rewinds: {offsets}"
        assert len(prompt) + len(got) - 1 <= offsets[0] <= len(prompt) + len(got)
        if ssd:
            assert runtime.disk_caches(c)[0].nb > 0
            runtime.close_caches(c)


def test_a_failed_rewind_is_an_error():
    """If the cache cannot drop rejected guesses, decoding stops loudly."""
    from mlx_lm.generate import generation_stream
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.sample_utils import make_sampler

    import anykv.lookup as L
    from anykv.diskkv import AnyKVError

    model = _llama()
    prompt = [3, 14, 15, 9, 26, 5, 35, 8, 9, 7] * 6
    real = None
    try:
        import mlx_lm.models.cache as C

        real = C.trim_prompt_cache
        C.trim_prompt_cache = lambda cache, n: 0  # a cache that cannot rewind
        with pytest.raises(AnyKVError, match="lookup"):
            for _ in L.lookup_generate_step(mx.array(prompt), model, make_prompt_cache(model), history=prompt,
                                            num_draft_tokens=6, max_tokens=40, sampler=make_sampler(temp=0.0),
                                            prefill_step_size=16, stream=generation_stream):
                pass
    finally:
        C.trim_prompt_cache = real


def test_lookup_reports_prefill_progress():
    """The prompt-lookup path reports prefill progress like mlx-lm's generator does."""
    from mlx_lm.generate import generation_stream
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.sample_utils import make_sampler

    model = _llama(1, 2.0)
    seen = []
    for _ in lookup_generate_step(mx.array(PROMPT_B), model, make_prompt_cache(model), history=PROMPT_B,
                                  num_draft_tokens=4, max_tokens=2, sampler=make_sampler(temp=0.0),
                                  prefill_step_size=16, stream=generation_stream,
                                  prompt_progress_callback=lambda done, total: seen.append((done, total))):
        pass
    assert seen == [(16, 60), (32, 60), (48, 60), (59, 60)]
