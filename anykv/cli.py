"""anykv command line: long-context generation for any mlx_lm model, K/V on the SSD."""

from __future__ import annotations

import argparse
import errno
import os
import resource
import sys
import time

# transformers' tokenizer warnings are noise here; anykv prints its own about context length.
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

DEFAULT_KV_DIR = os.path.expanduser(os.environ.get("ANYKV_KV_DIR", "~/Library/Caches/anykv"))
PREFILL_STEP = 4096  # prompt tokens per prefill chunk
NEAR_TIE = 0.5  # top-2 log-probability gap under which rounding can flip a greedy choice
PREFILL_STEP_SPILL = 16384  # for prompts that spill to the SSD, when the RAM budget has room


def _gib(n):
    return n / 2**30


def _rss_peak():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r if sys.platform == "darwin" else r * 1024


# ---------------------------------------------------------------------------
# setup helpers


def add_common(p, need_model=True):
    p.add_argument("--model", "-m", required=need_model, help="any mlx_lm model: HF repo id or local path")
    p.add_argument("--revision", help="model revision (git hash/branch) to pin")
    p.add_argument("--trust-remote-code", action="store_true",
                   help="allow a model that ships its own Python code (e.g. ERNIE-5.5) to run it. That code runs "
                        "with your permissions, so read it first")
    p.add_argument("--model-type",
                   help="load the model with this mlx_lm architecture instead of the one its config names "
                        "(for example qwen4_exp for the Qwen4 checkpoints)")
    p.add_argument("--kv-dir", default=DEFAULT_KV_DIR, help=f"where spilled K/V goes (default {DEFAULT_KV_DIR})")
    p.add_argument("--kv-ram-gb", type=float, default=None,
                   help="RAM budget for K/V across all SSD layers (default: 35%% of the memory free once the model "
                        "has loaded, 1-64 GB)")
    p.add_argument("--tail", type=int, default=None, help="recent tokens per layer always kept in RAM (default: from budget, max 4096)")
    p.add_argument("--block", type=int, default=256, help="tokens per disk block (default 256)")
    p.add_argument("--sparse", type=int, default=0, metavar="N",
                   help="approximate decode: attend to the recent tail plus the N best blocks of the rest "
                        "(RAM or SSD) per step (default 0 = exact)")
    p.add_argument("--no-native", action="store_true",
                   help="for a model that picks its own keys each step (Qwen4, DeepSeek-V3.2, GLM-5, GLM-5.3-Flash), "
                        "do not read only its picks from the SSD; use the generic modes instead (the native mode "
                        "is exact and on by default)")
    p.add_argument("--lookup", type=int, default=0, metavar="K",
                   help="prompt-lookup decoding: guess up to K (1-7) next tokens from earlier text and check "
                        "them in one pass; the same tokens as plain decoding except where two choices tie within "
                        "rounding (checking guesses in one batch rounds differently), faster when the answer "
                        "repeats the context, a little slower when it does not (default 0 = off)")
    p.add_argument("--prefill-step", type=int, default=None,
                   help=f"prompt tokens per prefill chunk (default {PREFILL_STEP}, or {PREFILL_STEP_SPILL} for a "
                        "prompt that spills to the SSD when that is at most a quarter of the RAM budget: each "
                        "chunk rereads the spilled K/V, so bigger chunks prefill faster)")
    p.add_argument("--max-context", type=int, default=1_048_576, help="refuse a prompt whose length plus --max-tokens exceeds this (default 1M)")
    p.add_argument("--os-cache", action="store_true", help="let macOS cache the K/V file in RAM (faster rereads, less honest memory)")


def available_gb():
    """Free + inactive + purgeable memory (macOS vm_stat), in GiB."""
    import subprocess

    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5).stdout
        page = int(out.split("page size of ")[1].split()[0])
        pages = 0
        for line in out.splitlines():
            if line.startswith(("Pages free", "Pages inactive", "Pages purgeable", "Pages speculative")):
                pages += int(line.split(":")[1].strip().rstrip("."))
        return pages * page / 2**30
    except Exception:
        return 8.0


def gather_limit_bytes(avail_gb):
    """Largest one-layer K+V that attention gathers for MLX's fused kernel. Past it,
    attention streams the layer in chunks: still exact, but about 3x slower. Gathering
    holds about three copies at once (the SSD read, the next layer's read-ahead and the
    joined K/V), so it gets a small share of free memory: 6%, between 2 and 32 GiB."""
    return int(min(32.0, max(2.0, 0.06 * avail_gb)) * 2**30)


def make_config(args, per_tok, n_layers):
    from .diskkv import DiskKVConfig

    from .diskkv import AnyKVError

    if args.kv_ram_gb is None:
        # A share of what is free once the model has loaded, so it shrinks when big jobs
        # run. For the generic modes it is a ceiling: RAM is used only as the context grows.
        args.kv_ram_gb = round(min(64.0, max(1.0, 0.35 * available_gb())), 1)
    if args.kv_ram_gb < 0:
        raise AnyKVError("--kv-ram-gb must be >= 0")
    if args.block <= 0:
        raise AnyKVError("--block must be > 0")
    if getattr(args, "prefill_step", None) is not None and args.prefill_step <= 0:
        raise AnyKVError("--prefill-step must be > 0")
    if args.tail is not None and args.tail < 0:
        raise AnyKVError("--tail must be >= 0")
    if args.sparse < 0:
        raise AnyKVError("--sparse must be >= 0")
    per_layer_tok = max(1, per_tok // max(1, n_layers))
    budget = int(args.kv_ram_gb * 2**30 / max(1, n_layers))
    tail = args.tail if args.tail is not None else max(args.block, min(4096, budget // per_layer_tok))
    cfg = DiskKVConfig(
        kv_dir=args.kv_dir,
        block=args.block,
        tail=tail,
        sparse_blocks=args.sparse,
        gather_bytes=0 if getattr(args, "stream", False) else gather_limit_bytes(available_gb()),
        no_os_cache=not args.os_cache,
        full_return=getattr(args, "full_return", False),
        ram_layers=getattr(args, "ram_layers", frozenset()),
    )
    # The RAM buffer also holds one prefill chunk while it is processed, and
    # sparse decoding keeps its attention buffer and block cache in RAM.
    from .diskkv import sparse_ram_tokens

    step = getattr(args, "prefill_step", None)
    if step is None:
        # A prompt that spills prefills in bigger chunks (each chunk rereads the spilled
        # K/V) when one costs at most a quarter of the budget: the chunk's room comes out
        # of the RAM pool, and a much smaller pool would slow decoding more than it saves.
        step = PREFILL_STEP
        roomy = PREFILL_STEP_SPILL * per_layer_tok * 4 <= budget
        args.prefill_step_spill = PREFILL_STEP_SPILL if roomy else PREFILL_STEP
        args.prefill_step = PREFILL_STEP
        step = args.prefill_step_spill
    else:
        args.prefill_step_spill = step
    fixed = tail + args.block + step + sparse_ram_tokens(cfg)
    pool_bytes = max(0, budget - fixed * per_layer_tok)
    cfg.pool_blocks = int(pool_bytes // (args.block * per_layer_tok))
    cfg.ram_tokens_max = cfg.pool_blocks * args.block + tail + args.block + step
    cfg.native_ram_bytes = -1 if getattr(args, "no_native", False) else int(args.kv_ram_gb * 2**30)
    cfg.native_max_tokens = int(getattr(args, "max_context", None) or cfg.native_max_tokens)
    return cfg


def check_args(args, draft=None):
    """Everything that can be checked from the arguments alone, before a model loads."""
    import math

    from .diskkv import AnyKVError

    for name, ok, want in (
        ("--block", args.block > 0, "a number of tokens above 0"),
        ("--prefill-step", args.prefill_step is None or args.prefill_step > 0, "a number of tokens above 0"),
        ("--tail", args.tail is None or args.tail >= 0, "a number of tokens, 0 or more"),
        ("--sparse", args.sparse >= 0, "a number of blocks, 0 or more"),
        ("--lookup", 0 <= getattr(args, "lookup", 0) <= 7, "from 0 to 7"),
        ("--kv-ram-gb", args.kv_ram_gb is None or (math.isfinite(args.kv_ram_gb) and args.kv_ram_gb >= 0),
         "a number of GB, 0 or more"),
        ("--max-tokens", getattr(args, "max_tokens", 1) > 0, "a number of tokens above 0"),
        ("--max-context", getattr(args, "max_context", 1) > 0, "a number of tokens above 0"),
    ):
        if not ok:
            raise AnyKVError(f"{name} must be {want}")
    if getattr(args, "model", None):
        from .runtime import check_model_path

        check_model_path(args.model)
        if draft:
            check_model_path(draft)
    if getattr(args, "lookup", 0) and (draft or args.sparse):
        raise AnyKVError(f"--lookup does not combine with {'--draft' if draft else '--sparse'}: "
                         "use one of them")
    try:
        os.makedirs(args.kv_dir, exist_ok=True)
        ok = os.path.isdir(args.kv_dir) and os.access(args.kv_dir, os.W_OK | os.X_OK)
    except OSError:
        ok = False
    if not ok:
        raise AnyKVError(f"--kv-dir {args.kv_dir} is not a folder anykv can write to")


def setup(args, draft=None):
    from . import runtime
    from .diskkv import AnyKVError, DiskKVConfig

    check_args(args, draft)
    print(f"anykv: loading {args.model} ...", file=sys.stderr)
    trust = getattr(args, "trust_remote_code", False)
    if trust:
        print("anykv: --trust-remote-code: running Python code that ships with the model", file=sys.stderr)
    model, tok, model_config = runtime.load(args.model, args.revision, return_config=True, trust_remote_code=trust,
                                             model_type=getattr(args, "model_type", None))
    args.trained_context = trained_context(model_config)
    pcfg = DiskKVConfig(kv_dir=args.kv_dir, no_os_cache=not args.os_cache)
    per_tok, n_disk, n_layers, full_return = runtime.probe(model, pcfg)
    args.full_return = full_return
    args.ram_layers = pcfg.ram_layers  # caches the probe found it cannot store on the SSD
    if full_return and args.sparse:
        print("anykv: --sparse does not apply to this model (it rebuilds its own attention from the full K/V); "
              "decoding stays exact", file=sys.stderr)
        args.sparse = 0
    cfg = make_config(args, per_tok, n_disk)
    from . import native

    if cfg.native_ram_bytes >= 0 and native.native_layers(model):
        ok, why = native.probe(model, cfg)
        if not ok:
            print(f"anykv: native picking did not match stock on this model ({why}); using the generic "
                  "modes instead", file=sys.stderr)
            cfg.native_ram_bytes = -1
    if cfg.native_ram_bytes >= 0 and native.native_layers(model):
        if args.sparse:
            print("anykv: this model picks its own keys each step, so --sparse is not needed: decoding reads "
                  "only the model's picks and stays exact", file=sys.stderr)
            args.sparse = cfg.sparse_blocks = 0
        print(f"anykv: native picking for {len(native.native_layers(model))} attention layers: each step reads "
              "only the keys the model picks (exact)", file=sys.stderr)
    for flag, on in (("--draft", bool(draft)), ("--lookup", getattr(args, "lookup", 0) > 0)):
        if on:  # say so now, not after the draft model loads and the prompt is read
            caches = runtime.make_cache(model, cfg, allow_none=True)
            try:
                why = rewind_blocker(caches, model)
            finally:
                runtime.close_caches(caches)
            if why:
                raise AnyKVError(f"{flag} needs a cache that can drop rejected guesses, but {why} "
                                 f"(output would be wrong). Run it without {flag}.")
    draft_model = None
    if draft:
        print(f"anykv: loading draft model {draft} ...", file=sys.stderr)
        from mlx_lm import load as mlx_load

        try:
            draft_model, dtok = mlx_load(draft, **runtime.trust_kwargs(trust))
        except Exception as e:  # noqa: BLE001 - the same readable message as for the main model
            raise AnyKVError("draft model: " + runtime._load_error(draft, e)) from e
        if dtok.vocab_size != tok.vocab_size:
            from .diskkv import AnyKVError

            raise AnyKVError("draft model must share the main model's tokenizer (vocab sizes differ)")
    if n_disk == 0 and not (cfg.native_ram_bytes >= 0 and native.native_layers(model)):
        from mlx_lm.models.cache import make_prompt_cache

        kinds = sorted({type(c).__name__ for c in make_prompt_cache(model)})
        print(f"anykv: this model has no standard K/V cache to move to the SSD (its caches: {', '.join(kinds)}), "
              "so it runs exactly like stock mlx-lm: 0 layers on SSD", file=sys.stderr)
        return model, tok, cfg, per_tok, draft_model
    if cfg.native_ram_bytes >= 0 and native.native_layers(model):
        how = native.describe(native.plan(model, cfg, cfg.native_ram_bytes), cfg.native_max_tokens,
                              cfg.native_ram_bytes)
        print(f"anykv: K/V RAM budget {args.kv_ram_gb:g} GB for those layers: {how}; kv-dir {cfg.kv_dir}",
              file=sys.stderr)
        return model, tok, cfg, per_tok, draft_model
    print(
        f"anykv: {n_disk}/{n_layers} K/V caches on SSD, {per_tok / 1024:.1f} KiB K/V per token; "
        f"K/V RAM budget {args.kv_ram_gb:g} GB (first {cfg.tail + cfg.pool_blocks * cfg.block:,} tokens stay in RAM, "
        f"then the newest {cfg.tail:,} plus SSD); "
        f"{'sparse ' + str(cfg.sparse_blocks) + ' blocks' if cfg.sparse_blocks else 'exact attention'}"
        f"{' (full-K/V mode: the model computes attention itself)' if cfg.full_return else ''}; "
        f"kv-dir {cfg.kv_dir}",
        file=sys.stderr,
    )
    return model, tok, cfg, per_tok, draft_model


def encode_chat(tok, messages):
    if getattr(tok, "has_chat_template", False) or getattr(tok, "chat_template", None):
        return tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
    text = "\n\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\n\nassistant:"
    return tok.encode(text)


def read_doc(path):
    if path in (None, ""):
        return None
    import stat

    from .diskkv import AnyKVError

    if path == "-":
        text, name = sys.stdin.buffer.read().decode("utf-8", errors="replace"), "stdin"
    else:
        name = path
        try:
            mode = os.stat(path).st_mode
        except OSError:
            raise AnyKVError(f"no such file: {path}") from None
        # regular files and pipes such as <(cmd); not directories, devices or sockets
        if not (stat.S_ISREG(mode) or stat.S_ISFIFO(mode)):
            raise AnyKVError(f"not a readable text file: {path}")
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                text = f.read()
        except OSError as e:
            raise AnyKVError(f"cannot read {path}: {e.strerror or e}") from None
    if not text.strip():
        raise AnyKVError(f"{name} is empty: there is nothing to read")
    return text


def user_message(doc, question):
    if doc is None:
        return question
    return f"<document>\n{doc}\n</document>\n\n{question}"


def _cache_offset(caches):
    """Tokens held by a cache list (from the first cache that reports an offset)."""
    for c in caches:
        off = getattr(c, "offset", None)
        if isinstance(off, int):
            return off
        inner = getattr(c, "caches", None)
        if inner:
            off = _cache_offset(list(inner))
            if off is not None:
                return off
    return None


def trained_context(config):
    """The context length the model's config.json advertises, if any."""
    if not isinstance(config, dict):
        return None
    for c in (config, config.get("text_config")):
        n = c.get("max_position_embeddings") if isinstance(c, dict) else None
        if isinstance(n, int) and n > 0:
            return n
    return None


def rewind_blocker(caches, model):
    """Why --draft/--lookup cannot run on these caches (they must drop rejected guesses
    exactly), or None. Every leaf cache must be an anykv SSD cache or a plain K/V cache."""
    from mlx_lm.models.cache import KVCache

    from .diskkv import DiskKVCache

    if len(caches) != len(model.layers):
        return "this model shares caches between layers"
    bad, native = set(), False
    stack = list(caches)
    while stack:
        c = stack.pop()
        inner = getattr(c, "caches", None)
        if isinstance(inner, (list, tuple)):
            stack += list(inner)
        elif getattr(c, "anykv_native", False):
            native = True
        elif not (isinstance(c, DiskKVCache) or type(c) is KVCache):
            bad.add(type(c).__name__)
    if native:
        return "native picking cannot rewind its picks (add --no-native to use the generic modes)"
    if bad:
        return f"this model keeps caches that cannot rewind ({', '.join(sorted(bad))})"
    return None


class Session:
    """Model + SSD cache that remembers which tokens it holds, so follow-up turns
    only process the new suffix (the cache is rewound to the shared prefix)."""

    def __init__(self, model, tok, cfg, per_tok, args, draft_model=None):
        self.model, self.tok, self.cfg, self.per_tok, self.args = model, tok, cfg, per_tok, args
        self.draft = draft_model
        self.caches = None
        self.n_main = 0
        self.held = []  # tokens whose K/V are in the main model's cache

    def reset(self):
        from . import runtime

        if self.caches is not None:
            runtime.close_caches(self.caches)
        self.caches, self.held = None, []

    def _fresh(self):
        from mlx_lm.models.cache import make_prompt_cache

        from . import runtime

        from .diskkv import AnyKVError, DiskKVCache

        self.reset()
        self.caches = runtime.make_cache(self.model, self.cfg, allow_none=True)
        self.n_main = len(self.caches)
        for flag, on in (("--draft", self.draft is not None), ("--lookup", getattr(self.args, "lookup", 0) > 0)):
            why = rewind_blocker(self.caches, self.model) if on else None
            if why:
                self.reset()
                raise AnyKVError(f"{flag} needs a cache that can drop rejected guesses, but {why} "
                                 f"(output would be wrong). Run it without {flag}.")
        if self.draft is not None:
            self.caches = self.caches + make_prompt_cache(self.draft)

    def _rewind_to(self, n_keep):
        """Trim every cache to the same prefix of at most n_keep tokens; return its
        length, or 0 if impossible. Main and draft caches are trimmed separately
        (speculative decoding can leave the draft a token behind)."""
        from mlx_lm.models.cache import can_trim_prompt_cache, trim_prompt_cache

        groups = [self.caches[: self.n_main]]
        if self.draft is not None:
            groups.append(self.caches[self.n_main :])
        offs = [_cache_offset(g) for g in groups]
        if any(o is None for o in offs):
            return 0
        n_keep = min([n_keep] + offs)
        if n_keep <= 0:
            return 0
        for g, off in zip(groups, offs):
            if off > n_keep and not can_trim_prompt_cache(g):
                return 0
        try:
            for g, off in zip(groups, offs):
                if off > n_keep and trim_prompt_cache(g, off - n_keep) != off - n_keep:
                    return 0
        except Exception:  # noqa: BLE001 - a layer that can't rewind this far (it may have
            return 0  # trimmed others first): the caller starts over with fresh caches
        return n_keep

    def generate(self, tokens, max_tokens, temp=0.0, top_p=1.0, on_text=None):
        """Generate after ``tokens`` (full conversation). Returns (text, stats)."""
        from mlx_lm.generate import stream_generate
        from mlx_lm.sample_utils import make_sampler

        from . import runtime
        from .diskkv import AnyKVError

        if len(tokens) + max_tokens > self.args.max_context:
            raise AnyKVError(f"prompt ({len(tokens)} tokens) + max tokens exceeds --max-context {self.args.max_context}")
        trained = getattr(self.args, "trained_context", None)
        if trained and len(tokens) > trained and not getattr(self, "_warned_len", False):
            self._warned_len = True
            print(f"anykv: warning: the prompt ({len(tokens):,} tokens) is longer than this model was trained for "
                  f"({trained:,}); anykv still serves it exactly, but the model's answers may be poor",
                  file=sys.stderr)

        if max_tokens <= 0:
            raise AnyKVError("--max-tokens must be > 0")
        from .diskkv import new_io_window

        new_io_window()
        common = 0
        if self.caches is not None:
            for a, b in zip(self.held, tokens):
                if a != b:
                    break
                common += 1
            common = min(common, len(tokens) - 1)  # always feed at least one token
        try:
            if self.caches is not None and common > 0:
                common = self._rewind_to(common)
        except BaseException:
            # Interrupted partway (Ctrl-C while a stalled disk is retried): some layers
            # may be trimmed and others not, so nothing in the cache can be trusted.
            self.reset()
            raise
        if self.caches is None or common == 0:
            self._fresh()
            common = 0
        self.held = list(tokens[:common])
        new = tokens[common:]
        from . import native

        if native._picked(self.caches):
            # Native layers write every token past their RAM prefix to the SSD.
            needed = native.ssd_bytes(self.caches, len(tokens) + max_tokens) - native.ssd_bytes(self.caches, common)
        else:
            ram_tokens = self.cfg.tail + self.cfg.pool_blocks * self.cfg.block
            spill_after = max(0, len(tokens) + max_tokens - ram_tokens)
            spill_now = max(0, common - ram_tokens)
            needed = (spill_after - spill_now) * self.per_tok
        runtime.check_disk(self.cfg.kv_dir, needed)
        step = prefill_step_for(self.cfg, self.args, len(tokens))

        sampler = make_sampler(temp=temp, top_p=top_p)
        out_tokens, text, last = [], [], None
        t0 = time.perf_counter()
        lookup = getattr(self.args, "lookup", 0)
        if lookup and self.draft is None:
            from .lookup import stream_lookup

            responses = stream_lookup(
                self.model, self.tok, new, history=list(tokens), max_tokens=max_tokens, sampler=sampler,
                prompt_cache=self.caches, prefill_step_size=step, num_draft_tokens=lookup,
                prompt_progress_callback=PrefillProgress(),
            )
        else:
            if self.draft is not None and len(new) >= PrefillProgress.MIN_TOKENS:
                print("anykv: no progress lines with --draft (mlx-lm's speculative decoding does not report "
                      "them); the prompt is being read", file=sys.stderr, flush=True)
            responses = stream_generate(
                self.model, self.tok, new, max_tokens=max_tokens, sampler=sampler,
                prompt_cache=self.caches, prefill_step_size=step,
                draft_model=self.draft, prompt_progress_callback=PrefillProgress(),
            )
        try:
            for r in responses:
                last = r
                out_tokens.append(r.token)
                text.append(r.text)
                if on_text:
                    on_text(r.text)
        except KeyboardInterrupt:
            self.reset()  # cache contents are now unknown; start clean next turn
            raise
        except BaseException:
            self.reset()
            raise
        # Take what the cache really holds from the cache itself.
        dks = runtime.disk_caches(self.caches)
        held_n = dks[0].offset if dks else 0
        self.held = (list(tokens) + out_tokens)[:held_n]
        stats = {
            "prompt_tokens": len(tokens),
            "new_prompt_tokens": len(new),
            "gen_tokens": len(out_tokens),
            "prompt_tps": last.prompt_tps if last else 0.0,
            "gen_tps": last.generation_tps if last else 0.0,
            "peak_gpu_gib": last.peak_memory if last else 0.0,
            "seconds": time.perf_counter() - t0,
            "disk_gib": sum(c.store.bytes_written for c in runtime.disk_caches(self.caches) if c.store) / 2**30,
            "finish": last.finish_reason if last else None,
            "sparse_engaged": any(getattr(c, "_slots", None) is not None for c in dks),
            "streamed": any(getattr(c, "streamed_calls", 0) for c in dks),
        }
        return "".join(text), out_tokens, stats


def _duration(seconds):
    m = int(seconds // 60)
    return f"{m // 60} h {m % 60:02d} min" if m >= 60 else (f"{m} min" if m else f"{int(seconds)} s")


class PrefillProgress:
    """Reports how far a long prompt has got, at most once a minute, so a prefill
    that takes hours is visibly moving. Prompts under MIN_TOKENS stay silent."""

    MIN_TOKENS = 32_768
    EVERY_S = 60.0

    def __init__(self, file=None, clock=time.perf_counter):
        self.file, self.clock = file, clock
        self.t0 = self.last_t = clock()
        self.last_done = 0

    def __call__(self, done, total):
        now = self.clock()
        if total < self.MIN_TOKENS or done >= total or now - self.last_t < self.EVERY_S:
            return
        # Speed over the last interval: prefill slows as the context grows, so the
        # average since the start would promise too early a finish.
        rate = (done - self.last_done) / (now - self.last_t)
        left = f", about {_duration((total - done) / rate)} left at this speed" if rate > 0 else ""
        print(f"anykv: prompt {done:,} of {total:,} tokens read ({100 * done / total:.0f}%) in "
              f"{_duration(now - self.t0)}, {rate:,.0f} tok/s now{left}",
              file=self.file or sys.stderr, flush=True)
        self.last_t, self.last_done = now, done


def print_stats(s, file=sys.stderr):
    print(
        f"\n[anykv] prompt {s['prompt_tokens']} tok ({s['new_prompt_tokens']} new) at {s['prompt_tps']:.1f} tok/s | "
        f"generated {s['gen_tokens']} tok at {s['gen_tps']:.1f} tok/s | peak GPU {s['peak_gpu_gib']:.2f} GB | "
        f"K/V written to SSD {s['disk_gib']:.2f} GiB",
        file=file,
    )


# ---------------------------------------------------------------------------
# commands


def cmd_run(args):
    doc = read_doc(args.file)
    if not args.prompt and doc is None:
        from .diskkv import AnyKVError

        raise AnyKVError("give --prompt and/or a file")
    model, tok, cfg, per_tok, draft = setup(args, args.draft)
    sess = Session(model, tok, cfg, per_tok, args, draft)
    q = args.prompt or "Summarize this document."
    tokens = encode_chat(tok, [{"role": "user", "content": user_message(doc, q)}]) if not args.raw else tok.encode(user_message(doc, q))
    print(f"anykv: prompt is {len(tokens)} tokens", file=sys.stderr)
    _, _, stats = sess.generate(tokens, args.max_tokens, args.temp, args.top_p,
                                on_text=lambda t: (sys.stdout.write(t), sys.stdout.flush()))
    sys.stdout.write("\n")
    print_stats(stats)
    sess.reset()
    return 0


def cmd_chat(args):
    from .diskkv import AnyKVError

    if args.file == "-":
        raise AnyKVError("chat reads your messages from the keyboard, so its document cannot come from stdin: "
                         "save it to a file, or use `anykv run ... - -p QUESTION`")
    doc = read_doc(args.file)  # before the model loads: a bad file should not cost a long load
    model, tok, cfg, per_tok, draft = setup(args, args.draft)
    sess = Session(model, tok, cfg, per_tok, args, draft)
    messages = []
    pending_doc = doc
    print("anykv chat. Commands: /reset (forget conversation), /stats, /quit. Ctrl-C stops a reply.", file=sys.stderr)
    if doc is not None:
        print(f"anykv: document loaded ({len(doc):,} characters); it is sent with your first message.", file=sys.stderr)
    last_stats = None
    while True:
        try:
            line = input("\nyou> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        line = line.strip()
        if not line:
            continue
        if line in ("/quit", "/exit"):
            break
        if line == "/reset":
            messages, pending_doc = [], doc
            sess.reset()
            print("(conversation cleared)")
            continue
        if line == "/stats":
            print_stats(last_stats, sys.stdout) if last_stats else print("(no reply yet)")
            continue
        content = user_message(pending_doc, line)
        messages.append({"role": "user", "content": content})
        tokens = encode_chat(tok, messages)
        # A long prompt prints progress lines first: start the reply line only when it begins.
        label = ["bot> "]
        if len(tokens) < PrefillProgress.MIN_TOKENS:
            sys.stdout.write(label.pop())
            sys.stdout.flush()

        def on_text(t, label=label):
            sys.stdout.write((label.pop() if label else "") + t)
            sys.stdout.flush()

        try:
            text, _, last_stats = sess.generate(tokens, args.max_tokens, args.temp, args.top_p, on_text=on_text)
        except KeyboardInterrupt:
            print("\n(stopped)")
            messages.pop()
            continue
        except Exception as e:  # keep the chat alive on a per-turn error
            print(f"\nanykv: error: {e}", file=sys.stderr)
            messages.pop()
            continue
        pending_doc = None
        messages.append({"role": "assistant", "content": text})
        print_stats(last_stats)
    sess.reset()
    return 0


FILLER = (
    "Record {i}: the shipment logged at dock {d} carried {n} crates of {item}, "
    "inspected by {who}, and was cleared at hour {h}. "
)
ITEMS = ["copper wire", "oranges", "glass panes", "wool", "ball bearings", "paper", "rice", "solar cells"]
WHO = ["Avery", "Brook", "Casey", "Devon", "Emery", "Finley", "Gray", "Harper"]


def synthetic_doc(tok, n_tokens, needle_at=0.37):
    """Deterministic text of about n_tokens with one 'needle' fact to retrieve."""
    per = max(1, len(tok.encode(FILLER.format(i=1000, d=12, n=345, item="oranges", who="Avery", h=14))))
    count = max(1, n_tokens // per)
    lines = []
    k = int(count * needle_at)
    for i in range(count):
        if i == k:
            lines.append("Important: the vault access code is 7319-ALDER. ")
        lines.append(FILLER.format(i=i, d=i % 40, n=(i * 37) % 900 + 10, item=ITEMS[i % 8], who=WHO[(i * 3) % 8], h=i % 24))
    return "".join(lines)


def build_prompt(tok, args):
    doc = read_doc(args.file) if args.file else synthetic_doc(tok, args.context)
    q = args.prompt or "What is the vault access code mentioned in the document? Answer briefly."
    return encode_chat(tok, [{"role": "user", "content": user_message(doc, q)}])


def prefill_step_for(cfg, args, n_tokens):
    """Prompt tokens per prefill chunk. A prompt that spills rereads the SSD every
    chunk, so it uses bigger ones. verify and bench give stock the same chunks."""
    if n_tokens > cfg.tail + cfg.pool_blocks * cfg.block:
        return getattr(args, "prefill_step_spill", args.prefill_step)
    return args.prefill_step


def stock_generate(model, tok, tokens, max_tokens, prefill_step, gaps=None):
    """Stock mlx_lm greedy decoding. With a list as gaps, appends the log-probability
    gap between the top two tokens at each step (how near a tie each choice was)."""
    import mlx.core as mx
    from mlx_lm.generate import stream_generate
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.sample_utils import make_sampler

    cache = make_prompt_cache(model)
    out, last = [], None
    for r in stream_generate(model, tok, tokens, max_tokens=max_tokens, sampler=make_sampler(temp=0.0),
                             prompt_cache=cache, prefill_step_size=prefill_step,
                             prompt_progress_callback=PrefillProgress()):
        out.append(r.token)
        last = r
        if gaps is not None:
            top2 = mx.sort(r.logprobs.astype(mx.float32))[-2:].tolist()
            gaps.append(top2[1] - top2[0])
    del cache
    return out, last


def cmd_verify(args):
    """Greedy output of anykv (forced onto the SSD) vs stock mlx_lm."""
    import mlx.core as mx

    if args.tail is None:
        args.tail = 256  # force most of the context onto the SSD
    if args.kv_ram_gb is None:
        args.kv_ram_gb = 0.0  # no RAM pool unless asked
    model, tok, cfg, per_tok, _ = setup(args)
    tokens = build_prompt(tok, args)
    from . import native

    if cfg.native_ram_bytes >= 0 and native.native_layers(model):
        where = (f"native-picking layers keep {cfg.native_ram_bytes / 2**30:g} GB of K/V in RAM "
                 f"(at least {native.MIN_CACHE_BLOCKS} picked blocks each), the rest on the SSD")
    else:
        where = f"SSD layers keep only {cfg.tail} recent tokens in RAM"
    print(f"anykv verify: prompt {len(tokens)} tokens, {args.max_tokens} greedy tokens, {where}", file=sys.stderr)

    mx.reset_peak_memory()
    gaps = []
    ref, rlast = stock_generate(model, tok, tokens, args.max_tokens, prefill_step_for(cfg, args, len(tokens)), gaps)
    stock_peak = mx.get_peak_memory()
    mx.clear_cache()
    mx.reset_peak_memory()
    sess = Session(model, tok, cfg, per_tok, args)
    _, got, stats = sess.generate(tokens, args.max_tokens)
    any_peak = mx.get_peak_memory()
    sess.reset()

    n = min(len(ref), len(got))
    first = next((i for i in range(n) if ref[i] != got[i]), None)
    print(f"stock : {tok.decode(ref)!r}")
    print(f"anykv : {tok.decode(got)!r}")
    print(f"peak GPU memory: stock {_gib(stock_peak):.2f} GiB, anykv {_gib(any_peak):.2f} GiB; "
          f"K/V written to SSD {stats['disk_gib']:.2f} GiB")
    if first is None and len(ref) == len(got):
        print(f"PASS: {len(ref)}/{len(ref)} greedy tokens identical to stock mlx_lm")
        return 0
    if first is None:
        first = n
    print(f"FAIL: first difference at generated token {first} "
          f"(stock {tok.decode(ref[first:first + 1])!r} vs anykv {tok.decode(got[first:first + 1])!r}); "
          f"{first}/{len(ref)} tokens matched before it")
    gap = f"stock's top two tokens there were {gaps[first]:.3f} apart in log-probability" if first < len(gaps) else ""
    rounding = [f for f, on in (("--lookup", getattr(args, "lookup", 0)), ("--stream", getattr(args, "stream", False)),
                                ("streaming a layer too big to gather", stats.get("streamed") and not getattr(args, "stream", False)))
                if on]
    if args.sparse and stats.get("sparse_engaged"):
        print("expected: --sparse is approximate (it attends to only some of the context), so it can differ "
              "from stock. Judge it by its answers, not by this check.")
    elif rounding and first < len(gaps) and gaps[first] <= NEAR_TIE:
        print(f"{gap}: a near-tie. {' and '.join(rounding)} {'round' if len(rounding) > 1 else 'rounds'} differently from stock "
              f"({'checking guesses in one batch' if '--lookup' in rounding else 'fp32 attention'}), "
              "so a choice this close can flip. Without it this check should pass.")
    else:
        print((gap + ". " if gap else "") + "This is not explained by rounding: "
              + ("plain decoding should match stock bit for bit" if not rounding else "the choice was not close")
              + ". Please report it with this output.")
    return 1


def cmd_bench(args):
    import mlx.core as mx

    model, tok, cfg, per_tok, _ = setup(args)
    tokens = build_prompt(tok, args)
    print(f"anykv bench: prompt {len(tokens)} tokens, {args.max_tokens} generated", file=sys.stderr)
    rows = []
    if not args.skip_stock:
        mx.clear_cache()
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        ref, r = stock_generate(model, tok, tokens, args.max_tokens, prefill_step_for(cfg, args, len(tokens)))
        rows.append(("stock mlx_lm", r.prompt_tps, r.generation_tps, mx.get_peak_memory(), time.perf_counter() - t0, 0.0, tok.decode(ref)))
    mx.clear_cache()
    mx.reset_peak_memory()
    sess = Session(model, tok, cfg, per_tok, args)
    t0 = time.perf_counter()
    _, got, s = sess.generate(tokens, args.max_tokens)
    rows.append(("anykv", s["prompt_tps"], s["gen_tps"], mx.get_peak_memory(), time.perf_counter() - t0, s["disk_gib"], tok.decode(got)))
    if not args.skip_stock:
        n = min(len(ref), len(got))
        same = next((i for i in range(n) if ref[i] != got[i]), n)
        print(f"greedy tokens identical: {same}/{len(ref)}" + ("" if same == len(ref) == len(got) else " (differs)"))
    sess.reset()
    print(f"\n{'runtime':<14}{'prefill tok/s':>15}{'decode tok/s':>14}{'peak GPU GiB':>14}{'total s':>10}{'SSD GiB':>9}")
    for name, ptps, gtps, peak, secs, disk, _ in rows:
        print(f"{name:<14}{ptps:>15.1f}{gtps:>14.1f}{_gib(peak):>14.2f}{secs:>10.1f}{disk:>9.2f}")
    for name, *_, out in rows:
        print(f"{name} answer: {out.strip()[:200]!r}")
    print(f"process peak RSS: {_gib(_rss_peak()):.2f} GiB")
    return 0


def _package_path():
    """A folder holding only this anykv package (a symlink to it), for another Python's
    path: adding the folder anykv is installed in could also expose this environment's
    other packages, built for a different Python."""
    pkg = os.path.dirname(os.path.abspath(__file__))
    try:
        import hashlib

        tag = hashlib.sha1(os.path.realpath(pkg).encode()).hexdigest()[:12]  # one per install
        shim = os.path.join(os.path.expanduser("~/Library/Caches/anykv"), "python-path", tag)
        os.makedirs(shim, exist_ok=True)
        link = os.path.join(shim, "anykv")
        if os.path.realpath(link) != os.path.realpath(pkg):
            tmp = f"{link}.{os.getpid()}"
            os.symlink(pkg, tmp)
            os.replace(tmp, link)  # atomic: a concurrent run sees the old or the new link
        return shim
    except OSError:
        return os.path.dirname(pkg)


def _maybe_run_in_omlx(args):
    """Models oMLX has its own code for (GLM-5.3-Flash) load only with oMLX's Python:
    when the app is installed, run this same command there instead."""
    from . import runtime

    if os.environ.get("ANYKV_IN_OMLX") or not getattr(args, "model", None) or runtime.in_omlx():
        return
    found = runtime.omlx_runtime()  # first: without oMLX there is nothing to look up
    if found is None:
        return
    mt = getattr(args, "model_type", None) or runtime.model_type_of(args.model, getattr(args, "revision", None))
    if mt not in runtime.OMLX_MODEL_TYPES:
        return
    py, paths = found
    env = dict(os.environ, ANYKV_IN_OMLX="1",
               PYTHONPATH=os.pathsep.join(paths + [_package_path()] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]))
    print(f"anykv: {mt} runs on oMLX's model code; continuing with oMLX's Python", file=sys.stderr)
    sys.stderr.flush()
    sys.stdout.flush()
    os.execve(py, [py, "-m", "anykv.cli", *sys.argv[1:]], env)


def main(argv=None):
    from . import __version__

    ap = argparse.ArgumentParser(prog="anykv", description=__doc__)
    ap.add_argument("--version", action="version", version=f"anykv {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="answer one prompt about an (optionally huge) file")
    add_common(p)
    p.add_argument("file", nargs="?", help="text file to put in context ('-' for stdin)")
    p.add_argument("--prompt", "-p", help="question or instruction")
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--temp", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--draft", help="smaller model with the same tokenizer for speculative decoding")
    p.add_argument("--raw", action="store_true", help="skip the chat template")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("chat", help="interactive chat, optionally about a file")
    add_common(p)
    p.add_argument("file", nargs="?", help="text file to load into the conversation")
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--temp", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--draft", help="smaller model with the same tokenizer for speculative decoding")
    p.set_defaults(fn=cmd_chat)

    for name, fn, helptext in (("verify", cmd_verify, "check greedy output is identical to stock mlx_lm"),
                               ("bench", cmd_bench, "compare peak memory and speed with stock mlx_lm")):
        p = sub.add_parser(name, help=helptext)
        add_common(p)
        p.add_argument("file", nargs="?", help="text file (default: synthetic document with a hidden fact)")
        p.add_argument("--context", type=int, default=4096 if name == "verify" else 32768, help="synthetic document size in tokens")
        p.add_argument("--prompt", "-p")
        p.add_argument("--max-tokens", type=int, default=48 if name == "verify" else 64)
        if name == "bench":
            p.add_argument("--skip-stock", action="store_true", help="only run anykv (stock would not fit)")
        else:
            p.add_argument("--stream", action="store_true",
                           help="test the chunked fallback used for layers too big to gather (fp32; may differ at near-ties)")
        p.set_defaults(fn=fn)

    args = ap.parse_args(argv)
    from .diskkv import AnyKVError

    # A quoted ~/... path: expand it once, before anything (the oMLX hand-off included) reads it.
    for name in ("model", "draft", "kv_dir"):
        if isinstance(getattr(args, name, None), str):
            setattr(args, name, os.path.expanduser(getattr(args, name)))
    if argv is None:
        _maybe_run_in_omlx(args)

    try:
        return args.fn(args)
    except AnyKVError as e:
        print(f"anykv: error: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nanykv: interrupted", file=sys.stderr)
        return 130
    except ValueError as e:
        print(f"anykv: error: {e}", file=sys.stderr)
        return 2
    except BrokenPipeError:
        # The reader went away (`anykv run ... | head`): stop quietly, as other tools do.
        try:
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        except OSError:
            pass
        return 141
    except OSError as e:
        from .diskkv import _TRANSIENT_ERRNOS

        kv_dir = os.path.realpath(os.path.expanduser(getattr(args, "kv_dir", None) or DEFAULT_KV_DIR))
        name = e.filename
        where = os.path.realpath(os.fspath(name)) if isinstance(name, (str, os.PathLike)) else None
        if where is not None and not (where == kv_dir or where.startswith(kv_dir + os.sep)):
            # Not the K/V disk (K/V reads and writes go through open files, with no name).
            print(f"anykv: error: {e}", file=sys.stderr)
            return 2
        if e.errno in (errno.ENOSPC, errno.EDQUOT):
            hint = "The K/V disk is full: free space or use --kv-dir on a larger disk."
        elif e.errno in _TRANSIENT_ERRNOS or e.errno == errno.ENODEV:
            hint = "The K/V disk stopped responding. Check its cable and that it is still mounted, then run again."
        else:
            hint = "Check that --kv-dir is on a disk with free space that you can write to."
        print(f"anykv: error: disk I/O failed ({e}). {hint} anykv's own K/V files are removed "
              "automatically when it exits.", file=sys.stderr)
        return 2
    except Exception as e:  # noqa: BLE001 - one readable line instead of a traceback
        print(f"anykv: error: unexpected {type(e).__name__}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
