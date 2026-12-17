"""The command line's guards: what it refuses and when, what it tells the user, how it
checks the disk, and how a chat survives an interrupted rewind."""

import errno
import os
import sys
import tempfile
import time
import types

import mlx.core as mx
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))

from arch_sweep import OVERRIDES, build  # noqa: E402

import anykv.diskkv as d  # noqa: E402
from anykv import cli, native, runtime  # noqa: E402
from anykv.diskkv import AnyKVError, DiskKVConfig  # noqa: E402


_TMP = None  # this test's own temporary folder (pytest removes it)


@pytest.fixture(autouse=True)
def setup(tmp_path):
    global _TMP
    _TMP = str(tmp_path)
    runtime.install()
    old = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(0)
    yield
    mx.set_default_device(old)


def _args(**kw):
    a = dict(model=None, kv_dir=_TMP, kv_ram_gb=None, block=256, tail=None, sparse=0, lookup=0,
             prefill_step=None, max_tokens=8, max_context=1 << 20, os_cache=False, no_native=False, stream=False,
             revision=None, trust_remote_code=False, model_type=None)
    a.update(kw)
    return types.SimpleNamespace(**a)


def _dsa(arch="deepseek_v32"):
    mx.random.seed(0)
    m = build(arch, OVERRIDES[arch])
    m.eval()
    mx.eval(m.parameters())
    return m


# ---- reading the document ------------------------------------------------------------


def test_unreadable_file_is_named_not_blamed_on_the_kv_disk(tmp_path):
    f = tmp_path / "notes.txt"
    f.write_text("hello")
    f.chmod(0)
    try:
        if os.access(f, os.R_OK):
            pytest.skip("running as a user who can read anything")
        with pytest.raises(AnyKVError, match="cannot read .*notes.txt"):
            cli.read_doc(str(f))
    finally:
        f.chmod(0o644)


def test_empty_document_is_refused(tmp_path, monkeypatch):
    f = tmp_path / "empty.txt"
    f.write_text("  \n")
    with pytest.raises(AnyKVError, match="empty"):
        cli.read_doc(str(f))
    monkeypatch.setattr(sys, "stdin", types.SimpleNamespace(buffer=types.SimpleNamespace(read=lambda: b"")))
    with pytest.raises(AnyKVError, match="stdin is empty"):
        cli.read_doc("-")


def test_stdin_is_decoded_like_a_file(monkeypatch):
    """Bytes that are not UTF-8 get replacement characters, as they do from a file path."""
    monkeypatch.setattr(sys, "stdin", types.SimpleNamespace(buffer=types.SimpleNamespace(read=lambda: b"caf\xe9 ok")))
    assert cli.read_doc("-") == "caf� ok"


def test_chat_refuses_a_document_on_stdin():
    with pytest.raises(AnyKVError, match="cannot come from stdin"):
        cli.cmd_chat(types.SimpleNamespace(file="-"))


def test_chat_checks_its_file_before_loading_the_model(monkeypatch):
    monkeypatch.setattr(cli, "setup", lambda *a: pytest.fail("the model was loaded before the file was checked"))
    with pytest.raises(AnyKVError, match="no such file"):
        cli.cmd_chat(types.SimpleNamespace(file="/nonexistent/contrat.txt", draft=None))


# ---- arguments checked before the model loads -----------------------------------------


@pytest.mark.parametrize("kw,msg", [
    ({"kv_ram_gb": float("inf")}, "--kv-ram-gb must be a number of GB"),
    ({"kv_ram_gb": -1.0}, "--kv-ram-gb must be a number of GB"),
    ({"kv_ram_gb": float("nan")}, "--kv-ram-gb must be a number of GB"),
    ({"lookup": 9}, "--lookup must be from 0 to 7"),
    ({"lookup": 3, "sparse": 2}, "--lookup does not combine with --sparse"),
    ({"max_context": 0}, "--max-context must be"),
])
def test_bad_arguments_are_refused_before_loading(kw, msg):
    with pytest.raises(AnyKVError, match=msg):
        cli.check_args(_args(**kw))


def test_unwritable_kv_dir_is_refused_before_loading(tmp_path):
    blocker = tmp_path / "a-file"
    blocker.write_text("x")
    with pytest.raises(AnyKVError, match="--kv-dir .* is not a folder anykv can write to"):
        cli.check_args(_args(kv_dir=str(blocker / "kv")))


def test_setup_checks_arguments_before_loading(monkeypatch):
    monkeypatch.setattr(runtime, "load", lambda *a, **k: pytest.fail("loaded before checking the arguments"))
    with pytest.raises(AnyKVError, match="--lookup does not combine with --draft"):
        cli.setup(_args(model="x", lookup=2), draft="some-draft")


def test_missing_local_model_folder_is_named():
    for path in ("/nonexistent/Qwen3-1.7B-4bt", "./not-here", "a/b/c"):
        with pytest.raises(AnyKVError, match="no such model folder"):
            runtime.check_model_path(path)
    runtime.check_model_path("mlx-community/Qwen3-1.7B-4bit")  # a hub id is left to the hub


# ---- error messages from main ---------------------------------------------------------


def _main_with(monkeypatch, exc, kv_dir):
    def boom(args):
        raise exc

    monkeypatch.setattr(cli, "cmd_run", boom)
    return cli.main(["run", "-m", "x", "-p", "q", "--kv-dir", kv_dir])


def test_os_error_outside_the_kv_dir_gets_no_disk_hint(monkeypatch, capsys, tmp_path):
    rc = _main_with(monkeypatch, PermissionError(errno.EACCES, "Permission denied", "/some/model/weights"),
                    str(tmp_path))
    err = capsys.readouterr().err
    assert rc == 2 and "Permission denied" in err and "--kv-dir" not in err


def test_kv_disk_errors_keep_their_hint(monkeypatch, capsys, tmp_path):
    rc = _main_with(monkeypatch, OSError(errno.ENOSPC, "No space left on device"), str(tmp_path))
    err = capsys.readouterr().err
    assert rc == 2 and "K/V disk is full" in err


def test_a_closed_pipe_ends_quietly(monkeypatch, capsys, tmp_path):
    real = os.dup2
    monkeypatch.setattr(os, "dup2", lambda a, b: None)  # leave pytest's stdout alone
    rc = _main_with(monkeypatch, BrokenPipeError(errno.EPIPE, "Broken pipe"), str(tmp_path))
    monkeypatch.setattr(os, "dup2", real)
    assert rc == 141 and capsys.readouterr().err == ""


# ---- --draft and --lookup -------------------------------------------------------------


def test_rewind_check_looks_inside_cache_lists(tmp_path):
    """DeepSeek-V3.2 keeps a CacheList per layer. In the generic modes every part of it
    can rewind, so --lookup is allowed; native picking cannot rewind its picks."""
    model = _dsa()
    generic = runtime.make_cache(model, DiskKVConfig(kv_dir=str(tmp_path)), allow_none=True)
    assert cli.rewind_blocker(generic, model) is None
    runtime.close_caches(generic)
    cfg = DiskKVConfig(kv_dir=str(tmp_path))
    cfg.native_ram_bytes = 1 << 20
    picked = runtime.make_cache(model, cfg, allow_none=True)
    assert "native picking" in cli.rewind_blocker(picked, model)
    runtime.close_caches(picked)


def test_rewind_check_names_the_real_reason(tmp_path):
    from mlx_lm.models import gemma3_text as G

    m = G.Model(G.ModelArgs(model_type="gemma3_text", hidden_size=64, num_hidden_layers=4, intermediate_size=128,
                            num_attention_heads=4, num_key_value_heads=2, head_dim=16, rms_norm_eps=1e-6,
                            vocab_size=100, sliding_window=8, sliding_window_pattern=2))
    caches = runtime.make_cache(m, DiskKVConfig(kv_dir=str(tmp_path)), allow_none=True)
    assert "RotatingKVCache" in cli.rewind_blocker(caches, m)
    runtime.close_caches(caches)


def test_lookup_on_a_cache_list_model_gives_the_plain_greedy_tokens(tmp_path):
    """--lookup is now allowed on DeepSeek-V3.2 in the generic modes: its tokens must be
    exactly plain greedy decoding, with every layer's CacheList rewound together."""
    from mlx.utils import tree_map
    from mlx_lm.generate import generate_step, generation_stream
    from mlx_lm.sample_utils import make_sampler

    from anykv.lookup import lookup_generate_step

    import mlx_lm.models.cache as C

    model = _dsa()
    model.update(tree_map(lambda a: a * 1.5 if a.ndim == 2 else a, model.parameters()))
    mx.eval(model.parameters())
    prompt = [3, 14, 15, 9, 26, 5, 35, 8, 9, 7] * 6
    full = runtime.probe(model, DiskKVConfig(kv_dir=str(tmp_path)))[3]
    assert full, "DeepSeek-V3.2 runs in full-K/V mode"
    cfg = lambda: DiskKVConfig(kv_dir=str(tmp_path), block=4, tail=4, full_return=True)
    ref_c = runtime.make_cache(model, cfg(), allow_none=True)
    ref = [t for t, _ in generate_step(mx.array(prompt), model, prompt_cache=ref_c, max_tokens=40,
                                       prefill_step_size=16)]
    c = runtime.make_cache(model, cfg(), allow_none=True)
    real, rejected = C.trim_prompt_cache, []
    C.trim_prompt_cache = lambda cache, n: (rejected.append(n), real(cache, n))[1]
    try:
        out = list(lookup_generate_step(mx.array(prompt), model, c, history=prompt, num_draft_tokens=4, max_tokens=40,
                                        sampler=make_sampler(temp=0.0), prefill_step_size=16,
                                        stream=generation_stream))
    finally:
        C.trim_prompt_cache = real
    assert [t for t, _, _ in out] == ref
    assert sum(fd for _, _, fd in out) > 0, "no guess was ever accepted"
    assert sum(n > 0 for n in rejected) >= 2, f"too few rejected guesses to test the rewind: {rejected}"
    offsets = {x.offset for x in runtime.disk_caches(c)}
    assert len(offsets) == 1, f"layers disagree after rewinds: {offsets}"
    runtime.close_caches(ref_c)
    runtime.close_caches(c)


# ---- the disk check before a reply ----------------------------------------------------


def test_native_disk_check_counts_every_token(tmp_path, monkeypatch):
    """With a budget below --max-context, native picking writes every token to the SSD,
    so the disk check before a reply must ask for all of it."""
    model = _dsa()
    args = _args(kv_dir=str(tmp_path), kv_ram_gb=0.001)
    per_tok, n_disk, _, full = runtime.probe(model, DiskKVConfig(kv_dir=str(tmp_path)))
    args.full_return = full
    cfg = cli.make_config(args, per_tok, n_disk)
    layout = native.plan(model, cfg, cfg.native_ram_bytes)
    assert layout and all(p == 0 for *_, p, _ in layout)
    asked = []

    def record(kv_dir, n):
        asked.append(n)
        raise KeyboardInterrupt  # stop before the model runs

    monkeypatch.setattr(runtime, "check_disk", record)
    sess = cli.Session(model, None, cfg, per_tok, args)
    with pytest.raises(KeyboardInterrupt):
        sess.generate(list(range(600)), 10)
    assert asked == [sum((600 + 10) * rowb for _, _, _, _, rowb, _, _ in layout)]


def test_native_startup_line_says_where_the_kv_goes(tmp_path):
    model = _dsa()
    cfg = DiskKVConfig(kv_dir=str(tmp_path))
    cfg.native_max_tokens = 1 << 20
    small = native.describe(native.plan(model, cfg, 1 << 20), cfg.native_max_tokens, 1 << 20)
    assert "every token's K/V is written to the SSD" in small and "lower --max-context" in small
    big = native.describe(native.plan(model, cfg, 64 << 30), cfg.native_max_tokens, 64 << 30)
    assert "nothing is written to the SSD" in big


# ---- interrupted chat turns and disk outages ------------------------------------------


def test_an_interrupted_rewind_starts_the_next_turn_fresh(monkeypatch):
    """Ctrl-C while a rewind waits on a stalled disk can leave layers trimmed to
    different lengths; the session must forget its cache rather than reuse it."""
    sess = cli.Session(None, None, DiskKVConfig(kv_dir=_TMP), 1, _args())
    sess.caches, sess.held = [], [1, 2, 3, 4]

    def stalled(n):
        raise KeyboardInterrupt

    sess._rewind_to = stalled
    with pytest.raises(KeyboardInterrupt):
        sess.generate([1, 2, 3, 9], 4)
    assert sess.caches is None and sess.held == []


def test_each_reply_gets_a_fresh_retry_window(monkeypatch):
    """An outage that used up its window in one reply must not leave the next reply
    with no retries at all."""
    monkeypatch.setattr(d, "IO_RETRY_DELAYS", (0,))
    monkeypatch.setattr(d, "_outage_since", time.monotonic() - 1000)  # a long-dead earlier outage
    monkeypatch.setattr(d, "_io_warned", True)
    sess = cli.Session(None, None, DiskKVConfig(kv_dir=_TMP), 1, _args())
    sess.caches, sess.held = [], [1, 2]
    sess._rewind_to = lambda n: (_ for _ in ()).throw(KeyboardInterrupt)
    with pytest.raises(KeyboardInterrupt):
        sess.generate([1, 2, 3], 4)  # a new reply starts
    fails = {"n": 1}

    def blip():
        if fails["n"]:
            fails["n"] -= 1
            raise OSError(errno.EIO, "Input/output error")
        return 7

    assert d._retry_io(blip) == 7
    assert np.isclose(fails["n"], 0)


def test_draft_on_a_cache_list_model_gives_the_plain_greedy_tokens(tmp_path):
    """--draft is allowed on DeepSeek-V3.2 in the generic modes too: with a draft that
    agrees (guesses accepted) and one that does not (every guess rewound), the tokens
    must be exactly plain greedy decoding."""
    from mlx.utils import tree_map
    from mlx_lm.generate import generate_step, speculative_generate_step
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.sample_utils import make_sampler

    def model(seed):
        mx.random.seed(seed)
        m = build("deepseek_v32", OVERRIDES["deepseek_v32"])
        m.eval()
        m.update(tree_map(lambda a: a * 1.5 if a.ndim == 2 else a, m.parameters()))
        mx.eval(m.parameters())
        return m

    main = model(0)
    prompt = [3, 14, 15, 9, 26, 5, 35, 8, 9, 7] * 6
    cfg = lambda: DiskKVConfig(kv_dir=str(tmp_path), block=4, tail=4, full_return=True)
    ref_c = runtime.make_cache(main, cfg(), allow_none=True)
    assert cli.rewind_blocker(ref_c, main) is None
    ref = [t for t, _ in generate_step(mx.array(prompt), main, prompt_cache=ref_c, max_tokens=40, prefill_step_size=16)]
    runtime.close_caches(ref_c)
    accepted = []
    for draft in (model(0), model(1)):
        c = runtime.make_cache(main, cfg(), allow_none=True) + make_prompt_cache(draft)
        out = list(speculative_generate_step(mx.array(prompt), main, draft, prompt_cache=c, max_tokens=40,
                                             num_draft_tokens=3, prefill_step_size=16, sampler=make_sampler(temp=0.0)))
        assert [t for t, _, _ in out] == ref
        accepted.append(sum(f for _, _, f in out))
        runtime.close_caches(c)
    assert accepted[0] > 0 and accepted[1] < accepted[0], accepted


# ---- second review: drafts, ~ paths, layout descriptions -------------------------------


def test_a_bad_draft_model_gets_the_model_message_not_the_disk_hint(monkeypatch, capsys, tmp_path):
    """A draft that cannot be found is reported like a main model that cannot be found."""
    from huggingface_hub.errors import LocalEntryNotFoundError

    import mlx_lm

    monkeypatch.setattr(runtime, "load", lambda *a, **k: (_dsa(), types.SimpleNamespace(vocab_size=1), {}))
    monkeypatch.setattr(runtime, "probe", lambda m, c: (1024, 1, 1, True))
    monkeypatch.setattr(cli, "make_config", lambda *a: types.SimpleNamespace(native_ram_bytes=-1))
    monkeypatch.setattr(cli, "rewind_blocker", lambda *a: None)
    monkeypatch.setattr(runtime, "make_cache", lambda *a, **k: [])

    def no_draft(*a, **k):
        raise LocalEntryNotFoundError("Cannot find an appropriate cached snapshot folder")

    monkeypatch.setattr(mlx_lm, "load", no_draft)
    with pytest.raises(AnyKVError, match="draft model: could not download 'nobody/no-draft'"):
        cli.setup(_args(model="x"), draft="nobody/no-draft")


def test_a_bad_local_draft_path_is_refused_before_loading():
    with pytest.raises(AnyKVError, match="no such model folder: /nonexistent/draft"):
        cli.check_args(_args(model="mlx-community/Qwen3-1.7B-4bit"), draft="/nonexistent/draft")


def test_tilde_paths_are_expanded_before_anything_reads_them(monkeypatch, tmp_path):
    seen = {}

    def grab(args):
        seen.update(model=args.model, draft=args.draft, kv_dir=args.kv_dir)
        return 0

    monkeypatch.setattr(cli, "cmd_run", grab)
    monkeypatch.setattr(cli, "_maybe_run_in_omlx", lambda args: seen.setdefault("omlx_saw", args.model))
    # main() hands a model to oMLX only when it reads the real command line (argv None)
    monkeypatch.setattr(sys, "argv", ["anykv", "run", "-m", "~/models/m", "--draft", "~/models/d", "--kv-dir", "~/kv",
                                      "-p", "q"])
    cli.main()
    home = os.path.expanduser("~")
    assert seen["model"] == seen["omlx_saw"] == f"{home}/models/m"
    assert seen["draft"] == f"{home}/models/d" and seen["kv_dir"] == f"{home}/kv"


def test_path_filenames_outside_the_kv_dir_get_no_disk_hint(monkeypatch, capsys, tmp_path):
    import pathlib

    rc = _main_with(monkeypatch, PermissionError(errno.EACCES, "Permission denied", pathlib.Path("/some/weights")),
                    str(tmp_path))
    err = capsys.readouterr().err
    assert rc == 2 and "--kv-dir" not in err


def test_describe_a_fixed_split_keeps_its_ram_prefix(tmp_path, monkeypatch):
    model = _dsa()
    cfg = DiskKVConfig(kv_dir=str(tmp_path))
    cfg.native_max_tokens = 1 << 40  # longer than any prefix: some tokens must go to the SSD
    monkeypatch.setattr(native, "CACHE_SHARE", 0.5)
    layout = native.plan(model, cfg, 1 << 30)
    assert any(p for *_, p, _ in layout)
    text = native.describe(layout, cfg.native_max_tokens, 1 << 30)
    assert "every token" not in text and "stay in RAM" in text


def test_native_rows_follow_the_model_dtype():
    """Rows are sized from the layer's projection matrices: fp32 counts 4 bytes,
    bf16 and quantized (bf16 scales) 2, as the real models use."""
    import mlx.nn as nn
    from mlx.utils import tree_map

    m = _dsa("glm_moe_dsa")
    attn = native.native_layers(m)[0][1]
    assert native._kv_itemsize(attn) == 4
    m.update(tree_map(lambda a: a.astype(mx.bfloat16) if mx.issubdtype(a.dtype, mx.floating) else a, m.parameters()))
    assert native._kv_itemsize(attn) == 2
    nn.quantize(m, group_size=32, bits=4,
                class_predicate=lambda p, mod: isinstance(mod, nn.Linear) and mod.weight.shape[-1] % 32 == 0)
    assert native._kv_itemsize(native.native_layers(m)[0][1]) == 2
