"""Native picking (anykv/native.py) must give exactly stock's logits: a tiny random
Qwen4 model, prompts and decoding past the indexer budget, with the RAM prefix and
the block cache small enough that most picks come from the SSD and blocks get evicted."""

import os
import sys

import mlx.core as mx
import pytest

sys.path.insert(0, os.path.dirname(__file__))


from arch_sweep import OVERRIDES, build  # noqa: E402

from anykv import native  # noqa: E402
from anykv.diskkv import DiskKVConfig  # noqa: E402


VARIANTS = {"glm_moe_dsa_shared": ("glm_moe_dsa", {"index_topk_freq": 2})}  # layers F, F, S, F


def _model(name="qwen4_exp"):
    mx.random.seed(0)
    base, extra = VARIANTS.get(name, (name, {}))
    m = build(base, {**OVERRIDES[base], **extra})
    m.eval()  # inference mode, as mlx_lm.load leaves a model: Qwen4 reads only picked keys
    mx.eval(m.parameters())
    return m


def _native_cache(model, tmp_path, prefix_tokens, cache_blocks, monkeypatch):
    monkeypatch.setattr(native, "MIN_CACHE_BLOCKS", 1)
    cfg = DiskKVConfig(kv_dir=str(tmp_path))
    caches = native.make_cache(model, cfg, 0)
    assert caches is not None, "no native adapter took this model"
    for c in caches:
        sub = getattr(c, "caches", ())
        if sub and isinstance(sub[0], native.PickedKV):
            sub[0].prefix_max = prefix_tokens
            sub[0].C = cache_blocks
    return caches


def _close(caches):
    for c in caches:
        sub = getattr(c, "caches", ())
        if sub and isinstance(sub[0], native.PickedKV):
            sub[0].close()


ARCHS = []
for _name in ("qwen4_exp", "deepseek_v32", "glm_moe_dsa"):
    try:
        __import__(f"mlx_lm.models.{_name}")
        ARCHS.append(_name)
    except ImportError:
        pass
if "glm_moe_dsa" in ARCHS:
    ARCHS.append("glm_moe_dsa_shared")


@pytest.mark.parametrize("arch", ARCHS)
@pytest.mark.parametrize("prefix,cache_blocks", [(0, 12), (16, 12), (64, 40), (100000, 12)])
def test_native_matches_stock(tmp_path, monkeypatch, arch, prefix, cache_blocks):
    from mlx_lm.models.cache import make_prompt_cache

    if arch != "qwen4_exp" and cache_blocks < 40:
        cache_blocks = 40  # token picks: up to index_topk + 1 distinct blocks per step
    model = _model(arch)
    ref = make_prompt_cache(model)
    got = _native_cache(model, tmp_path, prefix, cache_blocks, monkeypatch)
    try:
        mx.random.seed(3)
        prompt = mx.random.randint(2, 250, (1, 90))
        y = None
        for a, b in [(0, 40), (40, 56), (56, 90)]:
            r = model(prompt[:, a:b], cache=ref)
            g = model(prompt[:, a:b], cache=got)
            mx.eval(r, g)
            assert mx.array_equal(r, g).item(), f"prompt chunk {a}:{b}"
            y = r[:, -1:].argmax(-1)
        for step in range(80):
            r = model(y, cache=ref)
            g = model(y, cache=got)
            mx.eval(r, g)
            d = float(mx.abs(r - g).max())
            assert d == 0.0, f"decode step {step}: logits differ by {d}"
            y = r[:, -1:].argmax(-1)
        # a second prompt after decoding (a chat turn), then more decoding
        more = mx.random.randint(2, 250, (1, 30))
        r, g = model(more, cache=ref), model(more, cache=got)
        mx.eval(r, g)
        assert mx.array_equal(r, g).item(), "second prompt"
        y = r[:, -1:].argmax(-1)
        for step in range(20):
            r, g = model(y, cache=ref), model(y, cache=got)
            mx.eval(r, g)
            assert float(mx.abs(r - g).max()) == 0.0, f"second decode step {step}"
            y = r[:, -1:].argmax(-1)
        picked = sum(c.caches[0].stats["picked"] for c in got if getattr(c, "caches", None)
                     and isinstance(c.caches[0], native.PickedKV))
        missed = sum(c.caches[0].stats["missed"] for c in got if getattr(c, "caches", None)
                     and isinstance(c.caches[0], native.PickedKV))
        read = sum(c.caches[0].bytes_read for c in got if getattr(c, "caches", None)
                   and isinstance(c.caches[0], native.PickedKV))
        if prefix < 90:
            assert read > 0  # rows really came back from the SSD
            if cache_blocks < 40 or arch == "qwen4_exp" and cache_blocks <= 12:
                assert missed > 0  # and the cache was too small to hold them all
            fast = sum(c.caches[0].stats["fast_steps"] for c in got if getattr(c, "caches", None)
                       and isinstance(c.caches[0], native.PickedKV))
            if cache_blocks >= 40:
                assert fast > 0  # the whole context fit: steps ran without syncing
    finally:
        _close(got)


@pytest.mark.parametrize("arch", ARCHS)
@pytest.mark.parametrize("prefix,cache_blocks", [(0, 12), (64, 40)])
def test_native_rewind_matches_stock(tmp_path, monkeypatch, arch, prefix, cache_blocks):
    """A chat turn rewinds the cache to the conversation's shared prefix. After a trim,
    the next prompt and decoding must match stock run on the kept tokens alone (a fresh
    stock cache fed them with the same calls; stock Qwen4 cannot rewind at all)."""
    from mlx_lm.models.cache import can_trim_prompt_cache, make_prompt_cache, trim_prompt_cache

    if arch != "qwen4_exp" and cache_blocks < 40:
        cache_blocks = 40
    model = _model(arch)
    got = _native_cache(model, tmp_path, prefix, cache_blocks, monkeypatch)
    try:
        if not can_trim_prompt_cache(got):
            # recurrent layers (Qwen4) cannot rewind in stock either: chat starts over
            assert not can_trim_prompt_cache(make_prompt_cache(model))
            pytest.skip(f"{arch} has layers that cannot rewind (stock too)")
        mx.random.seed(5)
        prompt = mx.random.randint(2, 250, (1, 90))
        g = model(prompt, cache=got)
        mx.eval(g)
        steps = []  # tokens decoded one at a time
        y = g[:, -1:].argmax(-1)
        for _ in range(30):
            steps.append(y)
            g = model(y, cache=got)
            mx.eval(g)
            y = g[:, -1:].argmax(-1)
        kept = len(steps)
        for n in (13, 1):  # across blocks, then inside one
            assert trim_prompt_cache(got, n) == n
            kept -= n
            more = mx.random.randint(2, 250, (1, 9))
            ref = make_prompt_cache(model)  # stock, fed exactly the kept tokens
            mx.eval(model(prompt, cache=ref))
            for t in steps[:kept]:
                mx.eval(model(t, cache=ref))
            r, g = model(more, cache=ref), model(more, cache=got)
            mx.eval(r, g)
            assert mx.array_equal(r, g).item(), f"prompt after a trim of {n}"
            y = r[:, -1:].argmax(-1)
            steps = steps[:kept] + [more]
            kept += 1
            for step in range(15):
                steps.append(y)
                kept += 1
                r, g = model(y, cache=ref), model(y, cache=got)
                mx.eval(r, g)
                assert float(mx.abs(r - g).max()) == 0.0, f"decode step {step} after a trim of {n}"
                y = r[:, -1:].argmax(-1)
    finally:
        _close(got)


def test_chat_rewind_too_far_starts_over(monkeypatch):
    """A layer that cannot rewind as far as asked must make the chat start over with fresh
    caches (rewind returns 0), not leave some layers trimmed and others not."""
    from anykv import cli

    class Half:
        def __init__(self, ok):
            self.offset, self.ok = 50, ok

        def is_trimmable(self):
            return True

        def trim(self, n):
            if not self.ok:
                raise native.AnyKVError("cannot rewind the indexer that far")
            self.offset -= n
            return n

    sess = cli.Session.__new__(cli.Session)
    sess.caches, sess.n_main, sess.draft = [Half(True), Half(False)], 2, None
    monkeypatch.setattr(cli, "_cache_offset", lambda g: 50)
    assert sess._rewind_to(10) == 0


@pytest.mark.parametrize("arch", ARCHS)
def test_native_probe(tmp_path, monkeypatch, arch):
    """The load-time check passes on a correct adapter and catches a wrong one."""
    model = _model(arch)
    cfg = DiskKVConfig(kv_dir=str(tmp_path))
    ok, why = native.probe(model, cfg)
    assert ok, why
    orig = native.PickedKV._gather

    def off_by_a_bit(self, t, blocks=None, cur=None):
        k, v = orig(self, t, blocks, cur)
        return k * 1.001, v

    monkeypatch.setattr(native.PickedKV, "_gather", off_by_a_bit)
    ok, why = native.probe(model, cfg)
    assert not ok and "differ" in why, why
    assert not os.listdir(tmp_path), "the probe left K/V files behind"


REAL_PICKING = {  # the picking sizes of the released models (dimensions stay tiny)
    "qwen4_exp": {"text_config": {"indexer_budget": 2048, "indexer_compress_ratio": 4}},
    "deepseek_v32": {"index_topk": 2048},
    "glm_moe_dsa": {"index_topk": 2048},
}


@pytest.mark.parametrize("arch", [a for a in ARCHS if a in REAL_PICKING])
def test_native_probe_real_picking_sizes(tmp_path, arch):
    """The load-time check must pass with the real models' picking sizes, where one step
    can pick nearly every block (DeepSeek sparse attention picks 2048 single tokens)."""
    over = dict(OVERRIDES[arch])
    extra = REAL_PICKING[arch]
    if "text_config" in extra:
        over["text_config"] = {**over["text_config"], **extra["text_config"]}
    else:
        over.update(extra)
    mx.random.seed(0)
    model = build(arch, over)
    model.eval()
    mx.eval(model.parameters())
    ok, why = native.probe(model, DiskKVConfig(kv_dir=str(tmp_path)))
    assert ok, why
