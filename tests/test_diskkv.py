"""Numerical tests: DiskKVCache attention == stock MLX attention over the full history.

Every test runs in both attention paths (gather -> fused kernel, and the chunked
online-softmax stream) and with default and tiny stream tiles.
"""

import os
import tempfile

import mlx.core as mx
import numpy as np
import pytest

import anykv.diskkv as d
from anykv.diskkv import AnyKVError, DiskKVCache, DiskKVConfig


@pytest.fixture(params=["gather", "stream", "stream_tiny_tiles"])
def path(request, monkeypatch):
    if request.param == "stream_tiny_tiles":
        monkeypatch.setattr(d, "KEY_TILE", 5)
        monkeypatch.setattr(d, "SCORE_ELEMS", 8 * 7 * 5)
    return request.param


@pytest.fixture(autouse=True)
def exact_device(request):
    """Logic tests run on CPU, where fp32 matmul is exact. MLX's GPU fp32 matmul
    is only ~1e-3 accurate on prefill shapes, for stock attention and anykv alike
    (see test_gpu_no_worse_than_stock)."""
    if "gpu" in request.node.name:
        yield
        return
    old = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(old)


@pytest.fixture
def kvdir():
    with tempfile.TemporaryDirectory() as t:
        yield t


def cfg_for(path, kvdir, **kw):
    gb = 0 if path.startswith("stream") else (1 << 40)
    return DiskKVConfig(kv_dir=kvdir, gather_bytes=gb, **kw)


def ref_attention(q, K, V, scale, sinks=None, mask=None):
    S, L = q.shape[2], K.shape[2]
    if mask is None:
        mask = mx.arange(L)[None, :] <= mx.arange(L - S, L)[:, None]
    return mx.fast.scaled_dot_product_attention(q, K, V, scale=scale, mask=mask, sinks=sinks)


def run_sequence(cfg, chunks, Hq=8, Hkv=2, D=32, dtype=mx.float32, sinks=None, trims=None, seed=0, mask_fn=None, Dv=None):
    """Feed chunks like a model would; compare every attention call with stock."""
    rng = np.random.default_rng(seed)
    cache = DiskKVCache(cfg, 0)
    Ks, Vs = [], []
    worst = 0.0
    scale = D**-0.5
    for i, S in enumerate(chunks):
        if trims and i in trims:
            n = trims[i]
            cache.trim(n)
            Ks = [mx.concatenate(Ks, axis=2)[:, :, :-n]]
            Vs = [mx.concatenate(Vs, axis=2)[:, :, :-n]]
        k = mx.array(rng.standard_normal((1, Hkv, S, D)), dtype=dtype)
        v = mx.array(rng.standard_normal((1, Hkv, S, Dv or D)), dtype=dtype)
        q = mx.array(rng.standard_normal((1, Hq, S, D)), dtype=dtype)
        rk, rv = cache.update_and_fetch(k, v)
        Ks.append(k)
        Vs.append(v)
        L = sum(x.shape[2] for x in Ks)
        if mask_fn is not None:
            mask = mask_fn(S, L)
            refmask = mask
        else:
            mask = cache.make_mask(S) if S > 1 else None  # what models pass ("causal"/None)
            refmask = None
        out = cache.attend(q, rk, rv, scale, mask, sinks)
        ref = ref_attention(q, mx.concatenate(Ks, axis=2), mx.concatenate(Vs, axis=2), scale, sinks, refmask)
        worst = max(worst, float(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32)).max()))
    return cache, worst


PREFILL_THEN_DECODE = [37, 64, 5] + [1] * 40


@pytest.mark.parametrize("pool", [0, 3, 1000])
@pytest.mark.parametrize("tail", [0, 6, 50])
def test_exact_matches_stock(kvdir, path, pool, tail):
    cache, err = run_sequence(cfg_for(path, kvdir, block=8, tail=tail, pool_blocks=pool, stream_blocks=3), PREFILL_THEN_DECODE)
    assert err < 1e-4, err
    assert cache.nb > 0  # the SSD path really ran
    if pool < 1000:
        assert cache.middle_blocks > 0 and (cache.gathered_calls + cache.streamed_calls) > 0
    cache.close()


def test_gqa_and_mha(kvdir, path):
    for hq, hkv in [(8, 8), (8, 1), (12, 4)]:
        _, err = run_sequence(cfg_for(path, kvdir, block=4, tail=3), PREFILL_THEN_DECODE, Hq=hq, Hkv=hkv)
        assert err < 1e-4, (hq, hkv, err)


@pytest.mark.parametrize("D,Dv", [(48, 32), (16, 64)])
def test_value_width_differs_from_key_width(kvdir, path, D, Dv):
    cfg = cfg_for(path, kvdir, block=8, tail=8, pool_blocks=1)
    cache, worst = run_sequence(cfg, PREFILL_THEN_DECODE, D=D, Dv=Dv, trims={20: 30})
    assert cache.middle_blocks > 0 and worst < 1e-5


def test_raw_keys_access_is_refused(kvdir):
    cache = DiskKVCache(DiskKVConfig(kv_dir=kvdir), 0)
    with pytest.raises(AnyKVError):
        cache.keys
    with pytest.raises(AnyKVError):
        cache.values = mx.zeros((1,))


def test_bf16(kvdir, path):
    _, err = run_sequence(cfg_for(path, kvdir, block=8, tail=4), PREFILL_THEN_DECODE, dtype=mx.bfloat16)
    assert err < 2e-2, err


def test_sinks(kvdir, path):
    sinks = mx.array(np.random.default_rng(1).standard_normal(8), dtype=mx.float32)
    _, err = run_sequence(cfg_for(path, kvdir, block=8, tail=4), PREFILL_THEN_DECODE, sinks=sinks)
    assert err < 1e-4, err


def test_array_masks(kvdir, path):
    """Non-causal array masks (bool and additive) are honoured on every path."""
    rng = np.random.default_rng(5)

    def bool_mask(S, L):
        m = rng.random((S, L)) < 0.7
        m[:, 0] = True  # keep every row non-empty
        return mx.array(m)

    def add_mask(S, L):
        return mx.array(rng.standard_normal((S, L)), dtype=mx.float32)

    for fn in (bool_mask, add_mask):
        _, err = run_sequence(cfg_for(path, kvdir, block=4, tail=3, pool_blocks=2), PREFILL_THEN_DECODE, mask_fn=fn)
        assert err < 1e-4, (fn.__name__, err)


def test_trim_across_disk_boundary(kvdir, path):
    # rewind like speculative decoding, then once deep into SSD blocks and the pool
    trims = {10: 3, 20: 3, 30: 25, 35: 60}
    for pool in (0, 2, 1000):
        cache, err = run_sequence(cfg_for(path, kvdir, block=4, tail=2, pool_blocks=pool), PREFILL_THEN_DECODE, trims=trims)
        assert err < 1e-4, (pool, err)
        cache.close()


def test_sparse_with_full_budget_is_exact(kvdir, path):
    _, err = run_sequence(cfg_for(path, kvdir, block=8, tail=4, sparse_blocks=10_000), PREFILL_THEN_DECODE)
    assert err < 1e-4, err


def test_sparse_reads_fewer_blocks(kvdir, path):
    cache, _ = run_sequence(cfg_for(path, kvdir, block=4, tail=4, sparse_blocks=3), [200] + [1] * 10)
    # prefill reads every SSD block once (exact); each decode step at most 3
    assert cache.disk_blocks_attended <= 10 * 3 + cache.nb
    cache.close()


def test_bypass_is_detected(kvdir):
    cache = DiskKVCache(DiskKVConfig(kv_dir=kvdir), 0)
    k = mx.zeros((1, 2, 3, 8))
    cache.update_and_fetch(k, k)
    with pytest.raises(AnyKVError):
        cache.update_and_fetch(k, k)  # attention never reached anykv


def test_transformed_kv_is_refused(kvdir):
    cache = DiskKVCache(DiskKVConfig(kv_dir=kvdir), 0)
    k = mx.zeros((1, 2, 3, 8))
    rk, rv = cache.update_and_fetch(k, k)
    with pytest.raises(AnyKVError):
        cache.attend(mx.zeros((1, 4, 3, 8)), rk * 2, rv, 1.0, "causal")


def test_sliding_window_is_refused(kvdir):
    cache = DiskKVCache(DiskKVConfig(kv_dir=kvdir), 0)
    with pytest.raises(AnyKVError):
        cache.make_mask(4, window_size=512)


def test_files_are_anonymous(kvdir):
    cache, _ = run_sequence(DiskKVConfig(kv_dir=kvdir, block=4, tail=0), [64, 1])
    assert cache.store.bytes_written > 0
    assert os.listdir(kvdir) == []  # nothing left behind, even before close
    cache.close()


@pytest.mark.skipif(not mx.metal.is_available(), reason="no Metal GPU (e.g. a CI virtual machine)")
def test_gpu_no_worse_than_stock(kvdir):
    """On the GPU, the streaming path's error vs float64 is within stock's."""
    rng = np.random.default_rng(3)
    D, L, S = 64, 300, 128
    K = rng.standard_normal((1, 2, L, D))
    V = rng.standard_normal((1, 2, L, D))
    q = rng.standard_normal((1, 8, S, D))
    Kr, Vr = np.repeat(K, 4, axis=1), np.repeat(V, 4, axis=1)
    s = q @ Kr.transpose(0, 1, 3, 2) * D**-0.5
    mask = np.arange(L)[None] <= np.arange(L - S, L)[:, None]
    s = np.where(mask, s, -np.inf)
    s -= s.max(-1, keepdims=True)
    p = np.exp(s)
    p /= p.sum(-1, keepdims=True)
    exact = p @ Vr
    f32 = lambda a: mx.array(a, dtype=mx.float32)  # noqa: E731
    stock = mx.fast.scaled_dot_product_attention(f32(q), f32(K), f32(V), scale=D**-0.5, mask=mx.array(mask))
    c = DiskKVCache(DiskKVConfig(kv_dir=kvdir, block=16, tail=8, stream_blocks=4, gather_bytes=0), 0)
    rk, rv = c.update_and_fetch(f32(K[:, :, : L - S]), f32(V[:, :, : L - S]))
    c.attend(mx.zeros((1, 8, L - S, D)), rk, rv, 1.0, "causal")
    rk, rv = c.update_and_fetch(f32(K[:, :, L - S :]), f32(V[:, :, L - S :]))
    out = c.attend(f32(q), rk, rv, D**-0.5, "causal")
    e_stock = np.abs(np.array(stock) - exact).max()
    e_any = np.abs(np.array(out) - exact).max()
    assert c.nb > 0 and c.streamed_calls > 0
    assert e_any <= max(2 * e_stock, 1e-5), (e_any, e_stock)
    c.close()


@pytest.mark.parametrize("pool", [0, 2])
def test_chained_layers_with_read_ahead(kvdir, pool):
    """Several layers chained like a model: each layer reads the next one's SSD
    blocks ahead. Results must still match stock, including after new blocks
    spill past a read-ahead, the pool grows, and trims cross into the SSD."""
    rng = np.random.default_rng(7)
    cfg = DiskKVConfig(kv_dir=kvdir, block=4, tail=4, pool_blocks=pool)
    L, Hq, Hkv, D = 3, 4, 2, 16
    caches = [DiskKVCache(cfg, i) for i in range(L)]
    d.link(caches)
    Ks = [[] for _ in range(L)]
    Vs = [[] for _ in range(L)]
    worst = 0.0
    for step, S in enumerate([9, 13, 3] + [1] * 30 + [7] + [1] * 10):
        if step == 20:
            for i, c in enumerate(caches):
                c.trim(11)
                Ks[i] = [mx.concatenate(Ks[i], axis=2)[:, :, :-11]]
                Vs[i] = [mx.concatenate(Vs[i], axis=2)[:, :, :-11]]
        for i, c in enumerate(caches):  # layer by layer, as a forward pass does
            k = mx.array(rng.standard_normal((1, Hkv, S, D)), dtype=mx.float32)
            v = mx.array(rng.standard_normal((1, Hkv, S, D)), dtype=mx.float32)
            q = mx.array(rng.standard_normal((1, Hq, S, D)), dtype=mx.float32)
            rk, rv = c.update_and_fetch(k, v)
            Ks[i].append(k)
            Vs[i].append(v)
            out = c.attend(q, rk, rv, D**-0.5, c.make_mask(S) if S > 1 else None)
            ref = ref_attention(q, mx.concatenate(Ks[i], axis=2), mx.concatenate(Vs[i], axis=2), D**-0.5)
            worst = max(worst, float(mx.abs(out - ref).max()))
    assert all(c.middle_blocks > 0 for c in caches)
    assert worst < 1e-5
    for c in caches:
        c.close()


@pytest.mark.parametrize("pool", [1, 1000])  # pool of one block (rest on SSD), and everything in RAM
@pytest.mark.parametrize("sinks", [False, True])
def test_lagged_sparse_attends_to_its_slots(kvdir, pool, sinks):
    """Each sparse decode step equals exact attention over the tail plus exactly
    the blocks its slots hold, across a rewind, with background SSD reads landing
    in later steps and the RAM block cache evicting. Blocks come from the RAM pool
    and from the SSD alike."""
    rng = np.random.default_rng(5)
    cfg = DiskKVConfig(kv_dir=kvdir, block=4, tail=4, pool_blocks=pool, sparse_blocks=2)
    L, Hq, Hkv, D = 2, 4, 2, 8
    caches = [DiskKVCache(cfg, i) for i in range(L)]
    d.link(caches)
    Ks = [[] for _ in range(L)]
    Vs = [[] for _ in range(L)]
    sk = mx.array(rng.standard_normal((Hq,)), dtype=mx.float32) if sinks else None
    placed_later = set()  # (layer, block) put into a slot after the first step of a prompt
    orig_choose = DiskKVCache._choose

    def spy(self, ids):
        before = list(self._slots)
        orig_choose(self, ids)
        placed_later.update((self.layer, j) for j in self._slots if j not in before)

    DiskKVCache._choose = spy
    try:
        worst, lagged = 0.0, 0
        for step, S in enumerate([40, 30] + [1] * 60):
            if step == 30:
                for i, c in enumerate(caches):
                    c.trim(9)
                    Ks[i] = [mx.concatenate(Ks[i], axis=2)[:, :, :-9]]
                    Vs[i] = [mx.concatenate(Vs[i], axis=2)[:, :, :-9]]
            for i, c in enumerate(caches):
                k = mx.array(rng.standard_normal((1, Hkv, S, D)), dtype=mx.float32)
                v = mx.array(rng.standard_normal((1, Hkv, S, D)), dtype=mx.float32)
                q = mx.array(rng.standard_normal((1, Hq, S, D)), dtype=mx.float32)
                rk, rv = c.update_and_fetch(k, v)
                Ks[i].append(k)
                Vs[i].append(v)
                out = c.attend(q, rk, rv, D**-0.5, c.make_mask(S) if S > 1 else None, sk)
                mx.eval(out)
                if S == 1 and c.nb > cfg.sparse_blocks:
                    lagged += 1
                    bs = cfg.block
                    slots = c._slots
                    assert len(slots) == cfg.sparse_blocks and len(set(slots)) == len(slots)
                    assert all(0 <= j < c.nb for j in slots)
                    keep = [t for j in slots for t in range(j * bs, (j + 1) * bs)] + list(range(c.nb * bs, c.offset))
                    sel = mx.array(keep)
                    Kall, Vall = mx.concatenate(Ks[i], axis=2), mx.concatenate(Vs[i], axis=2)
                    ref = mx.fast.scaled_dot_product_attention(q, Kall[:, :, sel], Vall[:, :, sel],
                                                               scale=D**-0.5, sinks=sk)
                    worst = max(worst, float(mx.abs(out - ref).max()))
                    assert len(c._hot) <= d.hot_cap(cfg.sparse_blocks)
        assert lagged > 100
        assert worst < 1e-5
        assert placed_later, "later steps never changed a slot"
        if pool == 1:
            assert sum(c.hot_misses for c in caches) > 0, "no block was ever read in the background"
    finally:
        DiskKVCache._choose = orig_choose
        for c in caches:
            c.close()


def test_sparse_budget_counts_its_buffers():
    """The pool shrinks by what sparse decoding keeps in RAM."""
    import types

    from anykv.cli import make_config

    # 8 GB leaves room for a pool in both modes, so the difference is visible
    base = dict(kv_dir="/tmp", kv_ram_gb=8.0, block=256, tail=None, prefill_step=4096, os_cache=False)
    exact = make_config(types.SimpleNamespace(sparse=0, **base), per_tok=4096 * 28, n_layers=28)
    sparse = make_config(types.SimpleNamespace(sparse=8, **base), per_tok=4096 * 28, n_layers=28)
    assert exact.pool_blocks > 0 and sparse.pool_blocks > 0
    # by hand: N slots + the block cache (max(8, 2N) blocks) + a tail copy + 2 blocks of slack
    N, bs = 8, 256
    by_hand = (N + max(8, 2 * N)) * bs + sparse.tail + 2 * bs
    assert d.sparse_ram_tokens(sparse) == by_hand
    extra_blocks = -(-by_hand // bs)  # whole blocks
    assert exact.pool_blocks - sparse.pool_blocks in (extra_blocks - 1, extra_blocks, extra_blocks + 1)


@pytest.mark.parametrize("pool", [0, 1])
def test_full_return_hands_back_exact_history(kvdir, pool):
    """Full-K/V mode returns exactly the whole history every step, as a stock
    KVCache would, across spills, the RAM pool, read-ahead between layers, trims,
    and value width != key width."""
    rng = np.random.default_rng(9)
    cfg = DiskKVConfig(kv_dir=kvdir, block=4, tail=4, pool_blocks=pool, full_return=True)
    L, Hkv, D, Dv = 3, 2, 8, 12
    caches = [DiskKVCache(cfg, i) for i in range(L)]
    d.link(caches)
    Ks = [[] for _ in range(L)]
    Vs = [[] for _ in range(L)]
    for step, S in enumerate([11, 9, 2] + [1] * 25 + [6] + [1] * 8):
        if step == 15:
            for i, c in enumerate(caches):
                c.trim(10)
                Ks[i] = [mx.concatenate(Ks[i], axis=2)[:, :, :-10]]
                Vs[i] = [mx.concatenate(Vs[i], axis=2)[:, :, :-10]]
        for i, c in enumerate(caches):
            k = mx.array(rng.standard_normal((1, Hkv, S, D)), dtype=mx.float32)
            v = mx.array(rng.standard_normal((1, Hkv, S, Dv)), dtype=mx.float32)
            Ks[i].append(k)
            Vs[i].append(v)
            rk, rv = c.update_and_fetch(k, v)
            assert mx.array_equal(rk, mx.concatenate(Ks[i], axis=2)).item()
            assert mx.array_equal(rv, mx.concatenate(Vs[i], axis=2)).item()
    assert all(c.middle_blocks > 0 for c in caches)
    for c in caches:
        c.close()


def test_full_return_keys_property_is_never_stale(kvdir):
    """cache.keys/.values in full-K/V mode return the current history: after
    two updates to the same cache, and after a trim (no stale copy survives)."""
    rng = np.random.default_rng(4)
    cfg = DiskKVConfig(kv_dir=kvdir, block=4, tail=4, full_return=True)
    c = DiskKVCache(cfg, 0)
    hk, hv = [], []
    for S in (5, 1):
        k = mx.array(rng.standard_normal((1, 2, S, 8)), dtype=mx.float32)
        v = mx.array(rng.standard_normal((1, 2, S, 8)), dtype=mx.float32)
        hk.append(k)
        hv.append(v)
        c.update_and_fetch(k, v)
    full_k, full_v = mx.concatenate(hk, axis=2), mx.concatenate(hv, axis=2)
    # like stock's, .keys/.values may run past the history (spare buffer rows)
    def hist(x):
        return x[..., : c.offset, :]

    assert c.offset == 6 and c.keys.shape[2] >= 6
    assert mx.array_equal(hist(c.keys), full_k).item() and mx.array_equal(hist(c.values), full_v).item()
    c.trim(3)
    assert c.offset == 3
    assert mx.array_equal(hist(c.keys), full_k[:, :, :3]).item() and mx.array_equal(hist(c.values), full_v[:, :, :3]).item()
    c.close()


@pytest.mark.parametrize("pool", [0, 2])
def test_full_return_keeps_writes_into_new_rows(kvdir, pool):
    """Qwen4's block selector writes each block's key into the rows of .values
    that the last update added, and reads them back on later steps. In full-K/V
    mode those writes must survive: in RAM, after spilling to the SSD, and across
    a trim, exactly as with a stock KVCache."""
    from mlx_lm.models.cache import KVCache

    rng = np.random.default_rng(7)
    cfg = DiskKVConfig(kv_dir=kvdir, block=4, tail=4, pool_blocks=pool, full_return=True)
    c, ref = DiskKVCache(cfg, 0), KVCache()
    for step, S in enumerate((6, 1, 3, 1, 1, 9, 1, 1, 2, 1)):
        k = mx.array(rng.standard_normal((1, 1, S, 8)), dtype=mx.float32)
        for cache in (c, ref):
            got_k, _ = cache.update_and_fetch(k, k)
            n = got_k.shape[2]
            cache.values[..., n - S : n, :] = k * (step + 2)  # what the model stores
        # like stock's, .keys/.values may run past the history: compare the history
        assert mx.array_equal(c.values[..., : c.offset, :], ref.values[..., : ref.offset, :]).item(), step
        assert mx.array_equal(c.keys[..., : c.offset, :], ref.keys[..., : ref.offset, :]).item(), step
        if step == 6:
            c.trim(2)
            ref.trim(2)
    assert c.nb > 0, "the test must spill to the SSD"
    c.close()


def test_sparse_decode_is_deterministic(kvdir):
    """Background SSD reads never change the result: two runs over the same
    inputs give bit-identical outputs, however fast the reads land."""
    def run(seed_delay):
        import time as _t

        orig = d._Store.read_mx

        def slow(self, a, b):
            _t.sleep(seed_delay)
            return orig(self, a, b)

        d._Store.read_mx = slow
        try:
            rng = np.random.default_rng(3)
            cfg = DiskKVConfig(kv_dir=kvdir, block=4, tail=4, pool_blocks=1, sparse_blocks=2)
            caches = [DiskKVCache(cfg, i) for i in range(2)]
            d.link(caches)
            outs = []
            for S in [40] + [1] * 40:
                for c in caches:
                    k = mx.array(rng.standard_normal((1, 2, S, 8)), dtype=mx.float32)
                    v = mx.array(rng.standard_normal((1, 2, S, 8)), dtype=mx.float32)
                    q = mx.array(rng.standard_normal((1, 4, S, 8)), dtype=mx.float32)
                    rk, rv = c.update_and_fetch(k, v)
                    out = c.attend(q, rk, rv, 8**-0.5, c.make_mask(S) if S > 1 else None)
                    mx.eval(out)
                    outs.append(np.array(out))
            assert sum(c.hot_misses for c in caches) > 0
            for c in caches:
                c.close()
            return outs
        finally:
            d._Store.read_mx = orig

    fast, slow = run(0.0), run(0.02)
    assert all(np.array_equal(a, b) for a, b in zip(fast, slow))


def test_sparse_decode_tokens_reach_the_ram_buffer(kvdir):
    """Decode tokens written only to the attention buffer are in the RAM buffer
    whenever it is read: via .state between spills, after spills, after a rewind,
    and when a new prompt arrives."""
    rng = np.random.default_rng(8)
    cfg = DiskKVConfig(kv_dir=kvdir, block=4, tail=8, pool_blocks=0, sparse_blocks=2)
    c = DiskKVCache(cfg, 0)
    d.link([c])
    K = []

    def feed(S):
        k = mx.array(rng.standard_normal((1, 2, S, 8)), dtype=mx.float32)
        v = mx.array(rng.standard_normal((1, 2, S, 8)), dtype=mx.float32)
        q = mx.array(rng.standard_normal((1, 4, S, 8)), dtype=mx.float32)
        rk, rv = c.update_and_fetch(k, v)
        mx.eval(c.attend(q, rk, rv, 8**-0.5, c.make_mask(S) if S > 1 else None))
        K.append(k)

    def check():
        sk, _ = c.state  # what the RAM buffer holds: the tail (pool is empty)
        allk = mx.concatenate(K, axis=2)
        assert mx.array_equal(sk, allk[:, :, c.nb * cfg.block :]).item()

    feed(40)
    behind_seen = 0
    for step in range(60):
        feed(1)
        behind_seen = max(behind_seen, c._buf_behind)
        if step % 7 == 3:
            check()
    assert c._slots is not None and behind_seen >= 2
    for _ in range(3):
        feed(1)
    c.trim(3)
    K[:] = [mx.concatenate(K, axis=2)[:, :, :-3]]
    check()
    for _ in range(3):
        feed(1)
    feed(20)  # a new prompt
    check()
    # every spilled block holds the right tokens: read them all back
    allk = mx.concatenate(K, axis=2)
    for j in range(c.nb):
        k, _ = c._np_to_kv(c.store.read(j, j + 1))
        assert mx.array_equal(k, allk[:, :, j * 4 : (j + 1) * 4]).item()
    c.close()


def test_prefill_step_for_spilling_prompts():
    """Prompts that spill prefill in bigger chunks only when the budget can hold
    one; an explicit --prefill-step always wins; the pool reserves the chunk used."""
    import types

    from anykv.cli import PREFILL_STEP, PREFILL_STEP_SPILL, make_config

    def cfg(gb, step):
        a = types.SimpleNamespace(kv_dir="/tmp", kv_ram_gb=gb, block=256, tail=None, prefill_step=step,
                                  os_cache=False, sparse=0)
        return a, make_config(a, per_tok=4096 * 28, n_layers=28)

    a, big = cfg(64.0, None)
    assert (a.prefill_step, a.prefill_step_spill) == (PREFILL_STEP, PREFILL_STEP_SPILL)
    a, small = cfg(0.5, None)
    assert (a.prefill_step, a.prefill_step_spill) == (PREFILL_STEP, PREFILL_STEP)
    a, mid = cfg(4.0, None)  # a 16k chunk would be over a quarter of this budget
    assert a.prefill_step_spill == PREFILL_STEP
    a, explicit = cfg(64.0, 2048)
    assert (a.prefill_step, a.prefill_step_spill) == (2048, 2048)
    # the pool shrinks by exactly the extra chunk it reserves
    assert explicit.pool_blocks - big.pool_blocks == (PREFILL_STEP_SPILL - 2048) // 256


def test_reads_wait_only_for_their_own_blocks(kvdir):
    """A read of an old block does not wait behind a slow write of a new block,
    and a read of a block still being written waits for it and sees its bytes."""
    import threading
    import time as _t

    st = d._Store(DiskKVConfig(kv_dir=kvdir), 0, (1, 2, 4, 8), np.float32)
    blk = lambda x: np.full((1, 2, 4, 8), x, dtype=np.float32)
    st.write(0, blk(1), blk(2))
    st.flush()
    gate = threading.Event()
    orig = st._pwrite

    def slow(j, buf):
        if j == 1:
            gate.wait(5)
        return orig(j, buf)

    st._pwrite = slow
    st.write(1, blk(3), blk(4))
    t0 = _t.perf_counter()
    old = st.read(0, 1)
    assert _t.perf_counter() - t0 < 1.0, "read of block 0 waited for block 1's write"
    assert (old[0, : st.k_elems] == 1).all()
    threading.Timer(0.3, gate.set).start()
    new = st.read(1, 2)  # waits for the slow write
    assert (new[0, : st.k_elems] == 3).all() and (new[0, st.k_elems :] == 4).all()
    st.close()


def test_ram_buffer_never_grows_past_the_budget(kvdir):
    """Large RAM buffers grow by an eighth, clamped to the most the config needs."""
    cfg = DiskKVConfig(kv_dir=kvdir, block=4, tail=4, pool_blocks=5000, ram_tokens_max=5000 * 4 + 4 + 4 + 64)
    c = DiskKVCache(cfg, 0)
    k = mx.zeros((1, 2, 64, 8), dtype=mx.float32)
    caps = set()
    for _ in range(312):  # 19,968 tokens
        c.update_and_fetch(k, k)
        c._returned = None
        caps.add(c.buf_k.shape[2])
    assert max(caps) <= ((cfg.ram_tokens_max + 255) // 256) * 256
    assert len(caps) < 30, len(caps)  # 78 sizes if it grew by 256 tokens each time
    c.close()


def test_spilled_blocks_survive_a_slow_writer(kvdir):
    """Spilled blocks are sliced on the writer thread. Stall that thread while the
    cache moves its tail over the spilled region and appends more: every block
    read back afterwards must hold the tokens that were spilled."""
    import threading

    gate = threading.Event()
    d._WRITER.submit(gate.wait, 10)  # everything written next queues behind this
    rng = np.random.default_rng(12)
    cfg = DiskKVConfig(kv_dir=kvdir, block=4, tail=4, pool_blocks=0)
    c = DiskKVCache(cfg, 0)
    K = []
    try:
        for S in [13, 9, 1, 1, 7, 1, 1, 1, 22, 1]:
            k = mx.array(rng.standard_normal((1, 2, S, 8)), dtype=mx.float32)
            c.update_and_fetch(k, k * 2)
            c._returned = None
            K.append(k)
        assert c.nb >= 8 and c.store._pending, "nothing was waiting to be written"
    finally:
        gate.set()
    allk = mx.concatenate(K, axis=2)
    for j in range(c.nb):
        kb, vb = c._np_to_kv(c.store.read(j, j + 1))
        assert mx.array_equal(kb, allk[:, :, j * 4 : (j + 1) * 4]).item(), j
        assert mx.array_equal(vb, 2 * allk[:, :, j * 4 : (j + 1) * 4]).item(), j
    c.close()


def test_transient_disk_errors_are_retried(kvdir, monkeypatch, capsys):
    """A drive that stops answering for a moment (ENXIO, EIO) does not end the run:
    the write and the read are retried and the data comes back intact. A full disk
    is reported at once, without retries."""
    import errno

    monkeypatch.setattr(d, "IO_RETRY_DELAYS", (0, 0, 0))
    monkeypatch.setattr(d, "_io_warned", False)
    monkeypatch.setattr(d, "_outage_since", None)
    st = d._Store(DiskKVConfig(kv_dir=kvdir), 0, (1, 2, 4, 8), np.float32)
    blk = lambda x: np.full((1, 2, 4, 8), x, dtype=np.float32)
    real_pwrite, real_preadv = os.pwrite, os.preadv
    fails = {"w": 2, "r": 2}

    def flaky_pwrite(*a):
        if fails["w"]:
            fails["w"] -= 1
            raise OSError(errno.ENXIO, "Device not configured")
        return real_pwrite(*a)

    def flaky_preadv(*a):
        if fails["r"]:
            fails["r"] -= 1
            raise OSError(errno.EIO, "Input/output error")
        return real_preadv(*a)

    monkeypatch.setattr(d.os, "pwrite", flaky_pwrite)
    monkeypatch.setattr(d.os, "preadv", flaky_preadv)
    st.write(0, blk(5), blk(6))
    got = st.read(0, 1)
    assert fails == {"w": 0, "r": 0}
    assert (got[0, : st.k_elems] == 5).all() and (got[0, st.k_elems :] == 6).all()
    err = capsys.readouterr().err
    assert err.count("retrying") == 2 and err.count("answering again") == 2  # one warning per outage

    calls = {"n": 0}

    def full_disk(*a):
        calls["n"] += 1
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(d.os, "pwrite", full_disk)
    st.write(1, blk(1), blk(1))
    with pytest.raises(OSError) as ei:
        st.flush()
    assert ei.value.errno == errno.ENOSPC and calls["n"] == 1
    monkeypatch.setattr(d.os, "pwrite", real_pwrite)
    st.close()


def test_a_dead_disk_fails_once_not_per_queued_read(kvdir, monkeypatch):
    """The retry window is shared: once the disk has been gone for the whole window,
    every later call fails at once, and the pieces of a read that were still queued
    are cancelled. A dead disk ends the run in about one window, not one per piece."""
    import errno
    import time as _t

    monkeypatch.setattr(d, "IO_RETRY_WINDOW_S", 0.3)
    monkeypatch.setattr(d, "IO_RETRY_DELAYS", (0.05,))
    monkeypatch.setattr(d, "_io_warned", False)
    monkeypatch.setattr(d, "_outage_since", None)
    monkeypatch.setattr(d, "READ_PIECE_BYTES", 2048)  # one block per piece: 64 pieces
    st = d._Store(DiskKVConfig(kv_dir=kvdir), 0, (1, 2, 4, 8), np.float32)
    blk = lambda x: np.full((1, 2, 4, 8), x, dtype=np.float32)
    for j in range(64):
        st.write(j, blk(j), blk(j))
    st.flush()
    calls = {"n": 0}

    def dead(*a):
        calls["n"] += 1
        raise OSError(errno.ENXIO, "Device not configured")

    monkeypatch.setattr(d.os, "preadv", dead)
    t0 = _t.perf_counter()
    with pytest.raises(OSError) as ei:
        st.read(0, 64)
    assert ei.value.errno == errno.ENXIO
    # Every read worker must be free at once to pass this barrier: no piece is still retrying.
    import threading

    gate = threading.Barrier(d._PIECES._max_workers + 1, timeout=5)
    held = [d._PIECES.submit(gate.wait) for _ in range(d._PIECES._max_workers)]
    gate.wait()
    for f in held:
        f.result()
    took = _t.perf_counter() - t0
    assert took < 1.5, f"a dead disk held the read for {took:.1f} s"
    n = calls["n"]
    with pytest.raises(OSError):  # the window is used up: the next call fails without waiting
        st._read_into(np.empty(st.block_bytes, np.uint8), 0, 1)
    assert calls["n"] == n + 1
    monkeypatch.setattr(d.os, "preadv", os.preadv)
    st.close()


def test_native_reads_and_writes_retry_too(tmp_path, monkeypatch):
    """Native picking's own file reads and writes ride out a short outage as well."""
    import errno

    import anykv.native as nat

    monkeypatch.setattr(d, "IO_RETRY_DELAYS", (0,))
    monkeypatch.setattr(d, "_io_warned", False)
    monkeypatch.setattr(d, "_outage_since", None)
    fd = os.open(tmp_path / "f", os.O_RDWR | os.O_CREAT)
    real_pwrite, real_preadv = os.pwrite, os.preadv
    left = {"w": 1, "r": 1}

    def once(kind, real):
        def f(*a):
            if left[kind]:
                left[kind] -= 1
                raise OSError(errno.EIO, "Input/output error")
            return real(*a)
        return f

    monkeypatch.setattr(os, "pwrite", once("w", real_pwrite))
    monkeypatch.setattr(os, "preadv", once("r", real_preadv))
    nat._pwrite_all(fd, memoryview(b"abcdefgh"), 0)
    out = bytearray(8)
    nat._pread_into(fd, memoryview(out), 0)
    os.close(fd)
    assert bytes(out) == b"abcdefgh" and left == {"w": 0, "r": 0}

def test_gather_limit_follows_free_memory(monkeypatch):
    """Layers gather for the fused kernel up to 6% of free memory (2 to 32 GiB), so a
    big Mac keeps long contexts on the fast path; --stream forces the chunked path."""
    import types

    import anykv.cli as cli

    base = dict(kv_dir="/tmp", kv_ram_gb=8.0, block=256, tail=None, prefill_step=4096, os_cache=False, sparse=0)
    for free, want in ((8.0, 2.0), (170.0, 10.2), (1000.0, 32.0)):
        monkeypatch.setattr(cli, "available_gb", lambda free=free: free)
        cfg = cli.make_config(types.SimpleNamespace(**base), per_tok=4096 * 28, n_layers=28)
        assert cfg.gather_bytes == int(want * 2**30), (free, cfg.gather_bytes / 2**30)
    cfg = cli.make_config(types.SimpleNamespace(stream=True, **base), per_tok=4096 * 28, n_layers=28)
    assert cfg.gather_bytes == 0
