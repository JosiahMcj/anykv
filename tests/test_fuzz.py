"""Randomised append/trim sequences over random layouts: every attention call
must match stock attention over the true history, and the bookkeeping must
stay consistent (offset == pool + SSD-only + tail)."""

import tempfile

import mlx.core as mx
import numpy as np
import pytest

from anykv.diskkv import DiskKVCache, DiskKVConfig


@pytest.fixture(autouse=True)
def cpu():
    old = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(old)


def ref(q, K, V, scale):
    S, L = q.shape[2], K.shape[2]
    mask = mx.arange(L)[None, :] <= mx.arange(L - S, L)[:, None]
    return mx.fast.scaled_dot_product_attention(q, K, V, scale=scale, mask=mask)


@pytest.mark.parametrize("seed", range(int(__import__("os").environ.get("ANYKV_FUZZ", "40"))))
def test_random_sequences(seed):
    rng = np.random.default_rng(seed)
    block = int(rng.choice([1, 2, 4, 8]))
    cfg = dict(block=block, tail=int(rng.integers(0, 20)), pool_blocks=int(rng.integers(0, 6)),
               gather_bytes=int(rng.choice([0, 1 << 40])), stream_blocks=int(rng.integers(1, 5)),
               sparse_blocks=int(rng.choice([0, 0, 1000])))
    Hkv, rep, D = 2, int(rng.choice([1, 3])), 8
    Dv = int(rng.choice([8, 8, 12]))  # some runs with value width != key width (MLA-style)
    with tempfile.TemporaryDirectory() as d:
        c = DiskKVCache(DiskKVConfig(kv_dir=d, **cfg), 0)
        K = mx.zeros((1, Hkv, 0, D))
        V = mx.zeros((1, Hkv, 0, Dv))
        for _ in range(int(rng.integers(15, 40))):
            if K.shape[2] > 0 and rng.random() < 0.3:
                n = int(rng.integers(1, K.shape[2] + 1))
                assert c.trim(n) == n
                K, V = K[:, :, : K.shape[2] - n], V[:, :, : V.shape[2] - n]
            S = int(rng.choice([1, 1, 1, 2, 5, int(rng.integers(1, 30))]))
            k = mx.array(rng.standard_normal((1, Hkv, S, D)), dtype=mx.float32)
            v = mx.array(rng.standard_normal((1, Hkv, S, Dv)), dtype=mx.float32)
            q = mx.array(rng.standard_normal((1, Hkv * rep, S, D)), dtype=mx.float32)
            rk, rv = c.update_and_fetch(k, v)
            K, V = mx.concatenate([K, k], axis=2), mx.concatenate([V, v], axis=2)
            out = c.attend(q, rk, rv, D**-0.5, c.make_mask(S) if S > 1 else None)
            err = float(mx.abs(out - ref(q, K, V, D**-0.5)).max())
            assert err < 1e-4, (seed, cfg, err)
            # bookkeeping invariants
            assert c.offset == K.shape[2]
            assert c.offset == c.nb * block + c.ram_n
            assert 0 <= c.pool_n <= c.nb * block and c.pool_n % block == 0
            assert c.pool_n <= cfg["pool_blocks"] * block
            bound = cfg["pool_blocks"] * block + cfg["tail"] + 2 * block + 30
            assert c.buf_k.shape[2] <= ((max(bound, cfg["tail"] + block) + 255) // 256) * 256, (seed, cfg)
        c.close()
