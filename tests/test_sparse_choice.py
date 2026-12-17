"""Sparse decoding chooses the right blocks.

Other tests check that a sparse step attends exactly to whatever its slots hold.
These check what the slots hold, against an independent numpy ranking of the
blocks by their key-bound score:

* the first decode step after a prompt attends to the top N blocks for the
  prompt's last query;
* every later step follows the ranking for the query of two steps earlier: a
  block that enters a slot is in its top N, and a top-N block is missing from the
  slots only when every slot holds a block that ranks in the keep zone (top
  KEEP_ZONE*N).

Layouts: one cache; linked caches of one shape; linked caches whose K/V shapes
differ; a linked cache the model never uses, at the front or the back.
"""

import numpy as np
import pytest

import mlx.core as mx

from anykv import diskkv as d
from anykv.diskkv import KEEP_ZONE, DiskKVCache, DiskKVConfig

BS, N, REP = 4, 2, 2


def ranking(K, nb, q, scale):
    """Blocks [0, nb) by upper bound of q.k, best first (float64), and the scores."""
    B, H, _, D = K.shape
    Kb = K[:, :, : nb * BS].reshape(B, H, nb, BS, D)
    lo, hi = Kb.min(axis=3), Kb.max(axis=3)  # (B, H, nb, D)
    qs = (q * scale).reshape(B, H, -1, D)  # (B, H, rep, D)
    ub = np.einsum("bhrd,bhnd->bhrn", np.maximum(qs, 0), hi) + np.einsum("bhrd,bhnd->bhrn", np.minimum(qs, 0), lo)
    score = ub.reshape(-1, nb).max(axis=0)
    order = np.argsort(-score, kind="stable")
    return order.tolist(), score


def near_tie(score, order, cut):
    """True if the blocks either side of position cut score too close to call."""
    if cut <= 0 or cut >= len(order):
        return False
    a, b = score[order[cut - 1]], score[order[cut]]
    return abs(a - b) <= 1e-4 * max(1.0, abs(a))


class Layer:
    def __init__(self, cfg, i, H, D, rng):
        self.c = DiskKVCache(cfg, i)
        self.H, self.D, self.rng = H, D, rng
        self.K = np.zeros((1, H, 0, D), dtype=np.float32)
        self.hist = []  # per decode step: (query, nb when ranked)
        self.prev = None  # slots after the previous step

    def step(self, S):
        H, D = self.H, self.D
        k = self.rng.standard_normal((1, H, S, D)).astype(np.float32)
        v = self.rng.standard_normal((1, H, S, D)).astype(np.float32)
        q = self.rng.standard_normal((1, H * REP, S, D)).astype(np.float32)
        self.K = np.concatenate([self.K, k], axis=2)
        rk, rv = self.c.update_and_fetch(mx.array(k), mx.array(v))
        nb_seen = self.c.nb
        out = self.c.attend(mx.array(q), rk, rv, D**-0.5, "causal" if S > 1 else None)
        mx.eval(out)
        return q[:, :, -1:], nb_seen


LAYOUTS = {
    "single": [(2, 8)],
    "linked": [(2, 8), (2, 8), (2, 8)],
    "shapes_differ": [(2, 8), (2, 16), (1, 8)],
    "idle_front": [None, (2, 8), (2, 8)],
    "idle_back": [(2, 8), (2, 8), None],
}


@pytest.mark.parametrize("chunks", [(32, 32, 24), (88,)], ids=["chunked", "one-chunk"])
@pytest.mark.parametrize("pool", [1000, 0], ids=["ram", "ssd"])
@pytest.mark.parametrize("layout", list(LAYOUTS))
def test_sparse_slots_follow_the_ranking(tmp_path, layout, pool, chunks):
    """one-chunk: the layers first spill on a decode step that is already sparse,
    so they join the bounds bank one by one during a step."""
    cfg = DiskKVConfig(kv_dir=str(tmp_path), block=BS, tail=BS, pool_blocks=pool, sparse_blocks=N)
    rng = np.random.default_rng(11)
    layers = [Layer(cfg, i, *sh, rng) if sh else None for i, sh in enumerate(LAYOUTS[layout])]
    caches = [L.c if L else DiskKVCache(cfg, i) for i, L in enumerate(layers)]
    live = [L for L in layers if L]
    if len(caches) > 1:
        d.link(caches)
    checked = 0
    try:
        # multi-chunk prompt: every chunk is longer than PROMPT_TOKENS, so the last one chooses
        last_q = {}
        for S in chunks:
            for L in live:
                last_q[id(L)] = L.step(S)
        for t in range(40):
            for L in live:
                q, nb_seen = L.step(1)
                c = L.c
                scale = L.D**-0.5
                slots = list(c._slots)
                for s, j in c._deferred:  # chosen this step, lands at the start of the next
                    slots[s] = j
                if t == 0:
                    pq, pnb = last_q[id(L)]
                    if pnb <= N:  # nothing to choose from when the prompt attended: this step chose
                        pq, pnb = q, nb_seen
                    order, score = ranking(L.K, pnb, pq, scale)
                    if not near_tie(score, order, N):
                        assert sorted(slots) == sorted(order[:N]), (layout, "first step", slots, order[:N])
                        checked += 1
                elif t >= 2:
                    q2, nb2 = L.hist[t - 2]
                    order, score = ranking(L.K, nb2, q2, scale)
                    keep = order[: KEEP_ZONE * N]
                    if near_tie(score, order, N) or near_tie(score, order, KEEP_ZONE * N):
                        pass
                    else:
                        for j in order[:N]:
                            if j not in slots:
                                assert all(s in keep for s in slots), (layout, t, j, slots, keep)
                        entered = set(slots) - set(L.prev)
                        assert entered <= set(order[:N]), (layout, t, "entered", entered, order[:N])
                        checked += 1
                L.hist.append((q, nb_seen))
                L.prev = slots
        assert checked >= 30 * len(live)
    finally:
        for c in caches:
            c.close()
