"""Native picking: models that choose, at each step, which past tokens a query
attends to. anykv reads only those tokens from the SSD, so decoding past the RAM
budget runs close to stock speed and the output stays exactly stock's.

The design follows merc (github.com/ayaangazali/merc, MIT), which does this for
Qwen4 alone. Here it is a small adapter per architecture on shared parts:

* ``PickedKV``: one attention layer's K/V. The oldest tokens stay in a RAM prefix
  laid out like stock's cache, so a context that fits in RAM runs exactly as
  stock does. Tokens past the prefix go to an SSD file, one row per token, and
  the blocks the model picks are kept in a RAM block cache (least recently used
  out first).
* Lagged fetch: a layer's picks are computed lazily on the GPU. While the next
  layer builds its graph, the picks are read back, missing blocks are read from
  the SSD into the block cache, and only then does the GPU run the attention
  that gathers them. So every step reads exactly the blocks the model picked.
* Prefetch: the indexer also ranks a margin of extra candidates, which a
  background thread reads ahead so the next step mostly hits RAM.

Adapters: Qwen4 (``qwen4_exp``, QSA indexer), DeepSeek-V3.2 and GLM-5 (DeepSeek sparse
attention, in mlx-lm), and GLM-5.3-Flash (``glm5_next``) as mlx-vlm ships it and as oMLX
ships it. A model no adapter covers is left to anykv's generic modes.
"""

from __future__ import annotations

import fcntl
import math
import os
import sys
import tempfile
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx
import numpy as np

from .diskkv import F_NOCACHE, AnyKVError, DiskKVConfig, _retry_io

_RAW = {2: (np.uint16, mx.uint16), 4: (np.uint32, mx.uint32)}
_READERS = ThreadPoolExecutor(16, thread_name_prefix="anykv-native-read")
# Read-ahead jobs wait on reads in _READERS, so they run in a pool of their own: sharing
# one pool could fill every worker with jobs waiting for reads that never get a thread.
_AHEAD = ThreadPoolExecutor(4, thread_name_prefix="anykv-native-ahead")
MIN_CACHE_BLOCKS = 4096  # block-cache floor per layer: a step's picks plus prefetch must fit
MARGIN = 2  # the indexer ranks MARGIN x its budget; the extra candidates are read ahead
# Share of a layer's RAM budget for the block cache of picked blocks, the rest keeping the
# oldest tokens in the RAM prefix. Unset (the default): all prefix when the budget holds the
# longest allowed context, else all block cache (see make_cache).
CACHE_SHARE = float(os.environ["ANYKV_NATIVE_CACHE_SHARE"]) if os.environ.get("ANYKV_NATIVE_CACHE_SHARE") else None
READ_PIECE_BYTES = 8 << 20
READ_GROUPS = 8  # threads that share one batch of scattered block reads
INLINE_READS = 4  # this many missing blocks or fewer are read on the calling thread
PENDING_ROWS = 8  # fast-path rows kept out of the block cache until they are long evaluated


def _sdpa():
    """mlx-lm's shared attention function, wherever this mlx-lm version keeps it."""
    from .runtime import _sdpa_home

    return _sdpa_home().scaled_dot_product_attention


def _pread_into(fd, mv, off, eof_ok=False):
    """Fill mv from the file at off. With eof_ok, bytes past the end of the file read
    as zeros: the last block is partly written, and its unwritten rows are masked."""
    got = 0
    n = len(mv)
    while got < n:
        r = _retry_io(os.preadv, fd, [mv[got:]], off + got)
        if r == 0 and eof_ok and off + got >= os.fstat(fd).st_size:
            mv[got:] = bytes(n - got)
            return
        if r <= 0:
            raise OSError("short read from K/V file")
        got += r


def _pwrite_all(fd, mv, off):
    while len(mv):
        n = _retry_io(os.pwrite, fd, mv, off)
        if n <= 0:
            raise OSError("short write to K/V file (disk full?)")
        mv = mv[n:]
        off += n


class PickedKV:
    """K/V of one attention layer for a model that picks its own keys. Batch 1."""

    anykv_native = True

    def __init__(self, cfg: DiskKVConfig, layer: int, r: int, prefix_tokens: int, cache_blocks: int):
        self.cfg = cfg
        self.layer = layer
        self.r = r  # tokens per block: the model's own pick granularity
        self.prefix_max = max(0, prefix_tokens // r * r)  # tokens kept in the RAM prefix
        self.C = max(MIN_CACHE_BLOCKS, cache_blocks)  # block-cache slots
        self.offset = 0
        self.fd = None
        self.k = self.v = None  # RAM prefix, (1, H, cap, D) like stock's KVCache
        self.pool = None  # block cache (C, r, E) raw, E = one token's K then V elements
        self.queue = None  # shared by the model's layers: whose picks still need fetching
        self.check = None
        self.pending = None
        self.writes = deque()
        self.writer = ThreadPoolExecutor(1, thread_name_prefix=f"anykv-native-w{layer}")
        self.clock = 0
        self.keep = 1
        self.cand = np.zeros(0, np.int64)
        self.bytes_written = 0
        self.bytes_read = 0
        self.stats = {"picked": 0, "missed": 0, "prefetched": 0, "fast_steps": 0}
        self.hot = None  # per-block pick counts from the prompt (see note_prompt_picks)
        self.all_resident = False  # every block past the prefix is in the block cache
        self.eager = False  # fetch picks within the layer instead of one layer later
        self.rows_pending = []  # (position, row) of recent fast-path steps, stored by _settle

    # ---- layout -------------------------------------------------------------------

    def _open(self, k, v):
        """Layout from the first K/V: K (1, Hk, S, Dk) and V (1, Hv, S, Dv). Qwen4 has
        Hk == Hv heads of one width; MLA models (DeepSeek, GLM) have one latent K and
        a narrower V (the rope part) or none (Dv == 0)."""
        _, self.Hk, _, self.Dk = k.shape
        _, self.Hv, _, self.Dv = v.shape
        if v.dtype != k.dtype and self.Dv:
            raise AnyKVError("native picking needs keys and values of one dtype")
        self.same = self.Hk == self.Hv and self.Dk == self.Dv
        if not self.same and (self.Hk > 1 or self.Hv > 1):
            raise AnyKVError("native picking supports equal K/V heads or one-head (MLA) K/V")
        self.H, self.D, self.dtype = self.Hk, self.Dk, k.dtype
        self.KE, self.VE = self.Hk * self.Dk, self.Hv * self.Dv
        self.E = self.KE + self.VE  # elements of one token row: all K heads, then all V heads
        self.npt, self.raw = _RAW[k.dtype.size]
        self.rowb = self.E * np.dtype(self.npt).itemsize
        self.bblk = self.r * self.rowb
        os.makedirs(self.cfg.kv_dir, exist_ok=True)
        fd, path = tempfile.mkstemp(prefix=f"anykv-N{self.layer:03d}-", suffix=".kv", dir=self.cfg.kv_dir)
        os.unlink(path)  # freed by the OS on close, exit or crash
        if self.cfg.no_os_cache and sys.platform == "darwin":
            try:
                fcntl.fcntl(fd, F_NOCACHE, 1)
            except OSError:
                pass
        self.fd = fd
        self.nb_cap = 0
        self.slot_tab = None
        self._grow_table(1 << 14)

    def _grow_table(self, nb):
        """slot_tab[b] = cache slot of block b, or -1. slot_of is its numpy view."""
        cap = max(nb, 2 * self.nb_cap)
        new = mx.full((cap,), -1, mx.int32)
        if self.slot_tab is not None:
            new[: self.nb_cap] = self.slot_tab
        mx.eval(new)
        self.slot_tab, self.nb_cap = new, cap
        self.slot_of = np.asarray(self.slot_tab)

    def _alloc_pool(self):
        if self.pool is None:
            self.pool = mx.zeros((self.C, self.r, self.E), self.raw)
            mx.eval(self.pool)
            self.pool_np = np.asarray(self.pool)
            self.block_of = np.full(self.C, -1, np.int64)
            self.stamp = np.zeros(self.C, np.int64)
            self._warm_start()

    def note_prompt_picks(self, tok):
        """Count, per block, how often the prompt's queries picked it (lazily, on the GPU;
        older chunks count half as much), so decoding can start with the hottest blocks
        already in the block cache instead of missing them one step at a time."""
        nb = -(-self.offset // self.r)
        tok = tok.reshape(-1)
        b = (mx.maximum(tok, 0) // self.r).astype(mx.int32)
        hot = mx.zeros((nb,), mx.float32).at[b].add((tok >= 0).astype(mx.float32))  # -1 = no pick
        if self.hot is not None:
            old = self.hot[: min(nb, self.hot.shape[0])] * 0.5
            hot = hot + mx.pad(old, [(0, nb - old.shape[0])])
        # Evaluate now (in the background): a lazy sum would keep every chunk's picks alive
        # until decoding starts (67 MB per layer per 8k chunk for Qwen4).
        mx.async_eval(hot)
        self.hot = hot

    def _warm_start(self):
        """Fill a new block cache before the first decode step. When every block past
        the prefix fits (the open one included), load them all: then no step can miss
        and decoding needs no per-layer sync (see pick). Otherwise load the blocks the
        prompt's queries picked most."""
        hot, self.hot = (np.array(self.hot), None) if self.hot is not None else (None, None)
        first = self.prefix_max // self.r
        end = -(-self.offset // self.r)  # blocks holding any token, the open one included
        reserve = min(self.C // 4, 2048)  # room for the blocks later tokens start
        self._flush_writes()
        if end - first <= self.C - reserve:
            blocks = np.arange(first, end)
            if len(blocks):
                self.clock += 1
                self._insert(blocks, self._read_blocks(blocks))
            self.all_resident = True
            return
        if hot is None:
            return
        cand = np.arange(first, min(self.offset // self.r, len(hot)))  # complete blocks
        if not len(cand):
            return
        n = min(len(cand), self.C - reserve)
        best = cand[np.argpartition(-hot[cand], n - 1)[:n]] if n < len(cand) else cand
        self.clock += 1
        self._insert(np.sort(best), self._read_blocks(np.sort(best)))

    def _prefix_put(self, k, v, start):
        """Write rows [start, start+n) of k, v (all inside the prefix) into the RAM prefix."""
        n = k.shape[2]
        end = start + n
        if self.k is None or end > self.k.shape[2]:
            cap = min(self.prefix_max, max(end, 2 * (self.k.shape[2] if self.k is not None else 0), 4096))
            cap = -(-cap // self.r) * self.r
            nk = mx.zeros((1, self.Hk, cap, self.Dk), self.dtype)
            nv = mx.zeros((1, self.Hv, cap, self.Dv), self.dtype) if self.Dv else None
            if self.k is not None:
                nk[..., :start, :] = self.k[..., :start, :]
                if nv is not None:
                    nv[..., :start, :] = self.v[..., :start, :]
            self.k, self.v = nk, nv
        self.k[..., start:end, :] = k
        if self.Dv:
            self.v[..., start:end, :] = v

    # ---- SSD rows -----------------------------------------------------------------

    def _write_rows(self, rows_np, pos):
        """Rows (n, E) raw for tokens pos..pos+n, written in the background."""
        mv = memoryview(np.ascontiguousarray(rows_np)).cast("B")
        while self.writes and self.writes[0][2].done():
            self.writes.popleft()[2].result()  # a failed write is reported now
        b0, b1 = pos // self.r, (pos + rows_np.shape[0] - 1) // self.r
        self.writes.append((b0, b1, self.writer.submit(_pwrite_all, self.fd, mv, pos * self.rowb)))
        self.bytes_written += len(mv)

    def _flush_writes(self, blocks=None):
        for b0, b1, f in list(self.writes):
            if blocks is None or any(b0 <= b <= b1 for b in blocks):
                f.result()
        while self.writes and self.writes[0][2].done():
            self.writes.popleft()[2].result()

    def _read_rows(self, t0, t1):
        """Tokens [t0, t1) from the SSD as (n, E) raw numpy."""
        self._flush_writes()
        out = np.empty((t1 - t0, self.E), self.npt)
        mv = memoryview(out).cast("B")
        step = max(1, READ_PIECE_BYTES // self.rowb)
        jobs = [(a, min(t1, a + step)) for a in range(t0, t1, step)]
        futs = [_READERS.submit(_pread_into, self.fd, mv[(a - t0) * self.rowb : (b - t0) * self.rowb], a * self.rowb)
                for a, b in jobs]
        for f in futs:
            f.result()
        self.bytes_read += len(mv)
        return out

    def _read_blocks(self, blocks):
        """Blocks (sorted ids) from the SSD as (n, r, E) raw numpy. Runs of adjacent blocks
        are one read each; the reads are split into a few groups, one thread per group, so
        hundreds of scattered small reads cost a handful of thread hand-offs, not one each."""
        out = np.empty((len(blocks), self.r, self.E), self.npt)
        if not len(blocks):
            return out
        mv = memoryview(out).cast("B")
        cut = np.flatnonzero(np.diff(blocks) != 1) + 1
        step = max(1, READ_PIECE_BYTES // self.bblk)
        runs = []
        for s0, e in zip(np.r_[0, cut], np.r_[cut, len(blocks)]):
            runs += [(i, min(e, i + step)) for i in range(s0, e, step)]
        fd, bblk = self.fd, self.bblk

        def read_group(group):
            for i, j in group:
                _pread_into(fd, mv[i * bblk : j * bblk], int(blocks[i]) * bblk, True)

        groups = min(READ_GROUPS, len(runs))
        if groups <= 1:
            read_group(runs)
        else:
            for f in [_READERS.submit(read_group, runs[g::groups]) for g in range(groups)]:
                f.result()
        self.bytes_read += len(blocks) * self.bblk
        return out

    # ---- block cache --------------------------------------------------------------

    def _victims(self, n):
        c = self.cand[self.stamp[self.cand] < self.keep]
        if len(c) < n:
            K = min(self.C, max(4096, 4 * n))
            c = np.argpartition(self.stamp, K - 1)[:K]
            c = c[self.stamp[c] < self.keep]
        self.cand = c[n:]
        return c[:n]

    def _insert(self, blocks, data):
        """Put blocks (with their rows in data) into free or least recently used slots."""
        new = self.slot_of[blocks] < 0
        blocks, data = blocks[new], data[new]
        slots = self._victims(len(blocks))
        if len(slots) < len(blocks):
            raise AnyKVError(f"the block cache ({self.C} blocks) is too small for one step's picks")
        old = self.block_of[slots]
        if (old >= 0).any():
            self.all_resident = False
        self.slot_of[old[old >= 0]] = -1
        self.pool_np[slots] = data
        self.block_of[slots] = blocks
        self.slot_of[blocks] = slots
        self.stamp[slots] = self.clock
        return len(blocks)

    def _read_into_cache(self, blocks):
        """Read missing blocks from the SSD straight into the cache slots they take (no
        staging copy). A few blocks are read on this thread; more are split over a few
        reader threads."""
        slots = self._victims(len(blocks))
        if len(slots) < len(blocks):
            raise AnyKVError(f"the block cache ({self.C} blocks) is too small for one step's picks")
        old = self.block_of[slots]
        if (old >= 0).any():
            self.all_resident = False
        self.slot_of[old[old >= 0]] = -1
        self.block_of[slots] = -1  # the slot holds nothing valid until its read lands
        fd, bblk = self.fd, self.bblk
        mv = memoryview(self.pool_np.reshape(-1)).cast("B")

        def read_group(idx):
            for i in idx:
                sl = int(slots[i])
                _pread_into(fd, mv[sl * bblk : (sl + 1) * bblk], int(blocks[i]) * bblk, True)

        n = len(blocks)
        if n <= INLINE_READS:
            read_group(range(n))
        else:
            groups = min(READ_GROUPS, n)
            for f in [_READERS.submit(read_group, range(g, n, groups)) for g in range(groups)]:
                f.result()
        self.bytes_read += n * bblk
        self.block_of[slots] = blocks
        self.slot_of[blocks] = slots
        self.stamp[slots] = self.clock

    def _wait_prefetch(self):
        if self.pending is not None:
            miss, fut = self.pending
            self.pending = None
            data = fut.result()
            still = self.slot_of[miss] < 0
            self.stats["prefetched"] += self._insert(miss[still], data[still])

    def ensure(self, blocks):
        """Make every block in `blocks` (all past the prefix) resident."""
        self.clock += 1
        self.keep = self.clock
        s = self.slot_of[blocks]
        self.stamp[s[s >= 0]] = self.clock
        self._wait_prefetch()
        s = self.slot_of[blocks]
        self.stamp[s[s >= 0]] = self.clock
        miss = np.unique(blocks[s < 0])
        if len(miss):
            self._flush_writes(set(miss.tolist()))
            self._read_into_cache(miss)
        self.stats["picked"] += len(blocks)
        self.stats["missed"] += len(miss)

    def prefetch(self, blocks):
        self._wait_prefetch()
        blocks = blocks[blocks >= self.prefix_max // self.r]
        miss = blocks[self.slot_of[blocks] < 0]
        if len(miss):
            self._flush_writes(set(miss.tolist()))
            self.pending = (miss, _AHEAD.submit(self._read_blocks, miss))

    # ---- cache API used by the model's attention -----------------------------------

    def history(self, k, v):
        """Append k, v (S new tokens) and return every token's (keys, values), as stock's
        update_and_fetch does. Rows inside the prefix stay in RAM; later rows go to the
        SSD, and are read back here to build this layer's full K/V for a prompt."""
        if self.fd is None:
            self._open(k, v)
        self._resolve_pending_row()
        self._settle()
        S = k.shape[2]
        t0, t1 = self.offset, self.offset + S
        P = self.prefix_max
        if t0 < P:
            m = min(t1, P) - t0
            self._prefix_put(k[..., :m, :], v[..., :m, :], t0)
        if t1 > P:
            a = max(t0, P)
            rows_np = np.array(self._rows(k[..., a - t0 :, :], v[..., a - t0 :, :]))
            self._write_rows(rows_np, a)
            self._update_cached_blocks(rows_np, a)
            if self.pool is not None:
                touched = np.arange(a // self.r, (t1 - 1) // self.r + 1)
                if (self.slot_of[touched[touched < self.nb_cap]] < 0).any() or touched[-1] >= self.nb_cap:
                    self.all_resident = False  # rows past the cache: decoding syncs again
        self.offset = t1
        if self.nb_cap * self.r < t1 + self.r:
            self._grow_table(-(-(t1 + self.r) // self.r))
        if t1 <= P:
            return self.k[..., :t1, :], self._v_prefix(t1)
        parts_k, parts_v = ([self.k[..., :P, :]], [self._v_prefix(P)]) if P else ([], [])
        if t0 > P:
            ok, ov = self._split(mx.array(self._read_rows(P, t0)).view(self.dtype))
            parts_k.append(ok)
            parts_v.append(ov)
        a = max(t0, P)
        parts_k.append(k[..., a - t0 :, :])
        parts_v.append(v[..., a - t0 :, :])
        return mx.concatenate(parts_k, axis=2), mx.concatenate(parts_v, axis=2)

    update_and_fetch = history  # so the model's own code can use this cache for prompts

    def _v_prefix(self, n):
        if self.Dv:
            return self.v[..., :n, :]
        return mx.zeros((1, self.Hv, n, 0), self.dtype)

    def _rows(self, k, v):
        """K (1, Hk, n, Dk) and V as token rows (n, E) raw."""
        n = k.shape[2]
        parts = [k[0].transpose(1, 0, 2).reshape(n, self.KE)]
        if self.VE:
            parts.append(v[0].transpose(1, 0, 2).reshape(n, self.VE))
        return (mx.concatenate(parts, axis=-1) if len(parts) > 1 else parts[0]).view(self.raw)

    def _split(self, rows):
        """Token rows (n, E) in the model dtype back to K (1, Hk, n, Dk) and V."""
        n = rows.shape[0]
        k = rows[:, : self.KE].reshape(n, self.Hk, self.Dk).transpose(1, 0, 2)[None]
        if not self.VE:
            return k, mx.zeros((1, self.Hv, n, 0), self.dtype)
        v = rows[:, self.KE :].reshape(n, self.Hv, self.Dv).transpose(1, 0, 2)[None]
        return k, v

    def _update_cached_blocks(self, rows_np, pos):
        """Keep cached copies of blocks that these rows land in up to date."""
        if self.pool is None:
            return
        n = rows_np.shape[0]
        for b in range(pos // self.r, (pos + n - 1) // self.r + 1):
            sl = self.slot_of[b] if b < self.nb_cap else -1
            if sl >= 0:
                a, e = max(b * self.r, pos), min((b + 1) * self.r, pos + n)
                self.pool_np[sl, a - b * self.r : e - b * self.r] = rows_np[a - pos : e - pos]

    def pick(self, k, v, t, margin=None, blocks=None):
        """One decode step (one new token): append k, v and return the K and V rows at
        positions t (n,), as (1, Hk, n, Dk) and (1, Hv, n, Dv), in t's order. The rows
        past the RAM prefix are read from the SSD before the GPU uses them (see resolve).
        margin: extra block ids the model ranked next, read ahead in the background.
        blocks: when the model picks whole blocks (t is blocks[i] * r + 0..r-1 in order),
        the block ids, so only those are read back and gathered."""
        if self.fd is None:
            self._open(k, v)
        pos = self.offset
        P = self.prefix_max
        if self.nb_cap * self.r < pos + 1 + self.r:
            self._grow_table(-(-(pos + 1 + self.r) // self.r))
        if pos < P:
            # Every token, this one included, is in the RAM prefix: no SSD and no sync,
            # just the gather stock does.
            self._prefix_put(k, v, pos)
            self.offset = pos + 1
            return self._gather_prefix(t)
        self._alloc_pool()  # the block cache exists only once tokens live past the prefix
        row = self._rows(k, v)  # (1, E)
        if self.all_resident and self._place(pos):
            # Every block is in the block cache, so whatever the model picks is there: no
            # read-back, no sync. The new row joins the cache at the next step (_settle);
            # this step's gather takes it straight from `row`.
            # Rows of the last PENDING_ROWS steps are taken from the rows themselves; older
            # ones were evaluated long ago, so storing them now waits for nothing.
            self.rows_pending.append((pos, row))
            self._settle(keep=PENDING_ROWS)
            out = self._gather(t, blocks, cur=self.rows_pending)
            self.stats["fast_steps"] += 1
            self.offset = pos + 1
            return out
        self._settle()
        blk = t // self.r if blocks is None else blocks
        prev = self.queue.pop() if self.queue else None
        if prev is not None:
            prev.resolve()
        mx.async_eval(blk, *(() if row is None else (row,)), *(() if margin is None else (margin,)))
        if prev is not None:
            prev.schedule()
        out = self._gather(t, blocks)
        self.check = (pos, blk, row, margin)
        self.offset = pos + 1
        self.queue.append(self)
        if self.eager:
            # The model may start evaluating before the next layer runs (oMLX's GLM-5.3
            # does every few layers), so fetch this layer's picks now, not one layer later.
            flush(self.queue)
        return out

    def _place(self, pos):
        """Give the block of `pos` a cache slot if it has none, from free slots only.
        False (and the fast path ends) when no slot is free."""
        b, j = divmod(pos, self.r)
        if self.slot_of[b] >= 0:
            return True
        if j:  # a started block that is not cached: its earlier rows are only on the SSD
            self.all_resident = False
            return False
        free = np.flatnonzero(self.block_of < 0)
        if not len(free):
            self.all_resident = False
            return False
        sl = int(free[0])
        self.pool_np[sl] = 0
        self.block_of[sl] = b
        self.slot_of[b] = sl
        self.stamp[sl] = self.clock
        return True

    def _settle(self, keep=0):
        """Store the rows of fast-path steps in their cache slots and on the SSD, all but
        the newest `keep`."""
        while len(self.rows_pending) > keep:
            pos, row = self.rows_pending.pop(0)
            rows = np.array(row)
            b, j = divmod(pos, self.r)
            if self.slot_of[b] >= 0:
                self.pool_np[self.slot_of[b], j] = rows[0]
            self._write_rows(rows, pos)

    def _gather(self, t, blocks=None, cur=None):
        """Rows t (n,) of K and V: prefix rows from the RAM prefix, the rest from the
        block cache (filled before this graph runs). The results are contiguous arrays
        in the layout stock hands to the attention kernel, so the kernel sums in the
        same order and the output is bit-identical."""
        P = self.prefix_max
        if self.pool is None:  # every token is in the RAM prefix
            return self._gather_prefix(t)
        if blocks is not None:
            # whole blocks: one gather of (n_blocks, r, E), then the stock layout
            slot = mx.maximum(mx.take(self.slot_tab, mx.minimum(blocks, self.nb_cap - 1)), 0)
            g = mx.take(self.pool, slot, axis=0).view(self.dtype).reshape(-1, self.E)  # (n, E) in t order
            n = g.shape[0]
            ck = mx.contiguous(g[:, : self.KE].reshape(n, self.Hk, self.Dk).transpose(1, 0, 2))[None]
            cv = (mx.contiguous(g[:, self.KE :].reshape(n, self.Hv, self.Dv).transpose(1, 0, 2))[None] if self.VE
                  else mx.zeros((1, self.Hv, n, 0), self.dtype))
        else:
            ck, cv = self._gather_rows(t)
        if cur:  # the newest rows (consecutive positions) are not in the cache yet
            p0, m = cur[0][0], len(cur)
            rows = cur[0][1] if m == 1 else mx.concatenate([r for _, r in cur], axis=0)
            rk, rv = self._split(rows.view(self.dtype))  # (1, H, m, D)
            i = t - p0
            here = ((i >= 0) & (i < m))[None, None, :, None]
            i = mx.clip(i, 0, m - 1)
            ck = mx.where(here, mx.take(rk, i, axis=2), ck)
            if self.VE:
                cv = mx.where(here, mx.take(rv, i, axis=2), cv)
        if not P:
            return ck, cv
        pk, pv = self._gather_prefix(t)
        inp = (t < P)[None, None, :, None]
        return mx.where(inp, pk, ck), (mx.where(inp, pv, cv) if self.VE else cv)

    def _gather_rows(self, t):
        b = t // self.r
        slot = mx.maximum(mx.take(self.slot_tab, mx.minimum(b, self.nb_cap - 1)), 0)
        rowid = slot * self.r + t % self.r  # row in the pool seen as (C * r, E)
        if self.same:
            # (C * r * 2H, D): row (rowid, K or V, head h) is rowid * 2H + h (+ H for V)
            H, D = self.H, self.D
            flat = self.pool.reshape(-1, D)
            base = (rowid * 2 * H)[None] + mx.arange(H)[:, None]  # (H, n)
            ck = mx.take(flat, base, axis=0).view(self.dtype)[None]
            cv = mx.take(flat, base + H, axis=0).view(self.dtype)[None]
        else:  # one K head and one V head (MLA)
            g = mx.take(self.pool.reshape(-1, self.E), rowid, axis=0).view(self.dtype)  # (n, E)
            n = g.shape[0]
            ck = mx.contiguous(g[:, : self.KE]).reshape(1, 1, n, self.KE)
            cv = (mx.contiguous(g[:, self.KE :]).reshape(1, 1, n, self.VE) if self.VE
                  else mx.zeros((1, self.Hv, n, 0), self.dtype))
        return ck, cv

    def _gather_prefix(self, t):
        cap = self.k.shape[2]
        tp = mx.minimum(t, cap - 1)
        rows = (mx.arange(self.Hk) * cap)[:, None] + tp[None]  # (Hk, n)
        pk = mx.take(self.k.reshape(-1, self.Dk), rows, axis=0)[None]
        if not self.VE:
            return pk, mx.zeros((1, self.Hv, t.shape[0], 0), self.dtype)
        rows = (mx.arange(self.Hv) * cap)[:, None] + tp[None]
        return pk, mx.take(self.v.reshape(-1, self.Dv), rows, axis=0)[None]

    def resolve(self):
        """Read back this layer's picks, store its new row, and make the picked blocks
        resident, before the GPU runs this layer's attention."""
        pos, blk, row, _ = self.check
        mx.eval(blk, *(() if row is None else (row,)))
        if row is not None:
            rows = np.array(row)
            b, j = divmod(pos, self.r)
            if self.slot_of[b] < 0 and j == 0:
                self.clock += 1  # a new step: any slot not used since the last one may go
                self.keep = self.clock
                self._insert(np.array([b]), np.zeros((1, self.r, self.E), self.npt))
            if self.slot_of[b] >= 0:
                self.pool_np[self.slot_of[b], j] = rows[0]
            self._write_rows(rows, pos)
        picked = np.unique(np.array(blk)).astype(np.int64)
        picked = picked[picked >= self.prefix_max // self.r]
        if len(picked):
            self.ensure(picked)

    def schedule(self):
        _, _, _, marg = self.check
        self.check = None
        if marg is not None:
            self.prefetch(np.unique(np.array(marg).reshape(-1)).astype(np.int64))

    def _resolve_pending_row(self):
        """A prompt after decoding: finish the last decode step's bookkeeping first."""
        if self.queue:
            flush(self.queue)

    # ---- mlx_lm cache protocol --------------------------------------------------------

    @property
    def keys(self):
        """What a model's own code reads as cache.keys: the RAM prefix (stock code only
        re-assigns it through mx.depends to keep a graph evaluated)."""
        if self.k is None:
            if getattr(self, "_nokeys", None) is None:
                self._nokeys = mx.zeros((1,), mx.float32)
            return self._nokeys
        return self.k

    @keys.setter
    def keys(self, value):
        if self.k is not None and value is not None and value.shape == self.k.shape:
            self.k = value

    def make_mask(self, *args, **kwargs):
        from mlx_lm.models.cache import create_attention_mask

        return create_attention_mask(*args, offset=self.offset, **kwargs)

    @property
    def store(self):
        return self  # the CLI reads store.bytes_written, as for DiskKVCache

    @property
    def state(self):
        return []

    def is_trimmable(self):
        return True

    def trim(self, n):
        if self.queue:
            flush(self.queue)
        self._settle()
        n = min(self.offset, n)
        self.offset -= n
        self._wait_prefetch()
        if self.pool is not None:
            first = -(-self.offset // self.r)  # blocks from here on hold dropped tokens
            if first < self.nb_cap:
                gone = first + np.flatnonzero(self.slot_of[first:] >= 0)
                sl = self.slot_of[gone]
                self.slot_of[gone] = -1
                self.block_of[sl] = -1
                self.stamp[sl] = 0
            # a partly kept block stays cached: its dropped rows are never picked
        return n

    def empty(self):
        return self.offset == 0

    @property
    def nbytes(self):
        n = 0
        for a in (self.k, self.v, self.pool):
            if a is not None:
                n += a.nbytes
        return n

    def close(self):
        try:
            self._settle()
        except Exception:
            pass
        try:
            self._wait_prefetch()
        except Exception:
            pass
        try:
            self._flush_writes()
        except Exception:
            pass
        self.writer.shutdown(wait=True)
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
        self.k = self.v = self.pool = None


def flush(queue):
    while queue:
        kv = queue.pop()
        kv.resolve()
        kv.schedule()


class SlimIndex:
    """The QSA indexer's cache, holding only what it reads: one pooled key per complete
    block, the raw keys of the current partial block, and recent raw keys so a trim
    can rebuild the partial block. Stock keeps every raw key twice."""

    anykv_native = True
    RECENT = 8192

    def __init__(self):
        self.offset = 0
        self.blocks = None  # (1, cap, d) pooled block keys
        self.n_blocks = 0
        self.recent = None  # (1, m, d) raw keys of the last m tokens
        self.margin = None
        self.want_margin = True  # rank extra candidates for read-ahead (off when all blocks are cached)

    @property
    def state(self):
        return []

    def is_trimmable(self):
        return True

    def trim(self, n, r=None):
        n = min(self.offset, n)
        if self.recent is None or n > self.recent.shape[1] - 8:
            raise AnyKVError("cannot rewind the indexer that far")
        self.offset -= n
        self.recent = self.recent[:, : self.recent.shape[1] - n]
        self._r_trim = True
        return n

    def empty(self):
        return self.offset == 0

    @property
    def nbytes(self):
        return sum(a.nbytes for a in (self.blocks, self.recent) if a is not None)

    def append_blocks(self, bk):
        n = bk.shape[1]
        if n == 0:
            return
        if self.blocks is None or self.n_blocks + n > self.blocks.shape[1]:
            cap = max(4096, self.n_blocks + n, 2 * (self.blocks.shape[1] if self.blocks is not None else 0))
            # fp32: the selection casts block keys to fp32 before scoring every step; storing
            # the (exactly representable) fp32 copies once skips that cast over all blocks
            new = mx.zeros((1, cap, bk.shape[2]), mx.float32)
            if self.blocks is not None:
                new[:, : self.n_blocks] = self.blocks[:, : self.n_blocks]
            self.blocks = new
        self.blocks[:, self.n_blocks : self.n_blocks + n] = bk.astype(mx.float32)
        self.n_blocks += n

    def close(self):
        self.blocks = self.recent = None


# ---- Qwen4 (qwen4_exp) -------------------------------------------------------------

_QWEN4 = {}


def _qwen4_index(self, x, cache=None):
    """QSAIndexer.__call__ for a SlimIndex cache. Same selection as stock, from the
    pooled block keys only; also ranks MARGIN x the budget for read-ahead."""
    if not isinstance(cache, SlimIndex):
        return _QWEN4["index"](self, x, cache)
    B, S, _ = x.shape
    r = self.compress_ratio
    qk = self.index_qk_proj(x)
    split = self.n_heads * self.head_dim
    q = qk[..., :split].reshape(B, S, self.n_heads, self.head_dim)
    raw_k = qk[..., split:].reshape(B, S, self.head_dim)
    offset = cache.offset
    if getattr(cache, "_r_trim", False):  # after a trim, drop pooled blocks past the new end
        cache.n_blocks = offset // r
        cache._r_trim = False
    need = r - 1
    # rows: the up to r-1 raw keys before this chunk, then the chunk
    have = cache.recent.shape[1] if cache.recent is not None else 0
    prev = cache.recent[:, have - min(have, need) :] if have else mx.zeros((B, 0, self.head_dim), raw_k.dtype)
    rows = mx.concatenate([prev, raw_k], axis=1)
    if prev.shape[1] < need:
        rows = mx.pad(rows, [(0, 0), (need - prev.shape[1], 0), (0, 0)])
    m, d = rows.shape[1], rows.shape[2]
    windows = mx.as_strided(rows, (B, S, r, d), (m * d, d, d, 1))
    pooled = windows.astype(mx.float32).mean(axis=2).astype(raw_k.dtype)
    # row i of pooled ends at token offset+i; a block ends at tokens r-1, 2r-1, ...
    i0 = (r - 1 - offset) % r
    if i0 < S:
        cache.append_blocks(self.rope(self.k_layernorm(pooled), offset=offset - need)[:, i0::r])
    rec = mx.concatenate([cache.recent, raw_k], axis=1) if have else raw_k
    if rec.shape[1] > SlimIndex.RECENT + 4096:
        rec = rec[:, rec.shape[1] - SlimIndex.RECENT :]
    cache.recent = rec
    cache.offset = offset + S
    return _qwen4_select(self, q, cache, offset, S)


def _qwen4_select(self, q, cache, offset, S):
    import mlx_lm.models.qwen4_exp.layers as L

    B, r = q.shape[0], self.compress_ratio
    kv_len = offset + S
    if kv_len <= self.token_budget:
        return None
    n_blocks = kv_len // r
    block_keys = cache.blocks[:, :n_blocks]
    q = self.q_layernorm(q).transpose(0, 2, 1, 3)
    q = self.rope(q, offset=offset).astype(mx.float32)
    n_complete = (offset + 1 + mx.arange(S)) // r
    all_visible = offset + 1 >= n_blocks * r
    n_complete = mx.broadcast_to(n_complete, (B, S))
    k = min(self.block_topk, n_blocks)
    step = n_blocks if S <= 16 else max(L._TOPK_KEY_BLOCK, k)
    best = ids = None
    cache.margin = None
    for s0 in range(0, n_blocks, step):
        kb = block_keys[:, s0 : s0 + step]
        if best is not None:
            kb = mx.depends(kb, best)
        scores = q @ kb[:, None].swapaxes(-1, -2)  # kb is already fp32 (SlimIndex)
        scores = mx.maximum(scores, 0).sum(axis=1) / math.sqrt(self.head_dim)
        cols = mx.arange(s0, s0 + kb.shape[1])
        if not all_visible:
            scores = mx.where(cols < n_complete[..., None], scores, -mx.inf)
        cols = mx.broadcast_to(cols, scores.shape)
        if best is not None:
            scores = mx.concatenate([best, scores], axis=-1)
            cols = mx.concatenate([ids, cols], axis=-1)
        if S == 1 and MARGIN > 1 and cache.want_margin:
            k2 = min(n_blocks, k * MARGIN)
            if k2 > k:
                cache.margin = mx.take_along_axis(cols, mx.argpartition(-scores, k2 - 1, axis=-1)[..., :k2], axis=-1)
        top = mx.argpartition(-scores, k - 1, axis=-1)[..., :k]
        best = mx.take_along_axis(scores, top, axis=-1)
        ids = mx.take_along_axis(cols, top, axis=-1)
        if S > 16:
            mx.eval(best, ids)
    ids = mx.concatenate([ids, n_complete[..., None]], axis=-1)
    tok = (ids[..., None] * r + mx.arange(r)).reshape(B, S, -1)
    picked = mx.concatenate([best > -mx.inf, mx.ones((B, S, 1), mx.bool_)], axis=-1)
    valid = mx.repeat(picked, r, axis=-1) & (tok <= mx.arange(kv_len - S, kv_len)[:, None])
    return mx.minimum(tok, kv_len - 1), valid


def _qwen4_attention(self, x, mask=None, cache=None):
    if cache is None or not isinstance(cache[0], PickedKV):
        return _QWEN4["attn"](self, x, mask=mask, cache=cache)
    import mlx_lm.models.qwen4_exp.layers as L
    scaled_dot_product_attention = _sdpa()

    kv, idx = cache[0], cache[1]
    B, S, _ = x.shape
    if B != 1:
        raise AnyKVError("anykv serves one sequence at a time")
    offset = kv.offset
    q, gate = mx.split(self.q_proj(x).reshape(B, S, self.n_heads, -1), 2, axis=-1)
    gate = gate.reshape(B, S, -1)
    q = self.q_norm(q).transpose(0, 2, 1, 3)
    k = self.k_norm(self.k_proj(x).reshape(B, S, self.n_kv_heads, -1)).transpose(0, 2, 1, 3)
    v = self.v_proj(x).reshape(B, S, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
    q, k = self.rope(q, offset=offset), self.rope(k, offset=offset)
    kv_len = offset + S
    if S == 1 and kv_len > self.indexer.token_budget and self.sparse_attention and not self.training:
        # read-ahead only helps when blocks can miss
        idx.want_margin = not (kv.all_resident or kv.offset < kv.prefix_max)
        selection = self.indexer(x, idx)
        marg = idx.margin
        idx.margin = None
        tok, valid = selection
        r = self.indexer.compress_ratio
        keys, values = kv.pick(k, v, tok[0, 0], margin=None if marg is None else marg.reshape(-1),
                               blocks=tok[0, 0, ::r] // r)
        out = mx.fast.scaled_dot_product_attention(q, keys, values, scale=self.scale, mask=valid[:, None])
    else:
        keys, values = kv.history(k, v)
        selection = self.indexer(x, idx)
        idx.margin = None
        if selection is None:
            out = scaled_dot_product_attention(q, keys, values, cache=None, scale=self.scale, mask=mask)
        else:
            tok, valid = selection
            if kv_len > kv.prefix_max:
                kv.note_prompt_picks(tok)
            sparse = self.sparse_attention and not self.training and (
                S == 1 or kv_len >= self._min_context(q, keys, values))
            if sparse:
                out = self._sparse_attention(q, keys, values, tok, valid)
            else:
                out = scaled_dot_product_attention(q, keys, values, cache=None, scale=self.scale,
                                                   mask=L._key_mask(tok, valid, kv_len))
    out = out.transpose(0, 2, 1, 3).reshape(B, S, -1)
    return self.o_proj(out * mx.sigmoid(gate))


def _qwen4_model_call(self, *args, **kwargs):
    out = _QWEN4["model"](self, *args, **kwargs)
    cache = kwargs.get("cache", args[1] if len(args) > 1 else None)
    for c in cache or ():
        sub = getattr(c, "caches", None)
        if sub and isinstance(sub[0], PickedKV):
            flush(sub[0].queue)
            break
    return out


def _install_qwen4():
    if _QWEN4:
        return
    import mlx_lm.models.qwen4_exp.layers as L
    import mlx_lm.models.qwen4_exp.model as M

    _QWEN4.update(index=L.QSAIndexer.__call__, attn=L.Attention.__call__, model=M.Qwen4ExpModel.__call__)
    L.QSAIndexer.__call__ = _qwen4_index
    L.Attention.__call__ = _qwen4_attention
    M.Qwen4ExpModel.__call__ = _qwen4_model_call


def _qwen4_layers(model):
    """(layer index, attention module) of every QSA attention layer, or [] if this is
    not a Qwen4 model."""
    try:
        import mlx_lm.models.qwen4_exp.layers as L
    except ImportError:
        return []
    inner = getattr(model, "language_model", model)
    inner = getattr(inner, "model", inner)
    layers = getattr(inner, "layers", None) or []
    return [(i, l.self_attn) for i, l in enumerate(layers)
            if isinstance(getattr(l, "self_attn", None), L.Attention)]


# ---- DeepSeek-V3.2 and GLM-5 (DeepSeek sparse attention) -----------------------------
#
# The indexer scores every past token with small keys it keeps in its own cache (in RAM,
# about a quarter of the attention K/V) and picks index_topk of them. Decoding then reads
# only the picked rows of the latent K/V, so only those rows need to come from the SSD.

DSA_BLOCK = 4  # tokens per SSD block: picks are single tokens, so blocks stay small

_DSA = {}


def _make_dsa_call(orig, returns_topk):
    def call(self, x, mask=None, cache=None, prev_topk_indices=None):
        kw = {"prev_topk_indices": prev_topk_indices} if returns_topk else {}
        if cache is None or not isinstance(cache[0], PickedKV) or x.shape[1] != 1 or self.training:
            return orig(self, x, mask=mask, cache=cache, **kw)
        scaled_dot_product_attention = _sdpa()

        B, L, _ = x.shape
        if B != 1:
            raise AnyKVError("anykv serves one sequence at a time")
        kv = cache[0]
        idx_cache = cache[1] if len(cache.caches) > 1 else None  # a shared-indexer layer has none
        # the same projections as the model's own decoding
        qr = self.q_a_layernorm(self.q_a_proj(x))
        q = self.q_b_proj(qr)
        q = q.reshape(B, L, self.num_heads, self.q_head_dim).transpose(0, 2, 1, 3)
        q_nope, q_pe = mx.split(q, [self.qk_nope_head_dim], axis=-1)
        compressed_kv = self.kv_a_proj_with_mqa(x)
        compressed_kv, k_pe = mx.split(compressed_kv, [self.kv_lora_rank], axis=-1)
        k_pe = k_pe.reshape(B, L, 1, self.qk_rope_head_dim).transpose(0, 2, 1, 3)
        kv_latent = self.kv_a_layernorm(compressed_kv)
        offset = kv.offset
        q_pe = self.rope(q_pe, offset)
        k_pe = self.rope(k_pe, offset)
        kv_latent = mx.expand_dims(kv_latent, axis=1)
        if self.indexer is not None:
            topk = self.indexer(x, qr, mask, cache=idx_cache)
        else:
            topk = prev_topk_indices
        if topk is None:  # every past token fits in the budget: attend to all of them
            kv_latent, k_pe = kv.history(kv_latent, k_pe)
        else:
            topk = mx.stop_gradient(topk)
            kv_latent, k_pe = kv.pick(kv_latent, k_pe, topk[0, 0, 0])
            if mask is not None:
                mask = mx.take_along_axis(mask, topk, axis=-1)
        if self.indexer is not None and idx_cache is not None and idx_cache.keys is not None:
            # as stock: evaluate the indexer cache with this step so its graph cannot grow
            kv_latent = mx.depends(kv_latent, (idx_cache.keys, idx_cache.values))
        pe_scores = (q_pe * self.scale) @ k_pe.swapaxes(-1, -2)
        if mask is not None:
            pe_scores = mx.where(mask, pe_scores, mx.array(mx.finfo(pe_scores.dtype).min, pe_scores.dtype))
        q_nope = self.embed_q(q_nope)
        output = scaled_dot_product_attention(q_nope, kv_latent, kv_latent, cache=None, scale=self.scale,
                                              mask=pe_scores)
        output = self.unembed_out(output)
        output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
        out = self.o_proj(output)
        return (out, topk) if returns_topk else out

    return call


def _dsa_flush_call(orig):
    def call(self, *args, **kwargs):
        out = orig(self, *args, **kwargs)
        cache = kwargs.get("cache", args[1] if len(args) > 1 else None)
        _flush_model(cache)
        return out

    return call


def _flush_model(cache):
    for c in cache or ():
        sub = getattr(c, "caches", None)
        if sub and isinstance(sub[0], PickedKV):
            flush(sub[0].queue)
            return


def _dsa_modules():
    """(module with DeepseekV32Attention, module with DeepseekV32Model), or None. mlx-lm
    0.32.2 keeps both in one file; its main branch splits them into a package."""
    import importlib

    try:
        return (importlib.import_module("mlx_lm.models.deepseek_v32.layers"),
                importlib.import_module("mlx_lm.models.deepseek_v32.model"))
    except ImportError:
        pass
    try:
        m = importlib.import_module("mlx_lm.models.deepseek_v32")
    except ImportError:
        return None
    return (m, m) if hasattr(m, "DeepseekV32Attention") and hasattr(m, "DeepseekV32Model") else None


def _install_dsa():
    if _DSA:
        return
    V, VM = _dsa_modules()

    _DSA["v32"] = V.DeepseekV32Attention.__call__
    V.DeepseekV32Attention.__call__ = _make_dsa_call(_DSA["v32"], False)
    _DSA["v32m"] = VM.DeepseekV32Model.__call__
    VM.DeepseekV32Model.__call__ = _dsa_flush_call(_DSA["v32m"])
    try:
        import mlx_lm.models.glm_moe_dsa.layers as G
        import mlx_lm.models.glm_moe_dsa.model as GM
    except ImportError:
        return
    _DSA["glm"] = G.GlmMoeDsaAttention.__call__
    G.GlmMoeDsaAttention.__call__ = _make_dsa_call(_DSA["glm"], True)
    inner = [c for c in vars(GM).values() if isinstance(c, type) and c.__name__.endswith("Model")
             and c.__name__ != "Model" and "__call__" in vars(c) and c.__module__ == GM.__name__]
    for c in inner:
        _DSA["glmm_" + c.__name__] = c.__call__
        c.__call__ = _dsa_flush_call(c.__call__)


def _dsa_layers(model):
    mods = _dsa_modules()
    if mods is None:
        return []
    return [(i, a) for i, a in _attn_layers(model) if isinstance(a, mods[0].DeepseekV32Attention)]


def _attn_layers(model):
    inner = getattr(model, "language_model", model)
    inner = getattr(inner, "model", inner)
    layers = getattr(inner, "layers", None) or []
    return [(i, l.self_attn) for i, l in enumerate(layers) if getattr(l, "self_attn", None) is not None]


# ---- GLM-5.3-Flash (glm5_next, in mlx-vlm) ------------------------------------------------
#
# Like GLM-5, but the indexer ranks pools of index_kpool tokens (kept compressed in its own
# cache) and always adds the partial tail pool. The latent K is the only attention K/V
# (the rope part is empty), so the SSD rows hold just the latent.

_G5N = {}


def _glm5n_module():
    try:
        import mlx_vlm.models.glm5_next.language as G
    except Exception:
        return None
    return G


def _glm5n_call(self, x, padding_mask=None, cache=None, prev_topk_indices=None, last_only=False):
    if cache is None or not isinstance(cache[0], PickedKV) or x.shape[1] != 1 or self.training:
        return _G5N["attn"](self, x, padding_mask, cache, prev_topk_indices, last_only)
    G = _glm5n_module()
    batch, length, _ = x.shape
    if batch != 1:
        raise AnyKVError("anykv serves one sequence at a time")
    q_a, kv_a = mx.split(G.linear(self.qkv_a_proj, x), (self.q_lora_rank,), axis=-1)
    q_resid = self.q_a_layernorm(q_a)
    q = G.linear(self.q_b_proj, q_resid).reshape(batch, length, self.num_heads, self.q_head_dim).transpose(0, 2, 1, 3)
    new_latent = self.kv_a_layernorm(kv_a)[:, None]
    kv = cache[0]
    cache_offset = kv.offset
    if self.indexer is None:
        if prev_topk_indices is None:
            raise ValueError("Shared indexer layer has no previous top-k indices.")
        topk = prev_topk_indices
    else:
        topk = self.indexer(x, q_resid, padding_mask, cache[1], cache[2], cache_offset)
    kv_len = cache_offset + 1
    sel = topk[:, 0:1]
    valid = (sel >= 0) & (sel < kv_len)
    safe = mx.clip(sel, 0, max(kv_len - 1, 0))
    selected, _ = kv.pick(new_latent, mx.zeros((1, 1, 1, 0), new_latent.dtype), safe[0, 0])
    query = self.embed_q(q)
    output = G.scaled_dot_product_attention(query, selected, selected, cache=None, scale=self.scale,
                                            mask=valid[:, None])
    output = self.unembed_out(output)
    out = output.transpose(0, 2, 1, 3).reshape(batch, 1, -1)
    return G.linear(self.o_proj, out), topk


def _glm5n_model_call(self, *args, **kwargs):
    out = _G5N["model"](self, *args, **kwargs)
    cache = kwargs.get("cache", args[2] if len(args) > 2 else None)
    _flush_model(cache)
    return out


def _install_glm5n():
    if _G5N:
        return
    G = _glm5n_module()
    _G5N.update(attn=G.Glm5NextAttention.__call__, model=G.Glm5NextTextModel.__call__)
    G.Glm5NextAttention.__call__ = _glm5n_call
    G.Glm5NextTextModel.__call__ = _glm5n_model_call


def _glm5n_layers(model):
    G = _glm5n_module()
    if G is None or not hasattr(G, "Glm5NextAttention"):
        return []
    return [(i, a) for i, a in _attn_layers(model) if isinstance(a, G.Glm5NextAttention)]


# ---- GLM-5.3-Flash, oMLX's version (vendored from mlx-vlm PR 2030) --------------------
#
# oMLX ships its own glm5_next (fused decode kernels, a dense path for the leading rows of
# a prompt, CacheList(KVCache, PoolingCache) per sparse layer). Decoding gathers the picked
# latent rows with a kernel that returns them and an "index >= 0" mask; this adapter
# returns the same rows from the native store and leaves every other path unchanged.

_G5O = {}


def _glm5o_module():
    try:
        import mlx_vlm.models.glm5_next.language as G
    except Exception:
        return None
    return G if hasattr(G, "Glm5NextSparseAttention") else None


def _glm5o_dense_prefix_rows(self, length, mask, cache):
    """The model's own _dense_prefix_rows, accepting a PickedKV as the K/V cache (it only
    checks that the cache is a plain single-sequence one)."""
    G = _glm5o_module()
    kv, pool = G._cache_parts(cache)
    if not isinstance(kv, PickedKV):
        return _G5O["dense_rows"](self, length, mask, cache)
    kp = self.indexer.index_kpool
    if kp < 1 or (kp > 1 and not self.indexer.index_kpool_always_select_tail):
        return 0, 0
    past_len = kv.offset
    if pool is not None and isinstance(G.Glm5NextIndexer._processed(pool), list):
        return 0, 0
    if mask is not None:
        if not isinstance(mask, mx.array) or mask.ndim < 2:
            return 0, 0
        if mask.shape[-1] < past_len + length or mask.shape[-2] != length:
            return 0, 0
    select_max = self.indexer.index_topk // kp
    boundary = (select_max + 1) * kp - 1
    return min(length, max(0, boundary - past_len)), past_len


def _glm5o_forward(self, x, mask, cache, dense_rows=0, past_len=0):
    kv = cache[0] if cache is not None else None
    if not isinstance(kv, PickedKV) or x.shape[:2] != (1, 1) or mask is not None or self.training:
        return _G5O["forward"](self, x, mask, cache, dense_rows, past_len)
    G = _glm5o_module()
    B, L, _ = x.shape
    projected = self._decode_projections(x, cache)
    if projected is None:
        qr = self.q_a_layernorm(G.linear_forward(self.q_a_proj, x))
        q = G.linear_forward(self.q_b_proj, qr)
        compressed_kv = G.linear_forward(self.kv_a_proj_with_mqa, x)
        indexer_projected = None
    else:
        qr, q, compressed_kv, indexer_projected = projected
    q = q.reshape(B, L, self.num_heads, self.q_head_dim).transpose(0, 2, 1, 3)
    q_latent = None
    if indexer_projected is not None and indexer_projected[0] is not None:
        q_latent = G._mla_head_proj(self.embed_q, q)
        indexer_projected = (mx.depends(indexer_projected[0], [q_latent]),) + tuple(indexer_projected[1:])
    new_latent = mx.expand_dims(self.kv_a_layernorm(compressed_kv), axis=1)
    empty = mx.zeros((B, 1, L, 0), dtype=new_latent.dtype)
    topk = self.indexer(x, qr, mask, cache=cache[1], kv_cache=kv, score_from=0, projected=indexer_projected)
    if topk is None:  # every past token fits in the budget: attend to all of them
        kv_latent, _ = kv.history(new_latent, empty)
        attn_mask = None
    else:
        sel = topk[:, :, 0, :]
        kv_len = kv.offset + 1
        kv_latent, _ = kv.pick(new_latent, empty, mx.clip(sel, 0, kv_len - 1)[0, 0])
        attn_mask = (sel >= 0)[:, :, None, :]
    if cache[1] is not None and cache[1].pooled is not None:
        deps = tuple(v for v in cache[1].state if isinstance(v, mx.array))
        if deps:
            kv.keys = mx.depends(kv.keys, deps)
    qq = q_latent if q_latent is not None else G._mla_head_proj(self.embed_q, q)
    output = G.scaled_dot_product_attention(qq, kv_latent, kv_latent, cache=cache, scale=self.scale, mask=attn_mask)
    output = G._mla_head_proj(self.unembed_out, output)
    output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
    return self._finish(output, None)


def _glm5o_indexer_call(self, x, *args, **kwargs):
    """The model's own indexer; during the prompt it also tells a PickedKV which blocks
    the prompt's queries picked, for the warm start."""
    topk = _G5O["indexer"](self, x, *args, **kwargs)
    kv = kwargs.get("kv_cache")
    if topk is not None and isinstance(kv, PickedKV) and x.shape[1] > 1 and kv.prefix_max < kv.offset:
        kv.note_prompt_picks(topk)
    return topk


def _glm5o_model_call(self, *args, **kwargs):
    out = _G5O["model"](self, *args, **kwargs)
    _flush_model(kwargs.get("cache", args[1] if len(args) > 1 else None))
    return out


def _install_glm5o():
    if _G5O:
        return
    G = _glm5o_module()
    A = G.Glm5NextSparseAttention
    _G5O.update(forward=A._forward, dense_rows=A._dense_prefix_rows, model=G.Glm5NextModel.__call__,
                indexer=G.Glm5NextIndexer.__call__)
    A._forward = _glm5o_forward
    G.Glm5NextIndexer.__call__ = _glm5o_indexer_call
    A._dense_prefix_rows = _glm5o_dense_prefix_rows
    G.Glm5NextModel.__call__ = _glm5o_model_call


def _glm5o_layers(model):
    G = _glm5o_module()
    if G is None:
        return []
    return [(i, a) for i, a in _attn_layers(model) if isinstance(a, G.Glm5NextSparseAttention)]


# ---- registry --------------------------------------------------------------------------


def native_layers(model):
    """The layers native picking would serve, as (index, attention, kind) - empty when
    no adapter covers this model."""
    for find, kind in ((_qwen4_layers, "qwen4"), (_dsa_layers, "dsa"), (_glm5o_layers, "glm5o"),
                       (_glm5n_layers, "glm5n")):
        out = [(i, a, kind) for i, a in find(model)]
        if out:
            return out
    return []


def _pick_threshold(attn, kind):
    """Context length past which this layer's attention starts picking."""
    if kind == "qwen4":
        return int(attn.indexer.token_budget)
    ix = getattr(attn, "indexer", None)
    return int(getattr(ix, "index_topk", 0) or 0)


def probe(model, cfg: DiskKVConfig):
    """(True, "") when native picking gives exactly stock's logits on this model, else
    (False, why). A prompt just long enough that the model picks, then decoding, with no
    RAM prefix and a block cache too small to hold every block, so picks are read back
    from the SSD and some miss. Run once per load, like the generic modes' probe: an
    adapter rewrites the model's attention, and a new version of the model code could
    change what that must match."""
    import numpy as np
    from mlx_lm.models.cache import make_prompt_cache

    layers = native_layers(model)
    if not layers:
        return False, "no adapter for this model"
    need = 0
    for _, attn, kind in layers:
        need = max(need, _pick_threshold(attn, kind))
    n = need + 96
    toks = mx.array(np.random.default_rng(0).integers(2, 250, (1, n)), mx.int32)  # valid in any vocabulary
    ref = model.make_cache() if hasattr(model, "make_cache") else make_prompt_cache(model)
    got = None
    try:
        got = make_cache(model, DiskKVConfig(kv_dir=cfg.kv_dir, no_os_cache=cfg.no_os_cache), 0)
        kvs = [kv for kv in _picked(got)]
        for kv in kvs:
            # One slot more than the blocks the check ever fills (DSA picks single tokens, so
            # one step may touch every block), yet too few for the warm start to load them
            # all and keep its reserve (a quarter of the slots): the first steps miss.
            kv.C = -(-(n + 8) // kv.r) + 1
        y = None
        for a, b in ((0, n - 40), (n - 40, n)):
            rl, gl = _logits(model(toks[:, a:b], cache=ref)), _logits(model(toks[:, a:b], cache=got))
            mx.eval(rl, gl)
            if not mx.array_equal(rl, gl).item():
                return False, f"prompt logits differ by {float(mx.abs(rl - gl).max()):.3g}"
            y = rl[:, -1:].argmax(-1)
        for step in range(6):
            rl, gl = _logits(model(y, cache=ref)), _logits(model(y, cache=got))
            mx.eval(rl, gl)
            if not mx.array_equal(rl, gl).item():
                return False, f"decode step {step} logits differ by {float(mx.abs(rl - gl).max()):.3g}"
            y = rl[:, -1:].argmax(-1)
        if not any(kv.stats["picked"] for kv in kvs):
            return False, "the model did not pick during the check"
        if not any(kv.stats["missed"] for kv in kvs):
            return False, "no pick came from the SSD during the check"
        return True, ""
    except Exception as e:  # noqa: BLE001 - any failure means: do not use native picking
        return False, f"{type(e).__name__}: {e}"
    finally:
        for kv in _picked(got or []):
            kv.close()
        del ref
        mx.clear_cache()


def _logits(out):
    return out.logits if hasattr(out, "logits") else out  # mlx-vlm models return an output object


def _picked(caches):
    """Every PickedKV in a model's cache list."""
    out = []
    for c in caches or []:
        sub = getattr(c, "caches", None)
        if isinstance(sub, (list, tuple)):
            out += [x for x in sub if isinstance(x, PickedKV)]
        elif isinstance(c, PickedKV):
            out.append(c)
    return out


def plan(model, cfg: DiskKVConfig, ram_bytes: int):
    """How native picking lays out each picking layer for a K/V RAM budget of ram_bytes:
    a list of (layer, attn, kind, r, rowb, prefix_tokens, cache_blocks), empty when no
    adapter covers this model. make_cache builds exactly this, and the CLI uses it to
    describe RAM and SSD use and to check the disk."""
    layers = native_layers(model)
    out = []
    per_layer = ram_bytes // max(1, len(layers))
    for i, attn, kind in layers:
        es = _kv_itemsize(attn)
        if kind == "qwen4":
            r = attn.indexer.compress_ratio
            rowb = 2 * attn.n_kv_heads * attn.head_dim * es
        elif kind == "dsa":
            r = DSA_BLOCK
            rowb = (attn.kv_lora_rank + attn.qk_rope_head_dim) * es
        elif kind == "glm5o":
            r = attn.indexer.index_kpool
            rowb = attn.kv_lora_rank * es
        else:
            r = attn.indexer.index_kpool if attn.indexer is not None else DSA_BLOCK
            rowb = attn.kv_lora_rank * es
        if CACHE_SHARE is not None:  # fixed split (for experiments)
            cache_blocks = max(MIN_CACHE_BLOCKS, int(per_layer * CACHE_SHARE) // (r * rowb))
            prefix = max(0, per_layer - cache_blocks * r * rowb) // rowb
        elif per_layer // rowb >= cfg.native_max_tokens + r:
            # The budget holds the longest allowed context: keep every token in the RAM
            # prefix, so decoding runs as stock does, with no SSD and no syncs.
            prefix, cache_blocks = per_layer // rowb, MIN_CACHE_BLOCKS
        else:
            # It does not: the whole budget caches the blocks the model picks (least
            # recently used out first), which serves long contexts with the fewest misses.
            prefix, cache_blocks = 0, max(MIN_CACHE_BLOCKS, per_layer // (r * rowb))
        out.append((i, attn, kind, r, rowb, prefix, cache_blocks))
    return out


def _kv_itemsize(attn):
    """Bytes per K/V element: the K/V comes out in the dtype of the layer's projection
    matrices (for a quantized layer, of its bf16 or fp16 scales). Norm vectors are left
    out, since some models keep them in fp32. 2 when no such matrix is found."""
    from collections import Counter

    from mlx.utils import tree_flatten

    sizes = Counter(p.dtype.size for _, p in tree_flatten(attn.parameters())
                    if p.ndim >= 2 and mx.issubdtype(p.dtype, mx.floating))
    return sizes.most_common(1)[0][0] if sizes else 2


def describe(layout, max_tokens, budget_bytes):
    """Plain-language RAM and SSD use of a native layout (from plan), for the startup line."""
    if not layout:
        return ""
    kept = [p // r * r for _, _, _, r, _, p, _ in layout]  # what PickedKV really keeps in RAM
    if all(k >= max_tokens for k in kept):
        return ("every token's K/V stays in RAM up to --max-context, so nothing is written to the SSD, "
                "and RAM is used only as the context grows")
    if any(kept):  # a fixed split (ANYKV_NATIVE_CACHE_SHARE, for experiments)
        return (f"the first {min(kept):,} tokens of each layer stay in RAM and the rest is written to the "
                "SSD, with picked blocks cached in RAM (fixed split from ANYKV_NATIVE_CACHE_SHARE)")
    pool = sum(max(c, MIN_CACHE_BLOCKS) * r * rowb for _, _, _, r, rowb, p, c in layout if p < max_tokens)
    need = sum((max_tokens + r) * rowb for _, _, _, r, rowb, p, _ in layout)
    return (f"the budget cannot hold --max-context ({max_tokens:,} tokens, {need / 2**30:.1f} GB), so every "
            f"token's K/V is written to the SSD and {pool / 2**30:.1f} GB of RAM caches the blocks the model "
            "picks, taken in full at the first reply"
            + (" (more than the budget: the least one step's picks need)" if pool > budget_bytes * 1.01 else "")
            + ". To keep a shorter context entirely in RAM, lower "
            "--max-context to the length you need or raise --kv-ram-gb")


def ssd_bytes(caches, n_tokens):
    """Bytes the native layers will have written to the SSD once they hold n_tokens."""
    total = 0
    for c in caches:
        inner = getattr(c, "caches", None)
        if isinstance(inner, (list, tuple)):
            total += ssd_bytes(list(inner), n_tokens)
        elif isinstance(c, PickedKV):
            total += max(0, n_tokens - c.prefix_max) * getattr(c, "rowb", c.rowb_plan)
    return total


def make_cache(model, cfg: DiskKVConfig, ram_bytes: int):
    """The model's caches with every picking layer served natively, or None when no
    adapter covers this model. ram_bytes is the K/V RAM budget across those layers."""
    from mlx_lm.models.cache import make_prompt_cache

    layout = plan(model, cfg, ram_bytes)
    if not layout:
        return None
    caches = make_prompt_cache(model)
    queue = []
    for i, attn, kind, r, rowb, prefix, cache_blocks in layout:
        {"qwen4": _install_qwen4, "dsa": _install_dsa, "glm5o": _install_glm5o}.get(kind, _install_glm5n)()
        kv = PickedKV(cfg, i, r, prefix, cache_blocks)
        kv.rowb_plan = rowb
        kv.queue = queue
        kv.eager = kind == "glm5o"  # oMLX's GLM-5.3 evaluates partway through a decode step
        c = caches[i]
        if not hasattr(c, "caches"):
            raise AnyKVError("unexpected cache layout for a native-picking layer")
        c.caches = (kv, SlimIndex()) if kind == "qwen4" else (kv,) + tuple(c.caches[1:])
    return caches


def is_native(c):
    return getattr(c, "anykv_native", False)
