"""SSD-backed K/V cache for any mlx_lm model with standard attention.

Per full-attention layer, tokens live in one RAM buffer plus an SSD file::

    positions:  [0 ........ pool_n) [pool_n ...... nb*block) [nb*block ...... offset)
    where:       RAM "pool"          SSD only ("middle")       RAM "tail"

* Tokens that age out of the tail join the pool (the oldest tokens, kept in
  RAM) until it reaches the RAM budget; only after that are blocks written to
  the SSD file. The file is unlinked as soon as it is created, so its space
  returns to the OS when the process exits, even after a crash.
* While the
  middle is empty, pool + tail are one contiguous buffer and attention is a
  zero-copy slice handed to MLX's fused kernel - the same work as stock
  ``KVCache``, so output is identical and speed is the same.
* Once the middle is non-empty, attention gathers pool + SSD middle + tail for
  this one layer, runs the same fused kernel with the model's own mask, and
  frees the copy before the next layer. Peak memory grows with one layer's
  K/V, not all layers'. Output is still exact.
* If one layer's K/V is larger than ``gather_bytes``, attention streams it in
  chunks with an exact online-softmax merge instead (fp32).
* ``sparse_blocks > 0`` (opt-in, approximate): a decode step attends to the
  RAM tail plus the N blocks of the rest of the context (RAM pool or SSD) whose
  key min/max bound scores highest, from one persistent buffer per layer.
"""

from __future__ import annotations

import errno
import fcntl
import os
import sys
import tempfile
import threading
import time
import weakref
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import _BaseCache, create_attention_mask

F_NOCACHE = 48  # macOS fcntl: bypass the unified buffer cache for this fd
KEY_TILE = 2048  # keys per tile in the streaming fallback
SCORE_ELEMS = 1 << 25  # fp32 score elements per streaming tile (~128 MB)
READ_PIECE_BYTES = 4 << 20  # SSD read granularity for parallel reads

# An external drive can stop answering for a moment (a Thunderbolt or USB link
# reset, or the drive stalling under other heavy writes). Such errors are retried
# for up to IO_RETRY_WINDOW_S; a full disk is never retried. The window is shared by
# every read and write in the process: once the disk has been gone that long, all
# calls fail at once, so a dead disk ends the run in about half a minute instead of
# every queued read waiting out its own retries.
_TRANSIENT_ERRNOS = frozenset({errno.EIO, errno.ENXIO, errno.EAGAIN, errno.EINTR, errno.EBUSY, errno.ETIMEDOUT})
IO_RETRY_DELAYS = (0.25, 0.5, 1, 2, 4, 8, 16)
IO_RETRY_WINDOW_S = 30.0
_io_lock = threading.Lock()
_outage_since = None  # time.monotonic() of the first failure of the current outage
_io_warned = False


def new_io_window():
    """Start each reply with a fresh retry window. Within a reply every call shares one
    window, so a dead disk ends it in about IO_RETRY_WINDOW_S. Without this, an outage
    that used up its window in one chat turn would leave the next turn no retries at all
    (only a successful call closes an outage)."""
    global _io_warned, _outage_since
    with _io_lock:
        _outage_since, _io_warned = None, False


def _retry_io(fn, *args):
    """Run one pread/pwrite call, retrying it after a transient device error."""
    global _io_warned, _outage_since
    attempt = 0
    while True:
        try:
            result = fn(*args)
        except OSError as e:
            if e.errno not in _TRANSIENT_ERRNOS:
                raise
            with _io_lock:
                now = time.monotonic()
                if _outage_since is None:
                    _outage_since = now
                left = IO_RETRY_WINDOW_S - (now - _outage_since)
                warn, _io_warned = not _io_warned, True
            if warn:
                print(f"anykv: warning: the K/V disk did not respond ({e.strerror}); retrying for up to "
                      f"{IO_RETRY_WINDOW_S:.0f} s", file=sys.stderr, flush=True)
            if left <= 0:
                raise
            time.sleep(min(IO_RETRY_DELAYS[min(attempt, len(IO_RETRY_DELAYS) - 1)], left))
            attempt += 1
            continue
        if _outage_since is not None:
            with _io_lock:
                recovered, _outage_since = _io_warned, None
                _io_warned = False
            if recovered:
                print("anykv: the K/V disk is answering again", file=sys.stderr, flush=True)
        return result
# A sparse-decode slot keeps its block while it ranks in the top KEEP_ZONE*N blocks.
# Fewer swaps: 205 -> 234 tok/s at 112k tokens (2N -> 4N), with equal or lower loss.
KEEP_ZONE = 4
PROMPT_TOKENS = 16  # attention calls with more queries than this are a new prompt, not a verify step

# numpy has no bfloat16; bf16 bytes travel as uint16 and are re-viewed in MLX.
_NP_DTYPE = {mx.bfloat16: np.uint16, mx.float16: np.float16, mx.float32: np.float32}


class AnyKVError(RuntimeError):
    """Raised for unsupported models or misuse, with a readable message."""


class UnsupportedKV(AnyKVError):
    """One cache holds something anykv cannot store on the SSD (a boolean mask, say).
    The probe then leaves that cache as the model's own and moves the rest."""

    def __init__(self, msg, layer):
        super().__init__(msg)
        self.layer = layer


def hot_cap(sparse_blocks: int) -> int:
    """Blocks per layer kept in the RAM block cache of sparse decoding."""
    return max(8, 2 * sparse_blocks)


def sparse_ram_tokens(cfg: "DiskKVConfig") -> int:
    """K/V tokens per layer that sparse decoding keeps in RAM besides the pool and
    tail: the attention buffer (N block slots + a copy of the tail, with one block
    of slack) and the RAM block cache."""
    if cfg.sparse_blocks <= 0:
        return 0
    return (cfg.sparse_blocks + hot_cap(cfg.sparse_blocks)) * cfg.block + cfg.tail + 2 * cfg.block


# id(array) -> owning DiskKVCache for the K/V arrays most recently handed to the
# model. Each cache holds strong references to its last arrays, so ids cannot be
# recycled while registered. Used to refuse models that reuse one layer's K/V in
# another layer's attention (e.g. shared-KV layers), which would be wrong.
HANDED_OUT = weakref.WeakValueDictionary()

# Full-K/V mode: the last two caches' returned arrays, so a model that reads
# cache.keys right after an update gets them without another SSD read.
_RECENT_FULL = deque(maxlen=2)


@dataclass
class DiskKVConfig:
    kv_dir: str
    block: int = 256  # tokens per SSD block
    tail: int = 4096  # recent tokens always kept in RAM
    pool_blocks: int = 0  # oldest blocks also kept in RAM (per layer)
    sparse_blocks: int = 0  # 0 = exact; >0 = decode reads at most this many SSD-only blocks
    gather_bytes: int = 2 << 30  # per-layer K+V size up to which attention uses the fused kernel (the CLI sizes it to free memory)
    stream_blocks: int = 64  # blocks per chunk in the streaming fallback
    no_os_cache: bool = True  # F_NOCACHE so spilled K/V does not just move into page cache
    # Hand the model its true full K/V (rebuilt from RAM + SSD, one layer at a time)
    # instead of serving attention from the cache. For models that transform K/V
    # after the cache (MLA), attend in their own code, or share K/V between layers.
    full_return: bool = False
    # Most tokens the RAM buffer ever needs (pool + tail + a block + a prefill chunk);
    # large buffers grow geometrically but never past this. 0 = no known limit.
    ram_tokens_max: int = 0
    # K/V RAM budget in bytes for native picking (models that pick their own keys,
    # see native.py); -1 = do not use native picking.
    native_ram_bytes: int = -1
    native_max_tokens: int = 1 << 20  # longest context native picking plans its RAM for
    # K/V caches (numbered in model order) left as the model's own, in RAM: the probe
    # adds any that hold data anykv cannot store on the SSD.
    ram_layers: frozenset = frozenset()


class _Bounds:
    """Per-block key min/max of every SSD layer of one model, stacked as
    (layers, B, H, D, blocks), so a single batched ranking serves every layer in a
    decode step instead of a handful of small GPU kernels per layer.

    A layer joins when it stores its first bounds, so a cache the model never uses
    takes no part. A layer whose K shape differs from the others' gets a bank of its
    own (put returns False). When one batch cannot serve a step (block counts or
    query shapes differ, or a member did not attend), each member is ranked on its
    own, so no layer's choice is ever frozen."""

    def __init__(self, n_layers: int):
        self.L = n_layers
        self.lo = self.hi = None
        self.members = []  # rows with stored bounds, in forward order of their first block
        self.caches = {}  # row -> its cache, for every member
        self.q = {}  # row -> (this step's scaled query (B, H, rep, D) fp32, the layer's block count then)
        self.sel_q = deque()  # per step, oldest first: row -> lazy KEEP_ZONE*N block ranking, best first
        self.cur = None  # row -> ranking (list) the current step uses, or None

    def new_step(self, row):
        """True for the first layer of a decode step that takes part: its query from
        the step before is still waiting to be ranked. Works whichever layers skip a step."""
        return row in self.q

    def put(self, cache, start, mn, mxx):
        """Store bounds (m, B, H, D) of blocks [start, start+m) of cache's layer.
        False (and nothing stored) if its K shape differs from the bank's."""
        m, B, H, D = mn.shape
        if self.lo is not None and tuple(self.lo.shape[1:4]) != (B, H, D):
            return False
        row = cache._row
        if row not in self.caches:
            self.members.append(row)
            self.caches[row] = cache
        need = start + m
        if self.lo is None or need > self.lo.shape[-1]:
            cap = max(need, 64, 0 if self.lo is None else 2 * self.lo.shape[-1])
            lo = mx.zeros((self.L, B, H, D, cap), dtype=mx.float32)
            hi = mx.zeros((self.L, B, H, D, cap), dtype=mx.float32)
            if self.lo is not None:
                old = self.lo.shape[-1]
                lo[..., :old] = self.lo
                hi[..., :old] = self.hi
            self.lo, self.hi = lo, hi
        self.lo[row, ..., start:need] = mn.transpose(1, 2, 3, 0)
        self.hi[row, ..., start:need] = mxx.transpose(1, 2, 3, 0)
        mx.eval(self.lo, self.hi)
        return True

    def rows(self, row, a, b):
        return self.lo[row, ..., a:b], self.hi[row, ..., a:b]

    def reset(self):
        self.q.clear()
        self.sel_q.clear()
        self.cur = None

    def rank_step(self, n):
        """Rank the members' blocks for the queries of the step just done; the ranking is
        used at the start of the step after next, two tokens after those queries.
        Returns the lazy rankings (a list, maybe empty), for the caller to tie into the
        step's output."""
        q, self.q = self.q, {}
        rows = [r for r in self.members if r in q]
        if not rows:
            return []
        nbs = {r: q[r][1] for r in rows}
        q = {r: q[r][0] for r in rows}
        keep = KEEP_ZONE * n  # best first; past the top N is the keep zone
        if len(rows) == len(self.members) and len(set(nbs.values())) == 1 and len({q[r].shape for r in rows}) == 1:
            nb = nbs[rows[0]]
            Q = mx.stack([q[r] for r in rows])  # (L, B, H, rep, D)
            if rows == list(range(self.L)):
                lo, hi = self.lo[..., :nb], self.hi[..., :nb]  # (L, B, H, D, nb)
            else:
                idx = mx.array(rows)
                lo, hi = self.lo[idx][..., :nb], self.hi[idx][..., :nb]
            ub = mx.maximum(Q, 0) @ hi + mx.minimum(Q, 0) @ lo  # (L, B, H, rep, nb)
            score = ub.reshape(len(rows), -1, nb).max(axis=1)
            top = mx.argsort(-score, axis=-1)[:, : min(nb, keep)]
            self.sel_q.append((rows, top))
            return [top]
        tops = {}
        for r in rows:  # one layer at a time: slower, but never frozen
            nb = nbs[r]
            lo, hi = self.lo[r, ..., :nb], self.hi[r, ..., :nb]
            ub = mx.maximum(q[r], 0) @ hi + mx.minimum(q[r], 0) @ lo
            tops[r] = mx.argsort(-ub.reshape(-1, nb).max(axis=0))[: min(nb, keep)]
        self.sel_q.append(tops)
        return list(tops.values())

    def take(self):
        """At the first member of a step: the choice ranked two steps ago, if any."""
        if len(self.sel_q) < 2:
            self.cur = None
            return
        x = self.sel_q.popleft()
        if isinstance(x, dict):
            self.cur = {r: np.array(t).tolist() for r, t in x.items()}
        else:
            rows, top = x
            arr = np.array(top)  # one GPU-to-CPU copy for all layers
            self.cur = {r: arr[i].tolist() for i, r in enumerate(rows)}


def link(caches):
    """Connect a model's SSD caches in forward order: each reads the next one's
    blocks ahead, and sparse decoding ranks all of them in one batch per step."""
    bank = _Bounds(len(caches))
    for i, c in enumerate(caches):
        c.next_cache = caches[i + 1] if i + 1 < len(caches) else None
        c.chain = caches
        c._bank, c._row = bank, i


_WRITER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="anykv-write")
_READER = ThreadPoolExecutor(max_workers=4, thread_name_prefix="anykv-read")
# The internal SSD reaches its full speed only with several reads in flight.
_PIECES = ThreadPoolExecutor(max_workers=8, thread_name_prefix="anykv-piece")


class _Store:
    """Append-only block file for one layer. Block j holds K then V bytes."""

    def __init__(self, cfg: DiskKVConfig, layer: int, shape, np_dtype, v_shape=None):
        os.makedirs(cfg.kv_dir, exist_ok=True)
        fd, path = tempfile.mkstemp(prefix=f"anykv-L{layer:03d}-", suffix=".kv", dir=cfg.kv_dir)
        os.unlink(path)  # anonymous from here on: freed automatically on close/exit/crash
        if cfg.no_os_cache and sys.platform == "darwin":
            try:
                fcntl.fcntl(fd, F_NOCACHE, 1)
            except OSError:
                pass
        self.fd = fd
        self.shape = tuple(shape)  # (B, H, block, D) of one K block
        self.v_shape = tuple(v_shape or shape)  # (B, H, block, Dv): MLA models have Dv != D
        self.np_dtype = np_dtype
        self.k_elems = int(np.prod(self.shape))
        self.block_bytes = (self.k_elems + int(np.prod(self.v_shape))) * np.dtype(np_dtype).itemsize
        self._lock = threading.Lock()  # guards _pending
        self._pending = []  # (block id, future) of writes not yet known to be finished
        self.bytes_written = 0
        self.bytes_read = 0

    def write(self, j: int, k: np.ndarray, v: np.ndarray):
        buf = np.concatenate([k.reshape(-1).view(np.uint8), v.reshape(-1).view(np.uint8)])
        fut = _WRITER.submit(self._pwrite, j, buf)
        with self._lock:
            done = [f for _, f in self._pending if f.done()]
            self._pending = [(i, f) for i, f in self._pending if not f.done()]
            self._pending.append((j, fut))
        for f in done:
            f.result()  # a failed write (e.g. disk full) is reported now, not at some later read

    def write_range(self, j0, Kn, Vn, first, last, keep_alive):
        """Write blocks j0+first .. j0+last-1 from K (B, H, T, D) and V token arrays.
        Slicing and copying happen on the writer thread; keep_alive (the MLX arrays
        Kn and Vn view) stays referenced until then, so their memory cannot change."""
        bs = self.shape[2]

        def job():
            for j in range(first, last):
                sl = slice(j * bs, (j + 1) * bs)
                buf = np.concatenate([np.ascontiguousarray(Kn[:, :, sl, :]).reshape(-1).view(np.uint8),
                                      np.ascontiguousarray(Vn[:, :, sl, :]).reshape(-1).view(np.uint8)])
                self._pwrite(j0 + j, buf)
            del keep_alive[:]

        fut = _WRITER.submit(job)
        with self._lock:
            done = [f for _, f in self._pending if f.done()]
            self._pending = [(i, f) for i, f in self._pending if not f.done()]
            self._pending += [(j0 + j, fut) for j in range(first, last)]
        for f in done:
            f.result()

    def _pwrite(self, j, buf):
        mv = memoryview(buf)
        off = j * self.block_bytes
        while mv:
            n = _retry_io(os.pwrite, self.fd, mv, off)
            if n <= 0:
                raise OSError("short write to K/V file (disk full?)")
            mv = mv[n:]
            off += n
        self.bytes_written += len(buf)

    def flush(self, a=0, b=None):
        """Wait for the pending writes of blocks [a, b) (all blocks by default), so a
        read of old blocks never waits behind writes of new ones."""
        with self._lock:
            pend = [(i, f) for i, f in self._pending if i >= a and (b is None or i < b)]
        for _, f in pend:
            f.result()  # re-raises any write error (e.g. disk full) here
        with self._lock:
            self._pending = [p for p in self._pending if p not in pend]

    def _read_into(self, out: np.ndarray, a: int, b: int):
        mv = memoryview(out)
        n = (b - a) * self.block_bytes
        off = a * self.block_bytes
        got = 0
        while got < n:
            r = _retry_io(os.preadv, self.fd, [mv[got:n]], off + got)
            if r <= 0:
                raise OSError("short read from K/V file")
            got += r
        with self._lock:
            self.bytes_read += n

    def read(self, a: int, b: int) -> np.ndarray:
        """Blocks [a, b) as (b-a, K+V elements of one block), read in parallel pieces."""
        self.flush(a, b)
        bb = self.block_bytes
        buf = np.empty((b - a) * bb, dtype=np.uint8)
        step = max(1, READ_PIECE_BYTES // bb)
        pieces = [(s, min(b, s + step)) for s in range(a, b, step)]
        if len(pieces) == 1:
            self._read_into(buf, a, b)
        else:
            futs = [_PIECES.submit(self._read_into, buf[(s - a) * bb : (e - a) * bb], s, e) for s, e in pieces]
            try:
                for f in futs:
                    f.result()
            except BaseException:
                for f in futs:
                    f.cancel()  # pieces not started yet are dropped, not run against a failed disk
                raise
        return buf.view(self.np_dtype).reshape(b - a, -1)

    def read_mx(self, a: int, b: int) -> mx.array:
        """Like read(), but copied into MLX memory on the calling (background) thread,
        so the thread that builds the model's graph never pays for the copy."""
        return mx.array(self.read(a, b))

    def close(self):
        if self.fd is not None:
            try:
                self.flush()
            except Exception:
                pass
            os.close(self.fd)
            self.fd = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def _to_np(x: mx.array) -> np.ndarray:
    if x.dtype == mx.bfloat16:
        return np.array(x.view(mx.uint16), copy=False)
    return np.array(x, copy=False)


def _from_np(a, dtype) -> mx.array:
    x = a if isinstance(a, mx.array) else mx.array(a)
    return x.view(dtype) if dtype == mx.bfloat16 else x


class DiskKVCache(_BaseCache):
    """Drop-in replacement for mlx_lm's KVCache (one sequence) that spills to SSD."""

    def __init__(self, cfg: DiskKVConfig, layer: int):
        if cfg.block <= 0 or cfg.tail < 0 or cfg.pool_blocks < 0:
            raise AnyKVError("block must be > 0, tail and pool must be >= 0")
        self.cfg = cfg
        self.layer = layer
        self.offset = 0
        self.nb = 0  # blocks written to SSD; the tail starts at nb*block
        self.pool_n = 0  # leading tokens also held in RAM (multiple of block)
        self.ram_n = 0  # tail tokens
        self.buf_k = None  # (B, H, cap, D): [pool | tail]
        self.buf_v = None
        self.dtype = None
        self.store = None
        self._bank = _Bounds(1)  # per-block key bounds, only when sparse (runtime shares one per model)
        self._row = 0
        self._returned = None  # arrays handed to the model, checked again in attend()
        self._last_handed = ()  # keeps the last handed-out arrays alive (see HANDED_OUT)
        # Full-K/V mode: the copies the model took through .keys/.values since the last
        # update ({0: keys, 1: values}), and how many rows that update added. A model may
        # write into those rows (Qwen4's block selector stores each block's key in
        # .values); _keep_raw_writes copies them back before anything is spilled.
        self._raw_taken = {}
        self._last_new = 0
        self.next_cache = None  # the next SSD layer in forward order (set by runtime.make_cache)
        self._prefetch = None  # (first block, end block, future) read ahead for this layer
        self.prefetch_hits = 0
        # lagged sparse decode (see _lagged_sparse)
        self.chain = None  # all SSD layers of the model, in forward order
        self._hot = OrderedDict()  # SSD block id -> (k, v) kept in RAM, least recently used first
        self._pending_sel = None  # lazy block choice made with the last query of a prompt
        self._cur_sel = None  # block ids resolved for filling the slots
        self._cat_k = self._cat_v = None  # attention buffer: [N block slots | copy of the tail]
        self._slots = None  # block id held by each slot; None = buffer must be filled again
        self._cat_tail0 = -1  # absolute position of the first tail token copied into the buffer
        self._cat_tail_n = 0  # tail tokens copied
        self._reading = {}  # block id -> (first, end, future) of a background SSD read
        self._deferred = []  # (slot, block id) to fill at the start of the next step
        self._buf_behind = 0  # newest tail tokens so far only in the attention buffer
        self.hot_hits = 0
        self.hot_misses = 0
        self.attn_calls = 0
        self.disk_blocks_attended = 0
        self.gathered_calls = 0
        self.streamed_calls = 0

    # ---- mlx_lm cache protocol -------------------------------------------------
    def update_and_fetch(self, keys, values):
        if self._returned is not None:
            raise AnyKVError(
                "this model computes attention outside mlx_lm's shared "
                "scaled_dot_product_attention, so anykv cannot serve it "
                "(its K/V would be silently wrong). Use stock mlx_lm for this model."
            )
        if keys.shape[0] != 1:
            raise AnyKVError("anykv supports one sequence at a time (batch size 1)")
        if self.cfg.full_return:
            if self.middle_blocks:
                # Finish the earlier layers first, so their full copies (rebuilt from the
                # SSD) are freed before this layer builds its own: memory stays about one
                # layer. With everything in RAM there is no copy, and no sync: a sync per
                # layer per token cost ERNIE-5.5 about 10% of its decode speed.
                mx.eval(keys, values)
            self._keep_raw_writes()
            self._spill()
            self._append(keys, values)
            self._last_new = keys.shape[2]
            k, v = self._full_kv()
            _RECENT_FULL.append((self, k, v))  # for models that read .keys/.values right after
            return k, v
        bs, N = self.cfg.block, self.cfg.sparse_blocks
        if (self._slots is not None and keys.shape[2] == 1 and self.ram_n - self.cfg.tail < bs
                and self._cat_tail0 == self.nb * bs and self._cat_tail_n == self.ram_n
                and N * bs + self.ram_n < self._cat_k.shape[2]):
            # Sparse decode: the new token goes only into the attention buffer; the RAM
            # buffer catches up when something reads it (_sync_buf).
            i = N * bs + self.ram_n
            self._cat_k[..., i : i + 1, :] = keys
            self._cat_v[..., i : i + 1, :] = values
            self.ram_n += 1
            self.offset += 1
            self._cat_tail_n += 1
            self._buf_behind += 1
        else:
            self._sync_buf()
            self._spill()
            self._append(keys, values)
        # The real history is read by attend(). Return the new chunk; attend()
        # checks that exactly these arrays arrive, so a model that changes K/V
        # in between (and would get wrong results) is refused instead.
        self._returned = (keys, values)
        for a in self._last_handed:
            HANDED_OUT.pop(id(a), None)
        self._last_handed = (keys, values)
        HANDED_OUT[id(keys)] = self
        HANDED_OUT[id(values)] = self
        return keys, values

    @property
    def state(self):
        if self.buf_k is None:
            return []
        self._sync_buf()
        n = self.pool_n + self.ram_n
        return self.buf_k[..., :n, :], self.buf_v[..., :n, :]

    @state.setter
    def state(self, v):
        if v:
            raise AnyKVError("saving/loading prompt caches is not supported with anykv")

    def is_trimmable(self):
        return True

    def trim(self, n):
        """Drop the newest n tokens. Whole spilled blocks are discarded without
        reading them; only the block containing the new end is read back."""
        n = min(self.offset, n)
        self._sync_buf()
        for item in [x for x in _RECENT_FULL if x[0] is self]:
            _RECENT_FULL.remove(item)  # copies from before the trim are stale
        self._keep_raw_writes()  # writes into rows that survive the trim are kept
        bs = self.cfg.block
        if n > self.ram_n:
            rem = n - self.ram_n
            self.ram_n = 0
            for _ in range(rem // bs):
                if self.middle_blocks == 0:
                    self.pool_n -= bs
                self.nb -= 1
            rem %= bs
            if rem:
                self._unspill_last_block()  # tail now holds exactly that block
                self.ram_n -= rem
        else:
            self.ram_n -= n
        self.offset -= n
        self._returned = None
        self._prefetch = None
        self._pending_sel = self._cur_sel = None
        self._drop_decode_buffer()
        for j in [j for j in self._hot if j >= self.nb]:  # block ids past the end get rewritten
            del self._hot[j]
        return n

    def _drop_decode_buffer(self):
        """Forget the sparse attention buffer and every choice and read in flight."""
        self._sync_buf()
        self._slots = None
        self._cat_k = self._cat_v = None
        self._cat_tail0, self._cat_tail_n = -1, 0
        self._bank.reset()
        self._deferred = []
        reading, self._reading = self._reading, {}
        for fut in {r[2] for r in reading.values()}:
            try:
                fut.result()  # let it finish before blocks are rewritten or the file closes
            except Exception:
                pass

    def make_mask(self, N, return_array=False, window_size=None):
        if window_size:
            raise AnyKVError(
                "this model uses sliding-window attention on a plain K/V cache layer, "
                "which anykv does not support. Use stock mlx_lm for this model."
            )
        return create_attention_mask(N, offset=self.offset, return_array=return_array, window_size=None)

    def _full_kv(self):
        """The whole history as real arrays, exactly what a stock KVCache returns."""
        self._sync_buf()
        n_ram = self.pool_n + self.ram_n
        if self.middle_blocks == 0:
            return self.buf_k[..., :n_ram, :], self.buf_v[..., :n_ram, :]
        first = self.pool_n // self.cfg.block
        parts_k, parts_v = [], []
        if self.pool_n:
            parts_k.append(self.buf_k[..., : self.pool_n, :])
            parts_v.append(self.buf_v[..., : self.pool_n, :])
        self._prefetch_next()
        for k, v in self._read_runs([(first, self.nb)], contiguous=True):
            parts_k.append(k)
            parts_v.append(v)
        if self.ram_n:
            parts_k.append(self.buf_k[..., self.pool_n : n_ram, :])
            parts_v.append(self.buf_v[..., self.pool_n : n_ram, :])
        self.disk_blocks_attended += self.middle_blocks
        self.gathered_calls += 1
        return mx.concatenate(parts_k, axis=2), mx.concatenate(parts_v, axis=2)

    def keys_and_values(self):
        if self.cfg.full_return:
            return self._full_kv()
        raise AnyKVError(
            "this model reads another layer's K/V cache directly (shared K/V), "
            "which anykv does not support. Use stock mlx_lm for this model."
        )

    def _raw_get(self, which):
        if not self.cfg.full_return:
            raise AnyKVError(
                "this model reads or rewrites the cache's raw K/V arrays itself, "
                "which anykv does not support. Use stock mlx_lm for this model."
            )
        if self.buf_k is not None and self.middle_blocks == 0:
            # The whole history is in the RAM buffer, in order: hand out the buffer
            # itself, as a stock KVCache does with its .keys/.values. Models read rows
            # straight from it (Qwen4 gathers its picked keys: a slice would make it
            # copy the whole K/V every step) and write into it in place.
            self._sync_buf()
            return self.buf_k if which == 0 else self.buf_v
        got = None
        for c, k, v in reversed(_RECENT_FULL):  # newest copy for this cache
            if c is self:
                got = k if which == 0 else v
                break
        if got is None:
            got = self._full_kv()[which]
        self._raw_taken[which] = got
        return got

    def _keep_raw_writes(self):
        """Copy the newest rows of each copy the model took through .keys/.values
        back into the RAM buffer, so writes the model made there are kept. Those rows
        are the ones the last update added: still in RAM, nothing has spilled since."""
        taken, self._raw_taken = self._raw_taken, {}
        n = self._last_new
        if not taken or n == 0 or self.buf_k is None:
            return
        end = self.pool_n + self.ram_n
        if n > self.ram_n:
            raise AnyKVError("internal error: rows the model may have written were already moved to the SSD")
        for which, arr in taken.items():
            if arr.shape[2] != self.offset:
                continue  # a copy from before a trim: nothing of it is current
            buf = self.buf_k if which == 0 else self.buf_v
            buf[..., end - n : end, :] = arr[..., arr.shape[2] - n :, :]

    def _raw_set(self, which, value):
        # Models assign here only to bound MLX's lazy graph (e.g. DeepSeek-V3.2's
        # indexer: values = zeros, keys = mx.depends(keys, ...)); the data stays the
        # same or is never read again. Keep the real data and evaluate the buffers,
        # which bounds the graph the same way. The probe checks the result.
        if not self.cfg.full_return:
            self._raw_get(which)  # raises the refusal
        if self.buf_k is None:
            return
        cur = self.buf_k if which == 0 else self.buf_v
        if self.middle_blocks == 0 and value.shape == cur.shape and value.dtype == cur.dtype:
            # The buffer itself, plus dependencies (mx.depends): keep it, as stock does.
            if which == 0:
                self.buf_k = value
            else:
                self.buf_v = value
            return
        mx.eval(self.buf_k, self.buf_v)

    # Stock KVCache exposes .keys/.values. In the normal mode a model that touches
    # them would bypass the SSD, so it is refused clearly; full-K/V mode serves them.
    keys = property(lambda self: self._raw_get(0), lambda self, v: self._raw_set(0, v))
    values = property(lambda self: self._raw_get(1), lambda self, v: self._raw_set(1, v))

    def size(self):
        return self.offset

    def empty(self):
        return self.offset == 0

    @property
    def nbytes(self):
        return 0 if self.buf_k is None else self.buf_k.nbytes + self.buf_v.nbytes

    @property
    def middle_blocks(self):
        return self.nb - self.pool_n // self.cfg.block

    def close(self):
        for item in [x for x in _RECENT_FULL if x[0] is self]:
            _RECENT_FULL.remove(item)
        self._raw_taken = {}
        for a in self._last_handed:
            HANDED_OUT.pop(id(a), None)
        self._last_handed = ()
        self._drop_decode_buffer()
        pf, self._prefetch = self._prefetch, None
        if pf is not None:
            try:
                pf[2].result()  # let an in-flight read-ahead finish before the file closes
            except Exception:
                pass
        if self.store is not None:
            self.store.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    # ---- RAM buffer --------------------------------------------------------------
    def _ensure_capacity(self, need, B, H, D, Dv, dtype):
        if self.buf_k is not None and need <= self.buf_k.shape[2]:
            return
        cfg = self.cfg
        cap = max(need, cfg.tail + cfg.block)
        if self.buf_k is not None:
            # Growing copies the whole buffer, so grow a large one by an eighth, not by the
            # 256 tokens stock KVCache adds: at 112k tokens each copy took about 0.25 s.
            # Never past what the RAM budget allows.
            grown = self.buf_k.shape[2] + self.buf_k.shape[2] // 8
            if cfg.ram_tokens_max:
                grown = min(grown, cfg.ram_tokens_max)
            cap = max(cap, grown)
        cap = ((cap + 255) // 256) * 256
        nk = mx.zeros((B, H, cap, D), dtype=dtype)
        nv = mx.zeros((B, H, cap, Dv), dtype=dtype)
        n = self.pool_n + self.ram_n
        if n:
            nk[..., :n, :] = self.buf_k[..., :n, :]
            nv[..., :n, :] = self.buf_v[..., :n, :]
        self.buf_k, self.buf_v = nk, nv

    def _append(self, k, v):
        B, H, S, D = k.shape
        if self.dtype is None:
            if k.dtype not in _NP_DTYPE:
                raise UnsupportedKV(f"unsupported K/V dtype {k.dtype}", self.layer)
            if v.dtype != k.dtype:
                raise UnsupportedKV("keys and values with different dtypes are not supported", self.layer)
            self.dtype = k.dtype
        start = self.pool_n + self.ram_n
        self._ensure_capacity(start + S, B, H, D, v.shape[-1], k.dtype)
        self.buf_k[..., start : start + S, :] = k
        self.buf_v[..., start : start + S, :] = v
        self.ram_n += S
        self.offset += S

    def _spill(self):
        """Write tail tokens beyond the tail budget to SSD, in whole blocks."""
        bs = self.cfg.block
        m = (self.ram_n - self.cfg.tail) // bs
        if m <= 0:
            return
        a = self.pool_n
        K = self.buf_k[..., a : a + m * bs, :]
        V = self.buf_v[..., a : a + m * bs, :]
        mx.eval(K, V)
        B, H, _, D = K.shape
        if self.cfg.sparse_blocks > 0:
            Kb = K.reshape(B, H, m, bs, D)
            mn = Kb.min(axis=3).astype(mx.float32).transpose(2, 0, 1, 3)
            mxx = Kb.max(axis=3).astype(mx.float32).transpose(2, 0, 1, 3)
            if not self._bank.put(self, self.nb, mn, mxx):
                # K shape unlike the model's other SSD layers: rank this layer on its own
                self._bank, self._row = _Bounds(1), 0
                self._bank.put(self, self.nb, mn, mxx)
        # Blocks stay in RAM as pool while the pool is contiguous with them and has room;
        # only the blocks that leave RAM are written to the SSD.
        keep = 0
        if self.pool_n == self.nb * bs:
            keep = max(0, min(m * bs, self.cfg.pool_blocks * bs - self.pool_n))
        if keep < m * bs and self.store is None:
            self.store = _Store(self.cfg, self.layer, (B, H, bs, D), _NP_DTYPE[self.dtype], (B, H, bs, V.shape[-1]))
        if keep < m * bs:
            self.store.write_range(self.nb, _to_np(K), _to_np(V), keep // bs, m, [K, V])
        self.nb += m
        self.pool_n += keep
        drop = m * bs - keep  # tokens that now live only on SSD
        self.ram_n -= m * bs
        if drop:
            # Move the remaining tail down over the dropped tokens.
            src = a + m * bs
            if self.ram_n:
                tk = mx.array(self.buf_k[..., src : src + self.ram_n, :])
                tv = mx.array(self.buf_v[..., src : src + self.ram_n, :])
                mx.eval(tk, tv)
                self.buf_k[..., self.pool_n : self.pool_n + self.ram_n, :] = tk
                self.buf_v[..., self.pool_n : self.pool_n + self.ram_n, :] = tv
            mx.eval(self.buf_k, self.buf_v)

    def _unspill_last_block(self):
        """Make the newest SSD block part of the tail again (for trim)."""
        bs = self.cfg.block
        if self.nb == 0:
            raise AnyKVError("internal: trim past start of cache")
        if self.middle_blocks == 0:
            # The block is the end of the pool, which already sits right before the tail.
            self.pool_n -= bs
        else:
            k, v = self._np_to_kv(self.store.read(self.nb - 1, self.nb))
            B, H, _, D = k.shape
            self._ensure_capacity(self.pool_n + self.ram_n + bs, B, H, D, v.shape[-1], self.dtype)
            p = self.pool_n
            if self.ram_n:
                tk = mx.array(self.buf_k[..., p : p + self.ram_n, :])
                tv = mx.array(self.buf_v[..., p : p + self.ram_n, :])
                mx.eval(tk, tv)
                self.buf_k[..., p + bs : p + bs + self.ram_n, :] = tk
                self.buf_v[..., p + bs : p + bs + self.ram_n, :] = tv
            self.buf_k[..., p : p + bs, :] = k
            self.buf_v[..., p : p + bs, :] = v
            mx.eval(self.buf_k, self.buf_v)
        self.nb -= 1
        self.ram_n += bs

    # ---- SSD reads -----------------------------------------------------------------
    def _np_to_kv(self, arr):
        # arr: (n, K block + V block elements) -> K (B, H, n*bs, D), V (B, H, n*bs, Dv)
        st = self.store
        n = arr.shape[0]
        B, H, bs, D = st.shape
        Dv = st.v_shape[-1]
        x = _from_np(arr, self.dtype)
        k = x[:, : st.k_elems].reshape(n, B, H, bs, D).transpose(1, 2, 0, 3, 4).reshape(B, H, n * bs, D)
        v = x[:, st.k_elems :].reshape(n, B, H, bs, Dv).transpose(1, 2, 0, 3, 4).reshape(B, H, n * bs, Dv)
        return k, v

    @staticmethod
    def _runs(blocks, max_len):
        """Group sorted block ids into contiguous runs of at most max_len."""
        runs, start, prev = [], None, None
        for j in blocks:
            if start is None:
                start = prev = j
            elif j == prev + 1 and j - start < max_len:
                prev = j
            else:
                runs.append((start, prev + 1))
                start = prev = j
        if start is not None:
            runs.append((start, prev + 1))
        return runs

    def _select_middle(self, queries, scale):
        """Sparse decode: the SSD-only blocks with the highest score bound (sorted)."""
        first = self.pool_n // self.cfg.block
        kcap = self.cfg.sparse_blocks
        top = mx.argpartition(-self._score(queries, scale, first), kth=kcap - 1)[:kcap]
        return sorted((np.array(top) + first).tolist())

    # ---- attention -----------------------------------------------------------------
    def attend(self, queries, keys, values, scale, mask, sinks=None):
        if self.cfg.full_return:
            # keys/values are the full history (possibly transformed by the model):
            # exactly the stock computation.
            self.attn_calls += 1
            return mx.fast.scaled_dot_product_attention(queries, keys, values, scale=scale, mask=mask, sinks=sinks)
        if self._returned is None:
            raise AnyKVError("internal: attention called without a preceding cache update")
        rk, rv = self._returned
        self._returned = None
        if keys is not rk or values is not rv:
            raise AnyKVError(
                "this model transforms K/V between the cache and attention, which anykv "
                "does not support. Use stock mlx_lm for this model."
            )
        self.attn_calls += 1
        n_ram = self.pool_n + self.ram_n
        S = queries.shape[2]
        bs = self.cfg.block
        first = self.pool_n // bs
        plain_causal = (isinstance(mask, str) and mask == "causal") or (mask is None and S == 1)
        if self.cfg.sparse_blocks > 0 and plain_causal and self.nb > self.cfg.sparse_blocks:
            if S == 1:
                return self._lagged_sparse(queries, scale, sinks)
            if S > PROMPT_TOKENS:
                # A new prompt: the first decode step attends to the blocks its last query chooses.
                self._drop_decode_buffer()
                self._pending_sel = self._select_lazy(queries[:, :, -1:, :], scale)
        self._sync_buf()

        if self.middle_blocks == 0:
            # Everything is in RAM and contiguous: exactly what stock KVCache does.
            return mx.fast.scaled_dot_product_attention(
                queries, self.buf_k[..., :n_ram, :], self.buf_v[..., :n_ram, :], scale=scale, mask=mask, sinks=sinks
            )

        sparse = (self.cfg.sparse_blocks > 0 and S <= PROMPT_TOKENS and plain_causal
                  and self.middle_blocks > self.cfg.sparse_blocks)
        blocks = self._select_middle(queries, scale) if sparse else list(range(first, self.nb))
        self.disk_blocks_attended += len(blocks)
        per_tok = self.buf_k.shape[1] * (self.buf_k.shape[3] + self.buf_v.shape[3]) * self.buf_k.itemsize
        gather_tokens = n_ram + len(blocks) * bs

        if gather_tokens * per_tok <= self.cfg.gather_bytes:
            self.gathered_calls += 1
            parts_k, parts_v = [], []
            if self.pool_n:
                parts_k.append(self.buf_k[..., : self.pool_n, :])
                parts_v.append(self.buf_v[..., : self.pool_n, :])
            if not sparse:
                self._prefetch_next()
            for k, v in self._read_runs(self._runs(blocks, 1 << 30), contiguous=not sparse):
                parts_k.append(k)
                parts_v.append(v)
            if self.ram_n:
                parts_k.append(self.buf_k[..., self.pool_n : n_ram, :])
                parts_v.append(self.buf_v[..., self.pool_n : n_ram, :])
            K = mx.concatenate(parts_k, axis=2)
            V = mx.concatenate(parts_v, axis=2)
            if sparse:
                mask = "causal" if S > 1 else None  # every selected key precedes the queries
            out = mx.fast.scaled_dot_product_attention(queries, K, V, scale=scale, mask=mask, sinks=sinks)
            mx.eval(out)  # free this layer's gathered K/V before the next layer
            return out

        self.streamed_calls += 1
        # a read-ahead started for this layer before it grew past gather_bytes goes unused:
        # let it go rather than hold its buffer until the next trim
        self._prefetch = None
        out = self._stream_attend(queries, scale, mask, sinks, blocks)
        mx.eval(out)
        return out

    # ---- lagged sparse decode -----------------------------------------------------
    # A decode step attends to one persistent buffer per layer,
    #     [ N slots, one chosen block each | a copy of the RAM tail ]
    # handed to the fused kernel as a plain slice: nothing is copied per step but
    # the new token. Blocks (RAM pool or SSD) are ranked by their key min/max bound
    # against the query of two steps earlier. That ranking has finished on the GPU
    # by the time it is used, so a step never waits for the GPU, and a chosen block
    # that is not in RAM is read in the background: its slot keeps the block it
    # holds until the read lands.

    def _select_lazy(self, queries, scale):
        """Top-N blocks of the whole context by score bound for these queries (lazy)."""
        return mx.argpartition(-self._score(queries, scale, 0), kth=self.cfg.sparse_blocks - 1)[: self.cfg.sparse_blocks]

    def _scaled_query(self, queries, scale):
        B, Hq, S, D = queries.shape
        Hkv = self.buf_k.shape[1]
        return (queries.astype(mx.float32) * scale).reshape(B, Hkv, (Hq // Hkv) * S, D)

    def _score(self, queries, scale, first):
        """Upper bound of q.k over each block [first, nb): max over D of q*lo and q*hi,
        summed, which is q+ . hi + q- . lo (two small matmuls). Max over heads."""
        q = self._scaled_query(queries, scale)
        lo, hi = self._bank.rows(self._row, first, self.nb)  # (B, Hkv, D, n)
        ub = mx.maximum(q, 0) @ hi + mx.minimum(q, 0) @ lo  # (B, Hkv, rep*S, n)
        return ub.reshape(-1, self.nb - first).max(axis=0)

    def _lagged_sparse(self, queries, scale, sinks):
        """Approximate decode step from the attention buffer (see above)."""
        N, bs = self.cfg.sparse_blocks, self.cfg.block
        bank = self._bank
        self._prefetch = None  # sparse steps read only the blocks they choose
        if self._slots is None:
            self._fill_slots(queries, scale)
        else:
            self._land_deferred()
            if bank.new_step(self._row):
                # Once per step, at its first layer: rank the previous step's queries of all
                # layers in one batch, queued on its own now. It runs once the previous step
                # (already evaluating) finishes, ahead of this one, so when the step after
                # next reads it, it has finished: no step waits on the GPU. (Tied to this
                # step's output instead, it would be read while this step still runs.)
                tops = bank.rank_step(N)
                if tops:
                    mx.async_eval(*tops)
                # The ranking queued a step ago: one GPU-to-CPU copy for all layers.
                bank.take()
            ranked = bank.cur.get(self._row) if bank.cur is not None else None
            if ranked is not None:
                self._choose(ranked)
        self._mirror_tail()
        n = N * bs + self.ram_n
        out = mx.fast.scaled_dot_product_attention(
            queries, self._cat_k[..., :n, :], self._cat_v[..., :n, :], scale=scale, mask=None, sinks=sinks)
        pool_end = self.pool_n // bs
        self.disk_blocks_attended += sum(j >= pool_end for j in self._slots)
        bank.q[self._row] = (self._scaled_query(queries, scale), self.nb)
        return out

    def _fill_slots(self, queries, scale):
        """First decode step after a prompt or a rewind: choose the blocks now and
        wait for them (one GPU sync for all layers when the prompt chose them)."""
        chain = self.chain or [self]
        if chain[0] is self or self._pending_sel is not None and self._cur_sel is None:
            self._resolve_chain()
        if self._cur_sel is None:  # no choice from a prompt (e.g. it was too short): choose now
            self._pending_sel = self._select_lazy(queries, scale)
            self._resolve_chain_one()
        ids = [j for j in self._cur_sel if j < self.nb]
        self._cur_sel = None
        N, bs = self.cfg.sparse_blocks, self.cfg.block
        B, H, _, D = self.buf_k.shape
        cap = ((N * bs + self.ram_n + 2 * bs + 255) // 256) * 256
        self._cat_k = mx.zeros((B, H, cap, D), dtype=self.dtype)
        self._cat_v = mx.zeros((B, H, cap, self.buf_v.shape[-1]), dtype=self.dtype)
        self._slots = [None] * N
        for s, j in enumerate(ids):
            self._put_slot(s, j)
        self._cat_tail0, self._cat_tail_n = -1, 0
        # The bank needs no reset here: the slots are only None after
        # _drop_decode_buffer, which already reset it.

    def _block_kv(self, j):
        """K, V of block j from RAM (pool or block cache), reading it now if needed."""
        bs = self.cfg.block
        if j not in self._hot:
            if j < self.pool_n // bs:
                # One contiguous copy: a slice of the large RAM buffer copies about twice as
                # slowly, and a chosen block is usually chosen again soon.
                k = mx.contiguous(self.buf_k[..., j * bs : (j + 1) * bs, :])
                v = mx.contiguous(self.buf_v[..., j * bs : (j + 1) * bs, :])
            else:
                k, v = self._np_to_kv(self.store.read(j, j + 1))
            self._hot_put(j, k, v)
        self._hot.move_to_end(j)
        return self._hot[j]

    def _put_slot(self, s, j):
        bs = self.cfg.block
        k, v = self._block_kv(j)
        self._cat_k[..., s * bs : (s + 1) * bs, :] = k
        self._cat_v[..., s * bs : (s + 1) * bs, :] = v
        self._slots[s] = j

    def _choose(self, ranked):
        """Bring the top N of this ranking (best first, KEEP_ZONE*N long) into the slots.
        A slot keeps its block while that block is anywhere in the ranking, so blocks near
        the cut do not swap in and out every step. A block already in RAM takes its
        slot now; one on the SSD is read in the background and takes its slot at the
        start of the next step, so the result never depends on read timing."""
        bs, N = self.cfg.block, self.cfg.sparse_blocks
        ranked = [j for j in ranked if j < self.nb]
        keep = set(ranked)
        new = [j for j in ranked[:N] if j not in self._slots]
        if not new:
            return
        free = [s for s, j in enumerate(self._slots) if j not in keep][::-1]
        pool_end = self.pool_n // bs
        to_read = []
        for j in new:
            if not free:
                break
            s = free.pop()
            if j < pool_end or j in self._hot:
                self.hot_hits += j >= pool_end
                self._put_slot(s, j)
            else:
                self.hot_misses += 1
                self._deferred.append((s, j))
                if j not in self._reading:
                    to_read.append(j)
        for a, b in self._runs(sorted(to_read), 1 << 30):
            fut = _READER.submit(self.store.read_mx, a, b)
            for j in range(a, b):
                self._reading[j] = (a, b, fut)

    def _land_deferred(self):
        """Put the blocks chosen last step that had to come from the SSD into their slots."""
        bs = self.cfg.block
        for s, j in self._deferred:
            if j not in self._hot:
                a, b, fut = self._reading[j]
                k, v = self._np_to_kv(fut.result())  # normally finished long ago; re-raises a read error
                for i, jj in enumerate(range(a, b)):
                    self._reading.pop(jj, None)
                    self._hot_put(jj, k[..., i * bs : (i + 1) * bs, :], v[..., i * bs : (i + 1) * bs, :])
            self._put_slot(s, j)
        self._deferred = []

    def _sync_buf(self):
        """Copy the decode tokens that so far live only in the attention buffer into
        the RAM buffer, so everything that reads the RAM buffer sees them."""
        n = self._buf_behind
        if not n:
            return
        self._buf_behind = 0
        base = self.cfg.sparse_blocks * self.cfg.block
        B, H, _, D = self._cat_k.shape
        self.ram_n -= n  # a growing buffer copies only the tokens it already holds
        self._ensure_capacity(self.pool_n + self.ram_n + n, B, H, D, self._cat_v.shape[-1], self.dtype)
        self.ram_n += n
        a = self.pool_n + self.ram_n - n
        self.buf_k[..., a : a + n, :] = self._cat_k[..., base + self.ram_n - n : base + self.ram_n, :]
        self.buf_v[..., a : a + n, :] = self._cat_v[..., base + self.ram_n - n : base + self.ram_n, :]

    def _mirror_tail(self):
        """Keep the buffer's copy of the RAM tail current (normally one new token)."""
        base = self.cfg.sparse_blocks * self.cfg.block
        if base + self.ram_n > self._cat_k.shape[2]:
            cap = ((base + self.ram_n + 2 * self.cfg.block + 255) // 256) * 256
            B, H, _, D = self._cat_k.shape
            nk = mx.zeros((B, H, cap, D), dtype=self.dtype)
            nv = mx.zeros((B, H, cap, self._cat_v.shape[-1]), dtype=self.dtype)
            nk[..., :base, :] = self._cat_k[..., :base, :]
            nv[..., :base, :] = self._cat_v[..., :base, :]
            self._cat_k, self._cat_v = nk, nv
            self._cat_tail0 = -1
        t0 = self.nb * self.cfg.block
        a = self._cat_tail_n if self._cat_tail0 == t0 and self._cat_tail_n <= self.ram_n else 0
        if a < self.ram_n:
            self._sync_buf()  # never needed in practice: the buffer is behind only while in step
            p = self.pool_n
            self._cat_k[..., base + a : base + self.ram_n, :] = self.buf_k[..., p + a : p + self.ram_n, :]
            self._cat_v[..., base + a : base + self.ram_n, :] = self.buf_v[..., p + a : p + self.ram_n, :]
        self._cat_tail0, self._cat_tail_n = t0, self.ram_n

    def _resolve_chain(self):
        """Turn the pending block choices of every layer into block ids (one GPU
        sync for all layers) and read the SSD blocks not already in RAM."""
        chain = self.chain or [self]
        pend = [(c, c._pending_sel) for c in chain if c._pending_sel is not None]
        if pend:
            mx.eval([p for _, p in pend])
        jobs = []
        for c, p in pend:
            c._pending_sel = None
            ids = sorted(set(np.array(p).tolist()))
            c._cur_sel = ids
            pool_end = c.pool_n // c.cfg.block
            miss = [j for j in ids if j >= pool_end and j not in c._hot]
            for a, b in c._runs(miss, 1 << 30):
                jobs.append((c, a, b, _READER.submit(c.store.read, a, b)))
        for c, a, b, f in jobs:
            k, v = c._np_to_kv(f.result())
            bs = c.cfg.block
            for i, j in enumerate(range(a, b)):
                c._hot_put(j, k[..., i * bs : (i + 1) * bs, :], v[..., i * bs : (i + 1) * bs, :])

    def _hot_put(self, j, k, v):
        self._hot[j] = (k, v)
        self._hot.move_to_end(j)
        cap = hot_cap(self.cfg.sparse_blocks)
        while len(self._hot) > cap:
            self._hot.popitem(last=False)

    def _resolve_chain_one(self):
        chain, self.chain = self.chain, None
        try:
            self._resolve_chain()
        finally:
            self.chain = chain

    def _prefetch_next(self):
        """Start reading the next SSD layer's middle blocks while this layer computes."""
        nxt = self.next_cache
        if nxt is None or nxt._prefetch is not None or nxt.store is None:
            return
        if nxt.cfg.sparse_blocks and nxt.nb > nxt.cfg.sparse_blocks:
            return  # that layer decodes sparsely and reads only the blocks it chooses
        a, b = nxt.pool_n // nxt.cfg.block, nxt.nb
        if b <= a:
            return
        per_tok = nxt.buf_k.shape[1] * (nxt.buf_k.shape[3] + nxt.buf_v.shape[3]) * nxt.buf_k.itemsize
        if (nxt.pool_n + nxt.ram_n + (b - a) * nxt.cfg.block) * per_tok > nxt.cfg.gather_bytes:
            return  # that layer streams instead; it reads its own chunks
        nxt._prefetch = (a, b, _READER.submit(nxt.store.read, a, b))

    def _read_runs(self, runs, contiguous):
        """K, V for each run of SSD blocks, read in parallel. A matching read-ahead
        started by the previous layer is used when there is one.

        Whole reads run on _READER; each read splits itself into pieces on
        _PIECES. Neither pool waits on itself, so this cannot deadlock."""
        pf, self._prefetch = self._prefetch, None
        if contiguous and len(runs) == 1 and pf is not None and pf[0] == runs[0][0] and pf[0] < pf[1] <= runs[0][1]:
            b = runs[0][1]
            self.prefetch_hits += 1
            futs = [pf[2]] + ([_READER.submit(self.store.read, pf[1], b)] if pf[1] < b else [])
            arr = [f.result() for f in futs]
            return [self._np_to_kv(np.concatenate(arr) if len(arr) > 1 else arr[0])]
        if len(runs) == 1:
            return [self._np_to_kv(self.store.read(*runs[0]))]
        futs = [_READER.submit(self.store.read, a, b) for a, b in runs]
        try:
            return [self._np_to_kv(f.result()) for f in futs]
        except BaseException:
            for f in futs:
                f.cancel()
            raise

    def _stream_attend(self, queries, scale, mask, sinks, blocks):
        """Exact attention in chunks (online softmax, fp32) for very large layers."""
        B, Hq, S, D = queries.shape
        Hkv = self.buf_k.shape[1]
        if Hq % Hkv:
            raise AnyKVError(f"query heads ({Hq}) not a multiple of K/V heads ({Hkv})")
        rep = Hq // Hkv
        Dv = self.buf_v.shape[-1]
        q = (queries.astype(mx.float32) * scale).reshape(B, Hkv, rep, S, D)
        q0 = self.offset - S
        arr_mask = None
        no_mask = mask is None  # mlx_lm passes None only for a single query, but honour it exactly
        if mask is not None and not isinstance(mask, str):
            arr_mask = mask  # trailing axes: (S queries, offset keys at absolute positions)
        elif isinstance(mask, str) and mask != "causal":
            raise AnyKVError(f"unsupported attention mask {mask!r}")

        kc = KEY_TILE
        qc = max(1, min(S, SCORE_ELEMS // (B * Hq * kc)))
        tiles = [(a, min(S, a + qc)) for a in range(0, S, qc)]
        qs = [q[:, :, :, a:b] for a, b in tiles]
        M = [mx.full((B, Hkv, rep, b - a, 1), -float("inf"), dtype=mx.float32) for a, b in tiles]
        L = [mx.zeros((B, Hkv, rep, b - a, 1), dtype=mx.float32) for a, b in tiles]
        O = [mx.zeros((B, Hkv, rep, b - a, Dv), dtype=mx.float32) for a, b in tiles]

        def merge(k, v, kstart):
            T = k.shape[2]
            for c0 in range(0, T, kc):
                c1 = min(T, c0 + kc)
                ks0, ks1 = kstart + c0, kstart + c1
                kt = k[:, :, c0:c1].astype(mx.float32)[:, :, None].swapaxes(-1, -2)
                vt = v[:, :, c0:c1].astype(mx.float32)[:, :, None]
                for i, (a, b) in enumerate(tiles):
                    qa, qb = q0 + a, q0 + b
                    if arr_mask is None and not no_mask and ks0 > qb - 1:
                        continue  # all keys in the future of all queries
                    sc = qs[i] @ kt
                    if arr_mask is not None:
                        mt = arr_mask[..., a:b, ks0:ks1]
                        if mt.ndim == 4:  # (B, Hq, s, t) -> (B, Hkv, rep, s, t)
                            mt = mt.reshape(mt.shape[0], -1, 1, *mt.shape[2:]) if mt.shape[1] == 1 else mt.reshape(
                                mt.shape[0], Hkv, rep, *mt.shape[2:]
                            )
                        if mt.dtype == mx.bool_:
                            sc = mx.where(mt, sc, -float("inf"))
                        else:
                            sc = sc + mt.astype(mx.float32)
                    elif not no_mask and ks1 - 1 > qa:
                        kpos = mx.arange(ks0, ks1)
                        qpos = mx.arange(qa, qb)
                        sc = mx.where(kpos[None, :] <= qpos[:, None], sc, -float("inf"))
                    m_new = mx.maximum(M[i], sc.max(axis=-1, keepdims=True))
                    m_safe = mx.where(mx.isinf(m_new), 0.0, m_new)
                    alpha = mx.exp(M[i] - m_safe)
                    pr = mx.exp(sc - m_safe)
                    L[i] = L[i] * alpha + pr.sum(axis=-1, keepdims=True)
                    O[i] = O[i] * alpha + pr @ vt
                    M[i] = m_new
                mx.eval(M, L, O)  # bound the live graph to one tile

        bs = self.cfg.block
        if self.pool_n:
            merge(self.buf_k[..., : self.pool_n, :], self.buf_v[..., : self.pool_n, :], 0)
        runs = self._runs(blocks, self.cfg.stream_blocks)
        fut = _READER.submit(self.store.read, *runs[0]) if runs else None
        for i, (a, b) in enumerate(runs):
            arr = fut.result()
            fut = _READER.submit(self.store.read, *runs[i + 1]) if i + 1 < len(runs) else None
            k, v = self._np_to_kv(arr)
            merge(k, v, a * bs)
        if self.ram_n:
            n = self.pool_n + self.ram_n
            merge(self.buf_k[..., self.pool_n : n, :], self.buf_v[..., self.pool_n : n, :], self.nb * bs)

        m = mx.concatenate(M, axis=3) if len(M) > 1 else M[0]
        l = mx.concatenate(L, axis=3) if len(L) > 1 else L[0]
        o = mx.concatenate(O, axis=3) if len(O) > 1 else O[0]
        if sinks is not None:
            sk = sinks.astype(mx.float32).reshape(1, Hkv, rep, 1, 1)
            m_f = mx.maximum(m, sk)
            a = mx.exp(m - m_f)
            l = l * a + mx.exp(sk - m_f)
            o = o * a
        return (o / l).reshape(B, Hq, S, -1).astype(queries.dtype)
