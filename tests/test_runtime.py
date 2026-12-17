"""Disk-space guard and write-failure handling."""

import collections
import tempfile

import mlx.core as mx
import pytest

import anykv.runtime as rt
from anykv.diskkv import AnyKVError, DiskKVCache, DiskKVConfig

Usage = collections.namedtuple("Usage", "total used free")


def test_check_disk_refuses_when_short(monkeypatch):
    monkeypatch.setattr(rt.shutil, "disk_usage", lambda p: Usage(100 << 30, 96 << 30, 4 << 30))
    with tempfile.TemporaryDirectory() as d:
        with pytest.raises(AnyKVError, match="not enough free space"):
            rt.check_disk(d, 1 << 30)  # 1 GiB needed + 10 GiB reserve > 4 GiB free


def test_check_disk_allows_when_room(monkeypatch):
    monkeypatch.setattr(rt.shutil, "disk_usage", lambda p: Usage(100 << 30, 50 << 30, 50 << 30))
    with tempfile.TemporaryDirectory() as d:
        assert rt.check_disk(d, 10 << 30) == 50 << 30


def test_write_failure_surfaces_as_oserror(monkeypatch):
    """A failed background write is raised on the next read, not swallowed."""
    import os

    with tempfile.TemporaryDirectory() as d:
        c = DiskKVCache(DiskKVConfig(kv_dir=d, block=4, tail=0), 0)
        real = os.pwrite
        monkeypatch.setattr(os, "pwrite", lambda *a: (_ for _ in ()).throw(OSError(28, "No space left on device")))
        k = mx.zeros((1, 2, 8, 4))
        rk, rv = c.update_and_fetch(k, k)
        c.attend(mx.zeros((1, 2, 8, 4)), rk, rv, 1.0, "causal")
        k1 = mx.zeros((1, 2, 1, 4))
        rk, rv = c.update_and_fetch(k1, k1)  # spills 8 tokens -> write fails in background
        with pytest.raises(OSError):
            c.attend(mx.zeros((1, 2, 1, 4)), rk, rv, 1.0, None)
        monkeypatch.setattr(os, "pwrite", real)
        c.close()


def test_check_disk_skips_when_nothing_spills(monkeypatch):
    monkeypatch.setattr(rt.shutil, "disk_usage", lambda p: Usage(100 << 30, 99 << 30, 1 << 30))
    assert rt.check_disk("/nonexistent-anykv-dir", 0) is None


def test_keys_and_values_is_refused():
    with tempfile.TemporaryDirectory() as d:
        with pytest.raises(AnyKVError, match="shared K/V"):
            DiskKVCache(DiskKVConfig(kv_dir=d), 0).keys_and_values()


def test_unclosed_cache_is_released():
    import gc

    from anykv.diskkv import HANDED_OUT

    with tempfile.TemporaryDirectory() as d:
        c = DiskKVCache(DiskKVConfig(kv_dir=d), 0)
        k = mx.zeros((1, 2, 3, 4))
        c.update_and_fetch(k, k)
        del c, k
        gc.collect()
        assert len(HANDED_OUT) == 0


# ---- input files, context length, download check ----------------------------------

def test_read_doc_accepts_files_and_pipes_only(tmp_path):
    import os
    import threading

    from anykv.cli import read_doc

    f = tmp_path / "a.txt"
    f.write_text("hello")
    assert read_doc(str(f)) == "hello"
    fifo = str(tmp_path / "p")
    os.mkfifo(fifo)
    threading.Thread(target=lambda: open(fifo, "w").write("piped")).start()
    assert read_doc(fifo) == "piped"
    for bad in (str(tmp_path), "/dev/zero", str(tmp_path / "missing.txt")):
        with pytest.raises(AnyKVError):
            read_doc(bad)


def test_trained_context_reads_config():
    from anykv.cli import trained_context

    assert trained_context({"max_position_embeddings": 8192}) == 8192
    assert trained_context({"text_config": {"max_position_embeddings": 4096}}) == 4096
    assert trained_context({}) is None
    assert trained_context(None) is None


def test_is_cached_requires_every_weight_file(tmp_path, monkeypatch):
    import json

    import huggingface_hub

    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "config.json").write_text("{}")
    (snap / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "model-1.safetensors", "b": "model-2.safetensors"}}))
    (snap / "model-1.safetensors").write_text("x")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: str(snap))
    assert rt._is_cached("org/repo", None) is False  # second shard missing: a download is coming
    (snap / "model-2.safetensors").write_text("x")
    assert rt._is_cached("org/repo", None) is True


def test_trust_remote_code_reaches_mlx_lm(monkeypatch, tmp_path):
    """--trust-remote-code is passed to mlx_lm.load for the model and its tokenizer;
    without it nothing extra is passed, and a model that needs it gets a clear error."""
    import mlx_lm

    from anykv import runtime as R
    from anykv.diskkv import AnyKVError

    seen = []

    def fake_load(model_id, **kw):
        seen.append(kw)
        if not kw.get("trust_remote_code"):
            raise ValueError(f"The model at {model_id} requires importing and running a custom module "
                             "('m.py') to build its architecture. Pass trust_remote_code=True.")
        raise RuntimeError("stop here")

    monkeypatch.setattr(mlx_lm, "load", fake_load)
    model = str(tmp_path)  # a local model folder (mlx_lm.load is faked)
    with pytest.raises(AnyKVError, match="--trust-remote-code"):
        R.load(model, return_config=True)
    assert "trust_remote_code" not in seen[-1] and "tokenizer_config" not in seen[-1]
    with pytest.raises(AnyKVError, match="stop here"):
        R.load(model, return_config=True, trust_remote_code=True)
    assert seen[-1]["trust_remote_code"] is True
    assert seen[-1]["tokenizer_config"] == {"trust_remote_code": True}


def test_prefill_progress_line():
    """Long prompts print a progress line at most once a minute, with the speed of the
    last interval and the time left at that speed; short prompts print nothing."""
    import io

    from anykv.cli import PrefillProgress

    t = [0.0]
    out = io.StringIO()
    p = PrefillProgress(file=out, clock=lambda: t[0])
    p(16_384, 20_000)  # under MIN_TOKENS: silent
    t[0] = 30.0
    p(100_000, 1_000_000)  # under a minute since the start: silent
    t[0] = 60.0
    p(120_000, 1_000_000)
    t[0] = 90.0
    p(150_000, 1_000_000)  # 30 s after the last line: silent
    t[0] = 180.0
    p(240_000, 1_000_000)
    p(1_000_000, 1_000_000)  # finished: the stats line reports the end
    lines = out.getvalue().splitlines()
    assert lines == [
        "anykv: prompt 120,000 of 1,000,000 tokens read (12%) in 1 min, 2,000 tok/s now, about 7 min left at this speed",
        "anykv: prompt 240,000 of 1,000,000 tokens read (24%) in 3 min, 1,000 tok/s now, about 12 min left at this speed",
    ]
    t[0] = 180.0 + 3 * 3600
    p(250_000, 1_000_000)
    assert out.getvalue().splitlines()[-1].endswith("in 3 h 03 min, 1 tok/s now, about 225 h 00 min left at this speed")
