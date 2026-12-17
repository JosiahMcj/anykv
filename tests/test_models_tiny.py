"""Tiny random-weight models through the real mlx_lm model code (no downloads)."""

import tempfile
import types

import mlx.core as mx
import pytest

from anykv import runtime
from anykv.cli import Session
from anykv.diskkv import AnyKVError, DiskKVConfig


@pytest.fixture(autouse=True)
def setup():
    runtime.install()
    old = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(0)
    yield
    mx.set_default_device(old)


def llama():
    from mlx_lm.models import llama as L

    return L.Model(L.ModelArgs(model_type="llama", hidden_size=64, num_hidden_layers=3, intermediate_size=128,
                               num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-5, vocab_size=200))


def gemma4(shared):
    from mlx_lm.models import gemma4_text as G

    return G.Model(G.ModelArgs(hidden_size=64, num_hidden_layers=6, intermediate_size=128, num_attention_heads=4,
                               head_dim=16, global_head_dim=16, num_key_value_heads=2, vocab_size=200,
                               vocab_size_per_layer_input=200, hidden_size_per_layer_input=8,
                               num_kv_shared_layers=shared, sliding_window=8, sliding_window_pattern=3))


def gemma3():
    from mlx_lm.models import gemma3_text as G

    return G.Model(G.ModelArgs(model_type="gemma3_text", hidden_size=64, num_hidden_layers=4, intermediate_size=128,
                               num_attention_heads=4, head_dim=16, num_key_value_heads=2, vocab_size=200,
                               sliding_window=8, sliding_window_pattern=2, rms_norm_eps=1e-6))


def test_llama_probe_passes():
    with tempfile.TemporaryDirectory() as d:
        per_tok, n_disk, n, full_return = runtime.probe(llama(), DiskKVConfig(kv_dir=d))
        assert n_disk == 3 and per_tok > 0 and not full_return


def test_gemma4_shared_kv_is_served_in_full_kv_mode():
    """Shared-K/V layers defeat the normal mode, so the probe must fall back to
    full-K/V mode, and that mode must match stock over chunked prefill + decode."""
    from arch_sweep import compare

    with tempfile.TemporaryDirectory() as d:
        model = gemma4(shared=3)
        per_tok, n_disk, n, full_return = runtime.probe(model, DiskKVConfig(kv_dir=d))
        assert full_return and n_disk > 0
        worst, spilled, _ = compare(model, d, full_return=True)
        assert spilled > 0 and worst <= 1e-4


def test_gemma4_unshared_passes():
    with tempfile.TemporaryDirectory() as d:
        runtime.probe(gemma4(shared=0), DiskKVConfig(kv_dir=d))


def _args(d):
    return types.SimpleNamespace(prefill_step=16, max_context=1 << 20, kv_dir=d)


def test_draft_refused_on_sliding_window_model():
    with tempfile.TemporaryDirectory() as d:
        m = gemma3()
        s = Session(m, None, DiskKVConfig(kv_dir=d, block=4, tail=4), 1, _args(d), draft_model=llama())
        with pytest.raises(AnyKVError, match="--draft"):
            s._fresh()


def test_lookup_refused_on_sliding_window_model():
    """Prompt lookup rewinds rejected guesses; a sliding-window layer cannot, so
    the model is refused instead of giving wrong output."""
    with tempfile.TemporaryDirectory() as d:
        args = _args(d)
        args.lookup = 4
        s = Session(gemma3(), None, DiskKVConfig(kv_dir=d, block=4, tail=4), 1, args)
        with pytest.raises(AnyKVError, match="--lookup"):
            s._fresh()
