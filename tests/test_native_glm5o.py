"""Native picking for GLM-5.3-Flash as oMLX ships it (vendored mlx-vlm glm5_next with fused
decode kernels) must give exactly stock's logits. Run with oMLX's bundled Python:

  R=/Applications/oMLX.app/Contents/Resources
  PYTHONPATH=$R:$R/Python/framework-mlx-base/lib/python3.11/site-packages:. \
    $R/Python/cpython-3.11/bin/python3.11 tests/test_native_glm5o.py
"""

import os
import sys
import tempfile

import mlx.core as mx

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from anykv import native  # noqa: E402
from anykv.diskkv import DiskKVConfig  # noqa: E402


def _have():
    try:
        from omlx.patches.mlx_vlm_glm5_next_compat import apply_mlx_vlm_glm5_next_compat_patch

        apply_mlx_vlm_glm5_next_compat_patch()
    except Exception:
        return False
    return native._glm5o_module() is not None


# GLM-5.3-Flash's text config (architecture settings only), shrunk by _model below.
GLM53_TEXT = {'attention_bias': False,
 'attention_dropout': 0.0,
 'hc_eps': 1e-06,
 'hc_sinkhorn_iters': 20,
 'head_dim': 0,
 'hidden_act': 'silu',
 'index_kpool_always_select_tail': True,
 'index_kpool_compress': True,
 'index_share_for_mtp_iteration': True,
 'indexer_rope_interleave': True,
 'initializer_range': 0.02,
 'linear_attn_config': {'num_heads': 64, 'gate_lower_bound': -5.0, 'head_dim': 128, 'short_conv_kernel_size': 4,
                        'kda_layers': [i for i in range(45) if i % 4 != 3],
                        'full_attn_layers': list(range(3, 45, 4))},
 'max_position_embeddings': 1048576,
 'mhc': True,
 'mla_use_nope': True,
 'model_type': 'glm5_next_text',
 'moe_router_dtype': 'float32',
 'n_group': 1,
 'norm_topk_prob': True,
 'qk_rope_head_dim': 0,
 'rms_norm_eps': 1e-05,
 'routed_scaling_factor': 2.5,
 'scoring_func': 'sigmoid',
 'swiglu_limit': 10.0,
 'tie_word_embeddings': False,
 'topk_group': 1,
 'topk_method': 'noaux_tc',
 'dtype': 'bfloat16',
 'eos_token_id': [154820, 154827, 154829],
 'output_router_logits': False,
 'router_aux_loss_coef': 0.001,
 'use_cache': True}


def _model():
    """A tiny random model with GLM-5.3-Flash's own config, shrunk."""
    G = native._glm5o_module()
    from mlx_vlm.models.glm5_next.config import TextConfig

    c = dict(GLM53_TEXT)
    # 12 layers, sparse attention at 3, 7 and 11: the model starts evaluating a decode step
    # every 8 layers, between layer 7's attention and the next sparse layer
    c.update(vocab_size=256, hidden_size=64, intermediate_size=64, moe_intermediate_size=32, num_hidden_layers=12,
             layer_types=(["linear_attention"] * 3 + ["deepseek_sparse_attention"]) * 3,
             mlp_layer_types=["dense"] + ["sparse"] * 11, indexer_types=["full"] * 12, num_attention_heads=4, num_key_value_heads=4, n_shared_experts=1,
             n_routed_experts=4, num_experts_per_tok=2, first_k_dense_replace=1, kv_lora_rank=32, q_lora_rank=48,
             v_head_dim=16, qk_nope_head_dim=16, qk_head_dim=16, index_topk=8, index_head_dim=16, index_n_heads=2,
             index_kpool=4, hc_mult=2, linear_head_dim=16, linear_num_heads=4, pad_token_id=0, num_nextn_predict_layers=0,
             linear_attn_config={**c.get("linear_attn_config", {}), "head_dim": 16, "num_heads": 4})
    cfg = TextConfig.from_dict(c)
    mx.random.seed(0)
    m = G.LanguageModel(cfg)
    m.eval()
    for layer in m.model.layers:
        ix = getattr(layer.self_attn, "indexer", None)
        for name in ("index_kpool_compress_ape", "index_kpool_compress_gate"):
            if ix is not None and hasattr(ix, name):
                setattr(ix, name, mx.random.normal(getattr(ix, name).shape) * 0.1)
    mx.eval(m.parameters())
    return m


def _logits(out):
    return out.logits if hasattr(out, "logits") else out


def run(prefix, cache_blocks, kv_dir):
    model = _model()
    ref = model.make_cache()
    floor, native.MIN_CACHE_BLOCKS = native.MIN_CACHE_BLOCKS, 1
    try:
        got = native.make_cache(model, DiskKVConfig(kv_dir=kv_dir), 0)
    finally:
        native.MIN_CACHE_BLOCKS = floor
    assert got is not None, "no native adapter took the glm5_next model"
    kvs = [c.caches[0] for c in got if hasattr(c, "caches") and isinstance(c.caches[0], native.PickedKV)]
    for kv in kvs:
        kv.prefix_max, kv.C = prefix, cache_blocks
    try:
        mx.random.seed(3)
        prompt = mx.random.randint(2, 250, (1, 90))
        for a, b in [(0, 40), (40, 56), (56, 90)]:
            r, g = _logits(model(prompt[:, a:b], cache=ref)), _logits(model(prompt[:, a:b], cache=got))
            mx.eval(r, g)
            assert mx.array_equal(r, g).item(), f"prompt chunk {a}:{b}: {float(mx.abs(r - g).max())}"
        if prefix < 90:  # the prompt's picks were counted for the warm start
            assert any(kv.hot is not None for kv in kvs), "the prompt's picks were not noted"
        y = r[:, -1:].argmax(-1)
        for step in range(60):
            r, g = _logits(model(y, cache=ref)), _logits(model(y, cache=got))
            mx.eval(r, g)
            d = float(mx.abs(r - g).max())
            assert d == 0.0, f"decode step {step}: logits differ by {d}"
            y = r[:, -1:].argmax(-1)
        if prefix < 90:
            assert sum(kv.bytes_read for kv in kvs) > 0, "nothing came back from the SSD"
            if cache_blocks < 40:
                assert sum(kv.stats["missed"] for kv in kvs) > 0, "the miss path did not run"
    finally:
        for kv in kvs:
            kv.close()


def probe_check(kv_dir):
    """The load-time check passes on this model and catches a wrong gather."""
    model = _model()
    ok, why = native.probe(model, DiskKVConfig(kv_dir=kv_dir))
    assert ok, why
    orig = native.PickedKV._gather
    native.PickedKV._gather = lambda self, t, blocks=None, cur=None: tuple(
        x * 1.001 if i == 0 else x for i, x in enumerate(orig(self, t, blocks, cur)))
    try:
        ok, why = native.probe(model, DiskKVConfig(kv_dir=kv_dir))
    finally:
        native.PickedKV._gather = orig
    assert not ok and "differ" in why, why


def test_glm5o_matches_stock(tmp_path):
    import pytest

    if not _have():
        pytest.skip("no oMLX glm5_next here")
    for prefix, blocks in [(0, 40), (0, 14), (16, 40), (100000, 40)]:
        run(prefix, blocks, str(tmp_path))
    probe_check(str(tmp_path))


if __name__ == "__main__":
    if not _have():
        print("SKIP: no oMLX glm5_next")
        sys.exit(0)
    for prefix, blocks in [(0, 40), (0, 14), (16, 40), (100000, 40)]:
        run(prefix, blocks, tempfile.mkdtemp())
        print(f"ok prefix={prefix} blocks={blocks}")
    probe_check(tempfile.mkdtemp())
    print("ok probe")
