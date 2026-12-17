"""Every mlx-lm architecture, as a tiny random-weight model, through anykv.

For each model module in the installed mlx_lm this builds a small config,
then checks, on CPU in fp32:
  1. the startup probe either passes or refuses with AnyKVError;
  2. when it passes, a 70-token prompt (chunked prefill) plus 10 decode steps
     through anykv with K/V forced onto the SSD gives the same logits as
     stock mlx_lm at every step.
A model that passes the probe but then differs is the failure this hunts:
silently wrong output. Run:  .venv/bin/python tests/arch_sweep.py [names...]
"""

import dataclasses
import importlib
import os
import sys
import tempfile
import traceback

import mlx.core as mx

from anykv import runtime
from anykv.diskkv import AnyKVError, DiskKVConfig

SKIP = {"__init__", "activations", "base", "cache", "rope_utils", "switch_layers", "pipeline", "gated_delta",
        "ssm", "mla", "bitlinear_layers"}

# Small values for config fields, by name. Anything required and not listed is
# guessed from its type.
FILL = dict(
    hidden_size=64, d_model=64, n_embd=64, dim=64, embed_dim=64, model_dim=64,
    num_hidden_layers=4, n_layer=4, n_layers=4, num_layers=4,
    intermediate_size=128, ffn_hidden_size=128, n_inner=128, ffn_dim=128,
    num_attention_heads=4, n_head=4, n_heads=4, num_heads=4,
    num_key_value_heads=2, n_kv_heads=2, num_kv_heads=2, multi_query_group_num=2, kv_channels=16,
    head_dim=16, attention_head_dim=16, vocab_size=256, padded_vocab_size=256, n_positions=4096,
    rms_norm_eps=1e-5, layer_norm_eps=1e-5, layer_norm_epsilon=1e-5, norm_eps=1e-5, norm_epsilon=1e-5,
    max_position_embeddings=4096, seq_length=4096, rope_theta=10000.0, rotary_dim=8, partial_rotary_factor=0.5,
    moe_intermediate_size=32, expert_intermediate_size=32, shared_expert_intermediate_size=32,
    n_routed_experts=4, num_experts=4, num_local_experts=4, n_experts=4, moe_num_experts=4,
    num_experts_per_tok=2, moe_topk=2, n_shared_experts=1, num_shared_experts=1, moe_k=2,
    kv_lora_rank=16, q_lora_rank=16, qk_rope_head_dim=8, qk_nope_head_dim=8, v_head_dim=16,
    n_group=1, topk_group=1, first_k_dense_replace=1, routed_scaling_factor=1.0,
    sliding_window=8, window_size=8, attention_window_size=8, tie_word_embeddings=True,
    linear_num_value_heads=4, linear_num_key_heads=2, linear_key_head_dim=8, linear_value_head_dim=8,
    linear_conv_kernel_dim=4, conv_kernel=4, conv_L_cache=3, mamba_d_state=8, mamba_d_conv=4, mamba_expand=2,
    mamba_n_heads=4, mamba_d_head=16, mamba_n_groups=1, ssm_state_size=8, state_size=8,
    time_step_rank=8, mamba_chunk_size=16, chunk_size=16, block_size=16,
    full_attn_idxs=[1, 3], layer_types=None, num_global_key_value_heads=2, global_head_dim=16,
    hidden_size_per_layer_input=8, vocab_size_per_layer_input=256,
    mlp_only_layers=[], decoder_sparse_step=1, norm_topk_prob=True,
    # multipliers (Granite, MiniCPM): the 1e-5 type guess would wash out the attention signal
    embedding_multiplier=1.0, residual_multiplier=1.0, attention_multiplier=0.25, logits_scaling=1.0,
    scale_emb=1.0, scale_depth=1.4, dim_model_base=64,
)


def _guess(f, mod_name):
    t = f.type if not isinstance(f.type, str) else f.type
    name = f.name
    if name in FILL:
        return FILL[name]
    if name == "model_type":
        return mod_name
    s = str(t)
    if "int" in s:
        return 4
    if "float" in s:
        return 1e-5
    if "bool" in s:
        return False
    if "str" in s:
        return ""
    if "list" in s.lower() or "List" in s:
        return []
    if "dict" in s.lower():
        return {}
    return None


def build(mod_name, overrides=None):
    m = importlib.import_module(f"mlx_lm.models.{mod_name}")
    Args, Model = getattr(m, "ModelArgs", None), getattr(m, "Model", None)
    if Args is None or Model is None:
        return None
    kw = {}
    for f in dataclasses.fields(Args):
        if not f.init:
            continue  # computed in __post_init__
        required = f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING
        if required or f.name in FILL:
            kw[f.name] = _guess(f, mod_name)
    kw.update(overrides or {})
    args = Args(**{k: v for k, v in kw.items() if k in {f.name for f in dataclasses.fields(Args) if f.init}})
    model = Model(args)
    return model


SPARSE = 0  # --sparse N: also decode with at most N SSD blocks per step (approximate, so no equality check)


def compare(model, kv_dir, full_return=False, ram_layers=frozenset()):
    """Stock vs anykv (block 4, tail 4: almost everything on the SSD), per-step logits."""
    from mlx_lm.models.cache import make_prompt_cache

    # like the CLI, full-K/V mode never combines with sparse decoding
    sparse = 0 if full_return else SPARSE
    cfg = DiskKVConfig(kv_dir=kv_dir, block=4, tail=4, pool_blocks=1, full_return=full_return,
                       sparse_blocks=sparse, ram_layers=ram_layers)
    mx.random.seed(1)
    prompt = mx.random.randint(1, 200, (1, 70))
    ref_c = make_prompt_cache(model)
    any_c = runtime.make_cache(model, cfg)
    worst = 0.0
    try:
        # chunked prefill as the CLI does with --prefill-step: one 32-token chunk (more than
        # PROMPT_TOKENS) and 16-token ones, so both kinds of attention call run
        nxt = None
        for i, j in [(0, 32), (32, 48), (48, 64), (64, 70)]:
            ch = prompt[:, i:j]
            r = model(ch, cache=ref_c)
            a = model(ch, cache=any_c)
            mx.eval(r, a)
            worst = _worse(worst, _diff(r, a))
            nxt = mx.argmax(r[:, -1, :], axis=-1)[:, None]
        for _ in range(10):
            r = model(nxt, cache=ref_c)
            a = model(nxt, cache=any_c)
            mx.eval(r, a)
            worst = _worse(worst, _diff(r, a))
            nxt = mx.argmax(r[:, -1, :], axis=-1)[:, None]
        spilled = sum(c.nb for c in runtime.disk_caches(any_c))
        sparse_on = sum(c._slots is not None for c in runtime.disk_caches(any_c))
        return worst, spilled, sparse_on
    finally:
        runtime.close_caches(any_c)


def _worse(a, b):
    """max that keeps NaN (Python's max(0.0, nan) is 0.0)."""
    return a if a != a else b if b != b else max(a, b)


def _diff(r, a):
    r, a = r.astype(mx.float32), a.astype(mx.float32)
    if not mx.isfinite(r).all().item():
        return float("nan")
    if not mx.isfinite(a).all().item():
        return float("inf")
    return float(mx.abs(r - a).max()) / max(1.0, float(mx.abs(r).max()))


def history_matters(model):
    """True if the last-token logits change when the earlier tokens do. If not, the cache
    cannot affect the output and a matching comparison proves nothing (status WEAK)."""
    mx.random.seed(5)
    a = mx.random.randint(1, 200, (1, 70))
    b = mx.random.randint(1, 200, (1, 70))
    b[:, -1] = a[:, -1]
    return _diff(model(a)[:, -1:, :], model(b)[:, -1:, :]) > 1e-3


def fill_zero_params(model):
    """Random values for every all-zero parameter. Some modules start weights at zero and
    rely on the checkpoint (talkie's lm_head, baichuan_m1's K/V convolution, BitNet's
    packed weights); left at zero, the output cannot depend on the cache."""
    from mlx.utils import tree_flatten, tree_unflatten
    new = []
    for k, v in tree_flatten(model.parameters()):
        if v.size and not mx.any(v != 0).item():
            if mx.issubdtype(v.dtype, mx.floating):
                v = (0.1 * mx.random.normal(v.shape)).astype(v.dtype)
            else:
                v = mx.random.randint(0, 256, v.shape).astype(v.dtype)
            new.append((k, v))
    if new:
        model.update(tree_unflatten(new))
        mx.eval(model.parameters())
    return len(new)


def run_one(name, overrides=None):
    try:
        model = build(name, overrides)
    except SystemExit as e:
        return "BUILD-FAIL", f"module exits on import: {e}"
    except Exception as e:
        return "BUILD-FAIL", f"{type(e).__name__}: {str(e).splitlines()[0][:150] if str(e) else ''}"
    if model is None:
        return "N/A", "no Model/ModelArgs"
    try:
        mx.eval(model.parameters())
        if not history_matters(model):
            fill_zero_params(model)
    except Exception as e:
        return "BUILD-FAIL", f"eval params: {e}"
    with tempfile.TemporaryDirectory() as d:
        try:
            # a stock forward pass must work, else the config is just bad
            from mlx_lm.models.cache import make_prompt_cache
            c = make_prompt_cache(model)
            out = model(mx.array([[1, 2, 3, 4, 5]]), cache=c)
            mx.eval(out)
            print("STOCK-OK", flush=True)
        except Exception as e:
            return "BUILD-FAIL", f"stock forward: {type(e).__name__}: {str(e).splitlines()[0][:150] if str(e) else ''}"
        # Stock must give logits, and the same logits twice, before anykv can be judged against it.
        if not isinstance(out, mx.array):
            return "UNTESTABLE", f"stock forward returns {type(out).__name__}, not logits (an mlx-lm bug)"
        mx.random.seed(1)
        probe_ids = mx.random.randint(1, 200, (1, 70))  # the same ids compare() feeds
        first = model(probe_ids, cache=make_prompt_cache(model))
        again = model(probe_ids, cache=make_prompt_cache(model))
        if _diff(first, again) != 0.0:
            return "UNTESTABLE", "stock gives different logits for the same input twice"
        try:
            pcfg = DiskKVConfig(kv_dir=d)
            per_tok, n_disk, n, full_return = runtime.probe(model, pcfg)
        except AnyKVError as e:
            first = str(e).splitlines()[0]
            if "no layers" in first or "nothing to serve" in first or "plain KVCache" in first or "does not use" in first:
                return "NO-KV", first[:150]
            return "REFUSED", first[:150]
        except Exception as e:
            return "CRASH", f"probe: {type(e).__name__}: {e}\n{traceback.format_exc()[-800:]}"
        if n_disk == 0:
            # Nothing to move to the SSD: anykv must leave the model's own caches alone.
            caches = runtime.make_cache(model, pcfg, allow_none=True)
            kinds = sorted({type(c).__name__ for c in caches})
            if runtime.disk_caches(caches):
                return "WRONG", "probe found no SSD layers but make_cache replaced some"
            return "AS-STOCK", f"no standard K/V cache ({', '.join(kinds)}); runs exactly as stock, 0 layers on SSD"
        try:
            worst, spilled, sparse_on = compare(model, d, full_return, pcfg.ram_layers)
        except AnyKVError as e:
            return "REFUSED-LATE", str(e).splitlines()[0][:150]
        except Exception as e:
            return "CRASH", f"compare: {type(e).__name__}: {e}\n{traceback.format_exc()[-800:]}"
        left = os.listdir(d)
        if left:
            return "LEAK", f"files left in kv dir: {left}"
        if worst != worst:  # NaN reference
            return "BAD-REF", "stock produced non-finite logits"
        if spilled > 0 and not history_matters(model):
            return "WEAK", (f"{n_disk}/{n} layers on SSD, ran clean, but this random-weight model ignores earlier "
                            f"tokens, so the comparison cannot catch a wrong cache")
        if SPARSE and not full_return:
            if spilled == 0:
                return "NO-SPILL", f"{n_disk}/{n} layers, nothing reached the SSD under --sparse {SPARSE}"
            if worst != worst or worst == float("inf"):
                return "WRONG", f"{n_disk}/{n} layers on SSD, --sparse {SPARSE} gave non-finite logits"
            if not sparse_on:
                return "NO-SPARSE", f"{n_disk}/{n} layers on SSD, but sparse decoding never engaged"
            return "PASS", (f"{n_disk}/{n} layers on SSD, --sparse {SPARSE} ran and stayed finite "
                            f"(max rel diff vs stock {worst:.2g}, approximate by design), {spilled} blocks spilled")
        if worst <= 1e-4 and spilled > 0:
            mode = ", full-K/V mode" if full_return else ""
            return "PASS", f"{n_disk}/{n} layers on SSD{mode}, max rel diff {worst:.1e}, {spilled} blocks spilled"
        if spilled == 0:
            return "NO-SPILL", f"{n_disk}/{n} layers, nothing reached the SSD (max diff {worst:.1e})"
        return "WRONG", f"{n_disk}/{n} layers on SSD, max rel diff {worst:.3g}  <-- probe passed but output differs"


def main():
    import json
    import subprocess

    global SPARSE
    if "--sparse" in sys.argv:
        i = sys.argv.index("--sparse")
        SPARSE = int(sys.argv[i + 1])
        del sys.argv[i:i + 2]
    if sys.argv[1:2] == ["--one"]:
        # child: one architecture; a native crash only kills this process
        runtime.install()
        mx.set_default_device(mx.cpu)
        mx.random.seed(0)
        nm = sys.argv[2]
        st, msg = run_one(nm, OVERRIDES.get(nm))
        print("RESULT " + json.dumps([st, msg]), flush=True)
        return 0
    import mlx_lm.models as M
    root = os.path.dirname(M.__file__)
    # mlx-lm 0.32.2 has one file per architecture; later versions one folder each.
    found = [f[:-3] for f in os.listdir(root) if f.endswith(".py")]
    found += [f for f in os.listdir(root) if os.path.isfile(os.path.join(root, f, "__init__.py"))]
    names = sys.argv[1:] or sorted(n for n in set(found) if n not in SKIP)
    res = {}
    for nm in names:
        extra = ["--sparse", str(SPARSE)] if SPARSE else []
        p = subprocess.run([sys.executable, __file__, *extra, "--one", nm], capture_output=True, text=True, timeout=600)
        line = next((l for l in p.stdout.splitlines() if l.startswith("RESULT ")), None)
        if line:
            st, msg = json.loads(line[7:])
        else:
            stage = "after" if "STOCK-OK" in p.stdout else "before"
            kind = "CRASH" if stage == "after" else "STOCK-CRASH"
            st, msg = kind, f"process died (rc {p.returncode}) {stage} the stock forward pass succeeded"
        if st in ("CRASH", "STOCK-CRASH") and nm in STOCK_BROKEN:
            st, msg = "UNTESTABLE", STOCK_BROKEN[nm]
        res[nm] = (st, msg)
        print(f"{st:13s} {nm:24s} {msg}", flush=True)
    print()
    from collections import Counter
    print(Counter(s for s, _ in res.values()))
    return 1 if any(s in ("WRONG", "CRASH", "LEAK", "WEAK", "NO-SPARSE") for s, _ in res.values()) else 0


# Architectures stock MLX itself cannot run at a tiny size: anykv is not involved.
STOCK_BROKEN = {
    "phi3small": "stock MLX dies (SIGBUS) on its first forward pass at this size, with no anykv code "
                 "loaded (6/6 runs, 2026-12-14); a memory fault, so the crash point can move",
}

# Per-architecture config fixes, filled in as the sweep finds them.
def _lm(**kw):
    """A tiny text_config dict for the VLM wrappers; kw overrides or adds fields."""
    d = dict(hidden_size=64, num_hidden_layers=4, intermediate_size=128, num_attention_heads=4,
             num_key_value_heads=2, head_dim=16, vocab_size=256, rms_norm_eps=1e-5,
             max_position_embeddings=4096, rope_theta=10000.0)
    d.update(kw)
    return d


OVERRIDES = {
    # Qwen4 (mlx-lm after 0.32.2): a block budget of 16 tokens so its block selector
    # really picks within the sweep's 70 tokens. It writes each block's key into the
    # cache's .values, which anykv must keep (a bug found 2026-12-14).
    "qwen4_exp": dict(model_type="qwen4_exp", text_config=dict(
        hidden_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        vocab_size=256, rms_norm_eps=1e-6, eos_token_id=1,
        rope_parameters={"partial_rotary_factor": 0.5, "rope_theta": 10000.0, "rope_type": "default"},
        num_experts=4, num_experts_per_tok=2, moe_intermediate_size=32, shared_expert_intermediate_size=32,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
        linear_conv_kernel_dim=4, hc_count=2, hc_lowrank=8, indexer_n_heads=2, indexer_kv_heads=1,
        indexer_head_dim=16, indexer_budget=16, indexer_compress_ratio=4, ngram_size=3, heads_per_ngram=2,
        ngram_vocab_size_base=1000, ple_embed_dim=16, ple_layer_ids=[1], full_attention_interval=2,
        sparse_prefill_fused=False)),
    "olmo": dict(embedding_size=256, mlp_hidden_size=128),  # embedding_size is its vocabulary
    "afm7": dict(hidden_dim=64, num_kv_reuse_layers=1, num_heads=4, num_kv_heads=2),
    "baichuan_m1": dict(sliding_window_layers=[0, 2], conv_window=2, tie_word_embeddings=False),
    "afmoe": dict(layer_types=["sliding_attention", "full_attention"] * 2, num_dense_layers=1),
    "deepseek_v2": dict(rope_scaling={"factor": 1.0}, v_head_dim=24),  # keys 16 wide, values 24
    "exaone_moe": dict(layer_types=["sliding_attention", "full_attention"] * 2, is_moe_layer=[False, True, True, True]),
    "falcon_h1": dict(mamba_d_ssm=64),
    "gemma3_text": dict(sliding_window_pattern=2),
    "gemma3": dict(text_config=_lm(model_type="gemma3_text", sliding_window=8, sliding_window_pattern=2)),
    "gemma3n": dict(text_config=_lm(
        model_type="gemma3n_text", num_kv_shared_layers=2, vocab_size_per_layer_input=256, sliding_window=8,
        rope_local_base_freq=10000.0, rope_theta=1000000.0, final_logit_softcapping=30.0,
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        activation_sparsity_pattern=[0.0, 0.0, 0.0, 0.0], hidden_size_per_layer_input=8,
        altup_num_inputs=4, altup_coef_clip=120.0, altup_correct_scale=True, altup_active_idx=0, laurel_rank=8)),
    "gemma4_text": dict(sliding_window_pattern=2, num_kv_shared_layers=0),
    # small index_topk so the native sparse selection really runs within 70 tokens
    "deepseek_v32": dict(index_head_dim=16, index_n_heads=4, index_topk=8),
    "glm_moe_dsa": dict(rope_parameters={"rope_theta": 10000.0, "rope_type": "default"}, index_head_dim=16,
                        index_n_heads=4, index_topk=8, topk_method="noaux_tc", scoring_func="sigmoid",
                        moe_layer_freq=1),
    "granitemoehybrid": dict(layer_types=["mamba", "attention", "mamba", "attention"], shared_intermediate_size=32,
                             embedding_multiplier=1.0, attention_multiplier=0.25, logits_scaling=1.0,
                             residual_multiplier=1.0),
    "hunyuan": dict(rope_scaling={"factor": 1.0, "type": "dynamic", "alpha": 1.0}, use_cla=False,
                    cla_share_factor=2, use_mixed_mlp_moe=True, num_shared_expert=1, use_qk_norm=True),
    "jamba": dict(attn_layer_offset=1, attn_layer_period=2, expert_layer_offset=1, expert_layer_period=2),

    "dbrx": dict(ffn_config=dict(ffn_hidden_size=32, moe_num_experts=4, moe_top_k=2),
                 attn_config=dict(kv_n_heads=2, clip_qkv=8.0, rope_theta=10000.0)),
    "exaone4": dict(rope_scaling=None, sliding_window_pattern="LLLG"),
    "gpt_neox": dict(rotary_pct=0.5, rotary_emb_base=10000),
    "mamba2": dict(n_groups=1, time_step_limit=(0.001, 100.0)),
    "minicpm3": dict(rope_scaling={"original_max_position_embeddings": 4096}, qk_nope_head_dim=16),  # keys 24, values 16
    "youtu_llm": dict(v_head_dim=8),  # keys 16, values 8
    "plamo": dict(n_shared_head=2),
    "kimi_k3": dict(text_config=dict(
        model_type="kimi_linear", vocab_size=256, hidden_size=64, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=4, intermediate_size=128, rms_norm_eps=1e-5, max_position_embeddings=4096,
        linear_attn_config=dict(kda_layers=[1, 2, 3], num_heads=4, head_dim=16, short_conv_kernel_size=4),
        kv_lora_rank=16, qk_nope_head_dim=16, qk_rope_head_dim=8, v_head_dim=16, mla_use_nope=True,
        num_experts=4, num_experts_per_token=2, num_shared_experts=1, moe_intermediate_size=32,
        first_k_dense_replace=1)),
    "kimi_linear": dict(linear_attn_config=dict(kda_layers=[1, 2, 3], num_heads=4, head_dim=16,
                                               short_conv_kernel_size=4),
                        model_max_length=4096, num_experts_per_token=2),
    "lfm2": dict(block_dim=64, block_multiple_of=8, block_ffn_dim_multiplier=1.0, block_auto_adjust_ff_dim=False),
    "lfm2-vl": dict(text_config=dict(
        model_type="lfm2", vocab_size=256, hidden_size=64, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=4096, norm_eps=1e-5, conv_bias=False, conv_L_cache=3,
        block_dim=64, block_multiple_of=8, block_ffn_dim_multiplier=1.0, block_auto_adjust_ff_dim=False,
        intermediate_size=128, full_attn_idxs=[1, 3])),
    "llama4": dict(text_config=dict(
        model_type="llama4_text", attention_bias=False, attention_chunk_size=8, head_dim=16, hidden_size=64,
        interleave_moe_layer_step=2, intermediate_size=32, intermediate_size_mlp=128, max_position_embeddings=4096,
        num_attention_heads=4, num_experts_per_tok=1, num_hidden_layers=4, num_key_value_heads=2,
        num_local_experts=4, rms_norm_eps=1e-5, rope_scaling=None, rope_theta=10000.0, use_qk_norm=True,
        vocab_size=256)),
    "llama4_text": dict(no_rope_layers=[1, 0, 1, 1], use_qk_norm=True),
    "longcat_flash": dict(attention_method="MLA", zero_expert_type="identity", zero_expert_num=1,
                          router_bias=False, mla_scale_q_lora=True, mla_scale_kv_lora=True),
    "longcat_flash_ngram": dict(zero_expert_num=1, router_bias=False, mla_scale_q_lora=True,
                                mla_scale_kv_lora=True, ngram_vocab_size_ratio=4, emb_split_num=2,
                                emb_neighbor_num=3),
    "mellum": dict(layer_types=["sliding_attention", "full_attention"] * 2,
                   rope_parameters={"full_attention": {"rope_theta": 10000.0},
                                    "sliding_attention": {"rope_theta": 10000.0}}),
    "mimo_v2_flash": dict(hybrid_layer_pattern=[1, 0, 1, 0], moe_layer_freq=[0, 1, 1, 1],
                          add_swa_attention_sink_bias=True, add_full_attention_sink_bias=False,
                          sliding_window_size=8, swa_rope_theta=10000.0, swa_num_attention_heads=4,
                          swa_num_key_value_heads=2, swa_head_dim=16, swa_v_head_dim=16, v_head_dim=24,
                          partial_rotary_factor=0.5, topk_method="noaux_tc", scoring_func="sigmoid",
                          layernorm_epsilon=1e-5),
    "mistral3": dict(text_config=_lm(model_type="llama")),
    "pixtral": dict(text_config=_lm(model_type="llama")),
    "mistral4": dict(rope_parameters={"rope_theta": 10000.0, "rope_type": "default",
                                      "llama_4_scaling_beta": 0.1, "original_max_position_embeddings": 4096}),
    "ministral3": dict(layer_types=["sliding_attention", "full_attention"] * 2, sliding_window=8,
                       rope_parameters={"rope_theta": 10000.0, "rope_type": "default",
                                        "llama_4_scaling_beta": 0.1, "original_max_position_embeddings": 4096}),
    "nemotron-nas": dict(block_configs=[
        dict(attention=dict(n_heads_in_group=2), ffn=dict(ffn_mult=2.0)),
        dict(attention=dict(no_op=True), ffn=dict(ffn_mult=2.0)),
        dict(attention=dict(n_heads_in_group=2), ffn=dict(ffn_mult=2.0)),
        dict(attention=dict(replace_with_linear=True), ffn=dict(ffn_mult=2.0))]),
    "nemotron_h": dict(hybrid_override_pattern=["M", "*", "-", "*"], mamba_head_dim=16, mamba_proj_bias=False,
                       n_groups=1),
    "openelm": dict(num_query_heads=[4] * 4, num_kv_heads=[2] * 4, ffn_multipliers=[2.0] * 4, ffn_dim_divisor=8),
    "qwen2_vl": dict(text_config=_lm(model_type="qwen2", tie_word_embeddings=False)),
    "qwen3_vl": dict(text_config=_lm(model_type="qwen3", tie_word_embeddings=False)),
    "qwen3_vl_moe": dict(text_config=_lm(
        model_type="qwen3_moe", num_experts=4, num_experts_per_tok=2, decoder_sparse_step=1, mlp_only_layers=[],
        moe_intermediate_size=32, tie_word_embeddings=False, norm_topk_prob=True)),
    "recurrent_gemma": dict(attention_bias=False, conv1d_width=4, logits_soft_cap=30.0, num_key_value_heads=1,
                            block_types=["recurrent", "attention"]),
    "spark2_5": dict(layer_types=["sliding_attention", "full_attention"] * 2,
                     rope_parameters={"sliding_attention": {"rope_theta": 10000.0},
                                      "full_attention": {"rope_theta": 10000.0}}),
    "step3p5": dict(num_attention_groups=2, share_expert_dim=32, moe_top_k=2,
                    layer_types=["sliding_attention", "full_attention"] * 2),
    "muse_spark": dict(text_config=dict(
        hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=16, num_hidden_layers=4,
        vocab_size=256, rms_norm_eps=1e-5, post_norm_eps=1e-5, rope_parameters={"rope_theta": 10000.0},
        layer_rope_theta=[10000.0] * 4,
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        sliding_window=8, final_logit_softcapping=30.0, output_multiplier=1.0, num_local_experts=4,
        num_experts_per_tok=2, moe_hidden_size=32, moe_intermediate_size=32)),
    "prism_hadamard_qwen35": dict(
        schema_version=2, tensor_namespace="mlx-vlm-qwen3_5", gdn_activation_layout="grouped",
        quantization={"bits": 2, "group_size": 128, "mode": "affine"},
        modules=[{"path": "model.layers.0.mlp.down_proj", "embedding": False, "dtype": "float16", "block": 0}],
        text_config=dict(
            model_type="qwen3_5_text", hidden_size=64, intermediate_size=256, num_hidden_layers=4,
            num_attention_heads=4, num_key_value_heads=2, head_dim=16, vocab_size=256, rms_norm_eps=1e-5,
            max_position_embeddings=4096, linear_num_value_heads=4, linear_num_key_heads=2,
            linear_key_head_dim=8, linear_value_head_dim=8, linear_conv_kernel_dim=4, full_attention_interval=4,
            rope_parameters={"type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5})),
    "minimax_m3_vl": dict(text_config=dict(
        model_type="minimax_m3", hidden_size=64, intermediate_size=32, dense_intermediate_size=128,
        shared_intermediate_size=32, num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=4,
        num_local_experts=4, num_experts_per_tok=2, max_position_embeddings=4096, head_dim=16, vocab_size=256)),
}

# mlx-lm after 0.32.2 names these modules with underscores
OVERRIDES["nemotron_nas"] = OVERRIDES["nemotron-nas"]
OVERRIDES["lfm2_vl"] = OVERRIDES["lfm2-vl"]
OVERRIDES["flint"] = dict(layer_types=["sliding_attention", "full_attention"] * 2, sliding_window=8)

if __name__ == "__main__":
    sys.exit(main())
