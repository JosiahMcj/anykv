"""Every text architecture only mlx-vlm has, as a tiny random-weight model, through anykv.

The same checks as arch_sweep.py (probe, then 70 prompt tokens in chunks and 10
decode steps with K/V forced onto the SSD, logits compared with stock at every
step), but each model's text half is built from mlx-vlm and wrapped the way
anykv's loader wraps it (runtime.VLMText). Run with a Python that has mlx-vlm:
    PYTHONPATH=. <venv>/bin/python tests/arch_sweep_vlm.py [names...]
"""

import dataclasses
import importlib
import importlib.util
import inspect
import json
import os
import subprocess
import sys

import mlx.core as mx
import mlx.nn as nn

sys.path.insert(0, os.path.dirname(__file__))
import arch_sweep as A  # noqa: E402

# Text LLMs that mlx-lm 0.32.x cannot load and mlx-vlm can. Image/audio generators,
# encoders, OCR and detection models are left out: anykv serves text generation.
# qwen2_5_vl, llava and gemma4_unified are not here: mlx-lm loads them under
# another name (its MODEL_REMAPPING), so anykv never reaches mlx-vlm for them.
NAMES = [
    "inkling", "minimax_m3", "step3p7", "mimo_v2", "hy_v4", "mistral_large3", "k2_horizon",
    "longcat_flash_sparse", "deepseek_v4", "z1t", "qwen3_5_text", "qwen3_5_moe_text", "llada2_moe",
    "hrm_text", "limite", "lille_130m", "cohere2_moe", "nemotron_nas", "glm5_next", "ernie4_5_moe_vl",
    "zaya1_vl", "youtu_vl", "qwen4_exp", "glm4v", "glm4v_moe",
    # added in mlx-vlm 0.7.12
    "flint", "kolibri1", "lfm3", "lfm3_vl", "minicpmv4_7", "mistral_large4", "raon1_mini", "xing4_0",
]


class Holder(nn.Module):
    """Stands in for the full vision-language model: anykv only uses .language_model."""

    def __init__(self, lm):
        super().__init__()
        self.language_model = lm


def _fields(cls, name, overrides):
    kw = {}
    for f in dataclasses.fields(cls):
        if not f.init:
            continue
        required = f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING
        if required or f.name in A.FILL:
            kw[f.name] = A._guess(f, name)
    kw.update(overrides or {})
    names = {f.name for f in dataclasses.fields(cls) if f.init}
    return cls(**{k: v for k, v in kw.items() if k in names})


def _find(mod_name, attr):
    for sub in ("language", mod_name, "config", None):
        try:
            m = importlib.import_module(f"mlx_vlm.models.{mod_name}" + (f".{sub}" if sub else ""))
        except ImportError:
            continue
        if hasattr(m, attr):
            return getattr(m, attr)
    return None


def build(name, overrides=None):
    LM = _find(name, "LanguageModel")
    if LM is None:
        return None
    Text = _find(name, "TextConfig")
    Model = _find(name, "ModelConfig")
    ov = dict(overrides or {})
    text_ov = ov.pop("text", ov)
    if Text is not None:
        tcfg = _fields(Text, name, text_ov)
        params = list(inspect.signature(LM.__init__).parameters)
        if len(params) > 2 and Model is not None:
            # multimodal RoPE: the text model reads the vision config too
            Vision = _find(name, "VisionConfig")
            mov = {"text_config": tcfg, **ov.pop("model", {})}
            if Vision is not None:
                mov["vision_config"] = _fields(Vision, name, ov.pop("vision", {}))
            lm = LM(tcfg, _fields(Model, name, mov))
        else:
            lm = LM(tcfg)
    else:
        lm = LM(_fields(Model, name, text_ov))
    from anykv.runtime import VLMText

    return VLMText(Holder(lm))


def main():
    if sys.argv[1:2] == ["--one"]:
        nm = sys.argv[2]
        importlib.import_module(f"mlx_vlm.models.{nm}")  # import first so install() rebinds it
        from anykv import runtime

        A.build = build
        A.runtime = runtime
        runtime.install()
        mx.set_default_device(mx.cpu)
        mx.random.seed(0)
        st, msg = A.run_one(nm, OVERRIDES.get(nm))
        print("RESULT " + json.dumps([st, msg]), flush=True)
        return 0
    names = sys.argv[1:] or NAMES
    res = {}
    for nm in names:
        if importlib.util.find_spec(f"mlx_vlm.models.{nm}") is None:
            res[nm] = ("ABSENT", "not in this mlx-vlm version")
            print(f"{'ABSENT':13s} {nm:24s} not in this mlx-vlm version", flush=True)
            continue
        try:
            p = subprocess.run([sys.executable, __file__, "--one", nm], capture_output=True, text=True, timeout=600)
        except subprocess.TimeoutExpired:
            res[nm] = ("TIMEOUT", "over 600 s")
            print(f"{'TIMEOUT':13s} {nm:24s}", flush=True)
            continue
        line = next((l for l in p.stdout.splitlines() if l.startswith("RESULT ")), None)
        if line:
            st, msg = json.loads(line[7:])
        else:
            tail = (p.stderr.strip().splitlines() or ["?"])[-1][:200]
            st, msg = ("CRASH" if "STOCK-OK" in p.stdout else "STOCK-CRASH"), f"rc {p.returncode}: {tail}"
        res[nm] = (st, msg)
        print(f"{st:13s} {nm:24s} {msg}", flush=True)
    from collections import Counter

    print()
    print(Counter(s for s, _ in res.values()))
    return 1 if any(s in ("WRONG", "CRASH", "LEAK", "WEAK") for s, _ in res.values()) else 0


# Per-architecture config fixes, filled in as the sweep finds them.
_GLM5N = dict(
    vocab_size=256, hidden_size=64, intermediate_size=64, moe_intermediate_size=32, num_hidden_layers=8,
    num_attention_heads=4, num_key_value_heads=4, n_shared_experts=1, n_routed_experts=4,
    num_experts_per_tok=2, kv_lora_rank=32, q_lora_rank=48, qk_rope_head_dim=0, v_head_dim=16,
    qk_nope_head_dim=16, qk_head_dim=16, index_topk=8, index_head_dim=16, index_n_heads=2,
    linear_head_dim=16, linear_num_heads=4, hc_mult=2, index_kpool=4, first_k_dense_replace=1, pad_token_id=0)

OVERRIDES = {
    "step3p7": dict(num_attention_groups=2, share_expert_dim=32, moe_top_k=2, moe_num_experts=4,
                    moe_layers_enum=(1, 2, 3), layer_types=["sliding_attention", "full_attention"] * 2),
    "mimo_v2": dict(hybrid_layer_pattern=[1, 0, 1, 0], moe_layer_freq=[0, 1, 1, 1], sliding_window_size=8,
                    swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=16, swa_v_head_dim=16,
                    v_head_dim=24, partial_rotary_factor=0.5, n_shared_experts=None),
    "longcat_flash_sparse": dict(zero_expert_num=1, index_n_heads=4, index_head_dim=16, index_topk=8,
                                 index_init_tokens=4, index_local_tokens=8),
    "deepseek_v4": dict(num_key_value_heads=1, o_groups=2, o_lora_rank=16, index_n_heads=4, index_head_dim=16,
                        index_topk=8, index_block=4, index_keep=4, num_hash_layers=1, compress_ratios=[0, 4, 0, 4],
                        hc_mult=2, num_nextn_predict_layers=0),
    "limite": dict(attn_gate_channels=16, ve_dim=16, ve_gate_channels=4, ve_layers=[1, 3], xsa_layers=[0, 1, 2, 3],
                   global_layers=[1, 3], mudd_layers=[1, 2, 3], mudd_tap_idx={1: [0], 2: [0, 1], 3: [0, 1, 2]},
                   rope_n_pairs=4, mudd_inter=8, mudd_taps=3,
                   # the logit head is a sigmoid softcap whose default height is 0
                   softcap_logits={"kind": "sigmoid", "a": 30.0, "b": 0.0, "c": 1.0}),
    "ernie4_5_moe_vl": dict(mrope_section=[2, 2, 4], moe_num_experts=4, moe_k=2, moe_intermediate_size=32),
    "nemotron_nas": A.OVERRIDES["nemotron-nas"],
    "glm5_next": _GLM5N,
    "kolibri1": dict(layer_types=["sliding_attention", "full_attention"] * 2),
    "lfm3": dict(layer_types=["conv", "full_attention", "sliding_attention", "full_attention"]),
    "lfm3_vl": dict(layer_types=["conv", "full_attention", "sliding_attention", "full_attention"]),
    "raon1_mini": dict(num_experts_per_token=2, rda_config={"rda_layers": [1, 3], "mla_layers": [2, 4]}),
    "minicpmv4_7": dict(model=dict(image_token_id=250, video_token_id=251)),
}

if __name__ == "__main__":
    sys.exit(main())
