"""Load any mlx_lm model and give it an SSD-backed K/V cache."""

from __future__ import annotations

import os
import shutil
import sys

import mlx.core as mx

from .diskkv import HANDED_OUT, AnyKVError, DiskKVCache, DiskKVConfig, UnsupportedKV, link

_ORIG_SDPA = None


def _patched_sdpa(queries, keys, values, cache, scale, mask, sinks=None):
    if isinstance(cache, DiskKVCache):
        return cache.attend(queries, keys, values, scale, mask, sinks)
    owner = HANDED_OUT.get(id(keys)) or HANDED_OUT.get(id(values))
    if owner is not None:
        raise AnyKVError(
            "this model reuses one layer's K/V in another layer's attention (shared K/V), "
            "which anykv does not support. Use stock mlx_lm for this model."
        )
    return _ORIG_SDPA(queries, keys, values, cache, scale=scale, mask=mask, sinks=sinks)


_ORIG_VLM_SDPA = None


def _patched_vlm_sdpa(queries, keys, values, cache, scale, mask, sinks=None):
    """The same routing for mlx-vlm's own copy of the attention function."""
    if isinstance(cache, DiskKVCache):
        return cache.attend(queries, keys, values, scale, mask, sinks)
    owner = HANDED_OUT.get(id(keys)) or HANDED_OUT.get(id(values))
    if owner is not None:
        raise AnyKVError(
            "this model reuses one layer's K/V in another layer's attention (shared K/V), "
            "which anykv does not support. Use stock mlx_lm for this model."
        )
    return _ORIG_VLM_SDPA(queries, keys, values, cache, scale=scale, mask=mask, sinks=sinks)


def _sdpa_home():
    """The module that defines mlx_lm's shared attention function.

    mlx-lm 0.32.2 and earlier keep it in ``mlx_lm.models.base``. Later versions
    move it to ``mlx_lm.layers.attention``, and every model imports it from there.
    """
    try:
        import mlx_lm.layers.attention as home

        if hasattr(home, "scaled_dot_product_attention"):
            return home
    except ImportError:
        pass
    import mlx_lm.models.base as home

    return home


def install():
    """Route mlx_lm's shared attention function through anykv.

    Every model module imports ``scaled_dot_product_attention`` by name, so the
    name is rebound in each already-imported mlx_lm module as well.
    Safe to call repeatedly; non-anykv caches take the stock path unchanged.
    """
    global _ORIG_SDPA
    home = _sdpa_home()
    if _ORIG_SDPA is None:
        _ORIG_SDPA = home.scaled_dot_product_attention
    home.scaled_dot_product_attention = _patched_sdpa
    for name, mod in list(sys.modules.items()):
        if name.startswith("mlx_lm.") and getattr(mod, "scaled_dot_product_attention", None) is _ORIG_SDPA:
            mod.scaled_dot_product_attention = _patched_sdpa
    _install_vlm()


def _install_vlm():
    """mlx-vlm models call mlx-vlm's own attention function: route it the same way.
    Only when mlx-vlm is already imported (it loaded the model); importing it here
    would cost seconds for every mlx-lm model."""
    global _ORIG_VLM_SDPA
    home = sys.modules.get("mlx_vlm.models.base")
    if home is None or not hasattr(home, "scaled_dot_product_attention"):
        return
    if _ORIG_VLM_SDPA is None:
        _ORIG_VLM_SDPA = home.scaled_dot_product_attention
    for name, mod in list(sys.modules.items()):
        if (name.startswith("mlx_vlm.") or name == "mlx_vlm") and \
                getattr(mod, "scaled_dot_product_attention", None) is _ORIG_VLM_SDPA:
            mod.scaled_dot_product_attention = _patched_vlm_sdpa


def trust_kwargs(trust_remote_code: bool) -> dict:
    """mlx_lm.load arguments that let a model (and its tokenizer) run its own code."""
    if not trust_remote_code:
        return {}
    return {"trust_remote_code": True, "tokenizer_config": {"trust_remote_code": True}}


# Architectures oMLX (the Mac app) ships its own, faster code for. anykv loads them with
# oMLX's Python when the app is installed; without it they go through mlx-vlm.
OMLX_MODEL_TYPES = ("glm5_next",)


def omlx_runtime():
    """(python, [paths to put on PYTHONPATH]) of an installed oMLX app, or None."""
    import glob
    import re

    res = os.path.join(os.environ.get("ANYKV_OMLX_APP", "/Applications/oMLX.app"), "Contents", "Resources")
    pys = sorted(p for p in glob.glob(os.path.join(res, "Python", "cpython-3*", "bin", "python3.*"))
                 if re.search(r"python3\.\d+$", p) and os.access(p, os.X_OK))
    sites = sorted(glob.glob(os.path.join(res, "Python", "framework-mlx-base", "lib", "python3.*", "site-packages")))
    if not pys or not sites or not os.path.isdir(os.path.join(res, "omlx")):
        return None
    return pys[-1], [res, sites[-1]]


def in_omlx():
    """True when running on oMLX's Python with its patches importable."""
    try:
        import omlx.patches  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return True


def model_type_of(model_id: str, revision: str | None = None):
    """The model's config.json model_type, from a local folder, the HF cache, or else
    the hub (the same small file mlx-lm fetches first); None when it can't be read."""
    import json

    path = os.path.join(model_id, "config.json") if os.path.isdir(model_id) else None
    if path is None:
        try:
            from huggingface_hub import hf_hub_download
        except Exception:  # noqa: BLE001
            return None
        for local in (True, False):
            try:
                path = hf_hub_download(model_id, "config.json", revision=revision, local_files_only=local)
                break
            except Exception:  # noqa: BLE001 - not cached / not a repo: mlx-lm reports it later
                continue
        if path is None:
            return None
    try:
        with open(path) as f:
            return json.load(f).get("model_type")
    except Exception:  # noqa: BLE001
        return None


def _load_omlx(model_id, revision):
    """(text model, tokenizer, config) with oMLX's own loading recipe (its vendored
    model code and its quantization loader). Only on oMLX's Python."""
    import json
    from pathlib import Path

    from omlx.patches.mlx_vlm_glm5_next_compat import apply_mlx_vlm_glm5_next_compat_patch

    apply_mlx_vlm_glm5_next_compat_patch()
    from mlx_lm.tokenizer_utils import TokenizerWrapper
    from mlx_vlm.utils import load as vlm_load
    from omlx.engine import vlm as vlm_engine
    from omlx.utils import model_loading

    path = model_id
    if not os.path.isdir(path):
        from huggingface_hub import snapshot_download

        path = snapshot_download(model_id, revision=revision)
    vlm_engine._patch_video_processor_bug()
    vlm_engine._patch_torch_free_image_processor()
    vlm_engine.apply_pixtral_torch_free_patch()
    with vlm_engine._force_qwen4_exp_sanitize_on_load(Path(path)):
        custom = model_loading.maybe_load_custom_quantization(path, is_vlm=True)
        model, processor = custom if custom is not None else vlm_load(path, lazy=False, strict=True)
    model_loading.materialize_lazy_state(model)
    with open(os.path.join(path, "config.json")) as f:
        config = json.load(f)
    tok = _wrap_tokenizer(getattr(processor, "tokenizer", processor), config, path)
    print("anykv: loaded with oMLX's model code; text only", file=sys.stderr)
    return VLMText(model), tok, config


def check_model_path(model_id: str):
    """A model id that can only be a local path (a Hugging Face id is 'name' or 'owner/name')
    must be a folder; otherwise say so, instead of Hugging Face's repo-id syntax error."""
    looks_local = model_id.startswith(("/", "~", "./", "../")) or model_id.count("/") > 1
    if looks_local and not os.path.isdir(os.path.expanduser(model_id)):
        raise AnyKVError(f"no such model folder: {model_id}")


def load(model_id: str, revision: str | None = None, return_config: bool = False,
         trust_remote_code: bool = False, model_type: str | None = None):
    import contextlib

    check_model_path(model_id)
    from mlx_lm import load as mlx_load

    install()  # patch modules already imported; re-run below for the model's own module
    quiet = contextlib.nullcontext()
    # Hide the "Fetching N files" bar only when the model is fully on disk and the
    # user hasn't set HF's own progress-bar switch.
    if "HF_HUB_DISABLE_PROGRESS_BARS" not in os.environ and _is_cached(model_id, revision):
        from huggingface_hub.utils import disable_progress_bars

        quiet = disable_progress_bars()  # context manager: restores the previous state
    if in_omlx() and (model_type or model_type_of(model_id, revision)) in OMLX_MODEL_TYPES:
        try:
            model, tokenizer, config = _load_omlx(model_id, revision)
        except Exception as e:  # noqa: BLE001 - surface a readable message
            raise AnyKVError(_load_error(model_id, e)) from e
        install()
        _add_turn_end_tokens(tokenizer)
        return (model, tokenizer, config) if return_config else (model, tokenizer)
    try:
        with quiet:
            extra = {"model_config": {"model_type": model_type}} if model_type else {}
            model, tokenizer, config = mlx_load(model_id, revision=revision, return_config=True,
                                                **trust_kwargs(trust_remote_code), **extra)
    except Exception as e:  # noqa: BLE001 - surface a readable message
        vlm = _load_vlm(model_id, revision, trust_remote_code) if "not supported" in str(e) else None
        if not isinstance(vlm, tuple):
            msg = _load_error(model_id, e)
            if isinstance(vlm, Exception):
                first = (str(vlm).strip().splitlines() or [type(vlm).__name__])[0]
                msg += f" mlx-vlm could not load it either ({type(vlm).__name__}: {first[:300]})."
            elif vlm is None and "not supported" in str(e) and not _have_mlx_vlm():
                msg += (" Some architectures (GLM-5.3-Flash) are only in mlx-vlm: install it into anykv's "
                        "environment with  uv pip install --python <anykv folder>/.venv/bin/python 'mlx-vlm>=0.7.4,<0.8'")
            raise AnyKVError(msg) from e
        model, tokenizer, config = vlm
    install()
    _add_turn_end_tokens(tokenizer)
    if return_config:
        return model, tokenizer, config
    return model, tokenizer


class VLMText:
    """The text half of an mlx-vlm model, called like an mlx-lm model: tokens and a
    cache in, logits out. For architectures only mlx-vlm has (e.g. GLM-5.3-Flash)."""

    def __init__(self, vlm_model):
        self.vlm = vlm_model
        self.language_model = vlm_model.language_model

    def __call__(self, inputs, cache=None, **kwargs):
        if _starts_sequence(cache):
            # Multimodal-RoPE models (GLM-4V, Qwen2.5-VL, ERNIE-VL, ...) remember the
            # last prompt's position ids and reuse them on the next prompt; mlx-vlm's
            # own generator clears them between generations, and so must this.
            for name in ("_position_ids", "_rope_deltas"):
                if getattr(self.language_model, name, None) is not None:
                    setattr(self.language_model, name, None)
        out = self.language_model(inputs, cache=cache, **kwargs)
        return out.logits if hasattr(out, "logits") else out

    def make_cache(self):
        if hasattr(self.language_model, "make_cache"):
            return self.language_model.make_cache()
        # As mlx-vlm's own make_prompt_cache: one plain K/V cache per layer.
        from mlx_vlm.models.cache import KVCache

        return [KVCache() for _ in self.language_model.layers]

    @property
    def layers(self):
        return self.language_model.layers

    def parameters(self):
        return self.vlm.parameters()

    def update(self, parameters):
        self.vlm.update(parameters)
        return self

    def eval(self):
        self.vlm.eval()
        return self


def _starts_sequence(cache):
    """True when this call begins a new sequence: no cache, or caches still empty."""
    if cache is None:
        return True
    stack = list(cache) if isinstance(cache, (list, tuple)) else [cache]
    while stack:
        c = stack.pop(0)
        if c is None:
            continue
        inner = getattr(c, "caches", None)
        if isinstance(inner, (list, tuple)):
            stack = list(inner) + stack
            continue
        off = getattr(c, "offset", None)
        if off is None:
            continue
        try:
            return int(off) == 0
        except (TypeError, ValueError):  # per-row offsets (batched caches)
            return bool((off == 0).all()) if hasattr(off, "all") else False
    return False  # no cache says where it is: leave the model's state alone


def _local_path(model_id, revision):
    if os.path.isdir(model_id):
        return model_id
    try:
        from huggingface_hub import snapshot_download

        return snapshot_download(model_id, revision=revision, local_files_only=True)
    except Exception:  # noqa: BLE001
        return None


def _wrap_tokenizer(tok, config, path):
    """An mlx-lm TokenizerWrapper that stops at every end token the model's config
    names, as mlx-lm's own loader does (GLM ends a turn with <|user|>, not only
    <|endoftext|>)."""
    import json

    from mlx_lm.tokenizer_utils import TokenizerWrapper

    ids = []
    sources = [config or {}, (config or {}).get("text_config") or {}]
    if path:
        try:
            with open(os.path.join(path, "generation_config.json")) as f:
                sources.append(json.load(f))
        except Exception:  # noqa: BLE001 - optional file
            pass
    for src in sources:
        e = src.get("eos_token_id") if isinstance(src, dict) else None
        for i in (e if isinstance(e, (list, tuple)) else [e]):
            if isinstance(i, int) and i not in ids:
                ids.append(i)
    if isinstance(tok, TokenizerWrapper):
        for i in ids:
            tok.eos_token_ids.add(i)
        return tok
    base = getattr(tok, "eos_token_id", None)
    if isinstance(base, int) and base not in ids:
        ids.append(base)
    return TokenizerWrapper(tok, eos_token_ids=ids or None)


def _have_mlx_vlm():
    import importlib.util

    return importlib.util.find_spec("mlx_vlm") is not None


def _load_vlm(model_id, revision, trust_remote_code):
    """(text model, tokenizer, config) through mlx-vlm; None when mlx-vlm is not
    installed or has no text model for it, or the exception it raised loading it."""
    try:
        from mlx_vlm.utils import load as vlm_load
    except Exception:  # noqa: BLE001 - mlx-vlm not installed
        return None
    try:
        model, processor = vlm_load(model_id, revision=revision, trust_remote_code=trust_remote_code)
    except Exception as e:  # noqa: BLE001 - mlx-vlm cannot load it either: reported with mlx-lm's error
        return e
    if getattr(model, "language_model", None) is None:
        return None
    cfg = getattr(model, "config", None)
    config = cfg.to_dict() if hasattr(cfg, "to_dict") else (vars(cfg) if cfg is not None else {})
    tok = _wrap_tokenizer(getattr(processor, "tokenizer", processor), config, _local_path(model_id, revision))
    print("anykv: loaded with mlx-vlm (this architecture is not in mlx-lm); text only", file=sys.stderr)
    return VLMText(model), tok, config


def _is_cached(model_id, revision):
    if os.path.isdir(model_id):
        return True
    try:
        from huggingface_hub import snapshot_download
        from mlx_lm.utils import DEFAULT_ALLOW_PATTERNS

        # same file set mlx_lm downloads, so the completeness check matches
        path = snapshot_download(model_id, revision=revision, local_files_only=True,
                                 allow_patterns=DEFAULT_ALLOW_PATTERNS)
    except Exception:  # noqa: BLE001 - not cached (or not a repo id): let mlx_lm decide
        return False
    # The hub can't always prove a snapshot complete, so check the weights ourselves.
    try:
        import json

        if not os.path.isfile(os.path.join(path, "config.json")):
            return False
        index = os.path.join(path, "model.safetensors.index.json")
        if os.path.isfile(index):
            with open(index) as f:
                files = set(json.load(f).get("weight_map", {}).values())
            return bool(files) and all(os.path.isfile(os.path.join(path, w)) for w in files)
        return any(n.endswith(".safetensors") for n in os.listdir(path))
    except Exception:  # noqa: BLE001 - unreadable snapshot: treat as not cached
        return False


_TURN_END = ("<end_of_turn>", "<|im_end|>", "<|eot_id|>", "<|endofturn|>")


def _add_turn_end_tokens(tokenizer):
    """Stop at the chat template's end-of-turn token even when the model's
    config only lists the document-level EOS (e.g. Gemma)."""
    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    for t in _TURN_END:
        if t in vocab:
            try:
                tokenizer.add_eos_token(t)
            except Exception:
                pass


def _load_error(model_id, e):
    text = str(e)
    name = type(e).__name__
    if "RepositoryNotFound" in name or "Repository Not Found" in text or "404" in text:
        return (f"model '{model_id}' was not found on Hugging Face (or it is private/gated) "
                "and is not a local folder. Check the name, e.g. mlx-community/Llama-3.2-1B-Instruct-4bit.")
    if "GatedRepo" in name or "gated" in text.lower():
        return f"model '{model_id}' is gated: accept its license on huggingface.co and run `hf auth login` first."
    if any(w in name or w in text for w in ("ConnectionError", "LocalEntryNotFound", "offline", "Max retries", "NameResolution")):
        return (f"could not download '{model_id}': no network connection and it is not in the local "
                "Hugging Face cache. Connect to the internet once, or pass a local model folder.")
    if "trust_remote_code" in text or "custom module" in text:
        return (f"'{model_id}' ships its own Python code to build the model. Read that code, and if you trust "
                "it, run again with --trust-remote-code.")
    if "not supported" in text:
        return (f"'{model_id}' uses an architecture this mlx-lm version does not support ({text}). If mlx-lm "
                "has it under another name, pass that name with --model-type.")
    first = text.strip().splitlines()[0] if text.strip() else name
    return f"could not load model '{model_id}': {first}"


def _cache_types():
    """The plain K/V cache classes and the cache-list classes anykv recognizes:
    mlx-lm's, and mlx-vlm's own copies when mlx-vlm is loaded."""
    from mlx_lm.models.cache import CacheList, KVCache

    kv, lists = [KVCache], [CacheList]
    vc = sys.modules.get("mlx_vlm.models.cache")
    if vc is not None:
        kv += [c for c in (getattr(vc, "KVCache", None),) if c is not None and c not in kv]
        lists += [c for c in (getattr(vc, "CacheList", None),) if c is not None and c not in lists]
    # Subclasses that only change how the RAM buffer grows; they hold the same K/V.
    hy = sys.modules.get("mlx_vlm.models.hy_v4.cache")
    if hy is not None and getattr(hy, "HyV4KVCache", None) is not None:
        kv.append(hy.HyV4KVCache)
    return tuple(kv), tuple(lists)


def _walk_replace(caches, cfg, counter):
    kv_types, list_types = _cache_types()

    out = []
    for c in caches:
        if type(c) in kv_types:  # exact type: rotating/quantized/state caches stay as they are
            out.append(c if counter[0] in cfg.ram_layers else DiskKVCache(cfg, counter[0]))
            counter[0] += 1
        elif isinstance(c, list_types):
            c.caches = tuple(_walk_replace(list(c.caches), cfg, counter))
            out.append(c)
        else:
            out.append(c)
    return out


def make_cache(model, cfg: DiskKVConfig, allow_none: bool = False):
    """The model's own cache layout with every plain full-attention KVCache on SSD.
    With allow_none, a model with no such layer keeps its own caches unchanged."""
    from mlx_lm.models.cache import make_prompt_cache

    if cfg.native_ram_bytes >= 0:
        from . import native

        caches = native.make_cache(model, cfg, cfg.native_ram_bytes)
        if caches is not None:
            return caches
    base = make_prompt_cache(model)
    counter = [0]
    caches = _walk_replace(base, cfg, counter)
    dks = disk_caches(caches)
    link(dks)  # read-ahead between layers, and one batched sparse ranking per step
    if counter[0] == 0:
        if allow_none:
            return caches
        kinds = sorted({type(c).__name__ for c in base})
        raise AnyKVError(
            "this model has no standard full-attention layers to move to SSD "
            f"(its caches are: {', '.join(kinds)}). Use stock mlx_lm for it."
        )
    return caches


def _count_leaves(caches):
    _, list_types = _cache_types()
    return sum(_count_leaves(list(c.caches)) if isinstance(c, list_types) else 1 for c in caches)


def disk_caches(caches):
    from mlx_lm.models.cache import CacheList

    out = []
    for c in caches:
        if isinstance(c, DiskKVCache) or type(c).__name__ == "PickedKV":
            out.append(c)
        elif isinstance(c, CacheList) or isinstance(getattr(c, "caches", None), (list, tuple)):
            out += disk_caches(list(c.caches))  # mlx-lm's CacheList or another library's
    return out


def close_caches(caches):
    for c in disk_caches(caches):
        c.close()


def probe(model, cfg: DiskKVConfig):
    """Check that anykv serves this model exactly, and pick how.

    Returns (K/V bytes per token across SSD layers, SSD layers, all caches,
    full_return). The normal mode serves attention from the cache. If the model
    defeats it (it transforms K/V after the cache, attends in its own code, or
    shares K/V between layers), full-return mode is tried: the model gets its
    true full K/V and runs unchanged. Either mode is used only if the probe's
    logits match stock mlx_lm; otherwise the original error is raised.
    """
    for _ in range(4096):
        try:
            return _probe_modes(model, cfg)
        except UnsupportedKV as e:
            if e.layer in cfg.ram_layers:
                raise
            cfg.ram_layers = cfg.ram_layers | {e.layer}  # keep that one in RAM, move the rest
    raise AnyKVError("too many caches anykv cannot store")


def _probe_modes(model, cfg):
    try:
        return (*_probe(model, cfg, full_return=False), False)
    except UnsupportedKV:
        raise
    except AnyKVError as e:
        if "NaN" in str(e):
            raise
        try:
            return (*_probe(model, cfg, full_return=True), True)
        except UnsupportedKV:
            raise
        except AnyKVError:
            raise e from None


def _probe(model, cfg: DiskKVConfig, full_return: bool):
    """Run a few tokens through a forced-to-disk cache and compare with stock."""
    from mlx_lm.models.cache import make_prompt_cache

    pcfg = DiskKVConfig(kv_dir=cfg.kv_dir, block=4, tail=0, pool_blocks=0, no_os_cache=cfg.no_os_cache,
                        full_return=full_return, ram_layers=cfg.ram_layers)
    caches = make_cache(model, pcfg, allow_none=True)
    if not disk_caches(caches):
        return 0, 0, len(caches)  # nothing to move to the SSD: the model runs as stock
    try:
        toks = mx.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]])
        # Same tokens through a stock cache and through anykv with everything
        # forced onto the SSD: the logits must agree. This catches any way a
        # model could route K/V around anykv, whatever the mechanism.
        ref_cache = make_prompt_cache(model)
        r1 = model(toks[:, :12], cache=ref_cache)
        r2 = model(toks[:, 12:], cache=ref_cache)
        a1 = model(toks[:, :12], cache=caches)
        mx.eval(a1)
        a2 = model(toks[:, 12:], cache=caches)
        mx.eval(r1, r2, a2)
        dks = disk_caches(caches)
        for ref, got in ((r1, a1), (r2, a2)):
            ref32, got32 = ref.astype(mx.float32), got.astype(mx.float32)
            if not mx.isfinite(ref32).all().item():
                raise AnyKVError("the model itself produces NaN/inf logits on a probe input (stock mlx_lm); "
                                 "it looks broken or mis-quantized, independent of anykv")
            diff = float(mx.abs(ref32 - got32).max()) if mx.isfinite(got32).all().item() else float("inf")
            scale = max(1.0, float(mx.abs(ref32).max()))
            if not (diff <= 1e-3 * scale):
                raise AnyKVError(
                    "this model's output changes when its K/V is served by anykv "
                    f"(probe logits differ by {diff:.3g}), so it uses attention in a way anykv "
                    "does not support. Use stock mlx_lm for this model."
                )
        for c in dks:
            if not full_return and (c.attn_calls == 0 or c._returned is not None):
                raise AnyKVError(
                    "this model computes attention outside mlx_lm's shared function; "
                    "anykv cannot serve it. Use stock mlx_lm for it."
                )
        per_tok = 0
        for c in dks:
            if c.buf_k is None:
                continue  # a layer that never attends (e.g. a no-op attention block)
            B, H, _, D = c.buf_k.shape
            per_tok += H * (D + c.buf_v.shape[-1]) * c.buf_k.dtype.size
        return per_tok, len(dks), _count_leaves(caches)
    finally:
        close_caches(caches)


def check_disk(kv_dir: str, bytes_needed: int, reserve_gb: float = 10.0):
    if bytes_needed <= 0:
        return None  # nothing will be written to this disk
    os.makedirs(kv_dir, exist_ok=True)
    free = shutil.disk_usage(kv_dir).free
    if bytes_needed + reserve_gb * 2**30 > free:
        raise AnyKVError(
            f"not enough free space in {kv_dir}: this run may write up to "
            f"{bytes_needed / 2**30:.1f} GiB of K/V and {reserve_gb:.0f} GiB is kept in reserve, "
            f"but only {free / 2**30:.1f} GiB is free. Use --kv-dir on a larger disk or a shorter context."
        )
    return free
