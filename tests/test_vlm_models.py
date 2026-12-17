"""Models only mlx-vlm has must get their K/V onto the SSD and match stock exactly.

Runs three of arch_sweep_vlm.py's tiny models, one per path: a plain model
(normal mode), a text model with no make_cache of its own (full-K/V mode), and
GLM-5.3-Flash, whose boolean mask cache must stay in RAM while the rest moves.
Skipped when mlx-vlm is not installed.
"""

import os
import subprocess
import sys

import pytest

pytest.importorskip("mlx_vlm")

HERE = os.path.dirname(__file__)
CASES = {"lille_130m": "4/4 layers on SSD", "youtu_vl": "full-K/V mode", "glm5_next": "4/14 layers on SSD"}


@pytest.mark.parametrize("name", sorted(CASES))
def test_vlm_model_on_ssd_matches_stock(name):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.dirname(HERE), os.environ.get("PYTHONPATH", "")]))
    p = subprocess.run([sys.executable, os.path.join(HERE, "arch_sweep_vlm.py"), name],
                       capture_output=True, text=True, timeout=600, env=env)
    line = next((l for l in p.stdout.splitlines() if l.split()[1:2] == [name]), "")
    assert line.startswith("PASS"), p.stdout + p.stderr[-2000:]
    assert CASES[name] in line, line


@pytest.mark.parametrize("name", ["glm4v", "ernie4_5_moe_vl", "minicpmv4_7"])
def test_vlm_prompt_after_another_prompt(name):
    """Multimodal-RoPE models remember the last prompt's position ids. anykv's load
    check runs a short prompt first; the real prompt must not reuse its positions
    (a real GLM-4.6V answered "in the world" over and over before the fix)."""
    import importlib.util

    if importlib.util.find_spec(f"mlx_vlm.models.{name}") is None:
        pytest.skip(f"{name} is not in this mlx-vlm")
    import mlx.core as mx

    sys.path.insert(0, HERE)
    import arch_sweep_vlm as S
    from mlx_lm.models.cache import make_prompt_cache

    def fresh():
        mx.random.seed(0)  # the same weights every time
        m = S.build(name, S.OVERRIDES.get(name))
        mx.eval(m.parameters())
        return m

    long_ids = mx.random.randint(1, 200, (1, 40))
    ref = fresh()
    want = ref(long_ids, cache=make_prompt_cache(ref))
    model = fresh()
    model(long_ids[:, :12], cache=make_prompt_cache(model))  # a short prompt first, as the load check does
    got = model(long_ids, cache=make_prompt_cache(model))
    assert mx.array_equal(want, got).item(), "the longer prompt reused the short prompt's positions"
