#!/usr/bin/env bash
# Install anykv into ./.venv and put an `anykv` launcher in ~/.local/bin.
# Re-running is safe: it updates the install in place.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
die() { echo "install.sh: $*" >&2; exit 1; }

[ "$(uname -s)" = Darwin ] || die "anykv needs macOS on Apple Silicon (MLX)."
[ "$(uname -m)" = arm64 ] || die "this shell runs under Rosetta (x86_64); open a native arm64 Terminal."

uv="$(command -v uv || true)"
[ -n "$uv" ] || { [ -x "$HOME/.local/bin/uv" ] && uv="$HOME/.local/bin/uv"; }
[ -n "$uv" ] || die "uv is required: https://docs.astral.sh/uv/ (curl -LsSf https://astral.sh/uv/install.sh | sh)"

echo "==> creating $here/.venv (Python 3.12)"
[ -x "$here/.venv/bin/python" ] || "$uv" venv --quiet --python 3.12 "$here/.venv"
echo "==> installing anykv and mlx-lm"
"$uv" pip install --quiet --python "$here/.venv/bin/python" -e "$here[test]"

echo "==> running the unit tests"
"$here/.venv/bin/python" -m pytest -q "$here/tests" >/tmp/anykv-install-tests.log 2>&1 \
  || die "unit tests failed; see /tmp/anykv-install-tests.log"

mkdir -p "$HOME/.local/bin"
launcher="$HOME/.local/bin/anykv"
if [ -e "$launcher" ] && ! grep -q "anykv launcher" "$launcher" 2>/dev/null; then
  die "$launcher exists and is not an anykv launcher; not overwriting it"
fi
cat >"$launcher" <<EOF
#!/usr/bin/env bash
# anykv launcher (written by $here/install.sh)
exec "$here/.venv/bin/anykv" "\$@"
EOF
chmod +x "$launcher"

echo "==> done. Try:  anykv --help"
case ":$PATH:" in *":$HOME/.local/bin:"*) ;; *) echo "    (add ~/.local/bin to your PATH)";; esac
