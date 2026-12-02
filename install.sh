#!/bin/sh
# Installs cuda-live-check into your home directory. No sudo needed.
#
#   Install or update:  curl -fsSL https://raw.githubusercontent.com/iztanos/cuda-live-check/main/install.sh | sh
#   Uninstall:          curl -fsSL https://raw.githubusercontent.com/iztanos/cuda-live-check/main/install.sh | sh -s -- --uninstall
#
# It uses uv or pipx if you have them. If not, it makes a private Python
# environment under ~/.local/share and links the command into ~/.local/bin.
set -eu

SPEC=${CUDA_LIVE_CHECK_SPEC:-"cuda-live-check[lsp] @ git+https://github.com/iztanos/cuda-live-check"}
DATA_DIR=${XDG_DATA_HOME:-$HOME/.local/share}/cuda-live-check
BIN_DIR=$HOME/.local/bin

say() { printf '%s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }

find_python() {
    for p in python3 python; do
        if have "$p" && "$p" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
            echo "$p"
            return 0
        fi
    done
    return 1
}

uninstall() {
    if have uv && uv tool list 2>/dev/null | grep -q '^cuda-live-check'; then
        uv tool uninstall cuda-live-check
    fi
    if have pipx && pipx list --short 2>/dev/null | grep -q '^cuda-live-check'; then
        pipx uninstall cuda-live-check
    fi
    if [ -d "$DATA_DIR" ]; then
        rm -rf "$DATA_DIR"
        rm -f "$BIN_DIR/cuda-live-check"
    fi
    say "cuda-live-check has been removed."
}

install() {
    if have uv; then
        say "Installing with uv..."
        uv tool install --force "$SPEC"
    elif have pipx; then
        say "Installing with pipx..."
        pipx install --force "$SPEC"
    else
        py=$(find_python) || die "Python 3.10 or newer is needed. Install 'uv' (https://docs.astral.sh/uv/) and run this again; it can fetch Python for you."
        say "Installing into $DATA_DIR ..."
        rm -rf "$DATA_DIR"
        mkdir -p "$DATA_DIR" "$BIN_DIR"
        "$py" -m venv "$DATA_DIR/venv" 2>/dev/null \
            || die "Python could not create a virtual environment. Install 'uv' or 'pipx' and run this again."
        "$DATA_DIR/venv/bin/pip" install --quiet "$SPEC"
        ln -sf "$DATA_DIR/venv/bin/cuda-live-check" "$BIN_DIR/cuda-live-check"
    fi

    say ""
    if [ -x "$BIN_DIR/cuda-live-check" ]; then
        "$BIN_DIR/cuda-live-check" --version
    fi
    case ":$PATH:" in
        *":$BIN_DIR:"*) ;;
        *)
            say "Note: $BIN_DIR is not on your PATH yet, so your terminal can't find the command."
            say "Add this line to your ~/.bashrc (or ~/.zshrc) and open a new terminal:"
            say "    export PATH=\"\$HOME/.local/bin:\$PATH\""
            ;;
    esac
    say "Next: run 'cuda-live-check doctor' to check your CUDA setup."
}

case "${1:-}" in
    "") install ;;
    --uninstall) uninstall ;;
    -h|--help) sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//' ;;
    *) die "unknown option: $1 (use --uninstall or no option)" ;;
esac
