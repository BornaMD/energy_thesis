#!/usr/bin/env bash
# Set up the thesis Python environment from any working directory.
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
cd -- "$repo_root"

IFS= read -r python_version < .python-version
python_version="${python_version%$'\r'}"
if [[ ! "$python_version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    printf 'Expected an exact Python version in .python-version.\n' >&2
    exit 1
fi

venv="$repo_root/.ethesis"
venv_python="$venv/bin/python"
uv_bootstrap_dir=""

cleanup() {
    if [[ -n "$uv_bootstrap_dir" ]]; then
        rm -rf -- "$uv_bootstrap_dir"
    fi
}
trap cleanup EXIT

version_matches() {
    "$1" -I -B -c 'import platform, sys; sys.exit(platform.python_version() != sys.argv[1])' \
        "$python_version" >/dev/null 2>&1
}

if [[ -e "$venv" || -L "$venv" ]]; then
    if [[ ! -x "$venv_python" ]] || ! version_matches "$venv_python"; then
        printf 'The existing .ethesis cannot run Python %s. Move it aside and rerun setup.\n' "$python_version" >&2
        exit 1
    fi
    printf 'Using the existing .ethesis with Python %s.\n' "$python_version"
else
    python=""
    for candidate in "python${python_version%.*}" python3 python; do
        if command -v "$candidate" >/dev/null 2>&1 && version_matches "$candidate"; then
            python="$candidate"
            break
        fi
    done
    if [[ -z "$python" ]]; then
        if command -v uv >/dev/null 2>&1; then
            uv_command="$(command -v uv)"
        else
            if ! command -v curl >/dev/null 2>&1; then
                printf 'Install curl or uv to download Python %s.\n' "$python_version" >&2
                exit 1
            fi
            uv_bootstrap_dir="$(mktemp -d)"
            curl --fail --silent --show-error --location --proto '=https' \
                https://astral.sh/uv/0.13.15/install.sh --output "$uv_bootstrap_dir/install.sh"
            UV_UNMANAGED_INSTALL="$uv_bootstrap_dir/bin" sh "$uv_bootstrap_dir/install.sh"
            uv_command="$uv_bootstrap_dir/bin/uv"
        fi
        "$uv_command" python install --no-bin "$python_version"
        python="$("$uv_command" python find --managed-python "$python_version")"
    fi
    if ! version_matches "$python"; then
        printf 'Could not locate Python %s.\n' "$python_version" >&2
        exit 1
    fi
    "$python" -I -m venv "$venv"
fi

if ! "$venv_python" -I -m pip --version >/dev/null 2>&1; then
    "$venv_python" -I -m ensurepip --upgrade
fi
"$venv_python" -I -m pip --disable-pip-version-check install -r "$repo_root/requirements.txt"
"$venv_python" -I -m pip check
"$venv_python" -I -m ipykernel install --sys-prefix --name energy-thesis \
    --display-name "Energy thesis (Python $python_version)"

printf '\nSetup complete. Launch JupyterLab with .ethesis/bin/python -m jupyterlab\n'
