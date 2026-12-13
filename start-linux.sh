#!/usr/bin/env bash
set -eu
root="$(cd -- "$(dirname -- "$0")" && pwd)"
exec "${Q21_PYTHON:-python}" "$root/launch.py" --comfy "${COMFYUI_DIR:-$root/../ComfyUI}" "$@"
