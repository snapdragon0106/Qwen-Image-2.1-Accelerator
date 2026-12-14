"""Loaded only when the engine's extra configuration is explicitly enabled."""

import sys

NODE_CLASS_MAPPINGS = {}

if "nodes" in sys.modules and hasattr(sys.modules["nodes"], "common_ksampler"):
    from .engine import install
    from . import local_history

    install()
    local_history.install()
