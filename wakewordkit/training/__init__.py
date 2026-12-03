"""Train custom openWakeWord-compatible models (install wakewordkit[train]).

Run ``wakewordkit-train --help`` or see docs/TRAINING.md.
"""

from ._recipe import Recipe, VoiceSpec, Workspace, default_workdir, load_recipe

__all__ = [
    "Recipe",
    "VoiceSpec",
    "Workspace",
    "default_workdir",
    "load_recipe",
]
