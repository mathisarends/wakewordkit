from importlib.util import find_spec

import pytest

# The trainer needs the `train` extra; without it there is nothing to test.
_EXTRA = ("torch", "piper_tts", "yaml", "scipy", "soundfile", "httpx")
collect_ignore_glob = [] if all(find_spec(name) for name in _EXTRA) else ["test_*.py"]


@pytest.fixture
def recipe_file(tmp_path):
    def write(text: str):
        path = tmp_path / "recipe.yaml"
        path.write_text(text, encoding="utf-8")
        return path

    return write
