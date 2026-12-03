import subprocess
import sys

IMPORT_PUBLIC_TYPES = """
import sys
from wakewordkit import AudioFormat, CustomWakeWord, Detection, WakeWord
assert WakeWord.ALEXA.path.is_file()
loaded = {"openwakeword", "onnxruntime", "scipy", "sklearn", "soxr"} & set(sys.modules)
assert not loaded, loaded
"""


def test_importing_public_types_does_not_load_inference():
    result = subprocess.run(
        [sys.executable, "-c", IMPORT_PUBLIC_TYPES],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert result.returncode == 0, result.stderr
