import wave

import numpy as np
import pytest


@pytest.mark.parametrize("rate", [8000, 16000, 48000])
def test_short_final_chunk_is_accepted(
    openwakeword, load_example, tmp_path, capsys, rate
):
    path = tmp_path / "short.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(np.zeros(1301, np.int16).tobytes())

    load_example("detect_from_wav").main(str(path))

    assert "No wake word detected" in capsys.readouterr().out
