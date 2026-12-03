import numpy as np

from wakewordkit.training.download import npy_header


def test_npy_header_turns_a_byte_prefix_into_a_valid_array(tmp_path):
    rows = np.arange(3 * 16 * 96, dtype="<f2").reshape(3, 16, 96)
    header = npy_header(rows.shape, "<f2")
    prefix = tmp_path / "prefix.npy"
    prefix.write_bytes(header + rows.tobytes())

    loaded = np.load(prefix)

    assert len(header) == 128
    np.testing.assert_array_equal(loaded, rows)
