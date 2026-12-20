from wakewordkit import WakeWordKitError

NPY_HEADER_BYTES = 128
_VERSION_1_MAGIC = b"\x93NUMPY\x01\x00"
_LENGTH_FIELD_BYTES = 2


def npy_header(shape: tuple[int, ...], dtype: str) -> bytes:
    body = f"{{'descr': '{dtype}', 'fortran_order': False, 'shape': {shape}, }}"
    prefix_bytes = len(_VERSION_1_MAGIC) + _LENGTH_FIELD_BYTES
    padding = NPY_HEADER_BYTES - prefix_bytes - len(body) - len("\n")
    if padding < 0:
        raise WakeWordKitError(f"Shape {shape} does not fit a 128-byte header.")
    header = body + " " * padding + "\n"
    length = len(header).to_bytes(_LENGTH_FIELD_BYTES, "little")
    return _VERSION_1_MAGIC + length + header.encode("latin1")
