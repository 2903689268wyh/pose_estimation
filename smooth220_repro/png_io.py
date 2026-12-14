"""PNG read and write for grayscale, RGB, and RGBA images.

The experiment tools use this so packing and the synthetic check do not depend on OpenCV.
Only non-interlaced images are supported, which covers Blender stills and the files written here.
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np

_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_COLOR_CHANNELS = {0: 1, 2: 3, 4: 2, 6: 4}


def _chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def write_png(path: Path, image: np.ndarray) -> None:
    array = np.asarray(image)
    if array.ndim == 2:
        channels = 1
        color_type = 0
    elif array.ndim == 3 and array.shape[2] in (3, 4):
        channels = array.shape[2]
        color_type = 2 if channels == 3 else 6
    else:
        raise ValueError(f"Expected HxW, HxWx3, or HxWx4 image, got shape {array.shape}")
    if array.dtype == np.uint8:
        bit_depth = 8
    elif array.dtype == np.uint16:
        bit_depth = 16
    else:
        raise ValueError(f"Expected uint8 or uint16 image, got {array.dtype}")

    height, width = array.shape[:2]
    raw = bytearray()
    row_bytes = array.reshape(height, -1)
    for row in row_bytes:
        raw.append(0)
        if bit_depth == 16:
            raw.extend(row.astype(">u2").tobytes())
        else:
            raw.extend(row.tobytes())
    header = struct.pack(">IIBBBBB", width, height, bit_depth, color_type, 0, 0, 0)
    payload = _SIGNATURE + _chunk(b"IHDR", header) + _chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + _chunk(b"IEND", b"")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def read_png(path: Path) -> np.ndarray:
    data = Path(path).read_bytes()
    if not data.startswith(_SIGNATURE):
        raise ValueError(f"Not a PNG file: {path}")
    offset = len(_SIGNATURE)
    width = height = bit_depth = color_type = None
    compressed = bytearray()
    while offset < len(data):
        length = struct.unpack(">I", data[offset : offset + 4])[0]
        offset += 4
        tag = data[offset : offset + 4]
        offset += 4
        chunk = data[offset : offset + length]
        offset += length + 4
        if tag == b"IHDR":
            width, height, bit_depth, color_type, compression, filter_method, interlace = struct.unpack(">IIBBBBB", chunk)
            if compression or filter_method or interlace:
                raise ValueError(f"Unsupported PNG layout in {path}")
            if bit_depth not in (8, 16) or color_type not in _COLOR_CHANNELS:
                raise ValueError(f"Unsupported PNG type bit_depth={bit_depth} color_type={color_type} in {path}")
        elif tag == b"IDAT":
            compressed.extend(chunk)
        elif tag == b"IEND":
            break
    if width is None:
        raise ValueError(f"PNG missing IHDR: {path}")

    channels = _COLOR_CHANNELS[color_type]
    sample_bytes = bit_depth // 8
    bpp = channels * sample_bytes
    stride = width * bpp
    raw = zlib.decompress(bytes(compressed))
    expected = height * (stride + 1)
    if len(raw) < expected:
        raise ValueError(f"Truncated PNG pixels in {path}")

    rows = np.empty((height, stride), dtype=np.uint8)
    previous = np.zeros(stride, dtype=np.uint16)
    cursor = 0
    for y in range(height):
        filter_type = raw[cursor]
        cursor += 1
        filtered = np.frombuffer(raw, dtype=np.uint8, count=stride, offset=cursor).astype(np.uint16)
        cursor += stride
        recon = np.empty(stride, dtype=np.uint16)
        for x in range(stride):
            left = recon[x - bpp] if x >= bpp else 0
            up = previous[x]
            up_left = previous[x - bpp] if x >= bpp else 0
            value = int(filtered[x])
            if filter_type == 0:
                pass
            elif filter_type == 1:
                value += left
            elif filter_type == 2:
                value += up
            elif filter_type == 3:
                value += (left + up) // 2
            elif filter_type == 4:
                value += _paeth(left, up, up_left)
            else:
                raise ValueError(f"Unsupported PNG filter {filter_type} in {path}")
            recon[x] = value & 0xFF
        rows[y] = recon.astype(np.uint8)
        previous = recon

    if bit_depth == 16:
        samples = rows.reshape(height, width, channels, 2)
        image = (samples[:, :, :, 0].astype(np.uint16) << 8) | samples[:, :, :, 1].astype(np.uint16)
    else:
        image = rows.reshape(height, width, channels)
    if channels == 1:
        image = image[:, :, 0]
    return np.ascontiguousarray(image)


def _paeth(left: int, up: int, up_left: int) -> int:
    left, up, up_left = int(left), int(up), int(up_left)
    estimate = left + up - up_left
    distances = (abs(estimate - left), abs(estimate - up), abs(estimate - up_left))
    return (left, up, up_left)[distances.index(min(distances))]
