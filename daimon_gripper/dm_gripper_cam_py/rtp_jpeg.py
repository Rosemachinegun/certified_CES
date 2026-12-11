"""RFC 2435 RTP/JPEG parsing and frame reconstruction."""

from __future__ import annotations

import struct
import time
from dataclasses import dataclass

import cv2
import numpy as np


class RtpJpegError(ValueError):
    pass


@dataclass(frozen=True)
class RtpJpegPacket:
    timestamp: int
    ssrc: int
    marker: bool
    fragment_offset: int
    jpeg_type: int
    q: int
    width: int
    height: int
    restart_interval: int
    quant_tables: bytes | None
    scan_data: bytes


def is_rtp_jpeg(datagram: bytes) -> bool:
    return (
        len(datagram) >= 20
        and datagram[0] >> 6 == 2
        and datagram[1] & 0x7F == 26
    )


def parse_rtp_jpeg(datagram: bytes) -> RtpJpegPacket:
    if not is_rtp_jpeg(datagram):
        raise RtpJpegError("not an RTP/JPEG packet")

    first, second = datagram[0], datagram[1]
    padding = bool(first & 0x20)
    extension = bool(first & 0x10)
    csrc_count = first & 0x0F
    marker = bool(second & 0x80)
    timestamp, ssrc = struct.unpack_from("!II", datagram, 4)

    position = 12 + 4 * csrc_count
    if position > len(datagram):
        raise RtpJpegError("truncated RTP CSRC list")
    if extension:
        if position + 4 > len(datagram):
            raise RtpJpegError("truncated RTP extension")
        extension_words = struct.unpack_from("!H", datagram, position + 2)[0]
        position += 4 + 4 * extension_words

    end = len(datagram)
    if padding:
        padding_length = datagram[-1]
        if padding_length == 0 or padding_length > end - position:
            raise RtpJpegError("invalid RTP padding")
        end -= padding_length
    if position + 8 > end:
        raise RtpJpegError("truncated RTP/JPEG header")

    fragment_offset = int.from_bytes(datagram[position + 1 : position + 4], "big")
    jpeg_type = datagram[position + 4]
    q = datagram[position + 5]
    width = datagram[position + 6] * 8
    height = datagram[position + 7] * 8
    position += 8

    restart_interval = 0
    if 64 <= jpeg_type <= 127:
        if position + 4 > end:
            raise RtpJpegError("truncated RTP/JPEG restart header")
        restart_interval = struct.unpack_from("!H", datagram, position)[0]
        position += 4

    quant_tables = None
    if fragment_offset == 0 and q >= 128:
        if position + 4 > end:
            raise RtpJpegError("truncated RTP/JPEG quantization header")
        precision = datagram[position + 1]
        table_length = struct.unpack_from("!H", datagram, position + 2)[0]
        position += 4
        if precision != 0:
            raise RtpJpegError("16-bit RTP/JPEG quantization tables are unsupported")
        if table_length > end - position:
            raise RtpJpegError("truncated RTP/JPEG quantization tables")
        if table_length:
            quant_tables = bytes(datagram[position : position + table_length])
            position += table_length
        elif q == 255:
            raise RtpJpegError("RTP/JPEG Q=255 packet omitted quantization tables")

    return RtpJpegPacket(
        timestamp=timestamp,
        ssrc=ssrc,
        marker=marker,
        fragment_offset=fragment_offset,
        jpeg_type=jpeg_type,
        q=q,
        width=width,
        height=height,
        restart_interval=restart_interval,
        quant_tables=quant_tables,
        scan_data=bytes(datagram[position:end]),
    )


def _jpeg_segments(image: bytes, marker: int) -> list[bytes]:
    segments: list[bytes] = []
    position = 2
    while position + 4 <= len(image):
        if image[position] != 0xFF:
            position += 1
            continue
        code = image[position + 1]
        if code in (0xDA, 0xD9):
            break
        length = struct.unpack_from("!H", image, position + 2)[0]
        segment_end = position + 2 + length
        if length < 2 or segment_end > len(image):
            break
        if code == marker:
            segments.append(image[position:segment_end])
        position = segment_end
    return segments


def _opencv_jpeg(quality: int = 75) -> bytes:
    ok, encoded = cv2.imencode(
        ".jpg",
        np.zeros((8, 8, 3), dtype=np.uint8),
        [cv2.IMWRITE_JPEG_QUALITY, int(quality)],
    )
    if not ok:
        raise RtpJpegError("OpenCV could not generate JPEG tables")
    return encoded.tobytes()


_HUFFMAN_SEGMENTS = b"".join(_jpeg_segments(_opencv_jpeg(), 0xC4))


def _derived_quant_tables(q: int) -> bytes:
    if not 1 <= q <= 99:
        raise RtpJpegError(f"unsupported RTP/JPEG Q value: {q}")
    tables = bytearray()
    for segment in _jpeg_segments(_opencv_jpeg(q), 0xDB):
        payload = segment[4:]
        position = 0
        while position < len(payload):
            precision = payload[position] >> 4
            size = 128 if precision else 64
            position += 1
            if position + size > len(payload):
                raise RtpJpegError("invalid OpenCV quantization table")
            tables.extend(payload[position : position + size])
            position += size
    return bytes(tables)


def _make_jpeg_header(
    jpeg_type: int,
    width: int,
    height: int,
    quant_tables: bytes,
    restart_interval: int,
) -> bytes:
    base_type = jpeg_type & 0x3F
    if base_type not in (0, 1):
        raise RtpJpegError(f"unsupported RTP/JPEG type: {jpeg_type}")
    if len(quant_tables) < 128:
        raise RtpJpegError("RTP/JPEG requires two 8-bit quantization tables")

    header = bytearray(b"\xff\xd8")
    for table_number, table in enumerate((quant_tables[:64], quant_tables[64:128])):
        header.extend(b"\xff\xdb\x00\x43")
        header.append(table_number)
        header.extend(table)
    if restart_interval:
        header.extend(b"\xff\xdd\x00\x04")
        header.extend(struct.pack("!H", restart_interval))

    sampling = 0x21 if base_type == 0 else 0x22
    header.extend(b"\xff\xc0\x00\x11\x08")
    header.extend(struct.pack("!HH", height, width))
    header.extend(bytes((3, 0, sampling, 0, 1, 0x11, 1, 2, 0x11, 1)))
    header.extend(_HUFFMAN_SEGMENTS)
    header.extend(b"\xff\xda\x00\x0c\x03\x00\x00\x01\x11\x02\x11\x00\x3f\x00")
    return bytes(header)


class RtpJpegReassembler:
    def __init__(self, timeout_sec: float = 0.5, max_incomplete_frames: int = 8):
        self.timeout_sec = float(timeout_sec)
        self.max_incomplete_frames = int(max_incomplete_frames)
        self._frames: dict[tuple[int, int], dict] = {}
        self._quant_tables: dict[int, bytes] = {}

    def push(self, datagram: bytes, now: float | None = None) -> bytes | None:
        current = time.monotonic() if now is None else float(now)
        self.expire(current)
        packet = parse_rtp_jpeg(datagram)
        key = (packet.ssrc, packet.timestamp)
        state = self._frames.setdefault(
            key,
            {
                "created": current,
                "jpeg_type": packet.jpeg_type,
                "q": packet.q,
                "width": packet.width,
                "height": packet.height,
                "restart_interval": packet.restart_interval,
                "quant_tables": None,
                "fragments": {},
                "total_length": None,
            },
        )
        if packet.quant_tables is not None:
            state["quant_tables"] = packet.quant_tables
            if packet.q != 255:
                self._quant_tables[packet.q] = packet.quant_tables
        state["fragments"].setdefault(packet.fragment_offset, packet.scan_data)
        if packet.marker:
            state["total_length"] = packet.fragment_offset + len(packet.scan_data)

        completed = self._complete_frame(state)
        if completed is None:
            self._trim_oldest()
            return None
        self._frames.pop(key, None)
        return completed

    def _complete_frame(self, state: dict) -> bytes | None:
        total_length = state["total_length"]
        if total_length is None or 0 not in state["fragments"]:
            return None
        position = 0
        parts = []
        for offset, fragment in sorted(state["fragments"].items()):
            if offset != position:
                return None
            parts.append(fragment)
            position += len(fragment)
        if position != total_length:
            return None

        quant_tables = state["quant_tables"] or self._quant_tables.get(state["q"])
        if quant_tables is None:
            quant_tables = _derived_quant_tables(state["q"])
        header = _make_jpeg_header(
            state["jpeg_type"],
            state["width"],
            state["height"],
            quant_tables,
            state["restart_interval"],
        )
        scan = b"".join(parts)
        return header + scan + (b"" if scan.endswith(b"\xff\xd9") else b"\xff\xd9")

    def expire(self, now: float | None = None) -> int:
        current = time.monotonic() if now is None else float(now)
        expired = [
            key
            for key, state in self._frames.items()
            if current - state["created"] >= self.timeout_sec
        ]
        for key in expired:
            self._frames.pop(key, None)
        return len(expired)

    def _trim_oldest(self) -> None:
        while len(self._frames) > self.max_incomplete_frames:
            oldest = min(self._frames, key=lambda key: self._frames[key]["created"])
            self._frames.pop(oldest, None)
