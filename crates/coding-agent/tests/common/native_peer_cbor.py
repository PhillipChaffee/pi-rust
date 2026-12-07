#!/usr/bin/env python3
import sys

sys.dont_write_bytecode = True

import io
import json
import os
from pathlib import Path
import signal
import struct
import time

ROOT = Path(__file__).parent
CONFIG = json.loads((ROOT / "config.json").read_text())
STATE = Path(CONFIG["state"])


def record(kind, **fields):
    with (STATE / "events.jsonl").open("a") as output:
        output.write(json.dumps(dict(pid=os.getpid(), kind=kind, **fields)) + "\n")


def cbor(value):
    match value:
        case None:
            return b"\xf6"
        case bool():
            return bytes([0xF4 + value])
        case int():
            major, size, body = (0, value, b"") if value >= 0 else (1, -1 - value, b"")
        case float():
            return b"\xfb" + struct.pack(">d", value)
        case str():
            body = value.encode()
            major, size = 3, len(body)
        case list():
            major, size, body = 4, len(value), b"".join(cbor(item) for item in value)
        case dict():
            major, size = 5, len(value)
            body = b"".join(cbor(item) for pair in value.items() for item in pair)
        case _:
            raise AssertionError(type(value))
    if size < 24:
        return bytes([(major << 5) | size]) + body
    width = next(width for width in (1, 2, 4, 8) if size < 1 << (width * 8))
    return bytes([(major << 5) | (24 + (width.bit_length() - 1))]) + size.to_bytes(width, "big") + body


def uncbor(source):
    major, extra = divmod(source.read(1)[0], 32)
    if major == 7:
        if extra <= 22:
            return {20: False, 21: True, 22: None}[extra]
        width = 1 << (extra - 24)
        return struct.unpack({2: ">e", 4: ">f", 8: ">d"}[width], source.read(width))[0]
    size = extra if extra < 24 else int.from_bytes(source.read(1 << (extra - 24)), "big")
    match major:
        case 0:
            return size
        case 1:
            return -1 - size
        case 3:
            return source.read(size).decode()
        case 4:
            return [uncbor(source) for _ in range(size)]
        case 5:
            pairs = [(uncbor(source), uncbor(source)) for _ in range(size)]
            return dict(pairs)
        case _:
            raise AssertionError((major, extra))


def send(frame):
    data = cbor(frame)
    sys.stdout.buffer.write(struct.pack(">I", len(data)) + data)
    sys.stdout.buffer.flush()


def read_exact(size):
    data = bytearray()
    while len(data) < size:
        chunk = sys.stdin.buffer.read(size - len(data))
        if not chunk:
            raise EOFError("host closed frame")
        data.extend(chunk)
    return bytes(data)


def read_frame():
    first = sys.stdin.buffer.read(1)
    if not first:
        return None
    size = struct.unpack(">I", first + read_exact(3))[0]
    return uncbor(io.BytesIO(read_exact(size)))
