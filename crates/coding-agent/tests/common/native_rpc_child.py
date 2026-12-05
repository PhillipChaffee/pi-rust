#!/usr/bin/env python3
import io
import json
import os
from pathlib import Path
import signal
import struct
import sys
import time

ROOT = Path(__file__).parent
CONFIG = json.loads((ROOT / "native-ui-config.json").read_text())


def record(value):
    with (ROOT / "native-ui-results.jsonl").open("a") as output:
        output.write(json.dumps(dict(pid=os.getpid(), **value)) + "\n")


def refuse_to_exit():
    record(dict(stubborn=True))
    while True:
        time.sleep(60)


def header(major, size):
    if size < 24:
        return bytes([(major << 5) | size])
    for extra, fmt in [(24, ">B"), (25, ">H"), (26, ">I"), (27, ">Q")]:
        if size < 1 << (struct.calcsize(fmt) * 8):
            return bytes([(major << 5) | extra]) + struct.pack(fmt, size)
    raise AssertionError("oversized fixture value")


def encode(value):
    if value is None:
        return b"\xf6"
    if isinstance(value, bool):
        return b"\xf5" if value else b"\xf4"
    if isinstance(value, int):
        return header(0, value) if value >= 0 else header(1, -1 - value)
    if isinstance(value, str):
        data = value.encode()
        return header(3, len(data)) + data
    if isinstance(value, list):
        return header(4, len(value)) + b"".join(map(encode, value))
    if isinstance(value, dict):
        return header(5, len(value)) + b"".join(
            encode(key) + encode(item) for key, item in value.items()
        )
    raise AssertionError(type(value))


def decode(source):
    first = source.read(1)[0]
    major, extra = first >> 5, first & 31
    if major == 7:
        if extra in (20, 21, 22):
            return {20: False, 21: True, 22: None}[extra]
        fmt = {25: ">e", 26: ">f", 27: ">d"}[extra]
        return struct.unpack(fmt, source.read(struct.calcsize(fmt)))[0]
    size = extra
    if extra >= 24:
        fmt = {24: ">B", 25: ">H", 26: ">I", 27: ">Q"}[extra]
        size = struct.unpack(fmt, source.read(struct.calcsize(fmt)))[0]
    if major == 0:
        return size
    if major == 1:
        return -1 - size
    if major == 3:
        return source.read(size).decode()
    if major == 4:
        return [decode(source) for _ in range(size)]
    if major == 5:
        result = {}
        for _ in range(size):
            key = decode(source)
            result[key] = decode(source)
        return result
    raise AssertionError((major, extra))


def send(frame):
    data = encode(frame)
    sys.stdout.buffer.write(struct.pack(">I", len(data)) + data)
    sys.stdout.buffer.flush()


def receive():
    size = sys.stdin.buffer.read(4)
    if not size:
        return None
    assert len(size) == 4
    size = struct.unpack(">I", size)[0]
    data = sys.stdin.buffer.read(size)
    assert len(data) == size
    return decode(io.BytesIO(data))


def request(call, request_id, kind, method, params=None):
    send(dict(type=kind + "_call", call=call, id=request_id,
              method=method, params=params))
    answer = receive()
    if CONFIG["stubborn"] and kind == "ui" and method == "confirm":
        if answer is None or answer["type"] != "ui_result":
            refuse_to_exit()
    assert answer["call"] == call and answer["id"] == request_id, answer
    assert answer["type"] in (kind + "_result", kind + "_error"), answer
    record(dict(method=method, answer=answer))
    return answer


def dialog(call, request_id, method, title, **params):
    return request(call, request_id, "ui", method, dict(title=title, **params))


with (ROOT / "native-pids.log").open("a") as pids:
    pids.write(str(os.getpid()) + "\n")
signal.signal(signal.SIGTERM, signal.SIG_IGN)
send(dict(type="hello", protocol_version=1,
          extension=dict(name="native-ui-peer", version="1.0.0")))
assert receive() == dict(type="welcome", protocol_version=1)
for channel in ["session_start", "session_before_switch", "session_shutdown"]:
    send(dict(type="register_event", channel=channel))
send(dict(type="ready"))

while True:
    frame = receive()
    if frame is None:
        break
    assert frame["type"] == "call_event", frame
    call, channel = frame["call"], frame["channel"]
    record(dict(channel=channel))
    if channel == "session_start":
        capability = request(call, 1, "context", "has_ui")["value"]
        assert capability == CONFIG["has_ui"]
        if not capability:
            answer = dialog(call, 2, "confirm", "unbound", message="no UI")
            assert answer["code"] == "unsupported", answer
        elif CONFIG["startup"]:
            answer = dialog(call, 2, "confirm", "Native startup", message="ready?")
            if CONFIG["stubborn"]:
                refuse_to_exit()
            assert answer["value"] is True, answer
    elif channel == "session_before_switch":
        for request_id, method, params, expected in [
            (10, "confirm", dict(message="continue?"), True),
            (11, "select", dict(options=["red", "blue"]), "blue"),
            (12, "input", dict(placeholder="text"), "native input"),
        ]:
            answer = dialog(call, request_id, method, "Native " + method, **params)
            if CONFIG["stubborn"] and request_id == 10:
                refuse_to_exit()
            assert answer["value"] == expected, answer
        invalid = request(call, 13, "ui", "confirm", dict(title=17))
        assert invalid["code"] == "invalid_params", invalid
        unknown = request(call, 14, "ui", "not_a_dialog", {})
        assert unknown["code"] == "unknown_method", unknown
        invalid_timeout = dialog(call, 15, "input", "bad timeout", timeout="invalid")
        assert invalid_timeout["code"] == "invalid_params", invalid_timeout
    send(dict(type="call_result", call=call, result=None))
