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
    if isinstance(value, float):
        return b"\xfb" + struct.pack(">d", value)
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


def read_exact(size):
    data = bytearray()
    while len(data) < size:
        chunk = sys.stdin.buffer.read(size - len(data))
        if not chunk:
            raise EOFError("host closed frame")
        data.extend(chunk)
    return bytes(data)


def receive():
    first = sys.stdin.buffer.read(1)
    if not first:
        return None
    size = struct.unpack(">I", first + read_exact(3))[0]
    frame = decode(io.BytesIO(read_exact(size)))
    record("received", frame=frame)
    return frame


def complete(frame):
    send(dict(type="dispatch_complete", call=frame["call"],
              result=None, outcome=dict(type="ok")))


def access(frame):
    return dict(call=frame["call"], scope=dict(type="dispatch", id=frame["call"]),
                generation=frame["generation"])


request_id = 0


def lifecycle(frame, action):
    global request_id
    request_id += 1
    send(dict(type="lifecycle_call", access=access(frame),
              request=request_id, action=action))


def service(frame, method, params=None):
    global request_id
    request_id += 1
    value = dict(type="service_call", access=access(frame),
                 request=request_id, service="ui", method=method)
    if params is not None:
        value["params"] = params
    send(value)


record("spawn")
signal.signal(signal.SIGTERM, signal.SIG_IGN)
send(CONFIG["hello"])
welcome = receive()
if welcome is None or welcome["type"] != "welcome":
    record("handshake_refused")
    while sys.stdin.buffer.read(1):
        pass
    record("exit")
    sys.exit(0)
for declaration in CONFIG["declarations"]:
    send(declaration)
send(dict(type="ready"))
command = None
actions = iter(CONFIG["actions"])

while True:
    frame = receive()
    if frame is None or frame["type"] == "shutdown":
        record("exit")
        break
    kind = frame["type"]
    if kind == "dispatch":
        operation = frame["operation"]
        if operation["type"] == "command":
            command = frame
            lifecycle(frame, next(actions))
        else:
            channel = operation["channel"]
            if channel == "session_before_switch":
                lifecycle(frame, dict(type="new_session"))
                denial = receive()
                assert denial["type"] == "lifecycle_error", denial
                assert denial["error"]["code"] == "command_context_required", denial
            if channel == "session_start" and CONFIG["dialog"]:
                service(frame, "confirm", dict(title="C2 pending", message="continue?"))
                answer = receive()
                if answer is None or answer["type"] == "shutdown":
                    record("exit")
                    break
                assert answer["type"] == "service_complete", answer
            complete(frame)
    elif kind == "setup_invoke":
        record("setup", address=frame["address"], manager=frame["manager"])
        (STATE / "immediate-effect").write_text("written before callback return")
        if CONFIG["hold"]:
            while not (STATE / "release").exists():
                time.sleep(0.01)
        if CONFIG["eof"]:
            record("exit")
            break
        manager = frame["manager"]
        seed = CONFIG["seed"]
        offset = len(manager["file_entries"])
        manager["file_entries"].extend(seed["file_entries"][1:])
        manager["by_id"].extend([[key, index + offset - 1] for key, index in seed["by_id"]])
        manager["by_id"].sort()
        manager["labels_by_id"].extend(seed["labels_by_id"])
        manager["leaf_id"] = seed["leaf_id"]
        record("returning", manager=manager)
        send(dict(type="setup_complete", address=frame["address"], manager=manager,
                  outcome=CONFIG["outcome"]))
    elif kind in ("lifecycle_result", "lifecycle_error"):
        record("action_result", frame=frame)
        action = next(actions, None)
        if action is None:
            complete(command)
            record("command_done")
        else:
            lifecycle(command, action)
    elif kind in ("generation_advanced", "scope_retired", "cancel_scope"):
        pass
    else:
        raise AssertionError(frame)
