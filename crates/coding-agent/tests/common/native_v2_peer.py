import json
from pathlib import Path
import signal
import struct
import sys


root = Path(sys.argv[1])
plan = json.loads((root / "plan.json").read_text())


def read_exact(size):
    result = bytearray()
    while len(result) < size:
        chunk = sys.stdin.buffer.read(size - len(result))
        if not chunk:
            raise EOFError("host closed an incomplete fixture frame")
        result.extend(chunk)
    return bytes(result)


for step in plan:
    if "send" in step:
        sys.stdout.buffer.write((root / step["send"]).read_bytes())
        sys.stdout.buffer.flush()
    elif "expect" in step:
        prefix = read_exact(4)
        size = struct.unpack(">I", prefix)[0]
        actual = prefix + read_exact(size)
        assert actual == (root / step["expect"]).read_bytes(), step["expect"]
    elif "mark" in step:
        (root / step["mark"]).write_text("reached")
    elif "ignore_term" in step:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    elif "hang" in step:
        while True:
            signal.pause()
    elif "eof" in step:
        assert not sys.stdin.buffer.read(1), "expected the host to close stdin"
    else:
        raise AssertionError(step)
