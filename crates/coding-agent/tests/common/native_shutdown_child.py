record("spawn")
signal.signal(signal.SIGTERM, signal.SIG_IGN)
send(dict(type="hello", protocol_version=1,
          extension=dict(name="shutdown-peer", version="1")))
assert read_frame() == dict(type="welcome", protocol_version=1)
for channel in ["session_start", "session_before_switch", "session_shutdown"]:
    send(dict(type="register_event", channel=channel))
send(dict(type="ready"))

while True:
    frame = read_frame()
    if frame is None:
        record("exit")
        break
    assert frame["type"] == "call_event", frame
    channel = frame["channel"]
    reason = frame["payload"].get("reason")
    record("callback", channel=channel, reason=reason)
    if (CONFIG["hold_switch"] and channel == "session_before_switch") or (
        CONFIG["hold_quit"] and channel == "session_shutdown" and reason == "quit"
    ):
        record("pending", channel=channel)
        while True:
            signal.pause()
    send(dict(type="call_result", call=frame["call"], result=None))
