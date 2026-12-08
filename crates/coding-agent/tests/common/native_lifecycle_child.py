def receive():
    frame = read_frame()
    if frame is not None:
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
    record("lifecycle_sent", request=request_id, access=access(frame), action=action)


def service(frame, method, params=None, target="ui"):
    global request_id
    request_id += 1
    value = dict(type="service_call", access=access(frame),
                 request=request_id, service=target, method=method)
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
            if CONFIG.get("wait_probe", False):
                service(frame, "is_idle", target="context")
        else:
            channel = operation["channel"]
            if channel == "session_before_switch":
                lifecycle(frame, dict(type="new_session"))
                denial = receive()
                assert denial["type"] == "lifecycle_error", denial
                assert denial["error"]["code"] == "command_context_required", denial
            if channel == "session_start" and CONFIG.get("event_wait", False):
                lifecycle(frame, dict(type="wait_for_idle"))
                denial = receive()
                assert denial["type"] == "lifecycle_error", denial
                assert denial["error"]["code"] == "command_context_required", denial
                record("event_wait_denied", frame=denial)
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
    elif kind == "service_complete":
        assert CONFIG["wait_probe"], frame
        record("wait_probe_result", frame=frame)
    elif kind in ("generation_advanced", "scope_retired", "cancel_scope"):
        pass
    else:
        raise AssertionError(frame)
