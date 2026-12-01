import io
import json
import logging
import sys
import threading
from contextvars import copy_context

import pytest

from invoice_rag.logs import JsonFormatter, _JsonHandler, request_id, setup_logging


def record(msg: str = "hello", **extra: object) -> logging.LogRecord:
    rec = logging.getLogger("t").makeRecord(
        "t", logging.INFO, "f.py", 1, msg, (), None, extra=extra
    )
    return rec


def test_formatter_fields_and_extras() -> None:
    setup_logging("INFO")
    rec = record("query complete", status="answered", timings_ms={"llm": 1.5})
    out = json.loads(JsonFormatter().format(rec))
    assert set(out) == {"ts", "level", "logger", "msg", "status", "timings_ms"}
    assert (out["level"], out["logger"], out["msg"]) == ("INFO", "t", "query complete")
    assert out["ts"].endswith("+00:00")
    assert out["timings_ms"] == {"llm": 1.5}


def test_request_id_comes_from_the_context() -> None:
    setup_logging("INFO")
    token = request_id.set("req-42")
    try:
        inside = record()
    finally:
        request_id.reset(token)
    outside = record()
    assert json.loads(JsonFormatter().format(inside))["request_id"] == "req-42"
    assert "request_id" not in json.loads(JsonFormatter().format(outside))


def test_request_id_reaches_another_thread_via_copied_context() -> None:
    setup_logging("INFO")
    seen: list[str | None] = []
    token = request_id.set("req-9")
    ctx = copy_context()
    request_id.reset(token)
    t = threading.Thread(target=ctx.run, args=(lambda: seen.append(vars(record())["request_id"]),))
    t.start()
    t.join()
    assert seen == ["req-9"]


def test_exceptions_and_unserialisable_values() -> None:
    setup_logging("INFO")
    try:
        raise ValueError("bad")
    except ValueError:
        rec = logging.getLogger("t").makeRecord(
            "t", logging.ERROR, "f.py", 1, "failed", (), sys.exc_info(), extra={"obj": object()}
        )
    out = json.loads(JsonFormatter().format(rec))
    assert "ValueError: bad" in out["exc"]
    assert out["obj"].startswith("<object object")


def test_message_args_are_interpolated_and_escaped() -> None:
    rec = logging.getLogger("t").makeRecord(
        "t", logging.INFO, "f.py", 1, 'n=%d "q" %s', (3, "x\ny"), None
    )  # uvicorn logs this way, e.g. "Started server process [%d]"
    out = JsonFormatter().format(rec)
    assert "\n" not in out  # one JSON object per line, whatever the message contains
    assert json.loads(out)["msg"] == 'n=3 "q" x\ny'


def test_setup_logging_is_idempotent_and_keeps_other_handlers() -> None:
    root = logging.getLogger()
    other = logging.StreamHandler(io.StringIO())
    root.addHandler(other)
    try:
        setup_logging("DEBUG")
        setup_logging("WARNING")
        assert sum(isinstance(h, _JsonHandler) for h in root.handlers) == 1
        assert other in root.handlers
        assert root.level == logging.WARNING
        assert logging.getLogger("uvicorn.error").propagate is True
        assert logging.getLogger("uvicorn.error").handlers == []
        assert logging.getLogger("uvicorn.access").level == logging.WARNING
    finally:
        root.removeHandler(other)
        setup_logging("INFO")


def test_handler_writes_json_to_current_stderr(capsys: pytest.CaptureFixture[str]) -> None:
    setup_logging("INFO")
    logging.getLogger("invoice_rag.test").info("written", extra={"n": 1})
    lines = [json.loads(line) for line in capsys.readouterr().err.splitlines() if line]
    assert {"msg": "written", "n": 1}.items() <= lines[-1].items()
