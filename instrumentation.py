"""Optional flushed computation events for dedicated experiment processes."""
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import json
import time


_sink = ContextVar("plasmon_computation_event_sink", default=None)


def computation_event(operation, **fields):
    stream = _sink.get()
    if stream is not None:
        stream.write(json.dumps({"operation": operation, "utc": datetime.now(timezone.utc).isoformat(),
                                 "monotonic_seconds": time.perf_counter(), **fields}, allow_nan=False) + "\n")
        stream.flush()


@contextmanager
def timing_events(path):
    with open(path, "x", encoding="utf-8") as stream:
        token = _sink.set(stream)
        try:
            yield
        finally:
            _sink.reset(token)
