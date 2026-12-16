"""SenseTime quota waits for a single experiment, isolated from ordinary API retries."""
from __future__ import annotations

import threading
import time
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from datetime import datetime, timedelta
from urllib.parse import urlsplit

_INTERVAL = 180
_MAX_WAIT = 6 * 60 * 60
_ROUNDS = _MAX_WAIT // _INTERVAL
_MESSAGE = "已达到使用限制或余额不足"
_exhausted = threading.Event()
_timer: ContextVar[RolloutTimer | None] = ContextVar("rollout_timer", default=None)


class SenseTimeQuotaExhausted(SystemExit):
    """Bypass ordinary failure scoring and optimizer fallbacks on terminal exhaustion."""


class RolloutTimer:
    """Exclude confirmed quota blocks from the current item's timeout only."""

    def __init__(self, timeout: float):
        self._lock = threading.Lock()
        self._deadline = time.monotonic() + timeout
        self._expired = False

    def run(self, fn, *args, **kwargs):
        token = _timer.set(self)
        try:
            return fn(*args, **kwargs)
        finally:
            _timer.reset(token)

    def expired(self, now: float) -> bool:
        with self._lock:
            if now >= self._deadline:
                self._expired = True
            return self._expired

    @contextmanager
    def pause(self, request_start: float):
        with self._lock:
            if self._expired:
                # The watchdog already discarded this worker's result.
                raise TimeoutError("Rollout already timed out")
            remaining = self._deadline - request_start
            self._deadline = float("inf")
        try:
            yield
        finally:
            with self._lock:
                self._deadline = time.monotonic() + remaining


def _quota_error(err: Exception) -> bool:
    body = getattr(err, "body", None)
    if not isinstance(body, dict) or getattr(err, "status_code", None) == 429:
        return False
    detail = body.get("error", body)
    if not isinstance(detail, dict) or _MESSAGE not in str(detail.get("message", "")):
        return False
    code = detail.get("ref_code", body.get("ref_code"))
    if code is None:
        # The OpenAI SDK sometimes unwraps the error and drops the outer ref_code.
        try:
            code = err.response.json().get("ref_code")
        except (AttributeError, ValueError):
            return False
    return str(code) == "400001"


class QuotaRetry:
    """One deadline per logical request, including any intervening ordinary retries."""

    def __init__(self, client, stage: str):
        self.enabled = urlsplit(str(getattr(client, "base_url", ""))).hostname == "token.sensetime.com"
        self.stage = stage
        self.deadline = None
        self.rounds = 0
        self.waited = 0.0

    def call(self, create, **kwargs):
        if not self.enabled:
            return create(**kwargs)
        while not _exhausted.is_set():
            started = time.monotonic()
            try:
                response = create(**kwargs)
            except Exception as err:
                if not _quota_error(err):
                    raise
                timer = _timer.get()
                with timer.pause(started) if timer else nullcontext():
                    self._wait()
                continue
            if self.rounds:
                print(f"[SENSETIME QUOTA RECOVERED] Stage: {self.stage} "
                      f"Retry rounds: {self.rounds}/{_ROUNDS} "
                      f"Total wait: {timedelta(seconds=round(self.waited))}", flush=True)
            return response
        raise SenseTimeQuotaExhausted(1)

    def _wait(self) -> None:
        start = time.monotonic()
        if self.deadline is None:
            self.deadline = start + _MAX_WAIT
        remaining = self.deadline - start
        now = datetime.now().astimezone()
        if remaining <= 0 or self.rounds >= _ROUNDS:
            _exhausted.set()  # Wake other workers in this experiment only.
            print(f"[{now:%F %T}] [SENSETIME QUOTA EXHAUSTED] Stage: {self.stage} "
                  f"Error: 400001 {_MESSAGE}. Terminating current experiment.", flush=True)
            raise SenseTimeQuotaExhausted(1) from None

        delay = min(_INTERVAL, remaining)
        self.rounds += 1
        print(f"[{now:%F %T}] [SENSETIME QUOTA LIMIT]\n"
              f"Error: 400001 {_MESSAGE}\nStage: {self.stage}\n"
              f"Retry round: {self.rounds}/{_ROUNDS}\n"
              f"Waiting start: {now:%F %T}\n"
              f"Next retry: {now + timedelta(seconds=delay):%F %T}\n"
              f"Deadline: {now + timedelta(seconds=remaining):%F %T}", flush=True)
        if _exhausted.wait(delay):
            raise SenseTimeQuotaExhausted(1) from None
        self.waited += time.monotonic() - start
