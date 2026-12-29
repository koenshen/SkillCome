"""SenseTime quota and SCNet rate-limit waits, isolated from ordinary API retries."""
from __future__ import annotations

import math
import threading
import time
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from datetime import datetime, timedelta
from email.utils import parsedate_to_datetime
from random import SystemRandom
from urllib.parse import urlsplit

_INTERVAL = 180
_MAX_WAIT = 6 * 60 * 60
_ROUNDS = _MAX_WAIT // _INTERVAL
_MESSAGE = "已达到使用限制或余额不足"
_SCNET_MESSAGE = "Request Rate Reaches Maximum Limit"
_jitter = SystemRandom()  # Keep retries independent of seeded training and sampling.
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


def _scnet_rate_limit(err: Exception) -> bool:
    if getattr(err, "status_code", None) != 429:
        return False
    # The SDK can expose a plain string, a nested error or an unwrapped message.
    detail = getattr(err, "body", None)
    if isinstance(detail, dict):
        detail = detail.get("error", detail)
    if isinstance(detail, dict):
        detail = detail.get("message")
    return _SCNET_MESSAGE in str(detail) or _SCNET_MESSAGE in str(err)


def _retry_after(err: Exception, now: datetime) -> float:
    headers = getattr(getattr(err, "response", None), "headers", None)
    if not headers:
        return 0.0
    value = headers.get("Retry-After") or headers.get("retry-after")
    if not isinstance(value, str):
        return 0.0
    try:
        seconds = float(value)
    except ValueError:
        try:
            seconds = (parsedate_to_datetime(value) - now).total_seconds()
        except (TypeError, ValueError, OverflowError):
            return 0.0
    return seconds if math.isfinite(seconds) and seconds > 0 else 0.0


class QuotaRetry:
    """One deadline per logical request, including any intervening ordinary retries."""

    def __init__(self, client, stage: str):
        host = urlsplit(str(getattr(client, "base_url", ""))).hostname
        self.scnet = host == "api.scnet.cn"
        self.enabled = self.scnet or host == "token.sensetime.com"
        self.should_wait = _scnet_rate_limit if self.scnet else _quota_error
        self.label = "SCNET RATE" if self.scnet else "SENSETIME QUOTA"
        self.error = f"429 {_SCNET_MESSAGE}" if self.scnet else f"400001 {_MESSAGE}"
        self.stage = stage
        self.deadline = None
        self.rounds = 0
        self.waited = 0.0
        self.round_suffix = "" if self.scnet else f"/{_ROUNDS}"

    def call(self, create, **kwargs):
        if not self.enabled:
            return create(**kwargs)
        while not _exhausted.is_set():
            started = time.monotonic()
            if self.scnet and self.deadline is not None and started >= self.deadline:
                self._exhaust()
            try:
                response = create(**kwargs)
            except Exception as err:
                if not self.should_wait(err):
                    raise
                timer = _timer.get()
                with timer.pause(started) if timer else nullcontext():
                    self._wait(err)
                continue
            if self.rounds:
                print(f"[{self.label} RECOVERED] Stage: {self.stage} "
                      f"Retry rounds: {self.rounds}{self.round_suffix} "
                      f"Total wait: {timedelta(seconds=round(self.waited))}", flush=True)
            return response
        raise SenseTimeQuotaExhausted(1)

    def _exhaust(self) -> None:
        _exhausted.set()  # Wake other workers in this experiment only.
        print(f"[{datetime.now().astimezone():%F %T}] [{self.label} EXHAUSTED] Stage: {self.stage} "
              f"Error: {self.error}. Terminating current experiment.", flush=True)
        raise SenseTimeQuotaExhausted(1) from None

    def _wait(self, err: Exception) -> None:
        start = time.monotonic()
        if self.deadline is None:
            self.deadline = start + _MAX_WAIT
        remaining = self.deadline - start
        now = datetime.now().astimezone()
        if remaining <= 0 or (not self.scnet and self.rounds >= _ROUNDS):
            self._exhaust()

        interval = _INTERVAL
        if self.scnet:
            # Spread concurrent workers over 15-30, 30-60, 60-120, then 90-180 seconds.
            cap = min(30 * 2 ** min(self.rounds, 3), _INTERVAL)
            interval = max(_retry_after(err, now), _jitter.uniform(cap / 2, cap))
        delay = min(interval, remaining)
        self.rounds += 1
        next_retry = "none (deadline)" if self.scnet and delay >= remaining else (
            now + timedelta(seconds=delay)
        ).strftime("%F %T")
        print(f"[{now:%F %T}] [{self.label} LIMIT]\n"
              f"Error: {self.error}\nStage: {self.stage}\n"
              f"Retry round: {self.rounds}{self.round_suffix}\n"
              f"Waiting start: {now:%F %T}\n"
              f"Next retry: {next_retry}\n"
              f"Deadline: {now + timedelta(seconds=remaining):%F %T}", flush=True)
        if _exhausted.wait(delay):
            raise SenseTimeQuotaExhausted(1) from None
        self.waited += time.monotonic() - start
