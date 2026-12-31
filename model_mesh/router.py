"""One request: which model to ask, and what a failure means.

`route` asks the models of an alias one after the other. `dial` asks one model and
records what happened. Each kind of failure has its own consequence:

  429             the key is used too fast: wait, for all models
  5xx, no answer  three in a row, or one hang, and the model rests
  401, 403        the key is refused: the model rests for five minutes
  404, 410        the model is gone
  400, 413, 422   the model refuses this kind of request

docs/routing.md describes the rules for a reader without the code.
"""

from __future__ import annotations

import errno
import http.client
import json
import logging
import math
import socket
import threading
import time
import uuid
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from typing import Callable, Optional

from .index import FIDELITY_FAIL_STATUS, Index, OK
from .opclass import FIXED_FORM_OPS, check_fidelity, parse_content
from .quality import rank_key

logger = logging.getLogger("model_mesh.router")

AUTH_CODES = {401, 403}
GONE_CODES = {404, 410}
REJECT_CODES = {400, 413, 422}
REJECT_STATUS_NAMES = {f"http-{c}" for c in REJECT_CODES}

# A model whose slow answers take the whole time limit would also run into it now
# and then, so the ceiling stays below the limit.
_LATENCY_CEILING_FRACTION = 75.0 / 90.0


@dataclass
class RouterConfig:
    """All numbers of the router. The same defaults are in config.py, and those count
    when the server runs. A test compares them."""
    breaker_threshold: int = 3          # quick failures in a row until a model rests
    breaker_cooldown_s: float = 30.0    # the first rest, then doubling
    breaker_cooldown_max_s: float = 300.0
    # The wait after a 429, for all models. The limit is there for a wrong header.
    provider_pause_default_s: float = 5.0
    provider_pause_max_s: float = 60.0
    # The rest of the model that answered 429. It has its own clock: "too fast" is not
    # "broken", and must not count for the breaker.
    quota_backoff_base_s: float = 1.0
    quota_backoff_max_s: float = 1800.0
    quota_cooldown_floor_s: float = 10.0
    # More than fit into the time if they all hang. The time ends a request, not the count.
    max_attempts: int = 8               # models asked in the first round
    reprobe_top_n: int = 4              # models tested in the second round
    # One hang costs this much. Three fit into total_budget_s.
    request_timeout_s: float = 90.0
    probe_timeout_s: float = 45.0
    request_timeout_s_by_op_class: dict = field(
        default_factory=lambda: {"consolidation": 135.0, "reflect": 135.0,
                                 "retain": 135.0})
    probe_timeout_s_by_op_class: dict = field(
        default_factory=lambda: {"consolidation": 100.0, "reflect": 100.0,
                                 "retain": 100.0})
    # It must end by itself. The state is kept in a file, so one start without a key
    # would otherwise lock out every model for good.
    auth_cooldown_s: float = 300.0
    # For a model that fails often, but never three times in a row. The breaker does not
    # see that.
    min_success_rate: float = 0.5
    min_samples_for_floor: int = 4
    # With less time left, no try starts. It would run out for our reason and count
    # against the model.
    min_useful_dial_s: float = 12.0
    fidelity_cooldown_base_s: float = 60.0
    fidelity_cooldown_max_s: float = 900.0
    # For a model with fewer tries than min_samples_for_floor.
    min_failures_for_thin_floor: int = 2
    # The lowest ceiling. See latency_ceiling_ms.
    max_p95_ms_for_eligibility: float = 75_000.0
    # The third round.
    sweep_on_total_miss: bool = True
    sweep_max_models: int = 12
    # Must be less than the time that the client waits.
    total_budget_s: float = 280.0
    # Slower than this is overloaded: the model goes behind the quick ones, and comes
    # back when it is quick again.
    overload_p95_ms: float = 20_000.0
    tier_overrides: dict = field(default_factory=dict)

    def request_timeout_for(self, op_class: Optional[str]) -> float:
        """The seconds for one try in this lane."""
        return self.request_timeout_s_by_op_class.get(
            op_class, self.request_timeout_s)

    def probe_timeout_for(self, op_class: Optional[str]) -> float:
        """The seconds for one test question in this lane."""
        return self.probe_timeout_s_by_op_class.get(
            op_class, self.probe_timeout_s)

    def latency_ceiling_ms(self, op_class: Optional[str] = None) -> float:
        """Slower models than this are left out of the lane. It follows from the time limit of
        the lane, so that a longer limit also lets slower models in. At most half of the
        whole time, so that a second model can have its turn."""
        budget_s = self.request_timeout_for(op_class)
        return min(
            max(self.max_p95_ms_for_eligibility,
                budget_s * 1000.0 * _LATENCY_CEILING_FRACTION),
            self.total_budget_s * 1000.0 / 2.0,
        )


# Not every system has all of these.
_LOCAL_RESOLVER_ERRNOS = frozenset(
    e for e in (
        getattr(socket, "EAI_NONAME", None),
        getattr(socket, "EAI_AGAIN", None),
        getattr(socket, "EAI_FAIL", None),
        getattr(socket, "EAI_NODATA", None),
    )
    if e is not None
)

# The request never left this computer. A refused or broken connection is not here:
# that is an answer of the other side.
_LOCAL_ROUTE_ERRNOS = frozenset(
    e for e in (
        getattr(errno, "ENETUNREACH", None),
        getattr(errno, "EHOSTUNREACH", None),
        getattr(errno, "ENETDOWN", None),
        getattr(errno, "ECONNUNREACH", None),
    )
    if e is not None
)


def _is_local_resolver_failure(exc: BaseException) -> bool:
    """This computer could not look up the name."""
    reason = getattr(exc, "reason", exc)
    return isinstance(reason, socket.gaierror) and reason.errno in _LOCAL_RESOLVER_ERRNOS


def _is_local_network_failure(exc: BaseException) -> bool:
    """This computer could not reach the network. Decided by the error number, since the
    text differs between systems."""
    if _is_local_resolver_failure(exc):
        return True
    reason = getattr(exc, "reason", exc)
    return (isinstance(reason, OSError)
            and not isinstance(reason, socket.gaierror)
            and getattr(reason, "errno", None) in _LOCAL_ROUTE_ERRNOS)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """The key would go along to an address that is not in the settings. Without these
    methods a redirect is an error like any other."""

    def http_error_302(self, *args):
        return None

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


open_url = urllib.request.build_opener(_NoRedirect).open


def _seconds(retry_after: Optional[str]) -> Optional[float]:
    """`Retry-After` is a number of seconds or a date. None when it is neither."""
    try:
        seconds = float(retry_after)
    except (TypeError, ValueError):
        try:
            seconds = parsedate_to_datetime(retry_after).timestamp() - time.time()
        except (TypeError, ValueError, OverflowError):
            return None
    return max(0.0, seconds) if math.isfinite(seconds) else None


def hide_key(key: str, text: str) -> str:
    """Some providers repeat the key in their texts."""
    return text.replace(key, "<key>") if key else text


def diagnostic_text(key: str, value: object) -> str:
    """Hide decoded strings before container repr escapes quotes and backslashes."""

    def clean(item):
        if isinstance(item, str):
            return hide_key(key, item)
        if isinstance(item, list):
            return [clean(v) for v in item]
        if isinstance(item, dict):
            return {hide_key(key, k): clean(v) for k, v in item.items()}
        return item

    return hide_key(key, str(clean(value)))


def _read_by(resp, deadline: float) -> bytes:
    """The whole body, or TimeoutError at the deadline. The timeout of a socket
    starts again with every byte, so a provider that sends blank lines while it
    waits would never reach it."""
    # urllib exposes no timeout setter. CPython's buffered reader wraps a SocketIO.
    sock = getattr(getattr(resp.fp, "raw", None), "_sock", None)
    parts = []
    while not resp.isclosed():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("the answer was not complete in time")
        if sock is not None:
            sock.settimeout(remaining)
        part = resp.read1()
        if not part:
            break
        parts.append(part)
    if time.monotonic() > deadline:
        raise TimeoutError("the answer was not complete in time")
    # read1(), unlike read(), returns EOF even when Content-Length promised more.
    if resp.length:
        raise http.client.IncompleteRead(b"".join(parts), resp.length)
    return b"".join(parts)


def _parse(raw: bytes) -> dict:
    """The body as an object. ValueError when it is no JSON, or when it could not be logged
    and sent on: NaN, half a character, thousands of levels."""
    try:
        body = json.loads(raw)
        repr(body)
        json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
    except RecursionError:
        raise ValueError("nested too deep") from None
    return body if isinstance(body, dict) else {"error": body}


@dataclass
class Attempt:
    model_id: str
    status: str
    latency_ms: Optional[float]
    detail: str = ""


@dataclass
class RouteResult:
    ok: bool
    model_id: Optional[str] = None
    response: Optional[dict] = None
    attempts: list[Attempt] = field(default_factory=list)
    reprobed: bool = False
    swept: bool = False
    # Every model asked refused a free-form request: the request is at fault.
    refused: bool = False
    # The models left out for this request, and why.
    excluded: dict[str, str] = field(default_factory=dict)
    request_id: Optional[str] = None
    elapsed_ms: float = 0.0
    probe_dial_count: int = 0
    passed_probes: int = 0

    def audit_fields(self) -> dict:
        skips: dict[str, int] = {}
        statuses: dict[str, int] = {}
        # Failed probes already appear in attempts. Passing ones do not.
        if self.passed_probes:
            statuses[OK] = self.passed_probes
        for attempt in self.attempts:
            counts = skips if attempt.status.startswith("skipped-") else statuses
            counts[attempt.status] = counts.get(attempt.status, 0) + 1
        if self.ok:
            category = "success"
        elif "skipped-budget" in skips:
            category = "budget_exhausted"
        elif statuses:
            category = "upstream_attempts_failed"
        elif skips:
            category = "locally_skipped"
        else:
            category = "no_attempts"
        return {
            "request_id": self.request_id,
            "elapsed_ms": self.elapsed_ms,
            "dial_count": sum(statuses.values()),
            "probe_dial_count": self.probe_dial_count,
            "skip_counts": skips,
            "status_counts": statuses,
            "terminal_category": category,
        }


class Router:
    def __init__(
        self,
        index: Index,
        upstream_base: str,
        api_key: str | Callable[[], str],
        cfg: Optional[RouterConfig] = None,
        transport: Optional[Callable] = None,
    ):
        self.index = index
        self.upstream_base = upstream_base.rstrip("/")
        # Read for each request, so a new key works without a restart.
        self._api_key = api_key if callable(api_key) else (lambda: api_key)
        self.cfg = cfg or RouterConfig()
        self._transport = transport or self._http_post
        # The key is shared, so a 429 for one model stops them all.
        self._provider_pause_until = 0.0
        self._refused_key: Optional[str] = None
        self._failed_for_key = False
        self._quota: dict[str, dict] = {}
        self._quota_lock = threading.Lock()
        self._init_cooldown_state()

    def _init_cooldown_state(self) -> None:
        """The rest after answers in the wrong form, for each model and lane. In memory only:
        it lasts minutes, and must not keep a model out after a restart."""
        self._fidelity: dict[tuple[str, str], float] = {}
        self._fidelity_level: dict[tuple[str, str], int] = {}
        self._fidelity_strike: dict[tuple[str, str], int] = {}
        self._fidelity_armed_at: dict[tuple[str, str], float] = {}
        self._fidelity_lock = threading.Lock()
        self._clock = time.time

    def _advance_clock(self, seconds: float) -> None:
        """For tests: move the clock of these rests."""
        self._clock = lambda: time.time() + seconds

    def _fidelity_cooldown_left(self, model_id: str, op_class: str) -> float:
        """Seconds until this rest is over. Any good answer since then ends it, also one that
        another part of the program recorded."""
        key = (model_id, op_class)
        now = self._clock()
        with self._fidelity_lock:
            until = self._fidelity.get(key)
            if until is None:
                return 0.0
            armed_at = self._fidelity_armed_at.get(key)
        if armed_at is not None:
            try:
                last_ok = self.index.last_success_ts(model_id, op_class)
            except Exception:      # no record is no reason to fail
                last_ok = None
            if last_ok is not None and last_ok > armed_at:
                self._fidelity_succeed(model_id, op_class)
                return 0.0
        if until <= now:
            self._fidelity_succeed(model_id, op_class)
            return 0.0
        return until - now

    def _fidelity_fail(self, model_id: str, op_class: str) -> None:
        """Two wrong answers in a row start a rest. More of them during the rest change
        nothing. If it goes on after the rest, the next one is twice as long."""
        key = (model_id, op_class)
        now = self._clock()
        with self._fidelity_lock:
            if self._fidelity.get(key, 0.0) > now:
                return
            strikes = self._fidelity_strike.get(key, 0) + 1
            self._fidelity_strike[key] = strikes
            if strikes < 2:
                return
            level = self._fidelity_level.get(key, 0)
            self._fidelity_level[key] = level + 1
            window = min(self.cfg.fidelity_cooldown_max_s,
                         self.cfg.fidelity_cooldown_base_s * (2 ** level))
            self._fidelity[key] = now + window
            self._fidelity_armed_at[key] = now

    def _fidelity_succeed(self, model_id: str, op_class: str) -> None:
        """A good answer ends the rest and forgets the earlier ones."""
        key = (model_id, op_class)
        with self._fidelity_lock:
            self._fidelity.pop(key, None)
            self._fidelity_level.pop(key, None)
            self._fidelity_strike.pop(key, None)
            self._fidelity_armed_at.pop(key, None)

    @property
    def api_key(self) -> str:
        return self._api_key() or ""

    def _key_is_new(self) -> bool:
        """Is there another key than the one that was refused?"""
        try:
            return self._refused_key not in (None, self.api_key)
        except ValueError:             # it can not even be sent
            return False

    def key_refused(self) -> bool:
        """Did the last request fail because of the key that is still there?"""
        return self._failed_for_key and not self._key_is_new()

    def _http_post(
        self, url: str, body: dict, headers: dict, timeout: float
    ) -> tuple[int, dict]:
        """Send the request. Returns the status and the body, which is always an object. 598
        stands for "no answer", 599 for a body that is not JSON or a computer without
        network."""
        data = json.dumps(body).encode()
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        deadline = time.monotonic() + timeout
        try:
            with open_url(req, timeout=timeout) as resp:
                raw = _read_by(resp, deadline)
                try:
                    return resp.status, _parse(raw)
                except ValueError:
                    # Often a page that says "we will be back soon".
                    return 599, {"error": "malformed upstream body"}
        except urllib.error.HTTPError as e:
            try:
                payload = _parse(_read_by(e.fp, deadline))
            except Exception:
                payload = {"error": str(e)}
            if e.code == 429:
                payload["_retry_after_s"] = _seconds(e.headers.get("Retry-After"))
            return e.code, payload
        except (urllib.error.URLError, http.client.HTTPException, OSError) as e:
            # It says nothing about the model, so dial() records nothing. The request still
            # goes on to the next model.
            if _is_local_network_failure(e):
                return 599, {"error": f"local network fault, model not reached: {type(e).__name__}: {e}",
                             "_local_fault": True}
            return 598, {"error": f"{type(e).__name__}: {e}"}

    def quota_left(self, model_id: str) -> float:
        """Seconds until this model may be asked again after a 429."""
        with self._quota_lock:
            q = self._quota.get(model_id)
            return max(0.0, q["until"] - time.time()) if q else 0.0

    def quota_all(self) -> dict[str, dict]:
        """The same for all models, for /mesh/status."""
        now = time.time()
        with self._quota_lock:
            return {m: {"level": q["level"],
                        "cooldown_left_s": round(max(0.0, q["until"] - now), 1)}
                    for m, q in self._quota.items()}

    def _on_quota_hit(self, model_id: str, retry_after: Optional[float]) -> float:
        """A 429 for this model. `Retry-After` decides. Without it the rest doubles each time,
        but not for several 429 at once. A rest never gets shorter."""
        now = time.time()
        with self._quota_lock:
            q = self._quota.setdefault(model_id, {"level": 0, "until": 0.0})
            level = q["level"]
            if retry_after is not None:
                window = max(float(retry_after), self.cfg.quota_cooldown_floor_s)
                until = now + window
            elif q["until"] > now:
                until = q["until"]
            else:
                cd = self.cfg.quota_backoff_base_s * (2 ** level)
                if cd >= self.cfg.quota_backoff_max_s:
                    cd = self.cfg.quota_backoff_max_s
                else:
                    level += 1
                until = now + cd
            q["level"] = level
            q["until"] = max(q["until"], until)
            window = q["until"] - now
        logger.warning(
            "quota-cooldown model=%s window=%.1fs level=%d (retry-after=%s)",
            model_id, window, level, retry_after,
        )
        return window

    def _on_quota_clear(self, model_id: str) -> None:
        with self._quota_lock:
            if self._quota.pop(model_id, None) is not None:
                logger.warning("quota-cooldown model=%s cleared (success)", model_id)

    def request_timeout(self, op_class: Optional[str]) -> float:
        """The seconds for one try in this lane."""
        return self.cfg.request_timeout_for(op_class)

    def probe_timeout(self, op_class: Optional[str]) -> float:
        """The seconds for one test question in this lane."""
        return self.cfg.probe_timeout_for(op_class)

    def eligible(self, model_id: str, op_class: Optional[str] = None) -> bool:
        """May this model be in the order?"""
        return self.exclusion_reason(model_id, op_class) is None

    # In the order in which they are checked. The first one counts.
    EXCLUSION_REASONS = (
        "gone", "quota_cooldown", "breaker_cooldown", "reject",
        "fidelity_cooldown", "success_floor", "thin_evidence_floor",
        "latency_floor", "budget_floor",
    )

    def exclusion_reason(
        self, model_id: str, op_class: Optional[str] = None,
    ) -> Optional[str]:
        """Why this model is left out of the order, or None. The only place where that is
        decided, so /mesh/status shows what really happens. It only reads: looking at the
        status must not change anything."""
        b = self.index.breaker_get(model_id)
        if b["state"] == "gone":
            return "gone"
        if self.quota_left(model_id) > 0:
            return "quota_cooldown"
        # When the rest is over, the rules below still hold. Otherwise a model with the
        # worst record would come back before the others.
        if b["state"] in ("auth", "down") and time.time() < b["cooldown_until"]:
            if b["state"] == "down" or not self._key_is_new():
                return "breaker_cooldown"
        if op_class is not None:
            if self.index.unrebutted_reject(model_id, op_class) is not None:
                return "reject"
            if self._fidelity_cooldown_left(model_id, op_class) > 0.0:
                return "fidelity_cooldown"
            s = self.index.score(model_id, op_class)
            if (s is not None
                    and s.n >= self.cfg.min_samples_for_floor
                    and s.success_rate < self.cfg.min_success_rate):
                return "success_floor"
            if s is not None and s.n < self.cfg.min_samples_for_floor:
                failures = round(s.n * (1.0 - s.success_rate))
                successes = s.n - failures
                # Only failures are left to the breaker. If this rule came first, the third
                # failure would never happen and the breaker would never open.
                if (successes >= 1
                        and failures >= self.cfg.min_failures_for_thin_floor
                        and s.success_rate < self.cfg.min_success_rate):
                    return "thin_evidence_floor"
            if (s is not None
                    and s.n >= self.cfg.min_samples_for_floor
                    and s.p95_ms > self.cfg.latency_ceiling_ms(op_class)):
                return "latency_floor"
            if s is not None and s.n >= self.cfg.min_samples_for_floor:
                # What an average try costs, and is there time for a full second one?
                timeout_ms = 1000.0 * self.request_timeout(op_class)
                expected_ms = (s.success_rate * s.p95_ms
                               + (1.0 - s.success_rate) * timeout_ms)
                if expected_ms + timeout_ms > self.cfg.total_budget_s * 1000.0:
                    return "budget_floor"
        return None  # in the order

    def _on_success(self, model_id: str) -> None:
        """The model works. The breaker closes and forgets the failures."""
        prev = self.index.breaker_get(model_id)["state"]
        self.index.breaker_set(
            model_id, state="healthy", consec_fails=0,
            cooldown_until=0.0, cooldown_s=0.0,
        )
        if prev != "healthy":
            logger.warning("breaker-transition model=%s %s->healthy", model_id, prev)

    def _on_refused_key(self, model_id: str, key: str) -> None:
        """The model rests, but there is no record: this says nothing about what it can
        do. The rests for another key are over."""
        if key != self._refused_key:
            self.index.end_auth_rests()
            self._refused_key = key
        self.index.breaker_set(
            model_id, state="auth", consec_fails=0,
            cooldown_s=self.cfg.auth_cooldown_s,
            cooldown_until=time.time() + self.cfg.auth_cooldown_s,
        )

    def _on_transient_fail(self, model_id: str, hung: bool = False) -> None:
        """Count a failure, and let the model rest when it was one too many."""
        b = self.index.breaker_get(model_id)
        consec = b["consec_fails"] + 1
        # One hang is enough to open the breaker. Each further try would cost
        # another caller the whole time limit.
        if hung:
            consec = max(consec, self.cfg.breaker_threshold)
        # It failed the one try after its rest.
        if b["state"] == "recovering":
            cd = min(max(b["cooldown_s"], self.cfg.breaker_cooldown_s) * 2,
                     self.cfg.breaker_cooldown_max_s)
            self.index.breaker_set(
                model_id, state="down", consec_fails=consec,
                cooldown_s=cd, cooldown_until=time.time() + cd,
            )
            logger.warning(
                "breaker-transition model=%s recovering->down consec=%d "
                "cooldown_s=%.0f (failed recovery probe; doubled cooldown)",
                model_id, consec, cd)
        elif consec >= self.cfg.breaker_threshold:
            cd = (min(max(b["cooldown_s"], self.cfg.breaker_cooldown_s) * 2,
                      self.cfg.breaker_cooldown_max_s)
                  if b["state"] == "down" else self.cfg.breaker_cooldown_s)
            self.index.breaker_set(
                model_id, state="down", consec_fails=consec,
                cooldown_s=cd, cooldown_until=time.time() + cd,
            )
            logger.warning(
                "breaker-transition model=%s %s->down consec=%d cooldown_s=%.0f "
                "(threshold=%d)", model_id, b["state"], consec, cd,
                self.cfg.breaker_threshold)
        else:
            self.index.breaker_set(model_id, consec_fails=consec)

    def _transition_for_attempt(self, model_id: str) -> None:
        """The rest is over, and this is the one try that decides. Only here and not when the
        order is made, because looking at the status must not use up the try."""
        b = self.index.breaker_get(model_id)
        if b["state"] in ("down", "auth") and time.time() >= b["cooldown_until"]:
            self.index.breaker_set(model_id, state="recovering")

    def dial(
        self, model_id: str, body: dict, op_class: str, source: str,
        timeout: Optional[float] = None, request_id: Optional[str] = None,
    ) -> tuple[Optional[dict], Attempt]:
        """Ask one model and record the result. Returns the body and the attempt. The body
        also comes back when the answer has the wrong form, so look at the status."""
        self._transition_for_attempt(model_id)
        # Not `timeout or ...`: 0 seconds left must not become the full limit. No try,
        # no record: the time ran out for our reason.
        budget = self.request_timeout(op_class) if timeout is None else timeout
        if budget <= 0:
            return None, Attempt(
                model_id, "skipped-budget", None,
                f"non-positive dial grant {budget:.1f}s",
            )
        # Again after each wait: another request can get a 429 in the meantime.
        while (pause_left := self._provider_pause_until - time.time()) > 0:
            # No request that will only get another 429, and no record.
            if pause_left >= budget - 1.0:
                return None, Attempt(
                    model_id, "skipped-provider-pause", None,
                    f"provider 429 Retry-After window: {pause_left:.1f}s left",
                )
            time.sleep(pause_left)
            budget -= pause_left
        # Not waited for. Another model may be free now.
        quota_left = self.quota_left(model_id)
        if quota_left > 0:
            return None, Attempt(
                model_id, "skipped-quota-cooldown", None,
                f"model 429 quota cooldown: {quota_left:.1f}s left",
            )
        url = self.upstream_base + "/chat/completions"
        key = self.api_key
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
        }
        upstream_body = dict(body)
        upstream_body["model"] = model_id
        payload_chars = sum(
            len(str(m.get("content", ""))) for m in body.get("messages", [])
        )
        t0 = time.monotonic()
        status_code, payload = self._transport(
            url, upstream_body, headers, budget
        )
        ms = (time.monotonic() - t0) * 1000.0

        if status_code == 429:
            ra = payload.pop("_retry_after_s", None) if isinstance(payload, dict) else None
            self._on_quota_hit(model_id, ra)
            window = ra if ra is not None else self.cfg.provider_pause_default_s
            window = min(float(window), self.cfg.provider_pause_max_s)
            self._provider_pause_until = max(
                self._provider_pause_until, time.time() + window
            )
            logger.warning(
                "provider-pause armed: 429 on %s, window=%.1fs (retry-after=%s)",
                model_id, window, ra,
            )

        if status_code == 200:
            # Every answer passes here. One in the wrong form counts as a failure, or a
            # model that never does what it is asked would come first.
            ok, why = check_fidelity(payload, op_class, body)
            if not ok:
                self.index.record(model_id, op_class, source,
                                  FIDELITY_FAIL_STATUS, ms, payload_chars,
                                  request_id=request_id)
                # A message can also be a list of parts, or have no content.
                messages = body.get("messages") or [{}]
                logger.warning(
                    "fidelity-fail model=%s op_class=%s source=%s "
                    "payload_chars=%d why=%s system=%.200r user_tail=%.300r "
                    "response=%.300r",
                    model_id,
                    op_class,
                    source,
                    payload_chars,
                    why,
                    diagnostic_text(key, messages[0].get("content")),
                    diagnostic_text(key, messages[-1].get("content"))[-300:],
                    hide_key(key, parse_content(payload) or ""),
                )
                self._fidelity_fail(model_id, op_class)
                return payload, Attempt(model_id, FIDELITY_FAIL_STATUS, ms, why)
            self.index.record(model_id, op_class, source, OK, ms, payload_chars,
                              request_id=request_id)
            self._fidelity_succeed(model_id, op_class)
            self._on_success(model_id)
            self._on_quota_clear(model_id)
            return payload, Attempt(model_id, OK, ms)

        status = f"http-{status_code}"
        detail = diagnostic_text(key, payload.get("error", payload.get("detail", "")))[
            :200
        ]
        if status_code in GONE_CODES:
            self.index.mark_gone(model_id, status)
            self.index.record(model_id, op_class, source, status, ms, payload_chars,
                              request_id=request_id)
            return None, Attempt(model_id, status, ms, "the provider does not serve this model")
        if status_code in AUTH_CODES:
            self._on_refused_key(model_id, key)
            return None, Attempt(model_id, status, ms, "auth: check API key")
        if status_code in REJECT_CODES:
            # A refused chat leaves no record. A refused test question does, since every
            # one is alike.
            if source == "probe" or op_class in FIXED_FORM_OPS:
                self.index.record(model_id, op_class, source, status, ms,
                                  payload_chars, request_id=request_id)
            logger.warning(
                "reject model=%s op_class=%s status=%s payload_chars=%d detail=%s",
                model_id, op_class, status, payload_chars, detail or "(empty)",
            )
            return None, Attempt(
                model_id, status, ms, f"rejected (not retryable): {detail}"
            )
        if payload.get("_local_fault"):
            logger.error(
                "local-fault model=%s op_class=%s ms=%.0f detail=%s "
                "(not counted against the model: this computer could not reach "
                "the provider)",
                model_id, op_class, ms, detail or "(empty)",
            )
            return None, Attempt(model_id, status, ms, detail)
        self.index.record(model_id, op_class, source, status, ms, payload_chars,
                              request_id=request_id)
        if status_code != 429:
            # Slow enough to count as overloaded, or its whole time limit when
            # that is set shorter.
            self._on_transient_fail(model_id, hung=ms >= min(
                self.cfg.overload_p95_ms, 950.0 * self.request_timeout(op_class)))
        logger.warning(
            "transient model=%s op_class=%s status=%s ms=%.0f detail=%s",
            model_id, op_class, status, ms, detail or "(empty)",
        )
        return None, Attempt(model_id, status, ms, detail)

    def ranked(self, candidates: list[str], op_class: str) -> list[str]:
        """The models in the order in which they are asked."""
        return self.ranked_with_reasons(candidates, op_class)[0]

    def ranked_with_reasons(
        self, candidates: list[str], op_class: str,
    ) -> tuple[list[str], dict[str, str]]:
        """The order, and for each model that is left out the reason."""
        eligible = []
        excluded: dict[str, str] = {}
        for m in candidates:
            why = self.exclusion_reason(m, op_class)
            if why is not None:
                excluded[m] = why
            else:
                eligible.append(m)
        return sorted(eligible, key=lambda m: self._rank_key(m, op_class)), excluded

    def _rank_key(self, model_id: str, op_class: str) -> tuple:
        return rank_key(model_id, self.index.score(model_id, op_class),
                        self.cfg.overload_p95_ms, self.cfg.tier_overrides)

    def probe(
        self, model_id: str, op_class: str, messages: list[dict],
        timeout: Optional[float] = None,
        *,
        request_id: Optional[str] = None,
    ) -> Attempt:
        """Ask the test question."""
        body = {
            "model": model_id,
            "messages": messages,
            "max_tokens": 4096,
            "temperature": 0,
            "stream": False,
        }
        return self.dial(
            model_id, body, op_class, source="probe",
            timeout=self.probe_timeout(op_class) if timeout is None else timeout,
            request_id=request_id,
        )[1]

    def probe_verdict(
        self, model_id: str, op_class: str, messages: list[dict],
        timeout: Optional[float] = None,
    ) -> tuple[str, str]:
        """Ask the test question. Returns (verdict, detail):

          pass      it answered in the right form
          unusable  404 or 410: listed, but not served
          rejected  it refused the question or answered in the wrong form
          busy      anything else. It says nothing about what the model can do"""
        att = self.probe(model_id, op_class, messages, timeout)
        if att.status != OK:
            status = str(att.status or "")
            if status in ("http-404", "http-410"):
                return "unusable", f"not servable ({status})"
            if status == FIDELITY_FAIL_STATUS:
                return "rejected", f"fidelity: {str(att.detail or '')[:120]}"
            if status in REJECT_STATUS_NAMES:
                return "rejected", f"{status}: {str(att.detail or '')[:120]}"
            return "busy", f"{status}: {str(att.detail or '')[:120]}"

        return "pass", ""

    def route(
        self,
        candidates: list[str],
        body: dict,
        op_class: str,
        probe_messages: Optional[list[dict]] = None,
    ) -> RouteResult:
        """One request. Remembers for /health whether it failed because of the key."""
        started = time.monotonic()
        result = self._route(candidates, body, op_class, probe_messages)
        result.elapsed_ms = (time.monotonic() - started) * 1000.0
        self._failed_for_key = not result.ok and any(
            a.status in ("http-401", "http-403") for a in result.attempts)
        return result

    def _route(
        self,
        candidates: list[str],
        body: dict,
        op_class: str,
        probe_messages: Optional[list[dict]],
    ) -> RouteResult:
        """Three rounds within total_budget_s: the models in their order, then those that
        pass a test question now, then the rest."""
        request_id = uuid.uuid4().hex
        result = RouteResult(ok=False, request_id=request_id)
        deadline = time.monotonic() + self.cfg.total_budget_s

        def _remaining() -> float:
            return deadline - time.monotonic()

        def _dial(mid: str, source: str,
                   grant_s: Optional[float] = None) -> tuple[bool, Attempt, Optional[dict]]:
            """One try. Only a good answer ends the request. `grant_s` is the time that the
            caller has just checked: reading the clock again could give less."""
            payload, att = self.dial(
                mid, body, op_class, source=source,
                timeout=min(self.request_timeout(op_class),
                            grant_s if grant_s is not None else _remaining()),
                request_id=request_id,
            )
            result.attempts.append(att)
            if payload is not None and att.status == OK:
                return True, att, payload
            return False, att, None

        def _key_is_wrong() -> bool:
            """Every try says so, and no model ever answered. If one has, the others can be
            closed to this key: behind a gateway each model can have a lock of its own."""
            return (bool(result.attempts)
                    and all(a.status == "http-401" for a in result.attempts)
                    and not any(self.index.last_success_ts(m, op_class) for m in candidates))

        order, result.excluded = self.ranked_with_reasons(candidates, op_class)
        for model_id in order[: self.cfg.max_attempts]:
            left = _remaining()
            if left <= 1.0:
                result.attempts.append(
                    Attempt(model_id, "skipped-budget", None,
                            "cascade budget exhausted")
                )
                break
            if left < self.cfg.min_useful_dial_s:
                result.attempts.append(
                    Attempt(model_id, "skipped-budget", None,
                            f"remaining budget {left:.1f}s below "
                            f"min_useful_dial_s {self.cfg.min_useful_dial_s}s")
                )
                break
            ok, att, payload = _dial(model_id, "request", grant_s=left)
            if ok:
                result.ok, result.model_id, result.response = (
                    True, model_id, payload,
                )
                return result

        # Asking more models would only use up the quota.
        result.refused = (
            op_class not in FIXED_FORM_OPS and bool(result.attempts)
            and all(a.status in REJECT_STATUS_NAMES for a in result.attempts))
        if result.refused or _key_is_wrong():
            return result

        asked = {a.model_id for a in result.attempts}
        if probe_messages:
            # The evidence may be old, so ask now, also models that rest. Those come first
            # that this request has not asked. The box keeps time for the last round.
            reprobe_box = time.monotonic() + max(15.0, _remaining() * 0.25)

            def _box_left() -> float:
                return reprobe_box - time.monotonic()

            fresh: list[str] = []
            tested = 0
            for model_id in sorted(candidates, key=lambda m: (
                    m in asked, self._rank_key(m, op_class))):
                if (tested >= self.cfg.reprobe_top_n
                        or _remaining() <= 1.0 or _box_left() <= 1.0):
                    break
                if (self.index.breaker_get(model_id)["state"] == "gone"
                        or self.quota_left(model_id) > 0):
                    continue
                probe_left = min(_remaining(), _box_left())
                if probe_left < self.cfg.min_useful_dial_s:
                    result.attempts.append(
                        Attempt(model_id, "skipped-budget", None,
                                f"re-probe budget {probe_left:.1f}s below "
                                f"min_useful_dial_s "
                                f"{self.cfg.min_useful_dial_s}s")
                    )
                    continue
                tested += 1
                att = self.probe(
                    model_id,
                    op_class,
                    probe_messages,
                    timeout=min(self.probe_timeout(op_class), probe_left),
                    request_id=request_id,
                )
                if att.latency_ms is not None:
                    result.probe_dial_count += 1
                if att.status == OK:
                    result.passed_probes += 1
                    fresh.append(model_id)
                    continue
                result.attempts.append(att)
                if _key_is_wrong():
                    return result
            reprobed_any = bool(fresh)
            for model_id in fresh:
                asked.add(model_id)
                left = _remaining()
                if left <= 1.0:
                    result.attempts.append(
                        Attempt(model_id, "skipped-budget", None,
                                "cascade budget exhausted")
                    )
                    continue
                if left < self.cfg.min_useful_dial_s:
                    result.attempts.append(
                        Attempt(model_id, "skipped-budget", None,
                                f"remaining budget {left:.1f}s below "
                                f"min_useful_dial_s "
                                f"{self.cfg.min_useful_dial_s}s")
                    )
                    continue
                ok, att, payload = _dial(model_id, "request", grant_s=left)
                if ok:
                    result.reprobed = reprobed_any
                    result.ok, result.model_id, result.response = (
                        True, model_id, payload,
                    )
                    return result

        if self.cfg.sweep_on_total_miss:
            # Everything failed, so the rules have not helped. Ask the models that they
            # leave out too, but none that this request has asked already.
            swept_count = 0
            seen = set(order)
            sweep_order = order[self.cfg.max_attempts:] + [
                m for m in candidates if m not in seen
            ]
            for model_id in sweep_order:
                if swept_count >= self.cfg.sweep_max_models:
                    break
                if model_id in asked:
                    continue
                _b = self.index.breaker_get(model_id)
                # One that rests would most likely fail again, and its rest would start anew.
                if _b["state"] == "gone" or (
                        _b["state"] in ("down", "auth")
                        and time.time() < _b["cooldown_until"]):
                    continue
                left = _remaining()
                if left <= 1.0 or left < self.cfg.min_useful_dial_s:
                    result.attempts.append(
                        Attempt(model_id, "skipped-budget", None,
                                f"remaining budget {left:.1f}s below "
                                f"min_useful_dial_s "
                                f"{self.cfg.min_useful_dial_s}s")
                    )
                    continue
                ok, att, payload = _dial(model_id, "sweep", grant_s=left)
                result.swept = True
                swept_count += 1
                if ok:
                    result.ok, result.model_id, result.response = (
                        True, model_id, payload,
                    )
                    return result

        return result
