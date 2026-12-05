import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional


@dataclass
class TelemetryTrace:
    """Thread-safe collector for per-stage latencies (ms), LLM token usage, and failure flags."""

    stages_ms: Dict[str, float] = field(default_factory=dict)
    llm_calls: List[Dict[str, Any]] = field(default_factory=list)
    flags: Dict[str, bool] = field(
        default_factory=lambda: {
            "grader_failed": False,
            "router_failed": False,
            "rewriter_failed": False,
        }
    )
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def set_flag(self, name: str, value: bool = True) -> None:
        with self._lock:
            self.flags[name] = value

    def add_stage_ms(self, stage: str, elapsed_ms: float) -> None:
        with self._lock:
            self.stages_ms[stage] = self.stages_ms.get(stage, 0.0) + elapsed_ms

    def add_llm_call(
        self,
        stage: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        total_tokens: int,
        latency_ms: float,
    ) -> None:
        with self._lock:
            self.llm_calls.append(
                {
                    "stage": stage,
                    "model": model,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": total_tokens,
                    "latency_ms": round(latency_ms, 1),
                }
            )

    def to_dict(self, total_ms: float) -> Dict[str, Any]:
        with self._lock:
            calls_snapshot = list(self.llm_calls)
            stages_snapshot = dict(self.stages_ms)
            flags_snapshot = dict(self.flags)

        by_model: Dict[str, Dict[str, int]] = {}
        total_prompt = 0
        total_completion = 0
        total_tokens = 0

        for call in calls_snapshot:
            m = call["model"]
            bucket = by_model.setdefault(
                m,
                {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            )
            bucket["calls"] += 1
            bucket["prompt_tokens"] += call["prompt_tokens"]
            bucket["completion_tokens"] += call["completion_tokens"]
            bucket["total_tokens"] += call["total_tokens"]

            total_prompt += call["prompt_tokens"]
            total_completion += call["completion_tokens"]
            total_tokens += call["total_tokens"]

        return {
            "total_ms": round(total_ms, 1),
            "stages_ms": {k: round(v, 1) for k, v in stages_snapshot.items()},
            "tokens": {
                "total_prompt_tokens": total_prompt,
                "total_completion_tokens": total_completion,
                "total_tokens": total_tokens,
                "by_model": by_model,
            },
            "llm_calls": calls_snapshot,
            **flags_snapshot,
        }


_ACTIVE_TRACE: ContextVar[Optional[TelemetryTrace]] = ContextVar("finrag_active_trace", default=None)
_ACTIVE_STAGE: ContextVar[str] = ContextVar("finrag_active_stage", default="llm")


@contextmanager
def trace_scope() -> Iterator[TelemetryTrace]:
    trace = TelemetryTrace()
    token = _ACTIVE_TRACE.set(trace)
    try:
        yield trace
    finally:
        _ACTIVE_TRACE.reset(token)


@contextmanager
def stage_timer(stage_name: str) -> Iterator[None]:
    trace = _ACTIVE_TRACE.get()
    stage_token = _ACTIVE_STAGE.set(stage_name)
    t0 = time.perf_counter()
    try:
        yield
    finally:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if trace is not None:
            trace.add_stage_ms(stage_name, elapsed_ms)
        _ACTIVE_STAGE.reset(stage_token)


def record_llm_usage(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    total_tokens: int,
    latency_ms: float,
) -> None:
    trace = _ACTIVE_TRACE.get()
    if trace is not None:
        trace.add_llm_call(
            stage=_ACTIVE_STAGE.get(),
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_ms=latency_ms,
        )


def record_failure(flag_name: str) -> None:
    trace = _ACTIVE_TRACE.get()
    if trace is not None:
        trace.set_flag(flag_name, True)
