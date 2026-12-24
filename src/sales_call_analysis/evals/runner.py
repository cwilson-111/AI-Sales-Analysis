"""Run analyzers over evaluation records and keep every raw result.

A run directory holds one dataset sample:

    run.json                  the dataset spec (source, revision, seed, ...)
    records.jsonl             per call: id, outcome, length and keyword features
                              (no transcript text)
    results-<analyzer>.jsonl  "session" lines (model, digest, prompt hash,
                              date) and one "result" line per (call, repeat)

Every line is flushed as soon as it is written, so an interrupted run loses at
most the call in progress, and running again skips (call, repeat) pairs that
already have a result.
"""

from __future__ import annotations

import hashlib
import json
import logging
import platform
import re
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from .. import __name__ as package_name
from ..analyze import SYSTEM_PROMPT, AnalysisError, Analyzer, OllamaAnalyzer, OpenAIAnalyzer
from ..config import Settings
from ..models import ANALYSIS_JSON_SCHEMA
from ..scoring import SCORE_JSON_SCHEMA, SCORE_METHOD
from .records import EvalRecord, text_features, transcript_sha256

log = logging.getLogger(__name__)

RUN_FILE = "run.json"
RECORDS_FILE = "records.jsonl"
RESULTS_PREFIX = "results-"


class EvalError(Exception):
    pass


def prompt_sha256() -> str:
    """Hash of what the analyzers send besides the transcript: the system
    prompt, the JSON schemas the answers are constrained to and how the score
    is worked out."""
    schemas = [ANALYSIS_JSON_SCHEMA, SCORE_JSON_SCHEMA, SCORE_METHOD]
    payload = SYSTEM_PROMPT + "\n" + json.dumps(schemas, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class Meter:
    """Requests for the analysis (2 = asked again) and all tokens since the last reset."""

    requests: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    num_ctx: int | None = None

    def reset(self) -> None:
        self.requests = self.prompt_tokens = self.output_tokens = 0
        self.num_ctx = None


class _MeteredOllama:
    """Wraps ollama.Client: counts each chat request and its tokens."""

    def __init__(self, inner: Any, meter: Meter) -> None:
        self._inner = inner
        self._meter = meter

    def chat(self, **kwargs: Any) -> Any:
        # The separate request for the score isn't a retry, so it isn't counted.
        if not kwargs.get("logprobs"):
            self._meter.requests += 1
        self._meter.num_ctx = kwargs.get("options", {}).get("num_ctx")
        response = self._inner.chat(**kwargs)
        self._meter.prompt_tokens += int(getattr(response, "prompt_eval_count", None) or 0)
        self._meter.output_tokens += int(getattr(response, "eval_count", None) or 0)
        return response


class _MeteredCompletions:
    def __init__(self, inner: Any, meter: Meter) -> None:
        self._inner = inner
        self._meter = meter

    def create(self, **kwargs: Any) -> Any:
        self._meter.requests += 1
        response = self._inner.create(**kwargs)
        usage = getattr(response, "usage", None)
        if usage is not None:
            self._meter.prompt_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
            self._meter.output_tokens += int(getattr(usage, "completion_tokens", 0) or 0)
        return response


class _MeteredOpenAI:
    """Wraps openai.OpenAI far enough for OpenAIAnalyzer (chat.completions.create)."""

    def __init__(self, inner: Any, meter: Meter) -> None:
        self.chat = type("Chat", (), {})()
        self.chat.completions = _MeteredCompletions(inner.chat.completions, meter)


@dataclass
class Target:
    """An analyzer under evaluation, with what is known about the model."""

    analyzer: Analyzer
    info: dict[str, Any] = field(default_factory=dict)
    meter: Meter | None = None

    @property
    def name(self) -> str:
        return self.analyzer.name


def _ollama_info(client: Any, host: str, model: str) -> dict[str, Any]:
    info: dict[str, Any] = {"provider": "ollama", "model": model}
    for entry in client.list().models:
        if entry.model == model or entry.model == f"{model}:latest":
            info["digest"] = entry.digest
            break
    else:
        raise EvalError(f"Ollama has no model {model!r}; run `ollama pull {model}`")
    details = client.show(model).details
    if details is not None:
        info["parameter_size"] = details.parameter_size
        info["quantization"] = details.quantization_level
        info["family"] = details.family
    try:
        info["ollama_version"] = httpx.get(f"{host}/api/version", timeout=10).json()["version"]
    except (httpx.HTTPError, ValueError, KeyError):
        info["ollama_version"] = None
    return info


def build_target(spec: str, settings: Settings) -> Target:
    """`ollama:<model>` or `openai:<model>`."""
    provider, _, model = spec.partition(":")
    if not model:
        raise EvalError(f"analyzer {spec!r}: expected ollama:<model> or openai:<model>")
    meter = Meter()
    if provider == "ollama":
        import ollama

        client = ollama.Client(host=settings.ollama_host, timeout=600)
        info = _ollama_info(client, settings.ollama_host, model)
        analyzer: Analyzer = OllamaAnalyzer(
            settings.ollama_host,
            model,
            settings.ollama_max_ctx,
            client=_MeteredOllama(client, meter),
        )
        info["max_ctx"] = settings.ollama_max_ctx
        return Target(analyzer, info, meter)
    if provider == "openai":
        if settings.openai_api_key is None:
            raise EvalError("openai analyzers need SCA_OPENAI_API_KEY (or OPENAI_API_KEY)")
        from openai import OpenAI

        openai_client = OpenAI(
            api_key=settings.openai_api_key.get_secret_value(), timeout=300, max_retries=3
        )
        analyzer = OpenAIAnalyzer("", model, client=_MeteredOpenAI(openai_client, meter))
        return Target(analyzer, {"provider": "openai", "model": model}, meter)
    raise EvalError(f"analyzer {spec!r}: unknown provider {provider!r}")


def results_path(run_dir: Path, analyzer_name: str) -> Path:
    # ':' and '/' aren't allowed in Windows file names.
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", analyzer_name)
    return run_dir / f"{RESULTS_PREFIX}{slug}.jsonl"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Lines of a JSONL file. A cut-off last line (the process was killed
    mid-write) is dropped; a bad line anywhere else is an error."""
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            if number == len(lines):
                log.warning("%s: ignoring incomplete last line", path.name)
                break
            raise EvalError(f"{path} line {number}: {exc}") from exc
    return rows


def _append(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()


def _ensure_newline(path: Path) -> None:
    """Drop a cut-off last line so new lines don't get glued onto it."""
    if not path.exists() or path.stat().st_size == 0:
        return
    text = path.read_text(encoding="utf-8")
    if text.endswith("\n"):
        return
    keep = text[: text.rfind("\n") + 1]
    path.write_text(keep, encoding="utf-8")


def prepare_run_dir(run_dir: Path, dataset: dict[str, Any]) -> None:
    """Create the run directory, or check that it holds the same dataset spec."""
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / RUN_FILE
    if path.exists():
        stored = json.loads(path.read_text(encoding="utf-8"))["dataset"]
        if stored != dataset:
            raise EvalError(
                f"{run_dir} holds a different dataset sample:\n  stored: {stored}\n"
                f"  now:    {dataset}\nUse another --out directory."
            )
        return
    payload = {"dataset": dataset, "created_at": _now()}
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _sync_records(run_dir: Path, records: Sequence[EvalRecord]) -> None:
    path = run_dir / RECORDS_FILE
    _ensure_newline(path)
    known = {row["id"]: row for row in read_jsonl(path)}
    new = []
    for record in records:
        digest = transcript_sha256(record.transcript)
        if record.id in known:
            if known[record.id]["transcript_sha256"] != digest:
                raise EvalError(f"call {record.id}: transcript changed since the last run")
            if known[record.id]["outcome"] != record.outcome:
                raise EvalError(f"call {record.id}: outcome changed since the last run")
            continue
        new.append(
            {
                "id": record.id,
                "outcome": record.outcome,
                "source": record.source,
                "transcript_sha256": digest,
                **text_features(record.transcript),
            }
        )
    _append(path, new)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _identity(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "analyzer": row["analyzer"],
        "digest": row["model"].get("digest"),
        "prompt_sha256": row["prompt_sha256"],
    }


def _start_session(path: Path, target: Target) -> tuple[str, set[tuple[str, int]]]:
    """Write a session line; return its id and the (call, repeat) pairs already done."""
    _ensure_newline(path)
    rows = read_jsonl(path)
    session = {
        "type": "session",
        "session": datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ"),
        "analyzer": target.name,
        "model": target.info,
        "prompt_sha256": prompt_sha256(),
        "started_at": _now(),
        "harness": {
            "package": package_name,
            "python": platform.python_version(),
            "platform": platform.platform(terse=True),
        },
    }
    for row in rows:
        if row.get("type") == "session" and _identity(row) != _identity(session):
            raise EvalError(
                f"{path.name} was made with {_identity(row)}, now {_identity(session)}. "
                "Mixing them would blur the comparison; use another --out directory."
            )
    done = {(row["id"], int(row["repeat"])) for row in rows if row.get("type") == "result"}
    _append(path, [session])
    return str(session["session"]), done


@dataclass
class RunSummary:
    ran: int = 0
    skipped: int = 0
    failed: int = 0


def run(
    records: Sequence[EvalRecord],
    targets: Sequence[Target],
    run_dir: Path,
    repeats: int,
    clock: Callable[[], float] = time.perf_counter,
) -> RunSummary:
    """Score every record `repeats` times with every target.

    Order is pass by pass: every call once, then every call a second time,
    and so on, so an interrupted run still covers the whole sample once, and
    no call is analyzed twice in a row (the same order the service sees:
    each request follows a different call).
    """
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    _sync_records(run_dir, records)
    summary = RunSummary()
    for target in targets:
        path = results_path(run_dir, target.name)
        session, done = _start_session(path, target)
        todo = [
            (repeat, record)
            for repeat in range(repeats)
            for record in records
            if (record.id, repeat) not in done
        ]
        summary.skipped += len(records) * repeats - len(todo)
        log.info("%s: %d to run, %d already done", target.name, len(todo), len(done))
        started = clock()
        for number, (repeat, record) in enumerate(todo, 1):
            row = _analyze_once(target, record, repeat, session, clock)
            _append(path, [row])
            summary.ran += 1
            if row["status"] != "ok":
                summary.failed += 1
            elapsed = clock() - started
            eta = elapsed / number * (len(todo) - number)
            log.info(
                "%s %d/%d call %s repeat %d: %s in %.1f s (eta %.0f min)",
                target.name,
                number,
                len(todo),
                record.id,
                repeat,
                row["status"] if row["status"] != "ok" else row["analysis"]["close_likelihood"],
                row["seconds"],
                eta / 60,
            )
    return summary


def _analyze_once(
    target: Target, record: EvalRecord, repeat: int, session: str, clock: Callable[[], float]
) -> dict[str, Any]:
    if target.meter is not None:
        target.meter.reset()
    row: dict[str, Any] = {
        "type": "result",
        "session": session,
        "id": record.id,
        "repeat": repeat,
        "started_at": _now(),
    }
    start = clock()
    try:
        analysis = target.analyzer.analyze(record.transcript)
    except AnalysisError as exc:
        # Invalid output twice, or a transcript too long for the context window.
        row.update(status="failed", error=str(exc)[:500], analysis=None)
    except (httpx.TimeoutException, TimeoutError) as exc:
        row.update(status="timeout", error=str(exc)[:500], analysis=None)
    else:
        row.update(status="ok", error=None, analysis=analysis.model_dump())
    row["seconds"] = round(clock() - start, 3)
    if target.meter is not None:
        row.update(
            requests=target.meter.requests,
            prompt_tokens=target.meter.prompt_tokens,
            output_tokens=target.meter.output_tokens,
            num_ctx=target.meter.num_ctx,
        )
    return row
