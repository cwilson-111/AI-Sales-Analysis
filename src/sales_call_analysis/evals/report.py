"""Metrics and a Markdown report from a run directory's raw results.

Only reads files `runner` wrote, so metrics can be recomputed (or changed)
without running a model again.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import metrics
from .runner import (
    RECORDS_FILE,
    RESULTS_PREFIX,
    RUN_FILE,
    EvalError,
    read_jsonl,
    results_path,
)


@dataclass
class CallResults:
    """One analyzer's results for one call, over all repeats."""

    close: list[int]
    interest: list[int]
    sentiment: list[str]
    statuses: list[str]
    seconds: list[float]
    requests: list[int | None]
    answers: list[str]  # each valid analysis as canonical JSON


@dataclass
class AnalyzerResults:
    name: str
    info: dict[str, Any]
    prompt_sha256: str
    started: str
    calls: dict[str, CallResults]
    repeats_done: dict[str, set[int]]


def load_run(
    run_dir: Path, only: Sequence[str] = ()
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], list[AnalyzerResults]]:
    """The run's spec, records and results; `only` limits it to those analyzers."""
    run_file = run_dir / RUN_FILE
    if not run_file.exists():
        raise EvalError(f"{run_dir} is not a run directory (no {RUN_FILE})")
    spec = json.loads(run_file.read_text(encoding="utf-8"))
    records = {row["id"]: row for row in read_jsonl(run_dir / RECORDS_FILE)}
    analyzers = []
    for path in sorted(run_dir.glob(f"{RESULTS_PREFIX}*.jsonl")):
        rows = read_jsonl(path)
        sessions = [r for r in rows if r.get("type") == "session"]
        if not sessions:
            continue
        first = sessions[0]
        if only and first["analyzer"] not in only:
            continue
        calls: dict[str, CallResults] = {}
        done: dict[str, set[int]] = {}
        for row in rows:
            if row.get("type") != "result":
                continue
            call = calls.setdefault(row["id"], CallResults([], [], [], [], [], [], []))
            done.setdefault(row["id"], set()).add(int(row["repeat"]))
            call.statuses.append(row["status"])
            call.seconds.append(float(row["seconds"]))
            call.requests.append(row.get("requests"))
            if row["status"] == "ok":
                analysis = row["analysis"]
                call.close.append(int(analysis["close_likelihood"]))
                call.interest.append(int(analysis["customer_interest"]))
                call.sentiment.append(str(analysis["sentiment"]))
                call.answers.append(json.dumps(analysis, sort_keys=True))
        analyzers.append(
            AnalyzerResults(
                name=first["analyzer"],
                info=first["model"],
                prompt_sha256=first["prompt_sha256"],
                started=first["started_at"],
                calls=calls,
                repeats_done=done,
            )
        )
    if not analyzers:
        wanted = f" for {', '.join(only)}" if only else ""
        raise EvalError(f"{run_dir} has no results{wanted} yet")
    return spec, records, analyzers


@dataclass
class Row:
    """One line of the accuracy table."""

    name: str
    n: int
    repeats: str
    auc: float
    auc_ci: tuple[float, float]
    brier: float | None = None
    brier_ci: tuple[float, float] | None = None
    ece: float | None = None
    failure_rate: float | None = None
    retry_rate: float | None = None
    latency_median: float | None = None
    latency_p95: float | None = None


@dataclass
class Consistency:
    name: str
    n: int
    close_std_mean: float
    close_range_mean: float
    close_range_max: float
    close_changed: float
    interest_std_mean: float
    interest_range_max: float
    sentiment_changed: float
    answer_changed: float  # any field, summary text included


@dataclass
class Report:
    spec: dict[str, Any]
    analyzers: list[AnalyzerResults]
    repeats: dict[str, int]
    n_complete: int
    n_incomplete: int
    n_unlabelled: int
    n_unscored: int
    won: int
    lost: int
    rows: list[Row]
    consistency: list[Consistency]
    reliability: dict[str, list[metrics.Bin]]
    detail: dict[str, dict[str, Any]]


def _ci(stat: metrics.Statistic, s: Any, y: Any, n_boot: int, seed: int) -> tuple[float, float]:
    return metrics.bootstrap_ci(stat, s, y, n_boot=n_boot, seed=seed)


def _brier_stat(p: Any, y: Any) -> float:
    return metrics.brier(p, y)


def _auc_stat(s: Any, y: Any) -> float:
    return metrics.roc_auc(s, y)


def build_report(
    run_dir: Path, n_boot: int = 2000, seed: int = 0, only: Sequence[str] = ()
) -> Report:
    spec, records, analyzers = load_run(run_dir, only)
    # Each analyzer's own number of runs per call (the highest it reached).
    repeats = {a.name: max(max(r) + 1 for r in a.repeats_done.values()) for a in analyzers}
    # Only calls every analyzer finished (all its runs, failures included), so
    # every row is measured on the same calls.
    ids = [
        rid
        for rid in records
        if all(a.repeats_done.get(rid) == set(range(repeats[a.name])) for a in analyzers)
    ]
    n_incomplete = len(records) - len(ids)
    labelled = [rid for rid in ids if records[rid]["outcome"] is not None]
    scored = [rid for rid in labelled if all(a.calls[rid].close for a in analyzers)]
    y = np.array([records[rid]["outcome"] for rid in scored], dtype=np.int64)
    if len(set(y.tolist())) < 2:
        raise EvalError(
            f"need won and lost calls with results from every analyzer; have {len(scored)}"
        )

    rows: list[Row] = []
    consistency: list[Consistency] = []
    reliability: dict[str, list[metrics.Bin]] = {}
    detail: dict[str, dict[str, Any]] = {}
    for a in analyzers:
        p = np.array([np.mean(a.calls[rid].close) / 100 for rid in scored])
        results = [a.calls[rid] for rid in ids]
        statuses = [s for c in results for s in c.statuses]
        seconds = [s for c in results for s in c.seconds]
        requests = [r for c in results for r in c.requests if r is not None]
        rows.append(
            Row(
                name=a.name,
                n=len(scored),
                repeats=str(repeats[a.name]),
                auc=metrics.roc_auc(p, y),
                auc_ci=_ci(_auc_stat, p, y, n_boot, seed),
                brier=metrics.brier(p, y),
                brier_ci=_ci(_brier_stat, p, y, n_boot, seed),
                ece=metrics.ece(p, y),
                failure_rate=sum(s != "ok" for s in statuses) / len(statuses),
                retry_rate=(sum(r > 1 for r in requests) / len(requests)) if requests else None,
                latency_median=metrics.percentile(seconds, 50),
                latency_p95=metrics.percentile(seconds, 95),
            )
        )
        reliability[a.name] = metrics.reliability(p, y)
        repeated = [c for c in results if len(c.close) >= 2]
        if repeated:
            close = [metrics.spread(c.close) for c in repeated]
            interest = [metrics.spread(c.interest) for c in repeated]
            consistency.append(
                Consistency(
                    name=a.name,
                    n=len(repeated),
                    close_std_mean=float(np.mean([s.std for s in close])),
                    close_range_mean=float(np.mean([s.range for s in close])),
                    close_range_max=max(s.range for s in close),
                    close_changed=float(np.mean([s.range > 0 for s in close])),
                    interest_std_mean=float(np.mean([s.std for s in interest])),
                    interest_range_max=max(s.range for s in interest),
                    sentiment_changed=float(np.mean([len(set(c.sentiment)) > 1 for c in repeated])),
                    answer_changed=float(np.mean([len(set(c.answers)) > 1 for c in repeated])),
                )
            )
        # What the service would have stored: one answer per call (the first valid one).
        first = np.array([a.calls[rid].close[0] / 100 for rid in scored])
        interest_mean = np.array([np.mean(a.calls[rid].interest) for rid in scored])
        output_counter = Counter(round(v * 100) for v in p)
        detail[a.name] = {
            "auc_single_run": metrics.roc_auc(first, y),
            "auc_single_run_ci": _ci(_auc_stat, first, y, n_boot, seed),
            "auc_interest": metrics.roc_auc(interest_mean, y),
            "auc_interest_ci": _ci(_auc_stat, interest_mean, y, n_boot, seed),
            "mean_close_won": float(p[y == 1].mean() * 100),
            "mean_close_lost": float(p[y == 0].mean() * 100),
            "distinct_scores": len(output_counter),
            "top_scores": output_counter.most_common(5),
        }

    base_rate = float(y.mean())
    constant = np.full(len(y), base_rate)
    rows.append(
        Row(
            name=f"Baseline: always {base_rate:.2f} (base rate)",
            n=len(scored),
            repeats="-",
            auc=metrics.roc_auc(constant, y),
            auc_ci=(0.5, 0.5),
            brier=metrics.brier(constant, y),
            brier_ci=_ci(_brier_stat, constant, y, n_boot, seed),
            ece=metrics.ece(constant, y),
        )
    )
    for label, feature in (
        ("Baseline: transcript length (words)", "words"),
        ("Baseline: keyword count (+ phrases - phrases)", "keyword_score"),
    ):
        s = np.array([records[rid][feature] for rid in scored], dtype=np.float64)
        rows.append(
            Row(
                name=label,
                n=len(scored),
                repeats="-",
                auc=metrics.roc_auc(s, y),
                auc_ci=_ci(_auc_stat, s, y, n_boot, seed),
            )
        )
    return Report(
        spec=spec,
        analyzers=analyzers,
        repeats=repeats,
        n_complete=len(ids),
        n_incomplete=n_incomplete,
        n_unlabelled=len(ids) - len(labelled),
        n_unscored=len(labelled) - len(scored),
        won=int(y.sum()),
        lost=int(len(y) - y.sum()),
        rows=rows,
        consistency=consistency,
        reliability=reliability,
        detail=detail,
    )


def _f(value: float | None, digits: int = 2) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    return f"{value:.{digits}f}"


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


def _ci_text(value: float | None, ci: tuple[float, float] | None, digits: int) -> str:
    if value is None:
        return "—"
    if ci is None:
        return _f(value, digits)
    return f"{_f(value, digits)} [{_f(ci[0], digits)}, {_f(ci[1], digits)}]"


def _dataset_line(spec: dict[str, Any]) -> str:
    d = spec["dataset"]
    if d["source"] == "hf":
        channel = d["channel"] or "all channels"
        return (
            f"`{d['repo']}` (Parquet revision `{d['revision'][:12]}`), {channel}, "
            f"{d['format']} transcripts, balanced sample, seed {d['seed']}"
        )
    if d["source"] == "file":
        return f"private file `{d['file']}` (sha256 `{d['sha256'][:12]}`), seed {d['seed']}"
    return json.dumps(d)


def _model_line(a: AnalyzerResults) -> str:
    info = a.info
    bits = [f"`{a.name}`"]
    if info.get("digest"):
        bits.append(f"digest `{str(info['digest'])[:12]}`")
    if info.get("quantization"):
        bits.append(f"{info.get('parameter_size')} {info['quantization']}")
    if info.get("ollama_version"):
        bits.append(f"Ollama {info['ollama_version']}")
    bits.append(f"prompt `{a.prompt_sha256[:12]}`")
    bits.append(f"started {a.started[:10]} UTC")
    return ", ".join(bits)


def render_markdown(report: Report, n_boot: int = 2000) -> str:
    lines: list[str] = []
    synthetic = report.spec["dataset"]["source"] == "hf"
    lines.append(f"Data: {_dataset_line(report.spec)}.")
    lines.append(
        f"Calls: {report.won + report.lost} scored ({report.won} won / {report.lost} lost)"
        + (
            f"; {report.n_incomplete} not finished by every model, left out"
            if report.n_incomplete
            else ""
        )
        + (
            f"; {report.n_unlabelled} with no outcome (consistency only)"
            if report.n_unlabelled
            else ""
        )
        + (
            f"; {report.n_unscored} with no valid answer, left out of AUC/Brier/ECE"
            if report.n_unscored
            else ""
        )
        + "."
    )
    lines.append("Models: " + "; ".join(_model_line(a) for a in report.analyzers) + ".")
    if synthetic:
        lines.append(
            "Synthetic data: the outcomes were generated by GPT-4 together with the "
            "conversations, so AUC here measures whether a model picks up the signals the "
            "generator wrote in, not real-world deal prediction."
        )
    lines.append("")
    lines.append(
        "| Scorer | n | Runs | AUC [95% CI] | Brier [95% CI] | ECE | Failed | Retried | "
        "Latency median / p95 (s) |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for row in report.rows:
        latency = (
            f"{_f(row.latency_median, 1)} / {_f(row.latency_p95, 1)}"
            if row.latency_median is not None
            else "—"
        )
        lines.append(
            f"| {row.name} | {row.n} | {row.repeats} | {_ci_text(row.auc, row.auc_ci, 2)} | "
            f"{_ci_text(row.brier, row.brier_ci, 3)} | {_f(row.ece, 3)} | "
            f"{_pct(row.failure_rate)} | {_pct(row.retry_rate)} | {latency} |"
        )
    lines.append("")
    lines.append(
        "Model scores are the mean close likelihood over the runs, as a probability. "
        f"CIs: stratified percentile bootstrap, {n_boot} resamples, fixed seed. "
        "ECE: 10 equal-width bins. Failed: share of runs with no valid answer after the "
        "analyzer's own retry; Retried: share of runs that needed that retry. "
        "Latency: wall time per run, retries included. Length and keyword baselines "
        "only rank, so they have no Brier or ECE; the constant baseline's ECE is 0 by "
        "construction (it is fitted to this sample)."
    )
    lines.append("")
    if report.consistency:
        lines.append(
            "| Model | Calls | Close SD, mean | Close max−min, mean / max | Calls whose close "
            "changed | Interest SD, mean / max−min max | Calls whose sentiment changed | "
            "Calls whose answer text changed |"
        )
        lines.append("|---|---|---|---|---|---|---|---|")
        for c in report.consistency:
            lines.append(
                f"| {c.name} | {c.n} | {_f(c.close_std_mean, 1)} | "
                f"{_f(c.close_range_mean, 1)} / {_f(c.close_range_max, 0)} | "
                f"{_pct(c.close_changed)} | {_f(c.interest_std_mean, 1)} / "
                f"{_f(c.interest_range_max, 0)} | {_pct(c.sentiment_changed)} | "
                f"{_pct(c.answer_changed)} |"
            )
        lines.append("")
        lines.append(
            "Same transcript, same prompt, temperature 0, run again later in the pass order. "
            "SD is the population SD of a call's runs (0-100 scale), averaged over calls."
        )
        lines.append("")
    for name, bins in report.reliability.items():
        d = report.detail[name]
        lines.append(f"Reliability, {name}:")
        lines.append("")
        lines.append("| Predicted close | n | Mean predicted | Won |")
        lines.append("|---|---|---|---|")
        for b in bins:
            if b.n:
                lines.append(
                    f"| {b.low * 100:.0f}-{b.high * 100:.0f} | {b.n} | "
                    f"{b.mean_predicted * 100:.0f} | {b.observed_rate * 100:.0f}% |"
                )
        lines.append("")
        top = ", ".join(f"{score} ({count})" for score, count in d["top_scores"])
        single = _ci_text(d["auc_single_run"], d["auc_single_run_ci"], 2)
        lines.append(
            f"Single run (each call's first valid answer) AUC {single}; "
            f"customer interest AUC {_ci_text(d['auc_interest'], d['auc_interest_ci'], 2)}. "
            f"Mean close likelihood {d['mean_close_won']:.0f} on won calls, "
            f"{d['mean_close_lost']:.0f} on lost. {d['distinct_scores']} distinct mean scores; "
            f"most common: {top}."
        )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def write_report(
    run_dir: Path, n_boot: int = 2000, seed: int = 0, only: Sequence[str] = ()
) -> tuple[str, Path]:
    """Render the report and save it next to the results: report.md, or
    report-<analyzers>.md when limited to some analyzers."""
    text = render_markdown(build_report(run_dir, n_boot, seed, only), n_boot)
    name = "report.md"
    if only:
        name = (
            "report-"
            + "+".join(results_path(run_dir, a).stem[len(RESULTS_PREFIX) :] for a in only)
            + ".md"
        )
    path = run_dir / name
    path.write_text(text, encoding="utf-8")
    return text, path
