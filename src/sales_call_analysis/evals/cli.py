"""`sca eval run` and `sca eval report`."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from ..config import PROJECT_ROOT, Settings

log = logging.getLogger(__name__)

DEFAULT_OUT = PROJECT_ROOT / "eval-results"
DEFAULT_SEED = 2026


def add_parser(sub: Any) -> None:
    ev = sub.add_parser("eval", help="evaluate analyzers on calls with known outcomes")
    ev_sub = ev.add_subparsers(dest="eval_command", required=True)

    run = ev_sub.add_parser("run", help="score calls and save the raw results")
    source = run.add_mutually_exclusive_group()
    source.add_argument(
        "--file",
        type=Path,
        help="private JSONL/CSV of {id, transcript, outcome}; default: the public "
        "saas-sales-conversations dataset",
    )
    run.add_argument(
        "--channel",
        default="phone_call",
        help="public dataset only: communication_channel to sample, or 'any' (default phone_call)",
    )
    run.add_argument(
        "--format",
        choices=("plain", "labelled"),
        default="plain",
        help="public dataset only: plain = like Whisper output, no speakers (default); "
        "labelled = 'Rep:'/'Customer:' lines",
    )
    run.add_argument(
        "--n",
        type=int,
        help="calls to sample (public dataset: even, half won/half lost; default 60. "
        "Private file: default all)",
    )
    run.add_argument("--seed", type=int, default=DEFAULT_SEED, help="sample seed")
    run.add_argument("--repeats", type=int, default=3, help="runs per call (default 3)")
    run.add_argument(
        "--limit",
        type=int,
        help="only the first N calls of the sample (for timing); run again without it to finish",
    )
    run.add_argument(
        "--analyzer",
        action="append",
        dest="analyzers",
        metavar="PROVIDER:MODEL",
        help="ollama:<model> or openai:<model>; repeat for several (default "
        "ollama:<SCA_OLLAMA_MODEL>)",
    )
    run.add_argument("--out", type=Path, help="run directory (default eval-results/<sample>)")
    run.add_argument(
        "--cache-dir",
        type=Path,
        help="where the public dataset is cached (default <SCA_DATA_DIR>/eval-cache)",
    )

    report = ev_sub.add_parser("report", help="metrics and a Markdown table from a run directory")
    report.add_argument("run_dir", type=Path)
    report.add_argument("--bootstrap", type=int, default=2000, help="bootstrap resamples")
    report.add_argument("--seed", type=int, default=0, help="bootstrap seed")
    report.add_argument(
        "--analyzer",
        action="append",
        dest="analyzers",
        default=[],
        metavar="NAME",
        help="only these analyzers, e.g. ollama:llama3.2 (repeatable; default all in the run)",
    )


def _stored_dataset(run_dir: Path) -> dict[str, Any] | None:
    path = run_dir / "run.json"
    if not path.exists():
        return None
    stored: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))["dataset"]
    return stored


def _public_sample(
    settings: Settings, args: argparse.Namespace
) -> tuple[Path, dict[str, Any], Any]:
    from .hf_saas import REPO_ID, SaasSalesDataset, latest_revision

    channel = None if args.channel == "any" else args.channel
    n = args.n if args.n is not None else 60
    run_dir = args.out or DEFAULT_OUT / f"saas-{args.channel}-{args.format}-seed{args.seed}"
    stored = _stored_dataset(run_dir)
    # A run keeps the Parquet revision it started with, so resuming later
    # can't silently mix two versions of the dataset.
    revision = stored["revision"] if stored and stored.get("revision") else latest_revision()
    dataset = {
        "source": "hf",
        "repo": REPO_ID,
        "revision": revision,
        "channel": channel,
        "format": args.format,
        "seed": args.seed,
    }
    cache = args.cache_dir or settings.data_dir / "eval-cache"
    records = SaasSalesDataset(cache, revision).sample(n, args.seed, channel, args.format)
    return run_dir, dataset, records


def _file_sample(args: argparse.Namespace) -> tuple[Path, dict[str, Any], Any]:
    from .records import file_sha256, load_private_file
    from .sampling import random_subset

    path: Path = args.file
    records = random_subset(load_private_file(path), args.n, args.seed)
    run_dir = args.out or DEFAULT_OUT / f"file-{path.stem}-seed{args.seed}"
    dataset = {"source": "file", "file": path.name, "sha256": file_sha256(path), "seed": args.seed}
    return run_dir, dataset, records


def cmd_eval(settings: Settings, args: argparse.Namespace) -> int:
    # Hugging Face's client logs every HTTP request at INFO.
    for noisy in ("httpx2", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    try:
        return _cmd_eval(settings, args)
    except ImportError as exc:
        log.error('`sca eval` needs the eval extra: pip install -e ".[eval]" (%s)', exc)
        return 2


def _cmd_eval(settings: Settings, args: argparse.Namespace) -> int:
    from . import report, runner
    from .records import DatasetError

    try:
        if args.eval_command == "report":
            text, path = report.write_report(
                args.run_dir, args.bootstrap, args.seed, args.analyzers
            )
            print(text, end="")
            print(f"\n(written to {path})")
            return 0
        if args.file is not None:
            run_dir, dataset, records = _file_sample(args)
        else:
            run_dir, dataset, records = _public_sample(settings, args)
        if args.limit is not None:
            records = records[: args.limit]
        specs = args.analyzers or [f"ollama:{settings.ollama_model}"]
        targets = [runner.build_target(spec, settings) for spec in specs]
        runner.prepare_run_dir(run_dir, dataset)
        log.info("run directory %s: %d calls x %d runs", run_dir, len(records), args.repeats)
        summary = runner.run(records, targets, run_dir, args.repeats)
        print(
            f"{summary.ran} runs done ({summary.failed} failed), {summary.skipped} already done. "
            f"Results in {run_dir}; next: sca eval report {run_dir}"
        )
        return 0
    except (runner.EvalError, DatasetError, ValueError) as exc:
        log.error("%s", exc)
        return 1
