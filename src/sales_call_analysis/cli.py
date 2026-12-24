"""Command line: `sca setup | run [--once] | status | retry | analyze-file | demo | eval`."""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import logging.handlers
import signal
import sys
import threading
import webbrowser
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

from pydantic import ValidationError

from .analyze import Analyzer, build_analyzer
from .config import ENV_FILE, Settings
from .evals.cli import add_parser as add_eval_parser
from .evals.cli import cmd_eval
from .hubspot import HubSpotClient, HubSpotError
from .pipeline import Pipeline, SpeechToText, serve
from .speakers import Diarizer, LabellingTranscriber, SherpaDiarizer
from .store import JobStore
from .transcribe import Transcriber

log = logging.getLogger("sales_call_analysis")


def _setup_logging(settings: Settings, to_file: bool) -> None:
    handlers: list[logging.Handler] = []
    if sys.stderr is not None:  # None under pythonw.exe
        handlers.append(logging.StreamHandler())
    if to_file:
        settings.log_dir.mkdir(parents=True, exist_ok=True)
        handlers.append(
            logging.handlers.RotatingFileHandler(
                settings.log_dir / "service.log", maxBytes=5 << 20, backupCount=5, encoding="utf-8"
            )
        )
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=handlers,
    )
    # httpx logs every request at INFO, including recording URLs.
    logging.getLogger("httpx").setLevel(logging.WARNING)


@contextlib.contextmanager
def _single_instance(settings: Settings) -> Iterator[None]:
    """Hold a lock file so a second `run`/`once` exits instead of processing
    the same calls twice."""
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    lock_path = settings.data_dir / "service.lock"
    handle = lock_path.open("a+b")
    try:
        if sys.platform == "win32":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise SystemExit(f"another instance is already running (lock: {lock_path})") from None
    try:
        yield
    finally:
        handle.close()


def _hubspot(settings: Settings) -> HubSpotClient:
    return HubSpotClient(settings.hubspot_token.get_secret_value(), settings.hubspot_base_url)


def _transcriber(
    settings: Settings, analyzer: Analyzer, diarizer: Diarizer | None = None
) -> SpeechToText:
    transcriber = Transcriber(
        settings.whisper_model, settings.whisper_device, word_times=settings.speaker_labels
    )
    if not settings.speaker_labels:
        return transcriber
    return LabellingTranscriber(
        transcriber, diarizer or SherpaDiarizer(settings.model_dir), analyzer
    )


def _pipeline(settings: Settings, hubspot: HubSpotClient, store: JobStore) -> Pipeline:
    analyzer = build_analyzer(settings)
    return Pipeline(
        hubspot,
        _transcriber(settings, analyzer),
        analyzer,
        store,
        settings.data_dir / "tmp",
        lookback_days=settings.lookback_days,
        min_call_seconds=settings.min_call_seconds,
        max_attempts=settings.max_attempts,
        max_recording_bytes=settings.max_recording_mb << 20,
        create_note=settings.create_note,
        update_deals=settings.update_deals,
        transcript_days=settings.transcript_days,
    )


def cmd_setup(settings: Settings, _: argparse.Namespace) -> int:
    hubspot = _hubspot(settings)
    hubspot.check_access()
    print("HubSpot token works.")
    created = hubspot.ensure_properties()
    print("Created properties: " + ", ".join(created) if created else "All properties exist.")
    return 0


def cmd_run(settings: Settings, args: argparse.Namespace) -> int:
    with _single_instance(settings):
        hubspot = _hubspot(settings)
        store = JobStore(settings.db_path)
        pipeline = _pipeline(settings, hubspot, store)
        if args.once:
            hubspot.ensure_properties()
            summary = pipeline.run_once()
            log.info("pass finished: %s", summary)
            return 1 if summary.failed else 0
        stop = threading.Event()
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: stop.set())
        log.info("polling HubSpot every %d s", settings.poll_interval_seconds)
        serve(pipeline, settings.poll_interval_seconds, stop, prepare=hubspot.ensure_properties)
        log.info("stopped")
    return 0


def _when(ts: float | None) -> str:
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M") if ts else "-"


def cmd_status(settings: Settings, args: argparse.Namespace) -> int:
    store = JobStore(settings.db_path)
    counts = store.counts()
    print("Jobs: " + (", ".join(f"{k} {v}" for k, v in sorted(counts.items())) or "none yet"))
    for job in store.recent(args.limit):
        likelihood = job.analysis.close_likelihood if job.analysis else "-"
        line = f"{job.call_id:>14}  {job.status:<8} tries {job.attempts}  "
        line += f"close {likelihood!s:>3}  updated {_when(job.updated_at)}"
        if job.status == "pending" and job.next_attempt_at:
            line += f"  next try {_when(job.next_attempt_at)}"
        print(line)
        if job.last_error and job.status in ("pending", "failed"):
            print(f"{'':>16}{job.last_error[:200]}")
    return 0


def cmd_retry(settings: Settings, args: argparse.Namespace) -> int:
    hubspot = _hubspot(settings)
    store = JobStore(settings.db_path)
    for call_id in args.call_ids:
        hubspot.clear_call(call_id)
        store.reset(call_id)
        print(f"call {call_id}: cleared, it will be analyzed on the next pass")
    return 0


def cmd_analyze_file(settings: Settings, args: argparse.Namespace) -> int:
    """Transcribe and analyze one local recording, without HubSpot."""
    analyzer = build_analyzer(settings)
    transcript = _transcriber(settings, analyzer).transcribe(args.path)
    analysis = analyzer.analyze(transcript.text)
    print(
        json.dumps({"model": analyzer.name, **analysis.model_dump()}, indent=2, ensure_ascii=False)
    )
    if args.transcript:
        print("\n" + transcript.text)
    return 0


def cmd_demo(settings: Settings, args: argparse.Namespace) -> int:
    """Serve the demo page on this PC until Ctrl+C."""
    from .demo.jobs import CallQueue
    from .demo.separate import SeparateDiarizer
    from .demo.server import DemoServer

    analyzer = build_analyzer(settings)
    diarizer = SeparateDiarizer(settings.model_dir)
    calls = CallQueue(_transcriber(settings, analyzer, diarizer), analyzer)
    try:
        server = DemoServer(
            args.port, calls, settings.data_dir / "tmp", settings.max_recording_mb << 20
        )
    except OSError as exc:
        log.error("port %d can't be used (%s); try --port with another number", args.port, exc)
        return 1
    calls.start()
    print(f"Demo running at {server.url}  (Ctrl+C stops it)", flush=True)
    if not args.no_browser:
        webbrowser.open(server.url)
    with server, contextlib.suppress(KeyboardInterrupt):
        server.serve_forever()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sca", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("setup", help="check the HubSpot token and create the AI properties")
    run = sub.add_parser("run", help="poll HubSpot and analyze new recorded calls")
    run.add_argument("--once", action="store_true", help="one pass, then exit")
    status = sub.add_parser("status", help="show recent jobs")
    status.add_argument("--limit", type=int, default=20)
    retry = sub.add_parser("retry", help="analyze these HubSpot call IDs again")
    retry.add_argument("call_ids", nargs="+")
    analyze = sub.add_parser("analyze-file", help="analyze a local recording (no HubSpot)")
    analyze.add_argument("path", type=Path)
    analyze.add_argument("--transcript", action="store_true", help="print the transcript too")
    demo = sub.add_parser("demo", help="a page on this PC to drop calls into (no HubSpot)")
    demo.add_argument("--port", type=int, default=8322)
    demo.add_argument("--no-browser", action="store_true", help="don't open the page")
    add_eval_parser(sub)
    args = parser.parse_args(argv)

    try:
        if args.command in ("analyze-file", "demo", "eval"):
            # The commands that need no HubSpot token.
            settings = Settings(hubspot_token="unused")  # type: ignore[arg-type]
        else:
            settings = Settings()  # type: ignore[call-arg]
    except ValidationError as exc:
        print(f"Configuration error (see {ENV_FILE}):\n{exc}", file=sys.stderr)
        return 2
    _setup_logging(settings, to_file=args.command == "run")

    commands = {
        "setup": cmd_setup,
        "run": cmd_run,
        "status": cmd_status,
        "retry": cmd_retry,
        "analyze-file": cmd_analyze_file,
        "demo": cmd_demo,
        "eval": cmd_eval,
    }
    try:
        return commands[args.command](settings, args)
    except HubSpotError as exc:
        log.error("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
