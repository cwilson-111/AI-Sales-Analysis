import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from sales_call_analysis.analyze import AnalysisError, OllamaAnalyzer
from sales_call_analysis.evals import report, runner
from sales_call_analysis.evals.hf_saas import SaasSalesDataset
from sales_call_analysis.evals.records import EvalRecord
from sales_call_analysis.models import CallAnalysis

DATASET = {"source": "test", "seed": 1}


def record(i: int, outcome: int | None) -> EvalRecord:
    return EvalRecord(f"c{i}", f"transcript {i} " + "word " * i, outcome, "test")


RECORDS = [record(i, i % 2) for i in range(1, 7)]


class FakeAnalyzer:
    """Won calls (odd ids) score high; the score drifts by repeat so the
    consistency numbers aren't all zero. Fails on chosen ids."""

    def __init__(self, name="fake:model", fail_ids=()):
        self._name = name
        self.fail_ids = set(fail_ids)
        self.calls: list[str] = []

    @property
    def name(self):
        return self._name

    def analyze(self, transcript):
        call_id = "c" + transcript.split()[1]
        self.calls.append(call_id)
        if call_id in self.fail_ids:
            raise AnalysisError("invalid analysis twice")
        number = int(call_id[1:])
        seen = self.calls.count(call_id)
        return CallAnalysis(
            summary="s",
            sentiment="positive" if seen == 1 else "neutral",
            customer_interest=50,
            objections=[],
            next_steps=[],
            close_likelihood=min(100, (80 if number % 2 else 20) + number + seen * 5),
        )


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        self.now += 1.5
        return self.now


def target(analyzer, digest="d1"):
    return runner.Target(analyzer, {"provider": "fake", "digest": digest})


def results(run_dir: Path, name="fake:model"):
    return runner.read_jsonl(runner.results_path(run_dir, name))


def test_replay_writes_every_run_and_reports(tmp_path):
    fake = FakeAnalyzer()
    runner.prepare_run_dir(tmp_path, DATASET)
    summary = runner.run(RECORDS, [target(fake)], tmp_path, repeats=3, clock=Clock())
    assert (summary.ran, summary.skipped, summary.failed) == (18, 0, 0)
    # Pass by pass: every call once before any call a second time.
    assert fake.calls[:6] == [r.id for r in RECORDS]
    rows = results(tmp_path)
    assert rows[0]["type"] == "session"
    assert rows[0]["prompt_sha256"] == runner.prompt_sha256()
    assert {(r["id"], r["repeat"]) for r in rows[1:]} == {
        (r.id, k) for r in RECORDS for k in range(3)
    }
    assert all(r["seconds"] == 1.5 for r in rows[1:])
    stored = runner.read_jsonl(tmp_path / runner.RECORDS_FILE)
    assert [s["id"] for s in stored] == [r.id for r in RECORDS]
    assert "transcript" not in stored[0]

    rep = report.build_report(tmp_path, n_boot=200)
    model = rep.rows[0]
    assert model.name == "fake:model"
    assert model.n == 6 and rep.won == 3 and rep.repeats == {"fake:model": 3}
    assert model.auc == 1.0
    assert model.failure_rate == 0.0
    assert model.latency_median == 1.5
    (cons,) = rep.consistency
    assert cons.close_range_mean == 10  # 5 -> 10 -> 15 above the base score
    assert cons.sentiment_changed == 1.0 and cons.answer_changed == 1.0
    assert rep.rows[1].name.startswith("Baseline: always 0.50")
    assert rep.rows[1].auc == 0.5 and rep.rows[1].brier == 0.25
    text = report.render_markdown(rep)
    assert "| fake:model | 6 | 3 | 1.00 [1.00, 1.00] |" in text
    assert "Synthetic data" not in text  # only said for the public dataset


def test_resume_skips_finished_runs(tmp_path):
    runner.prepare_run_dir(tmp_path, DATASET)
    first = FakeAnalyzer()
    runner.run(RECORDS[:2], [target(first)], tmp_path, repeats=2, clock=Clock())
    assert len(first.calls) == 4

    # Simulate a crash in the middle of writing a line.
    path = runner.results_path(tmp_path, "fake:model")
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"type": "result", "id": "c3", "rep')

    second = FakeAnalyzer()
    summary = runner.run(RECORDS, [target(second)], tmp_path, repeats=2, clock=Clock())
    assert (summary.ran, summary.skipped) == (8, 4)
    assert second.calls == ["c3", "c4", "c5", "c6"] * 2
    rows = results(tmp_path)
    assert sum(r["type"] == "session" for r in rows) == 2
    assert len([r for r in rows if r["type"] == "result"]) == 12

    third = FakeAnalyzer()
    assert runner.run(RECORDS, [target(third)], tmp_path, repeats=2).ran == 0
    assert third.calls == []


def test_failures_are_recorded_and_counted(tmp_path):
    runner.prepare_run_dir(tmp_path, DATASET)
    fake = FakeAnalyzer(fail_ids={"c2"})
    summary = runner.run(RECORDS, [target(fake)], tmp_path, repeats=2, clock=Clock())
    assert summary.failed == 2
    failed = [r for r in results(tmp_path) if r.get("status") == "failed"]
    assert {r["id"] for r in failed} == {"c2"} and failed[0]["analysis"] is None
    rep = report.build_report(tmp_path, n_boot=100)
    assert rep.rows[0].failure_rate == pytest.approx(2 / 12)
    assert rep.n_unscored == 1 and rep.rows[0].n == 5  # c2 has no valid answer


def test_report_uses_only_calls_every_model_finished(tmp_path):
    runner.prepare_run_dir(tmp_path, DATASET)
    runner.run(RECORDS, [target(FakeAnalyzer("a:one"))], tmp_path, repeats=1)
    runner.run(RECORDS[:4], [target(FakeAnalyzer("b:two"))], tmp_path, repeats=1)
    rep = report.build_report(tmp_path, n_boot=100)
    assert [r.n for r in rep.rows[:2]] == [4, 4]
    assert rep.n_incomplete == 2
    # Limited to one analyzer, all of its calls count again.
    only_a = report.build_report(tmp_path, n_boot=100, only=["a:one"])
    assert [r.name for r in only_a.rows[:1]] == ["a:one"] and only_a.rows[0].n == 6
    # Each analyzer is complete at its own number of runs.
    runner.run(RECORDS, [target(FakeAnalyzer("a:one"))], tmp_path, repeats=2)
    assert report.build_report(tmp_path, n_boot=100).repeats == {"a:one": 2, "b:two": 1}
    _, path = report.write_report(tmp_path, n_boot=100, only=["a:one"])
    assert path.name == "report-a_one.md"


def test_resume_refuses_a_different_model_or_dataset(tmp_path):
    runner.prepare_run_dir(tmp_path, DATASET)
    runner.run(RECORDS[:1], [target(FakeAnalyzer(), digest="d1")], tmp_path, repeats=1)
    with pytest.raises(runner.EvalError, match="use another --out"):
        runner.run(RECORDS, [target(FakeAnalyzer(), digest="d2")], tmp_path, repeats=1)
    with pytest.raises(runner.EvalError, match="different dataset"):
        runner.prepare_run_dir(tmp_path, {**DATASET, "seed": 2})
    changed = [EvalRecord("c1", "other words", 1, "test")]
    with pytest.raises(runner.EvalError, match="transcript changed"):
        runner.run(changed, [target(FakeAnalyzer())], tmp_path, repeats=1)


GOOD = {
    "summary": "s",
    "sentiment": "positive",
    "customer_interest": 70,
    "objections": [],
    "next_steps": [],
    "close_likelihood": 80,
}


class FakeOllamaClient:
    def __init__(self, *answers):
        self.answers = list(answers)

    def chat(self, **kwargs):
        return _Response(self.answers.pop(0))


class _Response(dict):
    prompt_eval_count = 100
    eval_count = 20

    def __init__(self, content):
        super().__init__(message={"content": content})


def test_retries_and_tokens_are_counted_for_ollama(tmp_path):
    meter = runner.Meter()
    bad = json.dumps({**GOOD, "close_likelihood": 250})
    client = runner._MeteredOllama(FakeOllamaClient(bad, json.dumps(GOOD), "{}"), meter)
    analyzer = OllamaAnalyzer("h", "m", 32768, client=client)
    runner.prepare_run_dir(tmp_path, DATASET)
    runner.run(RECORDS[:1], [runner.Target(analyzer, {}, meter)], tmp_path, repeats=1)
    (row,) = [r for r in results(tmp_path, "ollama:m") if r["type"] == "result"]
    assert row["status"] == "ok"
    assert (row["requests"], row["prompt_tokens"], row["output_tokens"]) == (2, 300, 60)
    # The score request adds tokens but is not a retry.
    assert row["num_ctx"] == 8192


def test_results_file_names_are_safe_on_windows(tmp_path):
    assert runner.results_path(tmp_path, "ollama:qwen2.5:7b").name == (
        "results-ollama_qwen2.5_7b.jsonl"
    )


class LocalFS:
    """Stands in for HfFileSystem: maps the dataset root to a local folder."""

    def __init__(self, folder: Path):
        self.folder = folder
        self.opened: list[str] = []

    def glob(self, pattern):
        return [str(p) for p in sorted(self.folder.glob("*.parquet"))]

    def open(self, path, mode, block_size=None):
        name = Path(path).name
        self.opened.append(name)
        return (self.folder / name).open(mode)


def write_parquet(folder: Path):
    rows = []
    for i in range(12):
        turns = [
            {"speaker": "customer", "message": f"question {i}"},
            {"speaker": "sales_rep", "message": f"answer {i}"},
        ]
        rows.append(
            {
                "conversation_id": f"conv-{i:02}",
                "outcome": i % 2,
                "communication_channel": "phone_call" if i < 8 else "email",
                "conversation": json.dumps(turns),
                "embedding_0": 0.1,
            }
        )
    folder.mkdir()
    for part, chunk in enumerate((rows[:6], rows[6:])):
        pq.write_table(pa.Table.from_pylist(chunk), folder / f"000{part}.parquet", row_group_size=2)


def test_public_dataset_adapter_offline(tmp_path):
    write_parquet(tmp_path / "hub")
    fs = LocalFS(tmp_path / "hub")
    dataset = SaasSalesDataset(tmp_path / "cache", "rev123", fs=fs)
    records = dataset.sample(4, seed=3, channel="phone_call", fmt="plain")
    assert [r.outcome for r in records] == [1, 0, 1, 0]
    assert all(int(r.id[-2:]) < 8 for r in records)  # phone calls only
    number = int(records[0].id[-2:])
    assert records[0].transcript == f"question {number} answer {number}"
    assert records[0].source == "hf:DeepMostInnovations/saas-sales-conversations@rev123"

    # Second time everything comes from the cache.
    fs.opened.clear()
    again = SaasSalesDataset(tmp_path / "cache", "rev123", fs=fs).sample(
        4, seed=3, channel="phone_call", fmt="labelled"
    )
    assert fs.opened == []
    assert [r.id for r in again] == [r.id for r in records]
    assert again[0].transcript.startswith("Customer: question")
