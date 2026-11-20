"""Adapter for the DeepMostInnovations/saas-sales-conversations dataset on
Hugging Face (apache-2.0; 100,000 synthetic GPT-4 sales conversations with a
binary `outcome` = converted).

Only the columns needed are read, straight from the Hub's Parquet conversion
(the rows also carry 3072 embedding columns, ~3 GB in total): first
id/outcome/channel for every row to draw the sample, then the `conversation`
column of just the row groups that hold sampled rows. Both are cached under
`cache_dir`, keyed by the Parquet revision, so a re-run reads nothing from the
network.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .records import DatasetError, EvalRecord, TranscriptFormat, conversation_to_transcript
from .sampling import balanced_sample

log = logging.getLogger(__name__)

REPO_ID = "DeepMostInnovations/saas-sales-conversations"
PARQUET_REF = "refs/convert/parquet"
# Values of communication_channel in the dataset (about 14% each).
CHANNELS = ("phone_call", "video_call", "in_person", "email", "live_chat", "sms", "social_media")


@dataclass(frozen=True)
class IndexEntry:
    conversation_id: str
    outcome: int
    channel: str
    file: str
    row_group: int


def latest_revision() -> str:
    """Commit sha of the dataset's current Parquet conversion."""
    from huggingface_hub import HfApi

    info = HfApi().dataset_info(REPO_ID, revision=PARQUET_REF)
    if not info.sha:
        raise DatasetError(f"no Parquet revision found for {REPO_ID}")
    return str(info.sha)


class SaasSalesDataset:
    def __init__(self, cache_dir: Path, revision: str, fs: Any = None) -> None:
        self.revision = revision
        self._dir = cache_dir / "saas-sales-conversations" / revision
        self._fs = fs
        self._root = f"datasets/{REPO_ID}@{revision}/default/train"

    def _filesystem(self) -> Any:
        if self._fs is None:
            from huggingface_hub import HfFileSystem

            self._fs = HfFileSystem()
        return self._fs

    def _parquet(self, name: str) -> Any:
        import pyarrow.parquet as pq

        handle = self._filesystem().open(f"{self._root}/{name}", "rb", block_size=1 << 20)
        return pq.ParquetFile(handle)

    def index(self) -> list[IndexEntry]:
        """id, outcome, channel and location of every conversation."""
        path = self._dir / "index.json"
        if path.exists():
            rows = json.loads(path.read_text(encoding="utf-8"))
            return [IndexEntry(*row) for row in rows]
        fs = self._filesystem()
        names = sorted(Path(p).name for p in fs.glob(f"{self._root}/*.parquet"))
        if not names:
            raise DatasetError(f"no Parquet files at {self._root}")
        entries: list[IndexEntry] = []
        for name in names:
            log.info("indexing %s %s", REPO_ID, name)
            parquet = self._parquet(name)
            for group in range(parquet.metadata.num_row_groups):
                table = parquet.read_row_group(
                    group, columns=["conversation_id", "outcome", "communication_channel"]
                )
                for cid, outcome, channel in zip(
                    table.column("conversation_id").to_pylist(),
                    table.column("outcome").to_pylist(),
                    table.column("communication_channel").to_pylist(),
                    strict=True,
                ):
                    entries.append(IndexEntry(str(cid), int(outcome), str(channel), name, group))
        ids = [e.conversation_id for e in entries]
        if len(set(ids)) != len(ids):
            raise DatasetError(f"{REPO_ID}: conversation_id is not unique")
        self._dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                [[e.conversation_id, e.outcome, e.channel, e.file, e.row_group] for e in entries]
            ),
            encoding="utf-8",
        )
        tmp.replace(path)
        return entries

    def conversations(self, entries: Sequence[IndexEntry]) -> dict[str, list[dict[str, Any]]]:
        """The `conversation` turns of these entries, fetched once and cached."""
        path = self._dir / "conversations.jsonl"
        cached: dict[str, list[dict[str, Any]]] = {}
        if path.exists():
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        row = json.loads(line)
                        cached[row["id"]] = row["turns"]
        missing: dict[tuple[str, int], set[str]] = defaultdict(set)
        for entry in entries:
            if entry.conversation_id not in cached:
                missing[(entry.file, entry.row_group)].add(entry.conversation_id)
        if missing:
            self._dir.mkdir(parents=True, exist_ok=True)
            opened: dict[str, Any] = {}
            with path.open("a", encoding="utf-8") as out:
                for (name, group), wanted in sorted(missing.items()):
                    if name not in opened:
                        opened[name] = self._parquet(name)
                    table = opened[name].read_row_group(
                        group, columns=["conversation_id", "conversation"]
                    )
                    for cid, raw in zip(
                        table.column("conversation_id").to_pylist(),
                        table.column("conversation").to_pylist(),
                        strict=True,
                    ):
                        if cid in wanted:
                            turns = json.loads(raw)
                            if not isinstance(turns, list):
                                raise DatasetError(f"{cid}: conversation is not a JSON list")
                            cached[cid] = turns
                            out.write(json.dumps({"id": cid, "turns": turns}) + "\n")
                    out.flush()
        return {e.conversation_id: cached[e.conversation_id] for e in entries}

    def sample(
        self, n: int, seed: int, channel: str | None, fmt: TranscriptFormat
    ) -> list[EvalRecord]:
        """A balanced (n/2 won, n/2 lost) seeded sample, optionally of one channel."""
        if channel is not None and channel not in CHANNELS:
            raise DatasetError(f"unknown channel {channel!r}; one of {', '.join(CHANNELS)}")
        pool = [e for e in self.index() if channel is None or e.channel == channel]
        chosen = balanced_sample(
            pool, n, seed, outcome=lambda e: e.outcome, key=lambda e: e.conversation_id
        )
        turns = self.conversations(chosen)
        source = f"hf:{REPO_ID}@{self.revision[:12]}"
        records = []
        for entry in chosen:
            transcript = conversation_to_transcript(turns[entry.conversation_id], fmt)
            if not transcript:
                raise DatasetError(f"{entry.conversation_id}: empty conversation")
            records.append(EvalRecord(entry.conversation_id, transcript, entry.outcome, source))
        return records
