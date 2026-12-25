# AI Sales Call Analysis

Analyzes the call recordings already in HubSpot and writes the results back
to HubSpot, where reps and managers already work.

For every completed, recorded call it:

1. downloads the recording (deleted again right after transcription),
2. transcribes it with Whisper on this PC's GPU (faster-whisper; CPU if the GPU isn't usable)
   and labels who is speaking, `Rep:` or `Customer:`,
3. has a language model summarize it, rate sentiment and interest, list
   objections and next steps, and estimate how likely the deal is to close,
4. writes that to HubSpot:
   - **on the call**: AI summary, sentiment, interest (0-100), close
     likelihood (0-100), objections, next steps, model used, status;
   - **a timeline note** on the call's contacts and deals;
   - **on each associated deal**: `AI close likelihood` and `AI last call
     summary` (a deal keeps the value from its newest analyzed call).

It runs in the background, checking HubSpot every 5 minutes.

Progress and what's next: [docs/ROADMAP.md](docs/ROADMAP.md).

## Try it without HubSpot

```powershell
.venv\Scripts\sca.exe demo
```

![The demo page with a made-up call](docs/demo.png)

This opens a page on this PC where you drop in a recording and get the labelled
transcript, summary, objections, next steps and score. Click a time in the
transcript to hear that moment. Three made-up calls are already there, with the
results this software gave them. Only this PC can open the page. Uploads are
deleted after the analysis, and results are forgotten when the demo stops.

To get recordings of the made-up calls (`examples\demo-calls`) to drop in, run
`powershell -ExecutionPolicy Bypass -File scripts\voice_demo_calls.ps1`; it saves
them in `calls\demo`.

## HubSpot setup

1. In HubSpot: Settings → Integrations → Private Apps → Create a private app.
2. Scopes: `crm.objects.contacts.read`, `crm.objects.contacts.write` (calls and
   notes use these), `crm.objects.deals.read`, `crm.objects.deals.write`,
   `crm.schemas.contacts.write`, `crm.schemas.deals.write` (to create the AI
   properties). If HubSpot wants another one, `sca setup` prints the exact
   scope names it asked for.
3. Copy the access token into `config/.env` (below).

`sca setup` creates a property group **AI call analysis** on calls and deals
with the properties listed above. Add them to your call and deal views to see them.

## Install

Needs Python 3.11+, [Ollama](https://ollama.com) for local analysis, and for
GPU transcription an NVIDIA card (the CUDA libraries come with the install).

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -e .
ollama pull qwen2.5:14b
copy config\.env.example config\.env    # then fill in SCA_HUBSPOT_TOKEN
.venv\Scripts\sca.exe setup
```

Try a local recording without HubSpot:

```powershell
.venv\Scripts\sca.exe analyze-file calls\sales_call.mp3 --transcript
```

## Run

```powershell
.venv\Scripts\sca.exe run --once     # one pass, in this window
.venv\Scripts\sca.exe run            # keep polling until Ctrl+C
```

As a background task that starts when you log on and restarts if it stops:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\install_task.ps1
powershell -ExecutionPolicy Bypass -File scripts\uninstall_task.ps1   # to remove it
```

It runs as you (not as a Windows service) because Ollama and the GPU are in
your session. Only one instance runs at a time.

## Speaker labels

The two voices are told apart on this PC (sherpa-onnx, on the CPU; about 35 MB
of models are downloaded the first time and checked against a fixed checksum).
The language model then says which voice is the rep. If that doesn't work for a
call, its plain transcript is used.

- Works well with two clearly different voices: 99% or more of the speech was
  right in tests. Real people with nearly the same voice: 92-100%.
- It looks for two people at most. A third is filed under one of the two.
- A recording with only one person usually stays unlabelled, but not always.
- Needs a capable model: `qwen2.5:7b` got rep and customer the wrong way round
  in 36 of 100 made-up calls, `qwen2.5:14b` in none.

## The score

The model's own answer could jump on an unchanged call: 70 once, then 85.
It was nearly tied between two numbers, and tiny rounding differences on the
graphics card decided which one won. So with Ollama the score is now the average
of all the numbers the model was weighing. The same call moves by 1 point at most
(200 made-up calls, scored twice; the call above now gives 79 every time).

It ranks made-up calls about as well as before: AUC 0.83 against 0.80, a
difference that could be chance. It is still not a percentage chance of closing.
`SCA_ANALYZER=openai` still uses the model's own answer.

## Check on it

```powershell
.venv\Scripts\sca.exe status            # recent calls, status, errors, next retry
.venv\Scripts\sca.exe retry 12345678    # analyze a HubSpot call ID again
```

Log: `%LOCALAPPDATA%\SalesCallAnalysis\logs\service.log`.

A call that fails (HubSpot down, recording unreachable, model error) is retried
after 5, then 10 minutes. After 3 attempts it's marked **Failed** in HubSpot,
with the error in `AI analysis error`. Recordings with no real speech are
marked **Skipped**. Retries reuse the transcript and analysis already made.

## Which calls are picked up

Calls with a recording, status Completed, no `AI analysis status` yet, from
the last 30 days, and at least 30 seconds long. To re-analyze a call, clear
its `AI analysis status` in HubSpot or run `sca retry <call id>`.

## Configuration

All settings are in `config/.env` (see `config/.env.example` for each one), or
in environment variables of the same name.

| Setting | Default | |
|---|---|---|
| `SCA_ANALYZER` | `ollama` | `ollama` (local, free, transcripts stay on this PC) or `openai` (hosted) |
| `SCA_OLLAMA_MODEL` | `qwen2.5:14b` | any Ollama chat model. 14b needs a 12 GB graphics card; with less, use `qwen2.5:7b` and turn speaker labels off |
| `SCA_SPEAKER_LABELS` | `true` | label the transcript `Rep:` / `Customer:` |
| `SCA_OPENAI_MODEL` | `gpt-5-mini` | with `SCA_OPENAI_API_KEY` or `OPENAI_API_KEY` |
| `SCA_WHISPER_MODEL` | `small` | `tiny` … `large-v3`: bigger is more accurate and slower |
| `SCA_POLL_INTERVAL_SECONDS` | `300` | |
| `SCA_LOOKBACK_DAYS` | `30` | |
| `SCA_MIN_CALL_SECONDS` | `30` | |
| `SCA_TRANSCRIPT_DAYS` | not set | delete a transcript this many days after its call finished; not set keeps them. The analysis (summary, objections) is kept either way |
| `SCA_CREATE_NOTE` / `SCA_UPDATE_DEALS` | `true` | turn off the timeline note or the deal update |

## Data and privacy

Recordings are deleted right after transcription. Transcripts and analyses are
kept in `%LOCALAPPDATA%\SalesCallAnalysis\jobs.sqlite3` so retries don't
repeat work; they contain what customers said on the phone, so treat that
folder like the CRM itself. With `SCA_ANALYZER=ollama` nothing leaves this PC
except the results written to HubSpot; with `openai`, transcripts are sent to OpenAI.

The HubSpot token is sent only to HubSpot's own hosts. Recordings stored by
another dialer (Aircall, Twilio, …) are downloaded without it.

## Evaluation

`sca eval` measures how good the analysis is: does a higher close likelihood
go with deals that were actually won, does 80 mean about 80%, does the same
call get the same score twice, and how often the model fails or how slow it
is. It runs the same analyzers the service uses, with the same prompt.

```powershell
.venv\Scripts\python.exe -m pip install -e ".[eval]"
# Public synthetic dataset: 60 phone calls (30 won, 30 lost), 3 runs each, default model
.venv\Scripts\sca.exe eval run
# Several models on the same calls; Ctrl+C any time, run again to continue
.venv\Scripts\sca.exe eval run --analyzer ollama:qwen2.5:7b --analyzer ollama:llama3.2
# Your own calls with known outcomes (format below)
.venv\Scripts\sca.exe eval run --file eval-data\deals.jsonl --analyzer ollama:qwen2.5:7b
# Metrics and a Markdown table (also written to <run dir>\report.md)
.venv\Scripts\sca.exe eval report eval-results\saas-phone_call-plain-seed2026
```

Options: `--n` calls, `--repeats` runs per call (default 3), `--seed`,
`--limit N` (only the first N calls, to time a model before a long run),
`--format labelled` (public dataset with `Rep:`/`Customer:` lines, for
roadmap P1-2), `--channel any`, `--out` run directory.

**Run directories** (`eval-results\`, ignored by git) hold `run.json` (dataset,
revision, seed), `records.jsonl` (call ids, outcomes, length and keyword
counts; no transcript text) and one `results-<model>.jsonl` per model: a
session line with the model, its Ollama digest and quantization, the prompt
hash and the date, then one line per (call, run) with the full analysis,
wall time, model requests (2 = the answer was invalid and asked again) and
tokens. Running again skips finished (call, run) pairs. A run directory
refuses to mix in results from a different model digest, prompt or dataset
sample. `report` only reads these files, so metrics can be recomputed
without running a model.

### Data

**Public, synthetic:** [DeepMostInnovations/saas-sales-conversations](https://huggingface.co/datasets/DeepMostInnovations/saas-sales-conversations)
(apache-2.0): 100,000 B2B SaaS sales conversations generated by GPT-4, each
with `outcome` (1 = converted). Only the needed columns are fetched from the
Hub's Parquet files (the rows also carry 3072 embedding columns) and cached
in `%LOCALAPPDATA%\SalesCallAnalysis\eval-cache` (`--cache-dir` to change).
The sample is drawn from the `phone_call` channel only (14,324
conversations, about half converted), since the service analyzes calls; it is
balanced, half won and half lost, with a fixed seed, and a run keeps the
Parquet revision it started with. Each conversation is turned into what
Whisper would produce: the turns joined into one paragraph, no speaker
labels, no line breaks, with the generator's stage directions
(`*pauses*`) and emoji removed.

**Private, real:** a JSONL or CSV file of calls whose deals have closed,
exported from HubSpot (closed won / closed lost deals and their calls'
transcripts, e.g. from `jobs.sqlite3`). One call per row:

| Field | |
|---|---|
| `id` | any unique string, e.g. the HubSpot call ID |
| `transcript` | the call's transcript as the service saw it |
| `outcome` | `1` closed won, `0` closed lost, empty/`null` still open (used for consistency only) |

```json
{"id": "51234567890", "transcript": "Hi, this is Dana from ...", "outcome": 1}
```

Keep these files out of git: `*.csv`, `*.jsonl`, `eval-data\` and
`eval-results\` are ignored. A private file is used whole, at its own
won/lost ratio (calibration depends on the real base rate), unless `--n`
asks for a random subset.

### What the numbers mean

- **AUC**: the chance that a randomly picked won call scores higher than a
  randomly picked lost one (ties count half). 0.5 is guessing, 1.0 is
  perfect ranking. Computed on each call's mean close likelihood over its
  runs; the report also gives the single-run AUC (each call's first valid
  answer, which is what the service stores) and the AUC of customer interest.
- **95% CI**: percentile bootstrap (2000 resamples, won and lost calls
  resampled separately, fixed seed). With 60 calls it is wide; read it before
  comparing two models.
- **Brier score**: mean squared error of close likelihood / 100 against the
  outcome. 0 is perfect; always answering 50% scores 0.25.
- **ECE** (expected calibration error) and the **reliability table**: calls
  are grouped by predicted close likelihood (0-10, 10-20, …); each group's
  win rate is compared with its mean prediction. ECE is the
  size-weighted mean gap.
- **Consistency**: the same transcript analyzed again: per-call standard
  deviation and max − min of close likelihood and interest, and the share of
  calls whose close likelihood, sentiment, or any part of the answer changed
  between runs. Ollama caches whole prompts, so the second and later runs of
  a call usually reuse the first run's cached prompt; a difference between
  run 1 and the rest is that cache at work (see ROADMAP P1-1).
- **Failed / Retried**: share of runs with no valid answer after the
  analyzer's own retry, and share that needed the retry.
- **Latency**: wall time per run on the machine that ran it.
- **Baselines**: a constant (the sample's win rate), transcript length, and
  a fixed keyword count (commitment phrases minus objection phrases, chosen
  before looking at outcomes). A model that doesn't beat these isn't reading
  the call.

**Caveat on the public dataset.** Its outcomes were generated by GPT-4
together with the conversation, so AUC there measures whether a model picks
up the signals the generator wrote in, not whether it predicts real deals.
It is useful for comparing models and prompts, for consistency, failures
and speed. How accurate the close likelihood really is can only come from a
run on real calls with real outcomes (`--file`).

### Pilot results (synthetic data)

2026-11-19, dev Mac (M2, 8 GB), 100 phone calls (50 won / 50 lost), 3 runs
each. qwen2.5:7b, the service's default then, doesn't fit in 8 GB at the context
window the analyzer uses and couldn't be run here; details, the
reliability table and what's next are in
[ROADMAP P1-1](docs/ROADMAP.md).

| Scorer | n | Runs | AUC [95% CI] | Brier [95% CI] | ECE | Failed | Latency median / p95 (s) |
|---|---|---|---|---|---|---|---|
| ollama:llama3.2 (3B) | 100 | 3 | 0.73 [0.64, 0.82] | 0.218 [0.186, 0.250] | 0.129 | 0% | 13.5 / 17.5 |
| Baseline: always 0.50 | 100 | - | 0.50 | 0.250 | 0.000 | — | — |
| Baseline: transcript length | 100 | - | 0.59 [0.48, 0.70] | — | — | — | — |
| Baseline: keyword count | 100 | - | 0.57 [0.46, 0.67] | — | — | — | — |

Same call, three runs: close likelihood, interest and sentiment never
changed; one call's wording did. Synthetic outcomes: see the caveat above.

2026-12-24, Windows PC (RTX 5070), 100 synthetic phone calls, 3 runs each,
with plain transcripts (what the service has) and speaker-labelled ones:

| Model | Transcripts | AUC [95% CI] | Brier | ECE | Close changed between runs | Median (s) |
|---|---|---|---|---|---|---|
| qwen2.5:7b (default until then) | plain | 0.77 [0.68, 0.85] | 0.239 | 0.160 | 20% | 1.2 |
| llama3.2 (3B) | plain | 0.70 [0.61, 0.80] | 0.227 | 0.135 | 12% | 0.7 |
| qwen2.5:14b | plain | 0.80 [0.71, 0.87] | 0.218 | 0.141 | 19% | 2.5 |
| qwen2.5:7b | labelled | 0.66 [0.57, 0.74] | 0.262 | 0.177 | 11% | 1.2 |
| llama3.2 (3B) | labelled | 0.71 [0.62, 0.80] | 0.219 | 0.106 | 6% | 0.7 |
| qwen2.5:14b | labelled | 0.85 [0.78, 0.92] | 0.205 | 0.200 | 11% | 2.6 |

On plain transcripts the differences between models are within noise. Labels
hurt 7b; with them 14b is clearly ahead. None of the scores can be read as a
percentage chance. Paired comparisons are in the roadmap. All results in this
section use the model's own answer, from before the steadier score above.

Those transcripts were the dataset's own text. The same 100 calls read aloud by
computer voices at phone quality and put through the real transcription and
labelling, one run each:

| Setup, starting from audio | AUC [95% CI] | Rep named correctly |
|---|---|---|
| qwen2.5:7b, plain (old default) | 0.72 [0.62, 0.80] | - |
| qwen2.5:7b, labelled | 0.69 [0.61, 0.77] | 64 of 100 |
| qwen2.5:14b, plain | 0.80 [0.72, 0.88] | - |
| **qwen2.5:14b, labelled (default)** | **0.83 [0.75, 0.90]** | 100 of 100 |

The new default beats the old one by 0.12 [0.02, 0.21] on the same calls. The
labels' own share (0.03) is within noise; most of the gain is the bigger model.

## Tests

```powershell
.venv\Scripts\python.exe -m pip install -e ".[dev]"
.venv\Scripts\python.exe -m pytest
.venv\Scripts\ruff.exe check src tests
.venv\Scripts\mypy.exe
```

GitHub runs the same checks on every push to `main`.

`config/requirements.lock` holds the exact tested version and hash of every
package (Windows, Python 3.13, tests included). To install only those:

```powershell
.venv\Scripts\python.exe -m pip install --require-hashes -r config\requirements.lock
.venv\Scripts\python.exe -m pip install --no-deps --no-build-isolation -e .
```

To renew it, with [uv](https://docs.astral.sh/uv/), and then run the tests:

```powershell
"setuptools>=69" | uv pip compile pyproject.toml - --extra dev --python-version 3.13 --python-platform windows --generate-hashes --no-annotate --upgrade --custom-compile-command "see README.md, Tests" -o config\requirements.lock
```
