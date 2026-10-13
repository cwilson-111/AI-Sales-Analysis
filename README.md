# AI Sales Call Analysis

Analyzes the call recordings already in HubSpot and writes the results back
to HubSpot, where reps and managers already work.

For every completed, recorded call it:

1. downloads the recording (deleted again right after transcription),
2. transcribes it with Whisper on this PC's GPU (faster-whisper; CPU if the GPU isn't usable),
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
ollama pull qwen2.5:7b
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
| `SCA_OLLAMA_MODEL` | `qwen2.5:7b` | any Ollama chat model |
| `SCA_OPENAI_MODEL` | `gpt-5-mini` | with `SCA_OPENAI_API_KEY` or `OPENAI_API_KEY` |
| `SCA_WHISPER_MODEL` | `small` | `tiny` … `large-v3`: bigger is more accurate and slower |
| `SCA_POLL_INTERVAL_SECONDS` | `300` | |
| `SCA_LOOKBACK_DAYS` | `30` | |
| `SCA_MIN_CALL_SECONDS` | `30` | |
| `SCA_CREATE_NOTE` / `SCA_UPDATE_DEALS` | `true` | turn off the timeline note or the deal update |

## Data and privacy

Recordings are deleted right after transcription. Transcripts and analyses are
kept in `%LOCALAPPDATA%\SalesCallAnalysis\jobs.sqlite3` so retries don't
repeat work; they contain what customers said on the phone, so treat that
folder like the CRM itself. With `SCA_ANALYZER=ollama` nothing leaves this PC
except the results written to HubSpot; with `openai`, transcripts are sent to OpenAI.

The HubSpot token is sent only to HubSpot's own hosts. Recordings stored by
another dialer (Aircall, Twilio, …) are downloaded without it.

## Tests

```powershell
.venv\Scripts\python.exe -m pip install -e ".[dev]"
.venv\Scripts\python.exe -m pytest
.venv\Scripts\ruff.exe check src tests
.venv\Scripts\mypy.exe
```
