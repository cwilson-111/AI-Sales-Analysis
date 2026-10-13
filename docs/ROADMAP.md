# Roadmap

Status per item: ✅ done · 🔄 in progress · ⬜ not started · ⏸ waiting on the owner.
Each item says how to check it's done. When one is finished, mark it, add
the date and commit, and write down what was actually observed.

## Done

**v0.2.0: HubSpot call-analysis service** ✅ (2026-10-12, 7b64687)
- Polls HubSpot for completed, recorded calls; faster-whisper on the GPU (CPU
  fallback); Ollama or OpenAI analysis validated against a schema; writes AI
  properties on the call, a timeline note on its contacts and deals, and close
  likelihood on its deals. SQLite job journal, retries, logon scheduled task.
- Verified: the 13.7-minute sample call transcribed and analyzed in ~46 s
  (Whisper `small` on the RTX 5070 + qwen2.5:7b). `sca setup` and
  `sca run --once` against a local fake HubSpot: note, deal and call writes
  correct, a silent recording skipped, a 10-second call filtered out, second
  pass a no-op. Scheduled task stays running when HubSpot is unreachable.
  24 tests; ruff and mypy (strict) clean.

## P0: before it's trusted with the real CRM

**P0-1. First run against the real HubSpot portal** ⏸
- Needs: a private app token in `config\.env`.
- The scopes in `config/.env.example` come from HubSpot's docs and haven't
  been confirmed against a real portal. Neither has the use of the `/crm/v3/`
  paths (HubSpot now documents date-versioned `/crm/objects/2026-09/` paths).
- Verify: `sca setup` creates both property groups with no 403. `sca run --once`
  on a handful of real calls: the AI fields show on the call record, the note on
  the contact's and deal's timelines, `AI close likelihood` on the deal.
  `sca status` shows them done.

**P0-2. Recording downloads from the dialer in use** ⏸
- Needs: which dialer records the calls (HubSpot calling, Aircall, Twilio, …).
- HubSpot-hosted recordings get the HubSpot token; others are fetched without
  credentials. A dialer whose URLs need its own login fails with an HTTP 401/403
  and would need its credentials added.
- Verify: P0-1's calls download. If a dialer needs credentials, add them and
  test against a real recording from it.

**P0-3. Hosted model (OpenAI) live** ⏸
- Needs: `OPENAI_API_KEY` without the doubled `sk-sk-` prefix, and credits on
  the account (the last request got `insufficient_quota`).
- Verify: `SCA_ANALYZER=openai sca analyze-file calls\sales_call.mp3` returns
  a valid analysis.

**P0-4. Run it for a week** ⬜
- Install the scheduled task (`scripts\install_task.ps1`) and leave it on.
- Verify: no stuck calls in `sca status`; `service.log` shows no repeating
  errors; every recorded call from the week has an `AI analysis status`.

## P1: quality and trust

**P1-1. Is the close likelihood any good?** ⬜
- The same enrolled-customer call scored 70 on one run and 85 on another with
  qwen2.5:7b, so the number isn't reliable yet.
- Plan: pull calls whose deals are now closed won or lost, score them with
  qwen2.5:7b, a larger local model that fits 12 GB, and gpt-5-mini, and compare
  each against the real outcomes (how well it ranks wins above losses, and
  whether 80 means about 80%). Pick the default from the results; tune the prompt.
- Verify: a results table in this file with the model, number of calls, and scores.

**P1-2. Speaker labels** ⬜
- Transcripts have no speakers, so the model has to guess who raised an
  objection. Add diarization (who spoke when) and label rep and customer.
- Verify: on the sample call, objections are attributed to the customer only;
  compare P1-1's scores with and without labels.

**P1-3. Whisper model size** ⬜
- `small` is the default. Compare `medium` and `large-v3` on a few real calls
  for names, prices and product terms, and how long each takes.
- Verify: chosen size and timings recorded here.

**P1-4. Transcript retention** ⬜
- Transcripts (customer PII) stay in `jobs.sqlite3` indefinitely. Add a
  setting to delete them N days after a call is done.
- Verify: a test that a finished job's transcript is gone after N days and a
  pending job's is kept.

**P1-5. CI on GitHub** ⬜
- No CI yet. Add a workflow for ruff, mypy and pytest on Windows.
- Verify: green run on a push; a deliberately failing test turns it red.

**P1-6. Hash-locked dependencies** ⬜
- Pin every dependency with hashes (as Storage Scanner does), so an install
  can't silently pick up a changed package. Keep the `av<16` pin until
  faster-whisper supports PyAV 16+.
- Verify: a fresh venv installs with `--require-hashes`; tests pass.

## P2: later

**P2-1. Reporting** ⬜
- Start with HubSpot's own reports on the AI properties (close likelihood by
  rep, common objections). Build a separate dashboard only if those fall short.

**P2-2. Always-on host** ⬜
- While this PC is off, no calls get analyzed. Options: a small always-on PC with
  a GPU, or a cloud VM (GPU costs money; CPU-only Whisper is slow).

**P2-3. Real deal predictor** ⬜
- Once P1-1 has labeled outcomes, train a model on them (the old prototype's
  predictor had 8 made-up sentences and was dropped).

**P2-4. Webhooks instead of polling** ⬜
- HubSpot can notify on new calls, but that needs a public HTTPS endpoint.
  Only worth it with P2-2.

**P2-5. Other CRMs** ⬜
- `hubspot.py` is the only CRM-specific module. Another CRM means a client with
  the same methods.
