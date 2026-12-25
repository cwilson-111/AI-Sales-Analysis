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

**P1-1. Is the close likelihood any good?** 🔄 (harness and synthetic pilot 2026-11-19, d9862ab; real-outcome run not done)
- The same enrolled-customer call scored 70 on one run and 85 on another with
  qwen2.5:7b, so the number isn't reliable yet.
- Plan: pull calls whose deals are now closed won or lost, score them with
  qwen2.5:7b, a larger local model that fits 12 GB, and gpt-5-mini, and compare
  each against the real outcomes (how well it ranks wins above losses, and
  whether 80 means about 80%). Pick the default from the results; tune the prompt.
- Done: `sca eval` (README, "Evaluation"). Runs any `ollama:`/`openai:` model
  over calls with known outcomes, several times each, keeps every raw answer,
  and reports AUC with a bootstrap CI, Brier, ECE with a reliability table,
  run-to-run consistency, failures and latency next to three baselines.
- Pilot, 2026-11-19, on the dev Mac (M2, 8 GB), public synthetic data:
  100 phone calls (50 won / 50 lost) from
  `DeepMostInnovations/saas-sales-conversations` (Parquet revision
  `2c34b1b27c1a`, seed 2026), plain Whisper-style transcripts, prompt
  `e6200e1e088d`, 3 runs per call, Ollama 0.40.15. Raw results:
  `eval-results\saas-phone_call-plain-seed2026\` (not in git).

  | Scorer | n | Runs | AUC [95% CI] | Brier [95% CI] | ECE | Failed | Retried | Latency median / p95 (s) |
  |---|---|---|---|---|---|---|---|---|
  | ollama:llama3.2 (3.2B Q4_K_M, `a80c4f17acd5`) | 100 | 3 | 0.73 [0.64, 0.82] | 0.218 [0.186, 0.250] | 0.129 | 0.0% | 0.0% | 13.5 / 17.5 |
  | Baseline: always 0.50 (base rate) | 100 | - | 0.50 | 0.250 | 0.000 | — | — | — |
  | Baseline: transcript length (words) | 100 | - | 0.59 [0.48, 0.70] | — | — | — | — | — |
  | Baseline: keyword count | 100 | - | 0.57 [0.46, 0.67] | — | — | — | — | — |

  | Model | Calls | Close SD, mean | Close max−min, mean / max | Close changed | Sentiment changed | Any answer text changed |
  |---|---|---|---|---|---|---|
  | ollama:llama3.2 | 100 | 0.0 | 0.0 / 0 | 0% | 0% | 1% (1 call) |

  | Predicted close | 30-40 | 40-50 | 60-70 | 80-90 | 90-100 |
  |---|---|---|---|---|---|
  | Calls | 8 | 28 | 29 | 26 | 9 |
  | Won | 25% | 21% | 62% | 58% | 100% |

  **These outcomes are synthetic**: GPT-4 wrote each conversation and its
  outcome together, so this AUC says whether a model picks up the signals the
  generator wrote in, not whether it predicts real deals.
- What it shows: llama3.2 ranks won above lost calls better than chance and
  than the length and keyword baselines (single-run AUC is the same, 0.73),
  but the length baseline's CI overlaps its lower end. It only ever answers
  30, 40, 60, 80 or 90, and the numbers aren't probabilities: calls it puts
  at 80 were won 58% of the time, at 40 only 21%. No invalid answers in 300 runs.
- Temperature 0 is not bit-for-bit deterministic, and the cause here is
  Ollama's prompt cache: Ollama 0.40 keeps whole prompts cached (even after a
  different call in between), so runs 2 and 3 of a call reuse 573 of its 574
  prompt tokens from run 1 and compute only the last one, presumably in a
  different batch shape than run 1's full prompt, so the floating-point sums
  differ slightly. One call of 100 got different objections/next-steps wording
  (same scores) on runs 2-3 than on run 1. Re-running it after unloading the
  model reproduced run 1 exactly; re-running with the cache reproduced runs
  2-3 exactly. So each answer is reproducible given the cache state, and with
  llama3.2 the effect is rare and small. Whether this explains the 70-vs-85
  qwen2.5:7b call is not tested: `sca analyze-file` also re-transcribes, and
  faster-whisper's default temperature fallback (0.0, then 0.2 … 1.0 when a
  segment looks bad) samples, so the transcript itself can differ between runs.
- qwen2.5:7b could not be measured on this Mac: loaded at the 8192-token
  window the analyzer asks for it takes 5.7 GB (20% on the CPU) and the
  machine swaps. In two timing attempts the first run took 374 s and 239 s
  (model load included) and the next run was still unfinished after more
  than 5 minutes each time (llama3.2: 13.5 s). Its pilot belongs on the RTX
  5070 PC.
- Windows PC, 2026-12-24 (RTX 5070, Ollama 0.40.25): 100 public synthetic phone
  calls (50 won / 50 lost, seed 2026, Parquet revision `5ac9df0bebb7`, prompt
  `e6200e1e088d`), 3 runs each, 1,800 runs, none failed. The Mac pilot used an
  earlier dataset revision, so its row isn't a strict like-for-like.

  | Model | Transcripts | AUC [95% CI] | Brier | ECE | Close changed between runs | Median (s) |
  |---|---|---|---|---|---|---|
  | qwen2.5:7b (service default) | plain | 0.77 [0.68, 0.85] | 0.239 | 0.160 | 20% | 1.2 |
  | llama3.2 (3B) | plain | 0.70 [0.61, 0.80] | 0.227 | 0.135 | 12% | 0.7 |
  | qwen2.5:14b | plain | 0.80 [0.71, 0.87] | 0.218 | 0.141 | 19% | 2.5 |
  | qwen2.5:7b | labelled | 0.66 [0.57, 0.74] | 0.262 | 0.177 | 11% | 1.2 |
  | llama3.2 (3B) | labelled | 0.71 [0.62, 0.80] | 0.219 | 0.106 | 6% | 0.7 |
  | qwen2.5:14b | labelled | 0.85 [0.78, 0.92] | 0.205 | 0.200 | 11% | 2.6 |

  Paired differences in AUC on the same calls (stratified bootstrap, 4000
  resamples, not corrected for making nine comparisons):

  | Comparison | Difference [95% CI] |
  |---|---|
  | 14b − 7b, plain | +0.03 [−0.07, 0.12] |
  | 14b − llama3.2, plain | +0.09 [−0.03, 0.21] |
  | 14b − 7b, labelled | +0.19 [0.12, 0.27] |
  | 7b labelled − 7b plain | −0.11 [−0.19, −0.02] |
  | 14b labelled − 14b plain | +0.06 [−0.01, 0.14] |

- What it shows: on plain transcripts, which is what the service has today, no
  model is measurably better than another.
  Labels made 7b worse; with labels 14b clearly beats 7b. No score is a
  probability: 7b gave 83 of 100 plain calls a 30-50, and its 40-50 group was
  won 72% of the time.
- 7b changed its close likelihood on 20 of 100 identical plain transcripts, by
  up to 20 points. Most changes were between run 1 and run 2 (18 calls; 5
  between runs 2 and 3), which fits the prompt-cache effect above. So the model
  alone can cause a 70-vs-85 kind of gap, though that call wasn't re-tested.
- Next: export closed won/lost deals' call transcripts to
  `eval-data\deals.jsonl` (format in the README) and run `sca eval run --file
  eval-data\deals.jsonl` with 7b and 14b, plus gpt-5-mini once P0-3 is fixed.
- Verify: a results table in this file from real closed deals, with the model,
  number of calls, and scores.

**P1-2. Speaker labels** ✅ (2026-12-24; not yet on real calls with known speakers)
- Transcripts have no speakers, so the model has to guess who raised an
  objection. Add diarization (who spoke when) and label rep and customer.
- Verify: on the sample call, objections are attributed to the customer only;
  compare P1-1's scores with and without labels.
- 2026-12-24: compared on synthetic calls with perfect labels (P1-1). Labels
  hurt qwen2.5:7b and may help qwen2.5:14b, so both changed together.
- Done: `speakers.py`. sherpa-onnx cuts the call into stretches of one voice and
  fingerprints them; our own two-means sorts them (the library's grouping got
  only 78% of the speech right on similar voices); the language model names the
  rep. The default model is now qwen2.5:14b.
- Voices, measured as share of speech given to the right person: 28 mock calls
  of real people (LibriSpeech dev-clean-2, phone band), 24 of them pairs with
  the closest pitch available: 92-100%. The grouping was tuned on 12 of those;
  the 12 others scored 93-100%. One-person recordings: 3 of 4 recognized.
- Whole chain on the 100 synthetic calls, voiced with two Windows voices (one
  male, one female, so easy to tell apart), one run each:

  | Setup, starting from audio | AUC [95% CI] | Rep named correctly |
  |---|---|---|
  | qwen2.5:7b, plain (old default) | 0.72 [0.62, 0.80] | - |
  | qwen2.5:7b, labelled | 0.69 [0.61, 0.77] | 64 of 100 |
  | qwen2.5:14b, plain | 0.80 [0.72, 0.88] | - |
  | **qwen2.5:14b, labelled (default)** | **0.83 [0.75, 0.90]** | 100 of 100 |

  Paired AUC differences: 14b labelled − 7b plain +0.12 [0.02, 0.21]; 14b plain
  − 7b plain +0.09 [0.00, 0.18]; 14b labelled − 14b plain +0.03 [−0.04, 0.10].
- Whisper's silence filter dropped up to 90% of the words of some voiced calls at
  its default setting, so it's now 0.2 instead of 0.5. The real sample call came
  out the same either way (1,616 and 1,618 words), so this may only matter for
  computer voices.
- Real sample call (13.7 min): transcribed and labelled in 99 s, 37 turns, GPU at
  11.5 of 12.2 GB. A call long enough to need a 16k window won't fit and will be
  slower. Not checked: whether its labels and objections are right (needs
  someone to listen).
- The 70-vs-85 question: one unchanged transcript of that call scored 70 on the
  first run and 85 on the next two with qwen2.5:14b. So the model alone causes
  it, and a retry can change the score.
- ✅ Steadier score (2026-12-24, `scoring.py`): a second, short request asks only
  for the close likelihood, and the score is the average over the digits the
  model was weighing (its token probabilities). Method chosen on the 100 labelled
  synthetic calls above, checked on 100 others; qwen2.5:14b, each scored twice:

  | Calls | Old AUC | New AUC | Difference [95% CI] | New score moved between runs |
  |---|---|---|---|---|
  | 100 used to choose it | 0.86 | 0.84 | −0.02 [−0.07, 0.03] | 8 calls, by 1 point |
  | 100 unused | 0.73 | 0.82 | +0.08 [0.01, 0.16] | 10 calls, by 1 point |
  | All 200 | 0.80 | 0.83 | +0.04 [−0.01, 0.08] | 18 calls, by 1 point |

  Old = the model's own answer, first run. The sample call above: 79 four times,
  the first straight after a model reload. ECE is no better (0.17), so it's still
  not a percentage. Not repeated from audio, or with other models.
  A one-digit rating with a written scale was also tried and ranked slightly
  worse (0.82 against 0.84 on the first 100).

**P1-3. Whisper model size** ⬜
- `small` is the default. Compare `medium` and `large-v3` on a few real calls
  for names, prices and product terms, and how long each takes.
- Verify: chosen size and timings recorded here.

**P1-4. Transcript retention** ✅ (2026-12-24)
- Transcripts (customer PII) stay in `jobs.sqlite3` indefinitely. Add a
  setting to delete them N days after a call is done.
- Verify: a test that a finished job's transcript is gone after N days and a
  pending job's is kept.
- Done: `SCA_TRANSCRIPT_DAYS`, off by default because P1-1 may want the
  transcripts. Tests cover finished and pending calls, HubSpot being down, and
  that the text is gone from the database files, not just hidden. The analysis,
  whose summary can also name customers, is kept.

**P1-5. CI on GitHub** (written, not yet run on GitHub)
- `.github/workflows/tests.yml`: ruff, mypy and pytest on Windows, from the lock file.
- Verify: green run on a push; a deliberately failing test turns it red.

**P1-6. Hash-locked dependencies** ✅
- Done: `config/requirements.lock`. A fresh venv installed with `--require-hashes`
  passes all 112 tests; a changed hash is refused.
- Pin every dependency with hashes (as Storage Scanner does), so an install
  can't silently pick up a changed package. Keep the `av<16` pin until
  faster-whisper supports PyAV 16+.
- Verify: a fresh venv installs with `--require-hashes`; tests pass.

## P2: later

**P2-0. Demo page** ✅ (2026-12-24)
- `sca demo`: drop in a recording, see the result, no HubSpot needed. Checked in
  Chrome (desktop and phone width) with a made-up call, a file that isn't audio,
  and the 13.7-minute sample call (97 s).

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
