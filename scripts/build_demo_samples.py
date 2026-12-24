"""Run the voiced example calls through the real service and save the results
that `sca demo` shows as samples. First run scripts/voice_demo_calls.ps1.

    .venv\\Scripts\\python.exe scripts\\build_demo_samples.py
"""

import json
import time

from sales_call_analysis.analyze import build_analyzer
from sales_call_analysis.cli import _transcriber
from sales_call_analysis.config import PROJECT_ROOT, Settings
from sales_call_analysis.demo.jobs import SAMPLES_DIR, result_of

TITLES = {
    "ready-to-start": "Priya, medical office",
    "still-comparing": "Tom, delivery company",
    "not-a-fit": "Elena, restaurant",
}

settings = Settings(hubspot_token="unused")
analyzer = build_analyzer(settings)
transcriber = _transcriber(settings, analyzer)
for name, title in TITLES.items():
    started = time.monotonic()
    transcript = transcriber.transcribe(PROJECT_ROOT / "calls" / "demo" / f"{name}.wav")
    analysis = analyzer.analyze(transcript.text)
    result = result_of(transcript, analysis, analyzer.name, time.monotonic() - started)
    sample = {"id": name, "title": title, "result": result}
    path = SAMPLES_DIR / f"{name}.json"
    path.write_text(
        json.dumps(sample, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"{path.name}: {analysis.close_likelihood}, {len(transcript.turns)} turns")
