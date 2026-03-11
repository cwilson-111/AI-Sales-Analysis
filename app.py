import os
import csv
import re
import json
from transcribe import transcribe_call
from analyze_call import analyze_call
from deal_predictor import predict_deal

# ====== CONFIG ======
CALLS_FOLDER = r"Sales Call Analysis/calls"  # folder with all audio files
CSV_FILE = "call_analysis.csv"               # file to save results
SAVE_TO_CSV = True                            # toggle saving

# ====== FUNCTION: extract numeric % from LLM analysis ======
def extract_llm_probability(analysis_text):
    """
    Extract numeric likelihood_of_closing from JSON returned by LLM.
    Returns a float between 0 and 1.
    """
    try:
        data = json.loads(analysis_text)
        value = data.get("likelihood_of_closing")
        if value is not None:
            return float(value) / 100
    except json.JSONDecodeError:
        return None

# ====== CSV SETUP ======
if SAVE_TO_CSV:
    csv_file = open(CSV_FILE, "w", newline="", encoding="utf-8")
    writer = csv.writer(csv_file)
    writer.writerow(["File", "Transcript", "LLM Analysis", "LLM Deal Probability", "Predict Deal Probability"])

# ====== PROCESS FILES ======
audio_extensions = (".mp3", ".wav", ".m4a")  # supported formats

for file_name in os.listdir(CALLS_FOLDER):
    if file_name.lower().endswith(audio_extensions):
        file_path = os.path.join(CALLS_FOLDER, file_name)
        print(f"\n--- Processing: {file_name} ---\n")

        # 1️⃣ Transcribe audio
        transcript = transcribe_call(file_path)

        # 2️⃣ Analyze transcript with AI
        analysis = analyze_call(transcript)

        # 3️⃣ Predict deal probability (ML model)
        ml_probability = predict_deal(transcript)

        # 4️⃣ Extract numeric probability from LLM analysis
        llm_probability = extract_llm_probability(analysis)
        if llm_probability is None:
            # fallback if LLM failed to give a number
            llm_probability = ml_probability
        # After getting llm_probability and ml_probability
        if llm_probability is not None:
            hybrid_probability = (llm_probability + ml_probability) / 2
        else:
            hybrid_probability = ml_probability  # fallback if LLM didn't return a number

        # 5️⃣ Print results
        print("TRANSCRIPT:\n", transcript)
        print("\nLLM ANALYSIS:\n", analysis)
        print("\nLLM DEAL PROBABILITY:", llm_probability)
        print("PREDICT DEAL PROBABILITY:", ml_probability)
        print("HYBRID DEAL PROBABILITY:", hybrid_probability)

        # 6️⃣ Save to CSV if enabled
        if SAVE_TO_CSV:
            writer.writerow([file_name, transcript, analysis, llm_probability, ml_probability, hybrid_probability])

# ====== CLOSE CSV ======
if SAVE_TO_CSV:
    csv_file.close()
    print(f"\n✅ All results saved to {CSV_FILE}")