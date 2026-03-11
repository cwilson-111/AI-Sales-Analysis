import ollama
import json

def analyze_call(transcript):
    prompt = prompt = f"""
Analyze this sales call transcript.

Return your response as JSON EXACTLY like this:
{{
    "summary": "...",
    "customer_interest": "...",
    "objections": "...",
    "likelihood_of_closing": NUMBER  # ONLY a number 0-100, no text like high/medium
}}

Important:
- Do NOT use words like high, low, medium.
- The likelihood_of_closing must be a numeric value between 0 and 100.
- Respond ONLY in JSON format.

Transcript:
{transcript}
"""

    response = ollama.chat(
        model="llama3",
        messages=[{"role": "user", "content": prompt}]
    )

    return response["message"]["content"]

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
        # fallback: try regex
        import re
        match = re.search(r'(\d{1,3})\s*%', analysis_text)
        if match:
            return int(match.group(1)) / 100
    return None