import ollama

def analyze_call(transcript):

    prompt = f"""
    Analyze this sales call transcript.

    Provide:
    - Summary
    - Customer interest level
    - Objections
    - Likelihood of closing

    Transcript:
    {transcript}
    """

    response = ollama.chat(
        model="llama3",
        messages=[{"role": "user", "content": prompt}]
    )

    return response["message"]["content"]