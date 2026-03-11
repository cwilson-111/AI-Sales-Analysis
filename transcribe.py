import os
import whisper

# ====== CONFIG ======
# Path to the folder containing ffmpeg.exe
ffmpeg_path = r"C:\Users\<user>\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-8.0.1-full_build\bin"

# Add FFmpeg to PATH so Whisper can find it
os.environ["PATH"] += os.pathsep + ffmpeg_path

# Load Whisper model once (reused for all calls)
model = whisper.load_model("base")

# ====== FUNCTION ======
def transcribe_call(file_path):
    """
    Transcribe an audio file using Whisper.
    Returns the transcript as a string.
    """
    result = model.transcribe(file_path)
    return result["text"]