import os

# Path to the folder containing ffmpeg.exe
ffmpeg_path = r"C:\Users\<user>\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-8.0.1-full_build\bin"

# Add it to PATH so Whisper can find FFmpeg
os.environ["PATH"] += os.pathsep + ffmpeg_path

import whisper

model = whisper.load_model("base")

def transcribe_call(file_path):
    result = model.transcribe(file_path)
    return result["text"]

transcript = transcribe_call(r"Sales Call Analysis\sales_call.mp3")
print(transcript)
