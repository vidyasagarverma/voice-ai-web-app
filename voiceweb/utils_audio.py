import os
import tempfile
import subprocess

FFMPEG_PATH = r"C:\Users\Indiascope\Downloads\ai-voice-cloning-v2_0\ai-voice-cloning\ffmpeg.exe"

def webm_to_wav_bytes(webm_bytes: bytes) -> bytes:
    if not os.path.exists(FFMPEG_PATH):
        raise FileNotFoundError(f"ffmpeg.exe not found at: {FFMPEG_PATH}")

    with tempfile.TemporaryDirectory() as td:
        in_path = os.path.join(td, "in.webm")
        out_path = os.path.join(td, "out.wav")

        with open(in_path, "wb") as f:
            f.write(webm_bytes)

        try:
            subprocess.run(
                [FFMPEG_PATH, "-y", "-i", in_path, "-ac", "1", "-ar", "16000", out_path],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"ffmpeg failed: {e.stderr}") from e

        with open(out_path, "rb") as f:
            return f.read()