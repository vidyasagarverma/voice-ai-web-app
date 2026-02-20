import os
import tempfile
from faster_whisper import WhisperModel

WHISPER_SIZE = "small"

# Force CPU to avoid: cublas64_12.dll error
_whisper = WhisperModel(WHISPER_SIZE, device="cpu", compute_type="int8")

def transcribe_wav_bytes(wav_bytes: bytes) -> str:
    # Windows-safe temp file handling
    tmp_path = None
    try:
        fd, tmp_path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)

        with open(tmp_path, "wb") as f:
            f.write(wav_bytes)

        segments, _info = _whisper.transcribe(tmp_path)
        return " ".join([s.text.strip() for s in segments]).strip()
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except:
                pass