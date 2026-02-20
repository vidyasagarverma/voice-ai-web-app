# main.py
import time
import torch

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path

from utils_audio import webm_to_wav_bytes
from stt import transcribe_wav_bytes
from llm import answer_question
from tts import tts_mp3_bytes
from imggen import generate_image_png_base64


app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/", response_class=HTMLResponse)
def home():
    return Path("index.html").read_text(encoding="utf-8")


@app.post("/ask")
async def ask(audio: UploadFile = File(...)):
    t0 = time.perf_counter()

    def stamp(name: str):
        # GPU ops are async; synchronize to get accurate timings
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return (name, round(time.perf_counter() - t0, 3))

    webm = await audio.read()
    marks = [stamp("received_audio")]

    # 1) webm -> wav
    try:
        wav_bytes = webm_to_wav_bytes(webm)
    except Exception as e:
        return JSONResponse({"error": "ffmpeg conversion failed", "details": str(e)}, status_code=400)
    marks.append(stamp("ffmpeg_done"))

    # 2) STT
    try:
        transcript = transcribe_wav_bytes(wav_bytes)
    except Exception as e:
        return JSONResponse({"error": "transcription failed", "details": str(e)}, status_code=500)
    marks.append(stamp("stt_done"))

    if not transcript:
        return JSONResponse({"error": "Could not transcribe audio."}, status_code=400)

    # 3) LLM
    try:
        answer = answer_question(transcript)
    except Exception as e:
        return JSONResponse({"error": "LLM generation failed", "details": str(e)}, status_code=500)
    marks.append(stamp("llm_done"))

    # 4) TTS  ✅ FIXED
    try:
        tts_text = " ".join(answer.split())   # clean newlines etc.
        mp3 = await tts_mp3_bytes(tts_text)   # ✅ pass text, not function
    except Exception as e:
        return JSONResponse({"error": "TTS failed", "details": str(e)}, status_code=500)
    marks.append(stamp("tts_done"))

    # 5) Image (best effort)
    image_b64 = None
    try:
        image_b64 = generate_image_png_base64(transcript, answer)
    except Exception:
        image_b64 = None
    marks.append(stamp("image_done"))

    print("TIMINGS:", marks)

    return {
        "transcript": transcript,
        "answer": answer,
        "audio_mp3_hex": mp3.hex(),
        "image_png_base64": image_b64,
        "timings": marks,
        "cuda": torch.cuda.is_available(),
    }