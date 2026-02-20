# tts.py
EDGE_TTS_VOICE = "en-US-JennyNeural"

def _clean_text(text: str) -> str:
    # Remove weird whitespace/newlines that can confuse TTS
    return " ".join(text.split()).strip()

def _chunk_text(text: str, max_len: int = 450) -> list[str]:
    """
    Split text into chunks that edge-tts handles reliably.
    We prefer splitting at sentence boundaries.
    """
    text = _clean_text(text)
    if not text:
        return []

    chunks = []
    while len(text) > max_len:
        # try to cut at the last sentence end within max_len
        cut = max(text.rfind(". ", 0, max_len),
                  text.rfind("? ", 0, max_len),
                  text.rfind("! ", 0, max_len))
        if cut == -1:
            # fallback: split at last space
            cut = text.rfind(" ", 0, max_len)
        if cut == -1:
            cut = max_len

        chunk = text[:cut+1].strip()
        if chunk:
            chunks.append(chunk)
        text = text[cut+1:].strip()

    if text:
        chunks.append(text)

    return chunks


async def tts_mp3_bytes(text: str) -> bytes:
    import edge_tts

    parts = _chunk_text(text, max_len=450)
    if not parts:
        return b""

    mp3_all = b""
    for part in parts:
        communicate = edge_tts.Communicate(part, voice=EDGE_TTS_VOICE)
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                mp3_all += chunk["data"]

    return mp3_all