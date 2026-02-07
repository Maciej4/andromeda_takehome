"""Audio utilities: loading, publishing, recording, transcription, TTS caching, and LLM judging."""

import asyncio
import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import openai
import soundfile as sf
from livekit import rtc

SAMPLE_RATE = 48000
NUM_CHANNELS = 1
FRAME_DURATION_MS = 20
SAMPLES_PER_FRAME = SAMPLE_RATE * FRAME_DURATION_MS // 1000

VAD_RMS_THRESHOLD = 650.0
VAD_HANGOVER_S = 0.25

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TTS_CACHE_DIR = PROJECT_ROOT / ".cache" / "tts"


@dataclass
class SpeechEvent:
    event: str   # "start" | "stop"
    t: float     # seconds since conversation t0


@dataclass
class ConversationResult:
    user_transcript: str
    agent_transcript: str
    events: list[SpeechEvent]
    user_publish_end_t: float
    condition: str

    @property
    def response_latency_s(self) -> Optional[float]:
        """Seconds from end of user audio publish to first agent speech.

        Returns None if the agent never spoke.
        """
        starts = [e.t for e in self.events if e.event == "start"]
        if not starts:
            return None
        return starts[0] - self.user_publish_end_t

    @property
    def agent_spoke(self) -> bool:
        return any(e.event == "start" for e in self.events)



def load_wav_48k_i16(path: str | Path) -> np.ndarray:
    """Load a wav file as mono int16 at 48 kHz."""
    from scipy.signal import resample_poly

    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        g = np.gcd(sr, SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // g, sr // g).astype(np.float32)
    return (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)


async def publish_audio(source: rtc.AudioSource, pcm_i16: np.ndarray) -> float:
    """Publish int16 PCM frames to a LiveKit audio source.

    Returns wall-clock time when user speech ends, before synthetic
    silence tail is sent for VAD turn-finalization.
    """
    user_audio_end_wall: float | None = None
    for buf in (pcm_i16, np.zeros(SAMPLE_RATE // 2, dtype=np.int16)):
        i = 0
        while i < len(buf):
            chunk = buf[i : i + SAMPLES_PER_FRAME]
            i += SAMPLES_PER_FRAME
            if len(chunk) < SAMPLES_PER_FRAME:
                chunk = np.pad(chunk, (0, SAMPLES_PER_FRAME - len(chunk)))
            await source.capture_frame(
                rtc.AudioFrame(
                    data=chunk.tobytes(),
                    sample_rate=SAMPLE_RATE,
                    num_channels=NUM_CHANNELS,
                    samples_per_channel=SAMPLES_PER_FRAME,
                )
            )
        if user_audio_end_wall is None:
            user_audio_end_wall = time.perf_counter()

    if user_audio_end_wall is None:
        user_audio_end_wall = time.perf_counter()
    return user_audio_end_wall


def _rms_i16(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(x.astype(np.float32) ** 2)))


async def record_agent_audio(
    room: rtc.Room,
    t0: float,
    events: list[SpeechEvent],
    agent_identity: str = "agent",
) -> tuple[np.ndarray, int]:
    """Record all audio from the agent track until the room disconnects.

    Populates *events* in-place with RMS-based speech start/stop events.
    Returns (pcm_i16, sample_rate).
    """
    track = await _wait_for_audio_track(room, agent_identity)
    stream = rtc.AudioStream(track)

    chunks: list[np.ndarray] = []
    sr = SAMPLE_RATE
    last_voiced_t = -1e9
    speaking = False

    async for ev in stream:
        fr = ev.frame
        sr = fr.sample_rate
        data = np.frombuffer(fr.data, dtype=np.int16).copy()
        chunks.append(data)

        t = time.perf_counter() - t0
        rms = _rms_i16(data)
        if rms >= VAD_RMS_THRESHOLD:
            last_voiced_t = t
            if not speaking:
                speaking = True
                events.append(SpeechEvent("start", t))
        elif speaking and (t - last_voiced_t) >= VAD_HANGOVER_S:
            speaking = False
            events.append(SpeechEvent("stop", t))

    pcm = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int16)
    return pcm, sr


async def _wait_for_audio_track(
    room: rtc.Room, identity: str, timeout_s: float = 15.0
) -> rtc.Track:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        p = room.remote_participants.get(identity)
        if p:
            for pub in p.track_publications.values():
                if pub.track and pub.track.kind == rtc.TrackKind.KIND_AUDIO:
                    return pub.track
        await asyncio.sleep(0.05)
    raise RuntimeError(f"Timed out waiting for audio track from {identity}")


_whisper_model = None


def transcribe(wav_path: Path) -> str:
    """Transcribe a wav file to text using faster-whisper (cached model)."""
    global _whisper_model
    if _whisper_model is None:
        from faster_whisper import WhisperModel
        _whisper_model = WhisperModel("base", device="cpu", compute_type="int8")

    segments, _ = _whisper_model.transcribe(
        str(wav_path), language="en", word_timestamps=False, vad_filter=False
    )
    return " ".join(seg.text for seg in segments).strip()


def generate_tts(
    text: str,
    voice: str = "af_heart",
    speed: float = 1.0,
    lang: str = "a",
) -> Path:
    """Generate a resident wav from text via Kokoro TTS.

    Results are cached by content hash in .cache/tts/.  If the file already
    exists it is returned immediately without loading Kokoro.
    """
    TTS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_key = hashlib.sha256(
        f"{text}|{voice}|{speed}|{lang}".encode()
    ).hexdigest()[:16]
    cached = TTS_CACHE_DIR / f"{cache_key}.wav"
    if cached.exists():
        return cached

    from kokoro import KPipeline
    pipeline = KPipeline(lang_code=lang)
    chunks = []
    for _, _, audio in pipeline(text, voice=voice, speed=speed, split_pattern=r"\n+"):
        chunks.append(audio)
    if not chunks:
        raise RuntimeError(f"Kokoro produced no audio for: {text!r}")

    audio_arr = np.concatenate(chunks).astype("float32")
    sf.write(str(cached), audio_arr, 24000)
    return cached


def llm_judge(question: str, transcript: str, model: str = "gpt-4o-mini") -> bool:
    """Ask a yes/no question about a conversation transcript via OpenAI.

    Returns True if the model answers 'yes'.
    """
    client = openai.OpenAI()
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an evaluation judge for a voice assistant conversation. "
                    "Answer the following question about the transcript with ONLY "
                    "'yes' or 'no'. No explanation."
                ),
            },
            {
                "role": "user",
                "content": f"Transcript:\n{transcript}\n\nQuestion: {question}",
            },
        ],
        max_tokens=3,
        temperature=0.0,
    )
    answer = resp.choices[0].message.content.strip().lower()
    return answer.startswith("yes")
