"""Pytest fixtures: agent subprocess management and single-turn conversation runner."""

import asyncio
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import pytest
import pytest_asyncio
import soundfile as sf
from dotenv import load_dotenv
from livekit import api, rtc

from tests.audio import (
    SAMPLE_RATE,
    NUM_CHANNELS,
    ConversationResult,
    SpeechEvent,
    load_wav_48k_i16,
    publish_audio,
    record_agent_audio,
    transcribe,
)

load_dotenv()

SILENCE_STOP_S = 2.0
HARD_CAP_AFTER_USER_S = 15.0

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _make_token(identity: str, room_name: str) -> str:
    return (
        api.AccessToken(os.environ["LIVEKIT_API_KEY"], os.environ["LIVEKIT_API_SECRET"])
        .with_identity(identity)
        .with_name(identity)
        .with_grants(
            api.VideoGrants(
                room_join=True, room=room_name, can_publish=True, can_subscribe=True
            )
        )
        .to_jwt()
    )


def _assert_agent_still_running(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        raise AssertionError(f"Agent exited early (code {proc.returncode}).")


async def _wait_for_participant(
    room: rtc.Room, identity: str, timeout_s: float = 20.0
) -> None:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        if room.remote_participants.get(identity):
            return
        await asyncio.sleep(0.05)
    raise RuntimeError(f"Timed out waiting for participant {identity!r}")


@pytest.fixture
def room_name():
    """Unique room name per test to ensure a fresh agent context."""
    return f"test-{uuid.uuid4().hex[:8]}"


@pytest.fixture
def agent_process(room_name):
    """Launch abi_agent.py for a single test.

    Each test gets its own room and agent process so that conversation
    context from one test cannot leak into the next.
    """
    env = {
        **os.environ,
        "LIVEKIT_ROOM": room_name,
        "LIVEKIT_AGENT_IDENTITY": "agent",
        "LIVEKIT_USER_IDENTITY": "user",
    }
    proc = subprocess.Popen(
        [sys.executable, str(PROJECT_ROOT / "abi_agent.py")],
        env=env,
        stdout=None,
        stderr=None,
    )
    # Give the process a short window to crash fast on invalid config.
    time.sleep(0.5)
    _assert_agent_still_running(proc)
    yield proc
    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()


@pytest.fixture
def output_dir(room_name):
    d = PROJECT_ROOT / "outputs" / room_name
    d.mkdir(parents=True, exist_ok=True)
    return d


@pytest_asyncio.fixture
async def run_conversation(agent_process, room_name, output_dir):
    """Factory fixture: run a single-turn conversation and return a
    ConversationResult with transcripts, speech events, and timing."""

    async def _run(wav_path: str | Path, condition: str) -> ConversationResult:
        pcm_user = load_wav_48k_i16(wav_path)

        room = rtc.Room()
        token = _make_token("user", room_name)
        source = rtc.AudioSource(SAMPLE_RATE, NUM_CHANNELS, queue_size_ms=60)
        local_track = rtc.LocalAudioTrack.create_audio_track("wav", source)

        t0 = time.perf_counter()
        events: list[SpeechEvent] = []
        recorder: asyncio.Task | None = None

        try:
            await room.connect(
                os.environ["LIVEKIT_URL"], token, rtc.RoomOptions(auto_subscribe=True)
            )
            await _wait_for_participant(room, "agent")
            await room.local_participant.publish_track(
                local_track,
                rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE),
            )

            recorder = asyncio.create_task(record_agent_audio(room, t0, events))

            user_end_wall = await publish_audio(source, pcm_user)
            user_end_t = user_end_wall - t0

            # Wait for agent to finish speaking
            while True:
                await asyncio.sleep(0.05)
                now = time.perf_counter()
                speaking = events and events[-1].event == "start"
                last_voiced_wall = (
                    t0 + events[-1].t if events else user_end_wall
                )
                last_activity = max(user_end_wall, last_voiced_wall)
                silent = (not speaking) and (now - last_activity) >= SILENCE_STOP_S
                if silent or (now - user_end_wall) >= HARD_CAP_AFTER_USER_S:
                    break

        finally:
            await room.disconnect()

        # Collect recorded audio
        if recorder is None:
            raise RuntimeError("Agent recorder task was not started")
        agent_pcm, agent_sr = await recorder

        # Resample agent audio to 48 kHz if needed
        if agent_sr != SAMPLE_RATE and agent_pcm.size > 0:
            from scipy.signal import resample_poly
            a = agent_pcm.astype(np.float32) / 32767.0
            g = np.gcd(agent_sr, SAMPLE_RATE)
            a = resample_poly(a, SAMPLE_RATE // g, agent_sr // g).astype(np.float32)
            agent_pcm = (np.clip(a, -1, 1) * 32767).astype(np.int16)

        cond_dir = output_dir / condition
        cond_dir.mkdir(parents=True, exist_ok=True)
        user_wav = cond_dir / "user.wav"
        agent_wav = cond_dir / "agent.wav"
        input_wav = cond_dir / "input.wav"
        sf.write(str(user_wav), pcm_user, SAMPLE_RATE, subtype="PCM_16")
        sf.write(str(agent_wav), agent_pcm, SAMPLE_RATE, subtype="PCM_16")
        shutil.copy2(str(wav_path), str(input_wav))

        # Transcribe both sides
        user_text = transcribe(user_wav)
        agent_text = transcribe(agent_wav)

        # Save transcript artifact
        (cond_dir / "transcript.json").write_text(json.dumps({
            "user": user_text, "agent": agent_text,
        }, indent=2))

        return ConversationResult(
            user_transcript=user_text,
            agent_transcript=agent_text,
            events=events,
            user_publish_end_t=user_end_t,
            condition=condition,
        )

    return _run
