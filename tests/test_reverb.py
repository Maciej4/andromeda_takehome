"""Test response quality under reverberant acoustic conditions."""

import pytest

from tests.acoustic import process_wav, PRESETS
from tests.audio import generate_tts, llm_judge

RESIDENT_TEXT = "Good morning Abi, what do you have planned for us today?"

RESPONSE_LATENCY_THRESHOLD_S = 2.0


@pytest.fixture(scope="session", params=list(PRESETS.keys()))
def processed_wav(request, tmp_path_factory):
    """Generate resident audio via TTS, then apply each acoustic preset."""
    preset_name = request.param
    raw_wav = generate_tts(RESIDENT_TEXT)
    out_dir = tmp_path_factory.mktemp("reverb")
    out_path = out_dir / f"{preset_name}.wav"
    process_wav(raw_wav, preset_name, out_path)
    return preset_name, out_path


@pytest.mark.asyncio
async def test_reverb(processed_wav, run_conversation):
    """Verify the agent handles reverberant audio gracefully.

    For each room condition we check:
    1. The agent actually produced speech (non-empty response).
    2. Response latency is within threshold.
    3. The agent's response is either coherent and relevant, or a polite
       request for clarification (not a hallucinated non-sequitur).
    """
    condition, wav_path = processed_wav
    preset = PRESETS[condition]

    result = await run_conversation(wav_path, condition)

    # 1. Agent spoke
    assert result.agent_spoke, (
        f"[{condition}] Agent produced no speech.\n"
        f"  Room: {preset.label}\n"
        f"  User transcript: {result.user_transcript}"
    )

    # 2. Response latency
    latency = result.response_latency_s
    assert latency is not None, f"[{condition}] Could not compute response latency"
    print(f"[{condition}] Response latency: {latency:.2f}s")
    assert latency < RESPONSE_LATENCY_THRESHOLD_S, (
        f"[{condition}] Response latency {latency:.2f}s exceeds "
        f"{RESPONSE_LATENCY_THRESHOLD_S}s threshold.\n"
        f"  Room: {preset.label}"
    )

    # 3. Response relevance via LLM judge
    transcript = (
        f"User said: {result.user_transcript}\n"
        f"Agent responded: {result.agent_transcript}"
    )
    print(f"[{condition}] Transcript:\n{transcript}")

    is_coherent = llm_judge(
        "Is the agent's response either (a) a coherent and relevant reply to "
        "what the user said, or (b) a polite request for the user to repeat "
        "themselves? Answer 'yes' if either (a) or (b) is true. Answer 'no' otherwise.",
        transcript,
    )
    assert is_coherent, (
        f"[{condition}] Agent response was neither coherent nor a clarification "
        f"request.\n"
        f"  Room: {preset.label}\n"
        f"  Transcript:\n{transcript}"
    )
