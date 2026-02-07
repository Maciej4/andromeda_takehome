# Abi Voice Agent Test Suite

Pytest-based tests for the Abi voice agent running on LiveKit with OpenAI Realtime.

## Running

```bash
cp .env.example .env   # fill in LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET, OPENAI_API_KEY
uv run pytest tests/ -v -s
```

## Files

| File | Description |
|---|---|
| `abi_agent.py` | Voice agent under test (LiveKit + OpenAI Realtime) |
| `tts_kokoro.py` | CLI to generate resident wav files from text via Kokoro TTS |
| `tests/audio.py` | Audio utilities: wav I/O, LiveKit publish/record, transcription, TTS cache, LLM judge |
| `tests/acoustic.py` | Room acoustic presets and pyroomacoustics simulation |
| `tests/conftest.py` | Pytest fixtures: agent subprocess lifecycle and conversation runner |
| `tests/test_reverb.py` | Test: response quality under clean vs reverberant conditions |
| `proposal.md` | Test strategy proposal |

## AI Use

I used OpenAI codex to write parts of this codebase.
