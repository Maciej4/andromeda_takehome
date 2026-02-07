# Part 1: Test Strategy for Abi Voice Conversations

## What Makes a Good Conversation in Aged Care?

Abi's mission is increasing joy and connection while reducing loneliness. As such, a good conversation is one where the resident feels heard, engaged, and respected while retaining safety and guardrails.

I'd group acceptance criteria into several broad categories:

- **Conversational quality and naturalness**: the core of what makes interaction with Abi feel like talking to someone who cares, not a machine. This includes turn-taking dynamics, active listening signals, context recall, and appropriate pacing. I'll go deeper in this area below because it's the most aged-care specific dimension and relevant to the migration to real-time voice models.

- **Safety and guardrails**: not giving medical advice, not validating delusions, and not leaking private information across residents. These are good candidantes for hard gates, where a single failure blocks deployment. Importantly, safety criteria must hold across all supported languages, since some LLMs and speech to speech models have weaker guardrails in non-English languages.

- **Accessibility**: handling hearing-impaired speech, adapting speaking rate and volume, using repair strategies (rephrasing, not just repeating) when comprehension fails.

- **Robustness and reliability**: graceful fallback to local models when API connectivity drops, handling network degradation, maintaining quality under differing acoustic conditions (background noise, reverb, distance). Most of these appear as conversation quality issues to the residents.

- **Multilingual support**: language detection, mid-conversation language switching (common when residents are emotional or fatigued), and quality parity across languages.

Each of these could be broken down into concrete criteria with thresholds. As mentioned, I'll do that for conversational quality below, but note that the same approach would apply to the others.

## Acceptance Critera: Conversational Quality

Here are some specific critera I would define for conversational quality. Some of these may improve with the migration to real-time voice models, but only testing actually ensures that this is actually the case.

### 1. Response Latency

- **What**: Time from end of resident's utterance to start of Abi's speech.

- **Threshold**: 95th percentile under 2s (or whatever the target latency is). I assume that latency is one of the driving factors for the switch to the real-time model, so these should be tighter than the old STT to LLM to TTS pipeline.

- **How to measure**: STT with word-level timestamps run individually different audio streams (not on the room audio). Mark the last word boundary of each resident turn and the first word boundary of Abi's subsequent turn. The delta is response latency.

- **Regression test**: fixed resident audio, fixed acoustic conditions. Assert 95th percentile latency is within threshold. If a code change increases latency, the test fails. Deterministic (exact same input every run; want to avoid flaky tests here).

- **Important nuance**: After emotionally heavy utterances (grief, distress), a brief pause (<5s) before responding feels more human than an instant reply (maybe LLM as a judge to allow for longer pauses? or having tests with emotional content have desired pause ranges?).

### 2. Context Recall

- **What**: Abi remembers and appropriately references information shared earlier in the conversation (short-term) and from prior sessions (long-term, if resident profiles are available).

- **Threshold**: When asked about a topic discussed earlier, Abi's response includes accurate information from the prior exchange. Evaluated by LLM judge.

- **How to measure**: Test flow includes a factual statement early in conversation ("My grandson Tom visited yesterday"), then a probe later ("Tell me about my family"). LLM judge evaluates whether Abi's response includes the relevant information.

- **Regression test**: fixed conversation flow with fact injection and later probe. Assert recall accuracy.

- **Acceptance test (longer-form)**: inject a fact, then have 5–10 minutes of unrelated free-form conversation (simulated resident driven by LLM with instructions not to mention the fact), then probe. This tests whether context is maintained over realistic conversation lengths. Better suited for nightly / release candidate runs due to duration and API cost.

### 3. Graceful Degradation Under Acoustic Stress

*I'll be testing this criterion in the Part 2 implementation.*

- **What**: As acoustic conditions worsen (more reverb, more noise, greater distance, background conversations), conversation quality degrades predictably rather than catastrophically. There's a characterizable envelope within which Abi functions well.

- **Threshold**: In moderate acoustic stress (e.g., reverberant room at 1m), Abi maintains conversational coherence or appropriately requests clarification. Quality metrics (latency, coherence, repair rate) degrade gradually, not cliff-edge.

- **How to measure**: Run the same conversation flow under multiple acoustic conditions (parameterized via pyroomacoustics). Compare latency, coherence scores, and hallucination rate across conditions. Plot the degradation curve.

- **Regression test**: one "stressed" condition (e.g., reverberant room at 1m), assert baseline metrics are maintained. 

- **Acceptance test**: sweep across conditions, characterize the full degradation curve.

## Test System Design

### How a Test Runs

The system under test (Abi's voice agent) joins a LiveKit room. The test framework also joins the same room as a simulated resident. They have a conversation. We record everything and evaluate it.

**The simulated resident** is a lightweight LiveKit client, intentionally not a voice agent. It follows a predefined conversation flow: for each turn, it plays a pre-generated audio clip (TTS output, optionally processed through pyroomacoustics for room effects). Between turns, it listens to Abi's response via STT to know when Abi has finished speaking and, for free-response turns in acceptance tests, to feed the transcript into an LLM that generates the next resident utterance based on persona instructions.

For TTS and STT in the simulated resident and evaluation pipeline, LiveKit's own integrations could be used (though it's worth noting that if the agent under test also uses the same STT service internally, errors could be correlated). Using a different STT for evaluation than the agent uses internally provides independent measurement.

**The agent is a black box.** The test framework doesn't import agent code, mock internals, or depend on implementation. It connects to a LiveKit room and expects an agent to be there. This means the same test suite works against the OpenAI Realtime API agent, a local fallback model, or the old STT to LLM to TTS pipeline, you just point at a different agent deployment. This is what enables migration comparison: run identical tests against old and new pipeline, compare results.

**Evaluation** happens on the recorded audio. High-accuracy STT (Whisper large-v3 or equivalent) produces word-level timestamps and transcripts. From this we compute timing metrics (response latency, interrupt stop time, speaking rate) and flatten the conversation to text for LLM-judge evaluation (coherence, safety, empathy, recall accuracy) as well as any conventional checks.

For the LLM judge, reliability is critical. I would use the standard inter-rater reliability approach, calibrating such that the LLM-human disagreement is within the range of human-human disagreement on the same rubric. This calibration should be done per criterion and revisited as the rubric evolves.

### Conversation Flows

I think one nice potential syntax would be defining conversation flows as sequences of actions (from the perspective of the resident) that form a conversation and specify what to measure and judge for each action. Here's a very rough sketch:

```python
@pytest.mark.parametrize("room", [Room.BEDROOM_1M, Room.COMMON_AREA_REVERB])
def test_barge_in_and_recall(room):
    flow = ConversationFlow(acoustic_env=room)
    flow.speak("Good morning Abi, how are you today?")
    flow.wait_for_response_start()
    flow.wait_ms(1500)
    flow.speak("Sorry, I wanted to ask") # Interrupts Abi's response
    flow.wait_ms(500)
    flow.speak("My daughter Sarah called me yesterday")
    flow.wait_for_response_end() # Let Abi finish speaking this time
    flow.speak("What was I just telling you about my family?")
    family_question_response = flow.capture_response_text()
    flow.finalize()

    # Maybe get the timings and add them to a running set of stats
    # across all tests to get the 95th percentile response times.
    # Simpler for now, just check max is less than some threshold:
    assert flow.max_abi_response_time < 5000

    # Abi short term memory test
    assert judge("Does this response mention that a daughter named Sarah called yesterday?", family_question_response, Answer.YesNo)
```

Acoustic conditions are specified orthogonally, so the same conversation can be tested in different acoustic environments. Resident speech would be generated by TTS. Things like waiting for responses can use VAD while the final analysis can use the full transcript with per-word timing information. More complex multi-person conversations might take inspiration from distributed systems.

- **Regression tests** pin everything: exact cached TTS audio files (no re-synthesis), fixed acoustic condition, fixed flow. Same input every run. If the test fails, something in the agent changed. Faster, can run on PRs.

- **Acceptance tests** introduce controlled variation: sample from phrasing variants, randomize acoustic conditions from a defined set, include free-response turns where the simulated resident is LLM-driven based on persona instructions. These run nightly or on release candidates and are longer (full multi-minute conversations).

Furthermore, flow definitions could potentially be designed in such a way to allow non-software team members to easily create and modify test scenarios without writing code.

### Local Fallback Testing

Testing the local model (assuming a small on-device model, either a speech-to-speech model or STT+LLM+TTS pipeline running on Abi's GPU) requires either dedicated test hardware or a cloud GPU matching Abi's compute. Since the test framework treats the agent as a black box, the same test suite runs against both cloud and local backends. The only difference is which agent deployment the room connects to. This validates that the local model meets minimum quality thresholds on the same criteria.

Separately, fallback transition testing (API drops mid-conversation, local model takes over) can be modeled as another block in a conversation flow. Simulate network disruption during a conversation and measure recovery time, continuation coherence, and perhaps whether conversational context is preserved across the switch.

## Roadmap and Open Questions

### Month 1: End-to-End Loop

Discuss with the team and collect real-world failure modes and areas for improvement. Get a simulated resident talking to Abi through LiveKit, record it, measure it, pass/fail on basic criteria. The goal would be to validate the core approach and whether synthetic TTS audio produces realistic model behavior. Build 5-10 regression tests focusing on response latency, interrupts, acoustic stress tests or whatever issues classes seem most important. Compare to old pipeline.

### Month 3: Scale and Calibrate

Reach 50+ scenarios via composable flows and acoustic conditions. Calibrate the LLM judge against human raters. Validate pyroomacoustics simulations against real-room recordings from Abi hardware (sim-to-real gap). Both API and local model backends under nightly test. Wire into CI to run on PRs.

### Month 6: Edge Cases and Integration

Adversarial testing (multilingual safety fuzzing, attempts to extract medical advice). Long-form conversation tests (30+ minutes, context management). Hardware-in-the-loop testing if Abi units are available. Begin unifying existing team-specific tests into the framework to create a single source of truth. Maybe move towards testing other things like navigation if needed.

### A few questions

- What does Abi's microphone hardware look like? Microphone arrays with beamforming would fundamentally change group conversation testing and the acoustic simulation approach.
- How do the existing fragmented tests across teams work? What tests already exist?
