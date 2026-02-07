# abi_agent.py
import asyncio
import os
import signal
import time

from dotenv import load_dotenv
from livekit import rtc
from livekit.agents import AgentSession, room_io
from livekit.agents.voice import Agent
from livekit.api import AccessToken, VideoGrants
from livekit.plugins.openai import realtime
from openai.types.beta.realtime.session import TurnDetection


def make_token(*, identity: str, room: str) -> str:
    at = AccessToken(os.environ["LIVEKIT_API_KEY"], os.environ["LIVEKIT_API_SECRET"])
    at.with_identity(identity)
    at.with_grants(VideoGrants(room_join=True, room=room))
    return at.to_jwt()


async def main():
    load_dotenv()

    room_name = os.getenv("LIVEKIT_ROOM", "test-room")
    agent_identity = os.getenv("LIVEKIT_AGENT_IDENTITY", "agent")
    user_identity = os.getenv("LIVEKIT_USER_IDENTITY", "user")
    livekit_url = os.environ["LIVEKIT_URL"]

    # Connect agent participant to the room
    room = rtc.Room()
    await room.connect(
        livekit_url,
        make_token(identity=agent_identity, room=room_name),
        rtc.RoomOptions(auto_subscribe=True),
    )

    llm = realtime.RealtimeModel(
        model=os.getenv("OPENAI_REALTIME_MODEL", "gpt-realtime"),
        voice=os.getenv("OPENAI_REALTIME_VOICE", "alloy"),
        modalities=["text", "audio"],
        turn_detection=TurnDetection(
            type="server_vad",
            threshold=0.5,
            prefix_padding_ms=300,
            silence_duration_ms=500,
            create_response=True,
            interrupt_response=True,
        ),
    )

    session = AgentSession(llm=llm)
    agent = Agent(
        instructions="You are a helpful voice assistant. Keep replies concise."
    )

    t0 = time.perf_counter()

    @session.on("agent_state_changed")
    def _on_agent_state(e):
        print(f"[{time.perf_counter() - t0:7.3f}s] AGENT state -> {e.new_state}")

    @session.on("user_state_changed")
    def _on_user_state(e):
        print(f"[{time.perf_counter() - t0:7.3f}s] USER  state -> {e.new_state}")

    @session.on("error")
    def _on_error(e):
        print(f"[{time.perf_counter() - t0:7.3f}s] ERROR -> {e.error}")

    await session.start(
        agent=agent,
        room=room,
        room_options=room_io.RoomOptions(
            participant_identity=user_identity,
            close_on_disconnect=False,
        ),
    )

    print(
        f"Agent connected: room={room_name}, identity={agent_identity} (listening for {user_identity})"
    )

    stop = asyncio.Event()

    def _sig(*_args):
        stop.set()

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)

    try:
        await stop.wait()
    finally:
        await session.aclose()
        await room.disconnect()


if __name__ == "__main__":
    asyncio.run(main())
