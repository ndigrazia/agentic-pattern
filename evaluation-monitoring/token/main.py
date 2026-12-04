"""Main entry point for Token Monitoring Agent demonstration.

Runs a quick conversational demonstration with live token usage tracking,
and provides instructions for testing in ADK Web.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
load_dotenv(Path(__file__).resolve().parent / ".env")

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from metrics import calculate_tokens, tokenize_text
from token_agent.agent import root_agent, tracker


async def run_demo() -> None:
    print("=" * 75)
    print("🤖 ADK TOKEN USAGE MONITORING AGENT - QUICK DEMO")
    print("=" * 75)

    session_service = InMemorySessionService()
    session = await session_service.create_session(
        app_name="token_agent",
        user_id="demo_user",
        session_id="demo_session",
    )

    runner = Runner(
        agent=root_agent,
        session_service=session_service,
        app_name="token_agent",
    )

    query = "Give me 3 best practices for writing clean python code in 2 sentences."
    print(f"\n👤 User Query:\n   \"{query}\"\n")

    # Method before calling the model: calculate token amount
    pre_tokens = calculate_tokens(query)
    pre_token_ids = tokenize_text(query)
    print("=" * 75)
    print("🔢 METHOD BEFORE CALLING THE MODEL: TOKEN AMOUNT CALCULATION (tiktoken BPE)")
    print("=" * 75)
    print(f"  Input Prompt:      '{query}'")
    print(f"  Pre-calc Tokens:   {pre_tokens} tokens")
    print(f"  Pre-calc Token IDs:{pre_token_ids[:10]}...")
    print("=" * 75 + "\n")

    print("💬 Agent Response:")

    content = types.Content(role="user", parts=[types.Part(text=query)])
    async for event in runner.run_async(
        user_id="demo_user",
        session_id="demo_session",
        new_message=content,
    ):
        if event.content and event.content.parts:
            for part in event.content.parts:
                if getattr(part, "text", None):
                    print(part.text, end="")
    print("\n")

    # Verify session state from before_model_callback
    session_data = await session_service.get_session(
        app_name="token_agent",
        user_id="demo_user",
        session_id="demo_session",
    )
    if session_data and session_data.state:
        before_model_tokens = session_data.state.get("metrics:before_model_tokens")
        print(f"🔍 Pre-model callback recorded in state: {before_model_tokens} tokens")
    print()

    # Display tracked metrics
    print("=" * 75)
    print("📊 TRACKED SESSION TOKEN METRICS:")
    print("=" * 75)
    print(tracker.format_markdown_report(session_id="demo_session"))
    print("\n" + "=" * 75)
    print("🌐 TO TEST IN ADK WEB:")
    print("  Run: uv run run_web.py   (or: python run_web.py)")
    print("  Open: http://127.0.0.1:8000 in your browser")
    print("  Or run automated proof: python prove_adk_web.py")
    print("=" * 75 + "\n")


if __name__ == "__main__":
    asyncio.run(run_demo())

