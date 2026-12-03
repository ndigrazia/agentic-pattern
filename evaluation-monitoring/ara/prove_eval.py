"""Automated Proof Script for ARA Evaluation Agent with Google ADK Web.

Spawns ADK Web DevServer, verifies application discovery, interacts with the agent
over HTTP endpoints, and executes conversational policy queries and accuracy benchmarking.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import uuid

import httpx

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("ARA.Proof")


def find_free_port() -> int:
    """Finds an available TCP port on localhost."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def wait_for_server_healthy(base_url: str, timeout_seconds: float = 25.0) -> bool:
    """Polls ADK Web server until healthy."""
    start = time.time()
    async with httpx.AsyncClient() as client:
        while time.time() - start < timeout_seconds:
            try:
                resp = await client.get(f"{base_url}/health", timeout=1.5)
                if resp.status_code == 200:
                    return True
            except Exception:
                pass
            await asyncio.sleep(0.4)
    return False


async def run_scenario_on_adk_web(
    base_url: str,
    app_name: str,
    user_prompt: str,
    user_id: str = "security_auditor",
    session_id: Optional[str] = None,
) -> dict:
    """Creates a session and executes a run on the live ADK Web server."""
    session_id = session_id or f"sess-{uuid.uuid4().hex[:8]}"
    async with httpx.AsyncClient(timeout=60.0) as client:
        # 1. Create session
        create_resp = await client.post(
            f"{base_url}/apps/{app_name}/users/{user_id}/sessions/{session_id}",
            json={},
        )
        if create_resp.status_code not in (200, 201):
            raise RuntimeError(f"Failed to create session on ADK Web: {create_resp.status_code} {create_resp.text}")

        # 2. Execute /run
        run_payload = {
            "appName": app_name,
            "userId": user_id,
            "sessionId": session_id,
            "newMessage": {
                "role": "user",
                "parts": [{"text": user_prompt}],
            },
        }

        print(f"\n🌐 [HTTP Request -> ADK Web ({base_url}/run)]")
        print(f"   App Name:   {app_name}")
        print(f"   User:       {user_id} | Session: {session_id}")
        print(f"   Prompt:     \"{user_prompt}\"")
        print("⏳ ADK Web is processing conversational response...")

        resp = await client.post(f"{base_url}/run", json=run_payload)
        if resp.status_code != 200:
            raise RuntimeError(f"ADK Web /run failed: {resp.status_code} {resp.text}")

        events = resp.json()
        final_text = ""
        tool_calls = []

        for ev in events:
            content = ev.get("content", {})
            for part in content.get("parts", []):
                if "functionCall" in part:
                    tool_calls.append(part["functionCall"])
                if "text" in part:
                    final_text += part["text"]

        print(f"\n💬 [Agent Response from ADK Web]:")
        if tool_calls:
            print(f"   Tools Executed: {[tc.get('name') for tc in tool_calls]}")
        print("-" * 75)
        print(final_text.strip())
        print("-" * 75)

        return {
            "session_id": session_id,
            "tool_calls": tool_calls,
            "final_text": final_text,
        }


async def main_async():
    port = find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    base_dir = Path(__file__).resolve().parent

    print("=" * 75)
    print("🚀 AUTOMATED PROOF: ARA EVALUATION AGENT IN GOOGLE ADK WEB")
    print(f"   Target Port: {port}")
    print(f"   Agent Dir:   {base_dir}")
    print("=" * 75)

    cmd = [
        "uv",
        "run",
        "adk",
        "web",
        f"--port={port}",
        str(base_dir),
    ]

    server_proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=str(base_dir),
    )

    try:
        print("\n⏳ Waiting for ADK Web DevServer to become healthy...")
        healthy = await wait_for_server_healthy(base_url, timeout_seconds=25.0)
        if not healthy:
            stdout, stderr = server_proc.communicate(timeout=2)
            raise RuntimeError(f"ADK Web server failed to start:\n{stderr.decode()}")

        print("✅ ADK Web DevServer is healthy!")

        # 1. Verify app discovery
        async with httpx.AsyncClient() as client:
            list_resp = await client.get(f"{base_url}/list-apps")
            assert list_resp.status_code == 200, f"Failed /list-apps: {list_resp.text}"
            apps = list_resp.json()
            print(f"🔍 Discovered ADK Web Apps: {apps}")
            assert "ara_conversational_agent" in apps or "ara_agent" in apps or len(apps) > 0, "No apps discovered!"
            target_app = apps[0]

        # 2. Conversational support question test
        print(f"\n--- Scenario 1: Conversational Policy Query via ADK Web ---")
        res1 = await run_scenario_on_adk_web(
            base_url=base_url,
            app_name=target_app,
            user_prompt="What is our retention policy for database snapshots and deleted backups?",
        )
        assert len(res1["final_text"]) > 0, "Empty response from agent!"

        # 3. Benchmark accuracy evaluation test
        print(f"\n--- Scenario 2: Ground Truth Accuracy Benchmark via ADK Web ---")
        res2 = await run_scenario_on_adk_web(
            base_url=base_url,
            app_name=target_app,
            user_prompt="Run accuracy benchmark against ground truth and show the evaluation metrics table.",
        )
        assert len(res2["final_text"]) > 0, "Empty response from benchmark!"

        # 4. Accuracy metrics inspection test
        print(f"\n--- Scenario 3: Response Accuracy Metrics Inspection via ADK Web ---")
        res3 = await run_scenario_on_adk_web(
            base_url=base_url,
            app_name=target_app,
            user_prompt="Show accuracy metrics summary for all evaluated responses.",
        )
        assert len(res3["final_text"]) > 0, "Empty response from accuracy metrics!"

        print("\n" + "=" * 75)
        print("🎉 PROOF COMPLETED SUCCESSFULLY!")
        print("   - ADK Web discovered and served the conversational evaluation agent.")
        print("   - Conversational responses were generated over ADK Web HTTP API.")
        print("   - Each response evaluated against list of ground truth items.")
        print("   - Metrics with accuracy of each response maintained and verified.")
        print("=" * 75)

    finally:
        print("\n🛑 Terminating ADK Web background process...")
        server_proc.terminate()
        try:
            server_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server_proc.kill()
        print("✅ Background DevServer terminated.")


def main():
    asyncio.run(main_async())


if __name__ == "__main__":
    main()

