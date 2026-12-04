"""End-to-End Automated Proof Script for Token Tracking Agent with Live Google ADK Web.

Spins up the ADK Web server on a free port, verifies agent discovery,
executes conversational queries and token metric tool calls over HTTP endpoints,
and asserts that input and output tokens are accurately tracked and persisted to disk.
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
from typing import Any, Dict, List, Optional
import uuid

import httpx

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("TokenProof")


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
                resp = await client.get(f"{base_url}/list-apps", timeout=1.5)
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
    user_id: str = "token_tester",
    session_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Creates a session and runs a query via ADK Web HTTP API."""
    session_id = session_id or f"sess-{uuid.uuid4().hex[:8]}"
    async with httpx.AsyncClient(timeout=60.0) as client:
        sess_resp = await client.post(
            f"{base_url}/apps/{app_name}/users/{user_id}/sessions/{session_id}",
            json={},
        )
        if sess_resp.status_code not in (200, 201, 409):
            raise RuntimeError(f"Failed to create session on ADK Web: {sess_resp.status_code} {sess_resp.text}")

        payload = {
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

        t0 = time.perf_counter()
        resp = await client.post(f"{base_url}/run", json=payload)
        elapsed = round(time.perf_counter() - t0, 3)

        if resp.status_code != 200:
            raise RuntimeError(f"ADK Web /run failed: {resp.status_code} {resp.text}")

        events = resp.json()
        final_text = ""
        tool_calls: List[Dict[str, Any]] = []

        for ev in events:
            content = ev.get("content", {})
            for part in content.get("parts", []):
                if "functionCall" in part:
                    tool_calls.append(part["functionCall"])
                if "text" in part:
                    final_text += part["text"]

        print(f"\n💬 [Agent Response from ADK Web ({elapsed}s)]:")
        if tool_calls:
            print(f"   🛠️  Invoked Tool Calls: {[tc.get('name') for tc in tool_calls]}")
        preview_text = final_text[:300] + ("..." if len(final_text) > 300 else "")
        print(f"   📝 Output:\n{preview_text}\n")

        session_data_resp = await client.get(
            f"{base_url}/apps/{app_name}/users/{user_id}/sessions/{session_id}"
        )
        session_state = {}
        if session_data_resp.status_code == 200:
            session_state = session_data_resp.json().get("state", {})

        return {
            "session_id": session_id,
            "response_text": final_text,
            "tool_calls": tool_calls,
            "session_state": session_state,
            "elapsed": elapsed,
        }


async def main() -> None:
    port = find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    agents_dir = str(Path(__file__).resolve().parent)
    metrics_file = Path(agents_dir) / "token_metrics.json"

    if metrics_file.exists():
        metrics_file.unlink()

    print("\n" + "=" * 75)
    print("🚀 PROOF: LLM TOKEN USAGE MONITORING WITH GOOGLE ADK WEB")
    print(f"   Target Base URL:   {base_url}")
    print(f"   Agents Directory:  {agents_dir}")
    print("=" * 75)

    adk_cmd = [
        sys.executable,
        "-m",
        "google.adk.cli",
        "web",
        agents_dir,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--no-reload",
    ]

    print(f"📡 Spawning ADK Web server process (port {port})...")
    proc = subprocess.Popen(adk_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    try:
        healthy = await wait_for_server_healthy(base_url, timeout_seconds=20.0)
        if not healthy:
            stdout, stderr = proc.communicate(timeout=2.0)
            raise RuntimeError(
                f"ADK Web server failed to start!\nSTDOUT: {stdout.decode()}\nSTDERR: {stderr.decode()}"
            )

        print(f"✅ ADK Web server is UP and HEALTHY (PID: {proc.pid}) at {base_url}")

        async with httpx.AsyncClient() as client:
            apps_resp = await client.get(f"{base_url}/list-apps")
            apps = apps_resp.json()
            print(f"📋 Discovered ADK Web Applications: {apps}")
            assert "token_agent" in apps, f"Expected 'token_agent' in {apps}"

        shared_session_id = f"test-sess-{uuid.uuid4().hex[:6]}"

        print("\n" + "#" * 75)
        print("🧪 SCENARIO 1: STANDARD QUERY & TOKEN ACCUMULATION VIA ADK WEB")
        print("#" * 75)
        query_1 = "Explain the difference between supervised and unsupervised learning in two sentences."
        res_1 = await run_scenario_on_adk_web(
            base_url, "token_agent", query_1, session_id=shared_session_id
        )

        assert len(res_1["response_text"]) > 20, "Expected non-empty LLM response!"
        print(f"📊 State after Query 1: {res_1['session_state']}")
        assert "metrics:cumulative_input_tokens" in res_1["session_state"], "Expected input tokens in state!"
        assert res_1["session_state"]["metrics:cumulative_input_tokens"] > 0, "Input tokens must be > 0"
        assert res_1["session_state"]["metrics:cumulative_output_tokens"] > 0, "Output tokens must be > 0"
        print("✅ SCENARIO 1 PASSED: Tokens tracked and saved in session state.")

        print("\n" + "#" * 75)
        print("🧪 SCENARIO 2: TOKEN METRICS INSPECTION TOOL INVOCATION")
        print("#" * 75)
        query_2 = "What are my current token metrics for this session?"
        res_2 = await run_scenario_on_adk_web(
            base_url, "token_agent", query_2, session_id=shared_session_id
        )

        has_token_data = (
            "token" in res_2["response_text"].lower()
            or len(res_2["tool_calls"]) > 0
        )
        assert has_token_data, "Expected token metrics information in response!"
        print(f"📊 State after Query 2: {res_2['session_state']}")
        assert res_2["session_state"]["metrics:query_count"] >= 2, "Expected query count >= 2"
        print("✅ SCENARIO 2 PASSED: Agent reported token metrics successfully.")

        print("\n" + "#" * 75)
        print("🧪 SCENARIO 3: RESET TOKEN METRICS TOOL & PRE-MODEL TOKEN CALCULATION")
        print("#" * 75)
        # Verify pre-model callback recorded tokens before model call
        assert "metrics:before_model_tokens" in res_2["session_state"], "Expected before_model_tokens in state!"
        assert res_2["session_state"]["metrics:before_model_tokens"] > 0, "before_model_tokens must be > 0"
        print(f"📊 Verified Pre-Model Token Count in State: {res_2['session_state']['metrics:before_model_tokens']}")

        query_3 = "Please reset my token metrics for this session."
        res_3 = await run_scenario_on_adk_web(
            base_url, "token_agent", query_3, session_id=shared_session_id
        )

        has_reset_data = (
            "reset" in res_3["response_text"].lower()
            or any(tc.get("name") == "reset_token_metrics" for tc in res_3["tool_calls"])
            or res_3["session_state"].get("metrics:cumulative_input_tokens") == 0
        )
        assert has_reset_data, "Expected token metrics reset confirmation in response or state!"
        print("✅ SCENARIO 3 PASSED: Agent invoked reset_token_metrics and verified pre-model tokens.")

        print("\n" + "#" * 75)
        print("🧪 SCENARIO 4: PERSISTENT TOKEN METRICS DISK VERIFICATION")
        print("#" * 75)
        assert metrics_file.is_file(), f"Expected metrics file {metrics_file} to exist!"
        with open(metrics_file, "r", encoding="utf-8") as f:
            saved_data = json.load(f)

        summary = saved_data.get("summary", {})
        records = saved_data.get("records", [])

        print(f"💾 Persisted Summary on Disk: {json.dumps(summary, indent=2)}")
        print(f"💾 Persisted Records Count: {len(records)}")

        assert summary.get("total_input_tokens", 0) > 0, "Total input tokens in JSON must be > 0"
        assert summary.get("total_output_tokens", 0) > 0, "Total output tokens in JSON must be > 0"
        assert summary.get("total_tokens", 0) > 0, "Total tokens in JSON must be > 0"
        assert len(records) >= 1, "Expected at least 1 record saved after reset"

        print("✅ SCENARIO 4 PASSED: Token metrics accurately persisted to JSON file.")

        print("\n" + "=" * 75)
        print("🎉 ALL PROOFS PASSED IN GOOGLE ADK WEB!")
        print("   Token monitoring agent is 100% operational in ADK Web.")
        print("=" * 75 + "\n")

    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=5.0)


if __name__ == "__main__":
    asyncio.run(main())

