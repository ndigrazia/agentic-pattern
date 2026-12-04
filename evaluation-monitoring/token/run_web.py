"""Launcher for Google ADK Web UI with Token Usage Monitoring Agent.

Starts the FastAPI DevServer with Web UI allowing interactive testing of the
conversational agent and real-time LLM token usage tracking (input and output tokens).
"""

from __future__ import annotations

import os
from pathlib import Path
import socket
import subprocess
import sys
from dotenv import load_dotenv

load_dotenv()


def find_available_port(default_port: int = 8000) -> int:
    """Finds an available TCP port, starting with default_port."""
    for port in range(default_port, default_port + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return default_port


def main():
    port = int(os.getenv("PORT", str(find_available_port(8000))))
    base_dir = Path(__file__).resolve().parent

    cmd = [
        sys.executable,
        "-m",
        "google.adk.cli",
        "web",
        f"--port={port}",
        str(base_dir),
    ]

    print("=" * 75)
    print("🚀 GOOGLE ADK WEB - LLM TOKEN USAGE METRICS MONITORING AGENT")
    print("=" * 75)
    print(f"👉 Local Web UI available at: http://127.0.0.1:{port}")
    print(f"👉 Discovered Agent: token_agent")
    print("=" * 75)
    print("💡 What you can test in the Web UI:")
    print("  1. Ask any standard question to generate LLM tokens:")
    print("     - 'Explain quantum computing in two sentences.'")
    print("     - 'Write a python function to compute fibonacci numbers.'")
    print("  2. Inspect token metrics:")
    print("     - 'Show my token metrics'")
    print("     - 'How many input and output tokens were used in my last query?'")
    print("  3. View historical token breakdown:")
    print("     - 'Show recent query token history'")
    print("  4. Use tokenizer to calculate tokens directly:")
    print("     - 'Use tokenizer to calculate tokens for: Hello world!'")
    print("  5. Save token metrics to disk:")
    print("     - 'Save token metrics to disk'")
    print("  6. Reset token metrics:")
    print("     - 'Reset token metrics'")
    print("=" * 75)
    print("Press Ctrl+C to stop the server.\n")

    try:
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        print("\n🛑 Stopped ADK Web server.")


if __name__ == "__main__":
    main()
