"""Launcher for Google ADK Web UI with ARA Evaluation Agent.

Starts the FastAPI DevServer with Web UI allowing interactive testing of the
conversational agent and accuracy benchmarking against ground truth.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
from pathlib import Path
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
        "uv",
        "run",
        "adk",
        "web",
        f"--port={port}",
        str(base_dir),
    ]

    print("=" * 75)
    print("🚀 GOOGLE ADK WEB - ARA EVALUATION & ACCURACY MONITORING AGENT")
    print("=" * 75)
    print(f"👉 Local Web UI available at: http://127.0.0.1:{port}")
    print(f"👉 Discovered Agent: ara_conversational_agent")
    print("=" * 75)
    print("💡 What you can test in the Web UI:")
    print("  1. Ask standard support questions:")
    print("     - 'What is our backup retention policy for deleted databases?'")
    print("     - 'Can I get a refund for unused cloud credits?'")
    print("  2. Request an automated accuracy evaluation benchmark:")
    print("     - 'Run accuracy benchmark against ground truth'")
    print("     - 'Evaluate your accuracy'")
    print("  3. List ground truth benchmark questions:")
    print("     - 'Show ground truth scenarios'")
    print("=" * 75)
    print("Press Ctrl+C to stop the server.\n")

    try:
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        print("\n🛑 Stopped ADK Web server.")


if __name__ == "__main__":
    main()
