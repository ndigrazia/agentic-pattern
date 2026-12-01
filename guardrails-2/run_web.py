"""Convenience launcher for Google ADK Web UI with Guardrails-2 agents."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Launch Google ADK Web UI for Guardrails-2 Agents"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("ADK_PORT", "8000")),
        help="Port to bind ADK Web server (default: 8000 or $ADK_PORT)",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=os.getenv("ADK_HOST", "127.0.0.1"),
        help="Host address to bind ADK Web server (default: 127.0.0.1)",
    )

    args = parser.parse_args()
    base_dir = Path(__file__).resolve().parent

    cmd = [
        "uv",
        "run",
        "adk",
        "web",
        str(base_dir),
        f"--host={args.host}",
        f"--port={args.port}",
    ]

    print("=" * 75)
    print("🛡️  Starting Google ADK Web UI (Guardrails-2 Agents)")
    print(f"👉 Web Browser Interface:        http://{args.host}:{args.port}")
    print(f"👉 Discovered Applications List: http://{args.host}:{args.port}/list-apps")
    print(f"👉 Conversational Agent App:     http://{args.host}:{args.port}/apps/conversational_agent")
    print(f"👉 Guardrail Agent App:          http://{args.host}:{args.port}/apps/guardrail_agent")
    print("=" * 75)
    print("💡 In the Web UI, you can select:")
    print("   1. 'guardrail_agent': Direct input evaluation returning structured JSON.")
    print("   2. 'conversational_agent': Live chat with pre-execution safety guardrail.")
    print("   Press Ctrl+C to stop.")
    print("-" * 75 + "\n")

    try:
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        print("\n🛑 Stopping ADK Web server...")


if __name__ == "__main__":
    main()
