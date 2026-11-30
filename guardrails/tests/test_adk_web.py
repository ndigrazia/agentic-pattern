"""Unit tests for ADK Web application discovery and package exports."""

import importlib
from pathlib import Path
import sys

# Ensure repository path is available
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from google.adk.agents import BaseAgent, Agent
from google.adk.cli.utils.agent_loader import AgentLoader


def test_guardrails_package_exports_root_agent():
    """Verify guardrails_agent package exposes a valid root_agent required by adk web."""
    mod = importlib.import_module("guardrails_agent")
    assert hasattr(mod, "root_agent"), "guardrails_agent package must export 'root_agent'"

    agent = getattr(mod, "root_agent")
    assert isinstance(agent, BaseAgent), f"Expected BaseAgent, got {type(agent)}"
    assert agent.name == "guardrails_agent"


def test_main_exports_root_agent():
    """Verify main module exports root_agent for standalone execution."""
    mod = importlib.import_module("main")
    assert hasattr(mod, "root_agent"), "main module must export 'root_agent'"
    agent = getattr(mod, "root_agent")
    assert isinstance(agent, BaseAgent)
    assert agent.name == "guardrails_agent"


def test_agent_loader_discovers_guardrails_agent():
    """Verify ADK's AgentLoader discovers guardrails_agent in the directory."""
    base_dir = str(Path(__file__).resolve().parent.parent)
    loader = AgentLoader(base_dir)
    agents = loader.list_agents()

    assert "guardrails_agent" in agents, f"AgentLoader failed to discover guardrails_agent: {agents}"
    loaded = loader.load_agent("guardrails_agent")
    assert loaded.name == "guardrails_agent"
    assert len(loaded.tools) >= 4
