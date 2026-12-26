"""Схема графа в формате Mermaid: python -m scripts.show_graph"""
from app.agent import Agent

print(Agent(None, "", None, None, None, "").graph.get_graph().draw_mermaid())
