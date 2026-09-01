"""bootstrap — Composition Root（唯一知道所有具体实现的地方）。

组装：model / registry / executor / policy / approval / loop / presenter。
entrypoints 和 eval 都从这里拿装配好的 AgentLoop。
"""
from .agent_factory import create_agent
from .settings import load_permission_rules

__all__ = ["create_agent", "load_permission_rules"]
