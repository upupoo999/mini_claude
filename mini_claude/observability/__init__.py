"""observability —— 观测：事件落盘（recorder）+ 轨迹渲染（tracing）。

loop 已经每步 emit 事件，recorder 只是把 event_sink 指过来（零 loop 改动）。
"""
from .recorder import JsonlRecorder
from .tracing import render_trajectory_from_file

__all__ = ["JsonlRecorder", "render_trajectory_from_file"]
