"""transport — 呈现层（Presenter）+ 审批实现（ApprovalHandler）。

核心代码不 import 这里；由 bootstrap 注入。
"""
from .approval import AutoApproveHandler, AutoDenyHandler, CLIApprovalHandler
from .presenter import NullPresenter, RichPresenter

__all__ = ["RichPresenter", "NullPresenter", "CLIApprovalHandler", "AutoApproveHandler", "AutoDenyHandler"]
