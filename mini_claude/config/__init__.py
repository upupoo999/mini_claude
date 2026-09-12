"""config — 配置驱动。

Agent = 静态能力定义（AgentConfig）+ 一次运行的动态约束（RunConfig）。
配置保持纯数据（可序列化），实例化由 bootstrap/ 负责。
"""
from .agent import AgentConfig, ModelConfig
from .loader import ConfigError, load_app_config, model_name_or_default
from .run import RunConfig
from .specs import AgentSpec, AppConfig, ContextSpec, parse_app_config, render_config_template

__all__ = [
    "AgentConfig", "ModelConfig", "RunConfig",
    "AgentSpec", "ContextSpec", "AppConfig",
    "ConfigError", "load_app_config", "parse_app_config",
    "model_name_or_default", "render_config_template",
]
