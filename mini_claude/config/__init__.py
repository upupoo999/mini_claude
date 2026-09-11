"""config — 配置驱动。

Agent = 静态能力定义（AgentConfig）+ 一次运行的动态约束（RunConfig）。
配置保持纯数据（可序列化），实例化由 bootstrap/ 负责。
"""
from .agent import AgentConfig, ModelConfig
from .loader import ConfigError, load_model_config, parse_model_config
from .run import RunConfig

__all__ = ["AgentConfig", "ModelConfig", "RunConfig", "ConfigError", "load_model_config", "parse_model_config"]
