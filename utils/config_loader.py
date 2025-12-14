"""
Configuration Loader

加载和管理配置文件
"""

import yaml
import os
from typing import Dict, Any


class ConfigLoader:
    """配置加载器"""
    
    def __init__(self, config_file: str = "config/agent_configs.yaml"):
        """
        初始化配置加载器
        
        Args:
            config_file: 配置文件路径
        """
        self.config_file = config_file
        self.config = {}
        self.load()
    
    def load(self):
        """加载配置文件"""
        if not os.path.exists(self.config_file):
            raise FileNotFoundError(f"配置文件不存在: {self.config_file}")
        
        with open(self.config_file, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        获取配置值
        
        Args:
            key: 配置键（支持点号分隔的层级，如 "data_collector.update_interval"）
            default: 默认值
            
        Returns:
            配置值
        """
        keys = key.split('.')
        value = self.config
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        
        return value
    
    def get_agent_config(self, agent_name: str) -> Dict[str, Any]:
        """
        获取特定Agent的配置
        
        Args:
            agent_name: Agent名称（如 "data_collector"）
            
        Returns:
            Dict: Agent配置
        """
        return self.config.get(agent_name, {})
    
    def is_agent_enabled(self, agent_name: str) -> bool:
        """
        检查Agent是否启用
        
        Args:
            agent_name: Agent名称
            
        Returns:
            bool: 是否启用
        """
        agent_config = self.get_agent_config(agent_name)
        return agent_config.get('enabled', True)
    
    def get_all(self) -> Dict[str, Any]:
        """
        获取所有配置
        
        Returns:
            Dict: 完整配置
        """
        return self.config


# 全局配置实例
_config_loader = None


def get_config_loader(config_file: str = "config/agent_configs.yaml") -> ConfigLoader:
    """
    获取全局配置加载器实例（单例）
    
    Args:
        config_file: 配置文件路径
        
    Returns:
        ConfigLoader: 配置加载器实例
    """
    global _config_loader
    
    if _config_loader is None:
        _config_loader = ConfigLoader(config_file)
    
    return _config_loader

