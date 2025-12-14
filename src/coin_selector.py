"""
币种选择器模块
管理用户选择的监控币种
"""
import json
import os
from typing import List, Dict, Any
from loguru import logger


class CoinSelector:
    """币种选择器 - 管理用户选择的监控币种"""
    
    def __init__(self, config_file: str = 'data/monitored_coins.json'):
        """
        初始化币种选择器
        
        Args:
            config_file: 配置文件路径
        """
        self.config_file = config_file
        self.all_pairs = []  # 所有可用币种
        self.monitored_pairs = []  # 用户选择的监控币种
        
        # 确保data目录存在
        os.makedirs(os.path.dirname(config_file), exist_ok=True)
        
        logger.info(f"Coin selector initialized with config: {config_file}")
    
    def set_all_pairs(self, pairs: List[str]) -> None:
        """设置所有可用币种"""
        self.all_pairs = pairs
        
        # 如果配置文件不存在，默认监控所有币种
        if not os.path.exists(self.config_file):
            self.monitored_pairs = pairs.copy()
            self.save_config()
            logger.info(f"First time setup: monitoring all {len(pairs)} coins")
        else:
            self.load_config()
    
    def load_config(self) -> None:
        """从文件加载配置"""
        try:
            if os.path.exists(self.config_file):
                with open(self.config_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    
                # 加载监控币种和所有币种
                loaded_pairs = data.get('monitored_pairs', [])
                loaded_all_pairs = data.get('all_pairs', [])
                
                # 如果all_pairs为空，从配置文件加载
                if not self.all_pairs and loaded_all_pairs:
                    self.all_pairs = loaded_all_pairs
                
                # 如果有all_pairs，则过滤；否则直接使用配置
                if self.all_pairs:
                    self.monitored_pairs = [p for p in loaded_pairs if p in self.all_pairs]
                else:
                    self.monitored_pairs = loaded_pairs
                
                # 如果配置为空，默认监控所有币种（但不要覆盖配置文件）
                if not self.monitored_pairs and self.all_pairs:
                    self.monitored_pairs = self.all_pairs.copy()
                    self.save_config()
                
                logger.info(f"Loaded monitoring config: {len(self.monitored_pairs)}/{len(self.all_pairs) if self.all_pairs else len(self.monitored_pairs)} coins")
            else:
                # 文件不存在，默认监控所有
                self.monitored_pairs = self.all_pairs.copy()
                self.save_config()
                logger.info("Config file not found, monitoring all coins by default")
        except Exception as e:
            logger.error(f"Failed to load coin selector config: {e}")
            # 出错时默认监控所有币种
            self.monitored_pairs = self.all_pairs.copy()
    
    def save_config(self) -> None:
        """保存配置到文件"""
        try:
            data = {
                'monitored_pairs': self.monitored_pairs,
                'all_pairs': self.all_pairs,
                'last_updated': __import__('datetime').datetime.now().isoformat()
            }
            
            with open(self.config_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            
            logger.info(f"Saved monitoring config: {len(self.monitored_pairs)}/{len(self.all_pairs)} coins")
        except Exception as e:
            logger.error(f"Failed to save coin selector config: {e}")
    
    def get_monitored_pairs(self) -> List[str]:
        """获取监控币种列表"""
        return self.monitored_pairs.copy()
    
    def get_all_pairs(self) -> List[str]:
        """获取所有可用币种列表"""
        return self.all_pairs.copy()
    
    def is_monitoring(self, symbol: str) -> bool:
        """检查是否正在监控指定币种"""
        return symbol in self.monitored_pairs
    
    def add_pair(self, symbol: str) -> bool:
        """
        添加监控币种
        
        Returns:
            True if added, False if already monitoring or not available
        """
        if symbol not in self.all_pairs:
            logger.warning(f"Cannot add {symbol}: not in available pairs")
            return False
        
        if symbol in self.monitored_pairs:
            logger.debug(f"{symbol} is already being monitored")
            return False
        
        self.monitored_pairs.append(symbol)
        self.save_config()
        logger.info(f"Added {symbol} to monitoring list")
        return True
    
    def remove_pair(self, symbol: str) -> bool:
        """
        移除监控币种
        
        Returns:
            True if removed, False if not monitoring
        """
        if symbol not in self.monitored_pairs:
            logger.debug(f"{symbol} is not being monitored")
            return False
        
        self.monitored_pairs.remove(symbol)
        self.save_config()
        logger.info(f"Removed {symbol} from monitoring list")
        return True
    
    def set_monitored_pairs(self, pairs: List[str]) -> bool:
        """
        批量设置监控币种
        
        Returns:
            True if successful, False if any pair is not available
        """
        # 验证所有币种都在可用列表中
        invalid_pairs = [p for p in pairs if p not in self.all_pairs]
        if invalid_pairs:
            logger.warning(f"Cannot set monitoring: invalid pairs {invalid_pairs}")
            return False
        
        self.monitored_pairs = pairs.copy()
        self.save_config()
        logger.info(f"Updated monitoring list: {len(self.monitored_pairs)}/{len(self.all_pairs)} coins")
        return True
    
    def get_config_dict(self) -> Dict[str, Any]:
        """获取配置字典（用于API返回）"""
        return {
            'all_pairs': self.all_pairs,
            'monitored_pairs': self.monitored_pairs,
            'monitoring_count': len(self.monitored_pairs),
            'total_count': len(self.all_pairs)
        }

