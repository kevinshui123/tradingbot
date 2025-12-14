"""
AI Trading Bot - Multi-Agent System
核心模块包
"""

__version__ = "2.0.0"
__author__ = "AI Trading Bot Team"

# 导出核心模块（被Agent系统使用）
from .data_collector import DataCollector
from .ai_analyzer import AIAnalyzer, TradingDecision
from .trade_executor import TradeExecutor, TradeRecord
from .advanced_indicators import AdvancedIndicators
from .okx_adapter import OKXAdapter
from .coin_selector import CoinSelector
from .position_monitor import PositionMonitor

__all__ = [
    'DataCollector',
    'AIAnalyzer',
    'TradingDecision',
    'TradeExecutor',
    'TradeRecord',
    'AdvancedIndicators',
    'OKXAdapter',
    'CoinSelector',
    'PositionMonitor',
]
