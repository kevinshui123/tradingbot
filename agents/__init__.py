"""
Multi-Agent Trading System

A sophisticated cryptocurrency trading system based on multiple specialized AI agents
working together to analyze markets, make trading decisions, and manage risk.

Architecture:
- Data Collection Layer: DataCollectorAgent
- Analysis Layer: TechnicalAnalyst, OrderBookAnalyst, OnChainAnalyst, SentimentAnalyst
- Research Layer: BullishResearcher, BearishResearcher, DebateCoordinator
- Execution Layer: TradingExecutor, RiskManager
- Management Layer: PortfolioManager, Supervisor
"""

__version__ = "1.0.0"
__author__ = "AI Trading Team"

from .base_agent import BaseAgent, AgentState, AgentMessage

__all__ = [
    'BaseAgent',
    'AgentState',
    'AgentMessage',
]

