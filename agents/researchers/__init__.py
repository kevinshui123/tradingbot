"""Research and decision-making agents"""

from .bullish_researcher_agent import BullishResearcherAgent
from .bearish_researcher_agent import BearishResearcherAgent
from .debate_coordinator_agent_v2 import DebateCoordinatorAgentV2

__all__ = [
    'BullishResearcherAgent',      # 🐂 看涨研究员
    'BearishResearcherAgent',      # 🐻 看跌研究员
    'DebateCoordinatorAgentV2',    # 🎭 辩论协调员V2
]

