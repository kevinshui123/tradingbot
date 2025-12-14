"""
Bearish Researcher Agent - 看跌研究员

职责：
1. 从分析层提取所有看跌信号
2. 识别下跌风险
3. 构建看跌论据
4. 输出看跌案例报告
"""

import asyncio
from typing import Dict, Any, List
from loguru import logger

from agents.base_agent import BaseAgent, MessageType, MessagePriority


class BearishResearcherAgent(BaseAgent):
    """
    看跌研究员Agent
    
    从技术分析、订单簿分析等输入中提取看跌信号，
    构建系统化的看跌论据报告
    """
    
    def __init__(self, name: str, config: Dict[str, Any], message_bus=None):
        super().__init__(name, config, message_bus)
        self.update_interval = int(config.get('update_interval', 5))
        
        # 内部状态
        self.internal_state = {
            'latest_reports': {},  # {symbol: bearish_report}
            'analysis_cache': {}   # 缓存分析层数据
        }
        
        logger.info("🐻 Bearish Researcher Agent initialized")
    
    async def initialize(self):
        self.message_bus.subscribe(MessageType.ANALYSIS_REPORT, self.name)
        logger.info(f"🐻 {self.name} initialized and subscribed to ANALYSIS_REPORT")
    
    async def main_loop(self):
        """主循环：定期生成看跌报告（单次执行，由BaseAgent控制循环）"""
        try:
            logger.debug(f"🐻 BearishResearcher: main_loop starting...")
            # 从shared_state获取最新的分析数据
            if not hasattr(self, 'supervisor'):
                logger.warning(f"🐻 BearishResearcher: No supervisor attribute yet")
                return
            
            if not hasattr(self.supervisor, 'shared_state'):
                logger.warning(f"🐻 BearishResearcher: Supervisor has no shared_state yet")
                return
            
            technical_analysis = self.supervisor.shared_state.get('technical_analysis', {})
            orderbook_analysis = self.supervisor.shared_state.get('orderbook_analysis', {})
            
            if not technical_analysis and not orderbook_analysis:
                logger.info("🐻 BearishResearcher: No analysis data available yet")
                return
            
            logger.info(
                f"🐻 BearishResearcher: Found {len(technical_analysis)} technical + {len(orderbook_analysis)} orderbook analyses"
            )
            
            # 为每个币种生成看跌报告
            symbols = set(list(technical_analysis.keys()) + list(orderbook_analysis.keys()))
            
            for symbol in symbols:
                try:
                    bearish_report = self._generate_bearish_report(
                        symbol,
                        technical_analysis.get(symbol, {}),
                        orderbook_analysis.get(symbol, {})
                    )
                    
                    # 保存报告
                    self.internal_state['latest_reports'][symbol] = bearish_report
                    
                    # 发送给DebateCoordinator
                    await self.send_message(
                        receiver="DebateCoordinatorAgent",
                        message_type=MessageType.RESEARCH_REPORT,
                        data={
                            'symbol': symbol,
                            'stance': 'bearish',
                            'report': bearish_report
                        },
                        priority=MessagePriority.NORMAL
                    )
                    
                    logger.info(f"🐻 Bearish report sent for {symbol}: score={bearish_report['score']:.1f}, confidence={bearish_report['confidence']:.0%}")
                    
                except Exception as e:
                    logger.error(f"Failed to generate bearish report for {symbol}: {e}")
            
        except Exception as e:
            logger.error(f"Error in BearishResearcher main loop: {e}")
    
    def _generate_bearish_report(self, symbol: str, technical: Dict[str, Any], orderbook: Dict[str, Any]) -> Dict[str, Any]:
        """
        生成看跌案例报告
        
        Args:
            symbol: 交易对
            technical: 技术分析结果
            orderbook: 订单簿分析结果
        
        Returns:
            看跌报告
        """
        bearish_points = []
        bearish_score = 0
        confidence = 0.5
        
        # 1. 技术分析看跌信号
        if technical:
            tech_recommendation = technical.get('recommendation', 'HOLD')
            tech_score = technical.get('score', 0)
            tech_confidence = technical.get('confidence', 0.5)
            
            if tech_recommendation in ['SELL', 'SHORT']:
                bearish_score += abs(tech_score)
                confidence = max(confidence, tech_confidence)
                bearish_points.append({
                    'category': '技术分析',
                    'signal': f"技术指标显示{tech_recommendation}信号",
                    'strength': abs(tech_score),
                    'detail': f"技术评分: {tech_score}, 置信度: {tech_confidence:.1%}"
                })
            elif tech_score < 0:
                # 负分表示看跌倾向
                bearish_score += abs(tech_score) * 0.5
                bearish_points.append({
                    'category': '技术分析',
                    'signal': '技术指标偏向看跌',
                    'strength': abs(tech_score) * 0.5,
                    'detail': f"技术评分: {tech_score} (中性偏空)"
                })
        
        # 2. 订单簿看跌信号
        if orderbook:
            ob_recommendation = orderbook.get('recommendation', 'HOLD')
            ob_score = orderbook.get('score', 0)
            imbalance = orderbook.get('imbalance', 0)
            sell_pressure = orderbook.get('sell_pressure', 50)
            
            if ob_recommendation == 'SELL' or imbalance < -20:
                bearish_score += abs(ob_score)
                bearish_points.append({
                    'category': '订单簿',
                    'signal': '订单簿显示强劲卖盘',
                    'strength': abs(ob_score),
                    'detail': f"卖压: {sell_pressure:.1f}%, 失衡度: {imbalance:.1f}%"
                })
            elif imbalance < -5:
                bearish_score += abs(ob_score) * 0.3
                bearish_points.append({
                    'category': '订单簿',
                    'signal': '卖盘略强于买盘',
                    'strength': abs(ob_score) * 0.3,
                    'detail': f"卖压: {sell_pressure:.1f}%, 失衡度: {imbalance:.1f}%"
                })
        
        # 3. 计算综合看跌强度
        if bearish_score > 80:
            strength = 'very_strong'
            strength_desc = '非常强'
        elif bearish_score > 50:
            strength = 'strong'
            strength_desc = '强'
        elif bearish_score > 20:
            strength = 'moderate'
            strength_desc = '中等'
        elif bearish_score > 0:
            strength = 'weak'
            strength_desc = '弱'
        else:
            strength = 'none'
            strength_desc = '无'
        
        # 4. 生成看跌论据摘要
        if bearish_points:
            summary = f"发现 {len(bearish_points)} 个看跌信号，综合评分 {bearish_score:.0f}，强度{strength_desc}"
        else:
            summary = "未发现明显看跌信号"
        
        return {
            'symbol': symbol,
            'stance': 'bearish',
            'score': bearish_score,
            'strength': strength,
            'confidence': confidence,
            'summary': summary,
            'bearish_points': bearish_points,
            'point_count': len(bearish_points)
        }
    
    async def handle_message(self, message: Dict[str, Any]):
        """处理接收到的消息"""
        message_type = message.get('type')
        content = message.get('content', {})
        
        if message_type == MessageType.ANALYSIS_REPORT:
            # 缓存分析层数据
            symbol = content.get('symbol')
            analyst_type = content.get('analyst_type')
            
            if symbol and analyst_type:
                if symbol not in self.internal_state['analysis_cache']:
                    self.internal_state['analysis_cache'][symbol] = {}
                
                self.internal_state['analysis_cache'][symbol][analyst_type] = content

