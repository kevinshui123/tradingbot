"""
Risk Manager Agent

风险管理和持仓监控专家：
- 实时风险监控
- 持仓健康度评估
- 动态止损建议
- 减仓/加仓建议

这个Agent替代原有的"持仓监控AI"
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import asyncio
from typing import Dict, Any, List, Optional
from datetime import datetime

from agents.base_agent import BaseAgent, AgentMessage, MessageType, MessagePriority

# 导入现有模块
from src.ai_analyzer import AIAnalyzer
from src.position_monitor import PositionMonitor


class RiskManagerAgent(BaseAgent):
    """
    风险管理Agent / 持仓监控Agent
    
    这是持仓监控的核心，负责：
    1. 监控所有持仓的盈亏和风险
    2. 使用AI生成持仓调整建议
    3. 强制风控规则
    
    相当于原来的"持仓监控AI"
    """
    
    async def initialize(self):
        """初始化Agent"""
        self.logger.info("🔧 Initializing Risk Manager Agent...")
        
        # 创建AI分析器和持仓监控器（重用现有逻辑）
        self.ai_analyzer = AIAnalyzer()
        self.position_monitor = PositionMonitor()
        
        # 🔥 创建新的管理器（Rayner Teo风格）
        from src.trailing_stop_manager import TrailingStopManager
        from src.pending_order_manager import PendingOrderManager
        from src.short_term_position_manager import ShortTermPositionManager
        
        self.trailing_manager = TrailingStopManager()
        self.pending_order_manager = PendingOrderManager()
        self.short_term_manager = ShortTermPositionManager()
        
        self.logger.info("✅ 已初始化：TrailingStop / PendingOrder / ShortTermPosition管理器")
        
        # 🔥 配置（必须在_load_positions_from_file之前初始化）
        self.review_interval = self.config.get('review_interval', 60)  # 秒（持仓审视间隔，60秒=1分钟）
        self.max_position_size = self.config.get('max_position_size', 0.05)
        self.max_daily_loss = self.config.get('max_daily_loss', 0.05)
        self.max_drawdown = self.config.get('max_drawdown', 0.10)
        
        # 内部状态
        self.internal_state['positions'] = {}  # symbol -> position_data
        self.internal_state['market_data'] = {}  # symbol -> market_data
        self.internal_state['portfolio_review'] = None  # 最新的AI建议
        self.internal_state['last_review_time'] = None
        self.internal_state['startup_time'] = datetime.now()  # 🔥 记录启动时间
        
        # 🔥 从文件加载持仓数据（现在可以安全访问self.review_interval）
        self._load_positions_from_file()
        
        # 注册消息处理器
        self.register_handler(
            MessageType.POSITION_UPDATE,
            self._handle_position_update
        )
        
        self.register_handler(
            MessageType.DATA_UPDATE,
            self._handle_data_update
        )
        
        self.register_handler(
            MessageType.TRADE_EXECUTED,
            self._handle_trade_executed
        )
        
        # 🔥 注册交易信号处理器（完整协作架构）
        self.register_handler(
            MessageType.TRADE_SIGNAL,
            self._handle_trade_signal
        )
        
        self.logger.info("✅ Risk Manager Agent initialized")
    
    async def main_loop(self):
        """
        主循环：定期审查持仓组合和市场，生成AI建议
        
        - 有持仓时：审查持仓风险和AI建议
        - 无持仓时：分析市场机会，生成交易信号
        """
        # 🔥🔥🔥 系统启动后等待1分钟，确保数据收集完整
        startup_time = self.internal_state.get('startup_time')
        if startup_time:
            elapsed_since_startup = (datetime.now() - startup_time).total_seconds()
            if elapsed_since_startup < 60:  # 60秒 = 1分钟
                remaining = 60 - elapsed_since_startup
                self.logger.debug(f"⏳ 系统启动中，等待数据收集完整... 剩余 {remaining:.0f} 秒")
                return
            elif not self.internal_state.get('_warmup_completed'):
                # 🔥 第一次通过启动等待期，记录完成并输出日志
                self.internal_state['_warmup_completed'] = True
                self.logger.info("=" * 80)
                self.logger.info("✅ 系统预热完成！数据收集完整，开始持仓监视")
                self.logger.info("=" * 80)
        
        # 检查是否到了审查时间
        last_review = self.internal_state['last_review_time']
        if last_review:
            elapsed = (datetime.now() - last_review).total_seconds()
            if elapsed < self.review_interval:
                # 🔥 调试：显示下次审查时间
                remaining = self.review_interval - elapsed
                self.logger.debug(f"⏰ Next portfolio review in {remaining:.0f} seconds")
                return
        
        # 🔥 调试：显示当前持仓状态
        self.logger.debug(f"🔄 RiskManager main_loop - positions: {len(self.internal_state['positions'])}")
        
        try:
            has_positions = bool(self.internal_state['positions'])
            
            if has_positions:
                # 🔥 有持仓：审查持仓
                self.logger.info("🔍 Starting portfolio review...")
                self.logger.info(f"📊 Current positions count: {len(self.internal_state['positions'])}")
                
                # 收集所有持仓的最新市场数据
                positions_list = list(self.internal_state['positions'].values())
                
                # 🔥 调试：显示持仓详情
                for pos in positions_list:
                    self.logger.info(f"   📍 {pos.get('symbol')} {pos.get('side')} - Entry: ${pos.get('entry_price', 0):.2f}, Amount: ${pos.get('amount', 0):.2f}")
                
                # 🔥 计算持仓的盈亏和距离（AIAnalyzer需要这些字段）
                enriched_positions = []
                total_pnl = 0
                for pos in positions_list:
                    # 获取当前价格
                    symbol = pos.get('symbol')
                    market_data = self.internal_state['market_data'].get(symbol, {})
                    current_price = market_data.get('price', {}).get('current', pos.get('entry_price', 0))
                    
                    # 🔥 计算盈亏（与前端完全一致的公式）
                    entry_price = pos.get('entry_price', 0)
                    side = pos.get('side', 'long')
                    amount = pos.get('amount', 0)
                    leverage = pos.get('leverage', 1)
                    
                    # 价格变化百分比（小数形式）
                    if entry_price > 0:
                        price_change_percent = (current_price - entry_price) / entry_price
                    else:
                        price_change_percent = 0
                    
                    # 方向系数（做多为1，做空为-1）
                    direction = 1 if (side and side.lower() == 'long') else -1
                    
                    # 盈亏金额（与前端完全一致）
                    unrealized_pnl = amount * price_change_percent * direction * leverage
                    unrealized_pnl_percent = price_change_percent * direction * leverage
                    
                    # 🔥 调试日志：显示计算结果
                    self.logger.debug(f"   💰 {symbol} 盈亏计算: Entry=${entry_price:.8f}, Current=${current_price:.8f}, Amount=${amount:.2f}")
                    self.logger.debug(f"      价格变化={price_change_percent*100:.2f}%, 方向={direction}, 杠杆={leverage}x")
                    self.logger.debug(f"      → 盈亏金额=${unrealized_pnl:+.2f}, 盈亏比例={unrealized_pnl_percent*100:+.2f}%")
                    
                    total_pnl += unrealized_pnl
                    
                    # 🔥 计算距离止损/止盈的距离（考虑做多/做空方向）
                    stop_loss = pos.get('stop_loss', 0)
                    take_profit = pos.get('take_profit', 0)
                    
                    if current_price > 0:
                        if side.lower() == 'long':
                            # 做多：止损在下方，止盈在上方
                            distance_to_stop_loss = ((current_price - stop_loss) / current_price) if stop_loss > 0 else 0
                            distance_to_take_profit = ((take_profit - current_price) / current_price) if take_profit > 0 else 0
                        else:
                            # 做空：止损在上方，止盈在下方
                            distance_to_stop_loss = ((stop_loss - current_price) / current_price) if stop_loss > 0 else 0
                            distance_to_take_profit = ((current_price - take_profit) / current_price) if take_profit > 0 else 0
                    else:
                        distance_to_stop_loss = 0
                        distance_to_take_profit = 0
                    
                    # 创建enriched position
                    enriched_pos = pos.copy()
                    enriched_pos.update({
                        'current_price': current_price,
                        'unrealized_pnl': unrealized_pnl,
                        'unrealized_pnl_percent': unrealized_pnl_percent,
                        'distance_to_stop_loss': distance_to_stop_loss,
                        'distance_to_take_profit': distance_to_take_profit
                    })
                    enriched_positions.append(enriched_pos)
                
                # 🔥🔥🔥 增强持仓管理检查（Rayner Teo风格）
                await self._enhanced_position_management(enriched_positions)
                
                # 🔥🔥🔥 检查并执行挂单
                await self._check_pending_orders()
                
                # 🔥🔥🔥 传统止盈止损检查（保底）
                await self._check_stop_loss_take_profit(enriched_positions)
                
                # 🔥 计算持仓统计数据（AIAnalyzer需要portfolio_stats参数）
                portfolio_stats = {
                    'positions': enriched_positions,
                    'total_positions': len(enriched_positions),
                    'total_invested': sum(p.get('amount', 0) for p in enriched_positions),
                    'symbols': [p.get('symbol') for p in enriched_positions],
                    'unrealized_pnl': total_pnl
                }
                
                # 🔥 从supervisor获取其他Agent的分析结果
                technical_analysis = {}
                orderbook_analysis = {}
                debate_signals = []
                if self.supervisor and hasattr(self.supervisor, 'shared_state'):
                    technical_analysis = self.supervisor.shared_state.get('technical_analysis', {})
                    orderbook_analysis = self.supervisor.shared_state.get('orderbook_analysis', {})
                    debate_signals = self.supervisor.shared_state.get('signals', [])  # 🔥 综合决策信号
                    self.logger.info(f"   📊 获取到分析数据: technical={len(technical_analysis)}, orderbook={len(orderbook_analysis)}, signals={len(debate_signals)}")
                
                # 使用AI分析器生成持仓组合建议（传入其他Agent的分析）
                self.logger.info(f"🤖 Calling AI for portfolio review...")
                self.logger.info(f"   Positions: {len(enriched_positions)}")
                self.logger.info(f"   Market data: {len(self.internal_state['market_data'])} symbols")
                self.logger.info(f"   Technical analysis: {len(technical_analysis)} symbols")
                
                portfolio_review = await self.ai_analyzer.generate_portfolio_review(
                    portfolio_stats=portfolio_stats,
                    market_data_dict=self.internal_state['market_data'],
                    technical_analysis=technical_analysis,
                    orderbook_analysis=orderbook_analysis
                )
                
                if portfolio_review:
                    self.logger.info(f"✅ AI portfolio review received")
                    # 保存建议到shared_state供Web UI使用
                    if self.supervisor and hasattr(self.supervisor, 'shared_state'):
                        self.supervisor.shared_state['portfolio_review'] = portfolio_review
                    
                    # 保存到internal_state
                    self.internal_state['portfolio_review'] = portfolio_review
                    self.internal_state['last_review_time'] = datetime.now()
                    
                    # 🔥 详细输出AI持仓审视结果
                    self.logger.info("=" * 80)
                    self.logger.info(f"💼 AI持仓审视报告")
                    self.logger.info("=" * 80)
                    self.logger.info(f"📊 持仓数量: {len(positions_list)}")
                    
                    # 🔥 输出每个持仓的AI建议（正确的格式是positions_analysis数组）
                    if 'positions_analysis' in portfolio_review:
                        for pos_analysis in portfolio_review['positions_analysis']:
                            symbol = pos_analysis.get('symbol', 'N/A')
                            action = pos_analysis.get('action', 'N/A')
                            urgency = pos_analysis.get('urgency', 'N/A')
                            percentage = pos_analysis.get('percentage', 0)
                            reasoning_points = pos_analysis.get('reasoning_points', [])
                            
                            self.logger.info(f"\n🔹 {symbol}:")
                            self.logger.info(f"   建议: {action.upper()}")
                            if percentage > 0:
                                self.logger.info(f"   比例: {percentage}%")
                            self.logger.info(f"   紧急度: {urgency}")
                            
                            # 输出分析要点（最多显示前3条）
                            if reasoning_points:
                                self.logger.info(f"   理由:")
                                for i, point in enumerate(reasoning_points[:3], 1):
                                    self.logger.info(f"     {point}")
                            
                            # 🔔 发送Telegram持仓管理通知（增量功能，不影响原有流程）
                            try:
                                from config import config
                                if config.TELEGRAM_ENABLED and config.TELEGRAM_NOTIFY_POSITION_MANAGEMENT:
                                    from utils.telegram_notifier import notify_position_management
                                    
                                    self.logger.info(f"📱 准备发送Telegram持仓管理通知: {symbol}")
                                    
                                    # 找到对应的持仓数据
                                    position_data = None
                                    for pos in enriched_positions:
                                        if pos.get('symbol') == symbol:
                                            position_data = pos
                                            break
                                    
                                    if position_data:
                                        # 准备通知数据
                                        recommendation_data = {
                                            'action': action,
                                            'percent': percentage,
                                            'urgency': urgency,
                                            'reasoning': '\n'.join(reasoning_points) if reasoning_points else 'AI建议',
                                            'current_price': position_data.get('current_price', 0)
                                        }
                                        
                                        # 发送通知（异步，不阻塞主流程）
                                        success = notify_position_management(position_data, recommendation_data)
                                        if success:
                                            self.logger.info(f"✅ Telegram持仓管理通知已发送: {symbol}")
                                        else:
                                            self.logger.debug(f"⏭️ Telegram持仓管理通知未发送: {symbol} (可能是HOLD建议)")
                                    else:
                                        self.logger.warning(f"⚠️ 未找到持仓数据，无法发送通知: {symbol}")
                                else:
                                    if not config.TELEGRAM_ENABLED:
                                        self.logger.debug(f"📱 Telegram通知未启用")
                                    elif not config.TELEGRAM_NOTIFY_POSITION_MANAGEMENT:
                                        self.logger.debug(f"📱 持仓管理通知已禁用")
                            except Exception as telegram_error:
                                # 通知失败不影响主流程
                                self.logger.warning(f"⚠️ Telegram持仓管理通知发送失败: {telegram_error}")
                                import traceback
                                self.logger.warning(traceback.format_exc())
                    
                    # 输出整体组合建议
                    if 'summary' in portfolio_review:
                        summary = portfolio_review['summary']
                        self.logger.info(f"\n📋 组合总结:")
                        # 🔥 修复：summary可能是字符串或字典
                        if isinstance(summary, dict):
                            self.logger.info(f"   {summary.get('overview', 'N/A')}")
                        else:
                            self.logger.info(f"   {summary}")
                    
                    if 'overall_recommendation' in portfolio_review:
                        self.logger.info(f"\n💡 整体建议:")
                        self.logger.info(f"   {portfolio_review['overall_recommendation']}")
                    
                    self.logger.info("=" * 80)
                    
                    # 广播建议
                    await self.broadcast(
                        MessageType.RISK_ALERT,
                        {
                            'type': 'portfolio_review',
                            'review': portfolio_review,
                            'positions_count': len(positions_list),
                            'timestamp': datetime.now().isoformat(),
                        },
                        priority=MessagePriority.HIGH
                    )
                    
                    # 检查是否有紧急建议
                    self._check_urgent_recommendations(portfolio_review)
                    
                    self.logger.info(
                        f"✅ Portfolio review complete: {len(positions_list)} positions analyzed"
                    )
                else:
                    self.logger.warning("⚠️ Portfolio review returned None")
            
            else:
                # 🔥 无持仓：分析市场机会，生成交易信号（使用传统筛选方法）
                self.logger.debug("📊 No positions - analyzing market opportunities...")
                
                # 从supervisor获取最新市场数据和技术分析
                if self.supervisor and hasattr(self.supervisor, 'shared_state'):
                    latest_data = self.supervisor.shared_state.get('latest_market_data', {})
                    technical_analysis = self.supervisor.shared_state.get('technical_analysis', {})
                    
                    if latest_data and technical_analysis:
                        # 🔥 直接使用传统筛选方法（更可靠）
                        market_opportunities = self._analyze_market_opportunities_simple(
                            latest_data,
                            technical_analysis
                        )
                        
                        if market_opportunities:
                            # 保存到shared_state供Web UI使用
                            self.supervisor.shared_state['market_opportunities'] = market_opportunities
                            self.internal_state['last_review_time'] = datetime.now()
                            
                            self.logger.info(
                                f"✅ Market analysis complete: {len(market_opportunities)} opportunities found"
                            )
                        else:
                            self.logger.debug("📊 No clear trading opportunities at the moment")
                    else:
                        self.logger.debug("⏳ No market data or technical analysis available yet")
                else:
                    self.logger.warning("⚠️ Supervisor not available")
                    
        except Exception as e:
            self.logger.error(f"❌ Main loop failed: {e}")
            import traceback
            self.logger.error(traceback.format_exc())
    
    def _analyze_market_opportunities_simple(
        self, 
        market_data: Dict[str, Any], 
        technical_analysis: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """
        分析市场机会（无持仓时）- 使用传统技术指标筛选
        
        Args:
            market_data: 市场数据
            technical_analysis: 技术分析结果
            
        Returns:
            List[Dict]: 交易机会列表
        """
        opportunities = []
        
        for symbol, data in market_data.items():
            tech_analysis = technical_analysis.get(symbol, {})
            
            # 检查是否有AI分析结果
            ai_used = tech_analysis.get('ai_used', False)
            
            # 只考虑有明确信号的币种
            recommendation = tech_analysis.get('recommendation', 'HOLD')
            confidence = tech_analysis.get('confidence', 0)
            score = tech_analysis.get('score', 0)
            
            # 筛选条件：BUY信号 + 置信度>50% + 评分>30
            if recommendation == 'BUY' and confidence >= 0.5 and score > 30:
                price = data.get('price', {}).get('current', 0)
                opportunities.append({
                    'symbol': symbol,
                    'signal': 'BUY',
                    'action': 'long',  # 🔥 前端期待的字段
                    'score': score,
                    'confidence': confidence,
                    'reasoning': tech_analysis.get('reasoning', ''),  # 🔥 完整推理过程
                    'price': price,
                    'timestamp': datetime.now().isoformat(),
                    'ai_generated': ai_used,  # 🔥 标记是否使用了AI
                    'time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),  # 🔥 前端显示时间
                    # 🔥 前端Trading Signals期待的字段
                    'time_type': 'AI推荐' if ai_used else '技术指标',
                    'holding_time': '根据市场情况',
                    'entry': f"${price:,.2f}",
                    'leverage': '3x',  # 默认杠杆
                    'position': '5%',  # 默认仓位
                    'stop_loss': f"${price * 0.97:,.2f}",  # 默认3%止损
                    'risk_pct': '-3%',
                    'take_profit': f"${price * 1.06:,.2f}",  # 默认6%止盈
                    'reward_pct': '+6%',
                })
            elif recommendation == 'SELL' and confidence >= 0.5 and score < -30:
                price = data.get('price', {}).get('current', 0)
                opportunities.append({
                    'symbol': symbol,
                    'signal': 'SHORT',  # 做空机会
                    'action': 'short',  # 🔥 前端期待的字段
                    'score': score,
                    'confidence': confidence,
                    'reasoning': tech_analysis.get('reasoning', ''),  # 🔥 完整推理过程
                    'price': price,
                    'timestamp': datetime.now().isoformat(),
                    'ai_generated': ai_used,
                    'time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                    # 🔥 前端Trading Signals期待的字段
                    'time_type': 'AI推荐' if ai_used else '技术指标',
                    'holding_time': '根据市场情况',
                    'entry': f"${price:,.2f}",
                    'leverage': '3x',
                    'position': '5%',
                    'stop_loss': f"${price * 1.03:,.2f}",  # 做空3%止损
                    'risk_pct': '-3%',
                    'take_profit': f"${price * 0.94:,.2f}",  # 做空6%止盈
                    'reward_pct': '+6%',
                })
        
        # 按置信度和评分排序
        opportunities.sort(key=lambda x: (x['confidence'], abs(x['score'])), reverse=True)
        
        return opportunities[:5]  # 只返回前5个最佳机会
    
    async def _handle_position_update(self, message: AgentMessage):
        """
        处理持仓更新
        
        Args:
            message: 持仓更新消息
        """
        symbol = message.data.get('symbol')
        position_data = message.data.get('position_data')
        
        if not symbol or not position_data:
            return None
        
        # 更新持仓
        if position_data.get('closed', False) or position_data.get('size', 0) == 0:
            # 持仓已关闭
            if symbol in self.internal_state['positions']:
                del self.internal_state['positions'][symbol]
                self.logger.info(f"📉 Position closed: {symbol}")
        else:
            # 持仓更新
            self.internal_state['positions'][symbol] = position_data
            self.logger.debug(f"📊 Position updated: {symbol}")
        
        # 触发立即审查（如果是用户手动操作）
        if message.data.get('manual_action', False):
            self.logger.info(f"🔄 Manual action on {symbol}, forcing portfolio review")
            self.internal_state['portfolio_review'] = None  # 清空旧建议
            # 下一个main_loop会立即审查
        
        return None
    
    async def _handle_data_update(self, message: AgentMessage):
        """
        处理市场数据更新
        
        保存市场数据供持仓监控使用
        """
        symbol = message.data.get('symbol')
        market_data = message.data.get('market_data')
        
        if symbol and market_data:
            self.internal_state['market_data'][symbol] = market_data
        
        return None
    
    async def _handle_trade_executed(self, message: AgentMessage):
        """
        处理交易执行通知
        
        更新持仓状态
        """
        symbol = message.data.get('symbol')
        action = message.data.get('action')
        
        self.logger.info(f"📥 Trade executed: {symbol} {action}")
        
        # 清空该币种的旧建议，等待下次审查
        if symbol in self.internal_state.get('portfolio_review', {}).get('positions', {}):
            self.internal_state['portfolio_review'] = None
            self.logger.info("🔄 Cleared portfolio review after trade execution")
        
        return None
    
    async def _handle_trade_signal(self, message: AgentMessage):
        """
        处理交易信号（来自DebateCoordinatorAgent）
        
        🔥 完整协作架构：风控审查交易信号
        
        1. 检查仓位限制
        2. 检查风险限制
        3. 通过则记录信号，拒绝则发出警告
        """
        symbol = message.data.get('symbol')
        action = message.data.get('action')
        confidence = message.data.get('confidence', 0)
        position_size = message.data.get('position_size', 0.05)
        
        self.logger.info(
            f"📥 Received trade signal: {symbol} {action} "
            f"(confidence={confidence:.2%}, size={position_size:.1%})"
        )
        
        # 风控检查
        risk_check = self._check_risk_limits(symbol, action, position_size)
        
        if risk_check['approved']:
            self.logger.info(
                f"✅ Signal approved: {symbol} {action} "
                f"({risk_check['reason']})"
            )
            
            # 信号已经被DebateCoordinatorAgent保存到shared_state
            # RiskManager只负责审查，不需要重复保存
            
        else:
            self.logger.warning(
                f"⚠️ Signal rejected: {symbol} {action} "
                f"({risk_check['reason']})"
            )
            
            # 发送风险警报
            await self.broadcast(
                MessageType.RISK_ALERT,
                {
                    'type': 'signal_rejected',
                    'symbol': symbol,
                    'action': action,
                    'reason': risk_check['reason'],
                    'timestamp': datetime.now().isoformat(),
                },
                priority=MessagePriority.HIGH
            )
        
        return None
    
    def _check_risk_limits(
        self, 
        symbol: str, 
        action: str, 
        position_size: float
    ) -> Dict[str, Any]:
        """
        检查风险限制
        
        Args:
            symbol: 交易对
            action: 动作（long/short）
            position_size: 仓位大小
            
        Returns:
            Dict: {'approved': bool, 'reason': str}
        """
        # 1. 检查仓位大小限制
        if position_size > self.max_position_size:
            return {
                'approved': False,
                'reason': f'Position size {position_size:.1%} exceeds limit {self.max_position_size:.1%}'
            }
        
        # 2. 检查是否已有该币种的仓位
        position_key = f"{symbol}_{action}"
        if position_key in self.internal_state['positions']:
            return {
                'approved': False,
                'reason': f'Already have an open {action} position for {symbol}'
            }
        
        # 3. 检查总仓位数量
        total_positions = len(self.internal_state['positions'])
        max_positions = self.config.get('max_positions', 5)
        if total_positions >= max_positions:
            return {
                'approved': False,
                'reason': f'Maximum positions limit reached ({total_positions}/{max_positions})'
            }
        
        # 4. 其他风控检查可以在这里添加
        
        return {
            'approved': True,
            'reason': 'All risk checks passed'
        }
    
    def _check_urgent_recommendations(self, portfolio_review: Dict):
        """
        检查是否有紧急建议
        
        Args:
            portfolio_review: 持仓组合审查结果
        """
        if not portfolio_review or 'positions' not in portfolio_review:
            return
        
        urgent_count = 0
        
        for symbol, review in portfolio_review['positions'].items():
            if not review:
                continue
            
            recommendation = review.get('recommendation', {})
            action = recommendation.get('action', '').lower()
            urgency = recommendation.get('urgency', '').lower()
            
            # 紧急减仓或平仓
            if action in ['reduce', 'close'] and urgency == 'high':
                urgent_count += 1
                self.logger.warning(
                    f"⚠️ URGENT: {symbol} - {action.upper()} "
                    f"(reason: {recommendation.get('reason', 'N/A')})"
                )
        
        if urgent_count > 0:
            # 发送紧急警报
            asyncio.create_task(
                self.broadcast(
                    MessageType.RISK_ALERT,
                    {
                        'type': 'urgent_action_required',
                        'count': urgent_count,
                        'message': f'{urgent_count}个持仓需要紧急处理',
                        'timestamp': datetime.now().isoformat(),
                    },
                    priority=MessagePriority.CRITICAL
                )
            )
    
    def get_portfolio_review(self) -> Optional[Dict]:
        """
        获取最新的持仓组合建议
        
        Returns:
            Dict: 持仓组合审查结果
        """
        return self.internal_state.get('portfolio_review')
    
    def get_positions(self) -> Dict[str, Any]:
        """
        获取所有持仓
        
        Returns:
            Dict: 持仓数据
        """
        return self.internal_state.get('positions', {})
    
    def _load_positions_from_file(self):
        """从文件加载持仓数据（🔥 带验证和自动修正）"""
        try:
            import json
            import os
            
            positions_file = 'data/positions.json'
            self.logger.info(f"📂 Loading positions from {positions_file}...")
            
            if os.path.exists(positions_file):
                with open(positions_file, 'r', encoding='utf-8') as f:
                    positions_list = json.load(f)
                
                self.logger.info(f"📄 Found {len(positions_list)} position(s) in file")
                
                # 🔥🔥🔥 验证并修正每个持仓的止盈止损
                needs_save = False
                for pos in positions_list:
                    symbol = pos.get('symbol')
                    side = pos.get('side', '').lower()
                    entry_price = pos.get('entry_price', 0)
                    stop_loss = pos.get('stop_loss', 0)
                    take_profit = pos.get('take_profit', 0)
                    
                    if entry_price <= 0:
                        continue
                    
                    fixed = False
                    
                    # 验证做多的止盈止损
                    if side == 'long':
                        # 止损应该 < 入场价
                        if stop_loss >= entry_price or stop_loss == 0:
                            old_sl = stop_loss
                            pos['stop_loss'] = entry_price * 0.988  # 1.2%止损
                            self.logger.warning(f"⚠️ {symbol} 做多止损错误（{old_sl:.6f} >= {entry_price:.6f}），自动修正为 {pos['stop_loss']:.6f}")
                            fixed = True
                        # 止盈应该 > 入场价
                        if take_profit <= entry_price or take_profit == 0:
                            old_tp = take_profit
                            pos['take_profit'] = entry_price * 1.024  # 2.4%止盈（2R）
                            self.logger.warning(f"⚠️ {symbol} 做多止盈错误（{old_tp:.6f} <= {entry_price:.6f}），自动修正为 {pos['take_profit']:.6f}")
                            fixed = True
                    
                    # 验证做空的止盈止损
                    elif side == 'short':
                        # 止损应该 > 入场价
                        if stop_loss <= entry_price or stop_loss == 0:
                            old_sl = stop_loss
                            pos['stop_loss'] = entry_price * 1.012  # 1.2%止损
                            self.logger.warning(f"⚠️ {symbol} 做空止损错误（{old_sl:.6f} <= {entry_price:.6f}），自动修正为 {pos['stop_loss']:.6f}")
                            fixed = True
                        # 止盈应该 < 入场价
                        if take_profit >= entry_price or take_profit == 0:
                            old_tp = take_profit
                            pos['take_profit'] = entry_price * 0.976  # 2.4%止盈（2R）
                            self.logger.warning(f"⚠️ {symbol} 做空止盈错误（{old_tp:.6f} >= {entry_price:.6f}），自动修正为 {pos['take_profit']:.6f}")
                            fixed = True
                    
                    if fixed:
                        needs_save = True
                        self.logger.info(f"✅ {symbol} {side.upper()} 止盈止损已修正：SL={pos['stop_loss']:.6f}, TP={pos['take_profit']:.6f}")
                
                # 🔥 如果有修正，保存回文件
                if needs_save:
                    self.logger.warning("=" * 80)
                    self.logger.warning("🔧 检测到错误的止盈止损，已自动修正并保存")
                    self.logger.warning("=" * 80)
                    with open(positions_file, 'w', encoding='utf-8') as f:
                        json.dump(positions_list, f, indent=2, ensure_ascii=False)
                    self.logger.info(f"💾 已保存修正后的持仓数据到 {positions_file}")
                
                # 转换为字典格式
                positions_dict = {}
                for pos in positions_list:
                    key = f"{pos['symbol']}_{pos['side']}"
                    positions_dict[key] = pos
                
                self.internal_state['positions'] = positions_dict
                self.logger.info(f"✅ Loaded {len(positions_dict)} positions from file")
                
                # 🔥 显示持仓详情
                if positions_dict:
                    self.logger.info("=" * 60)
                    self.logger.info("📊 Active Positions Loaded:")
                    for key, pos in positions_dict.items():
                        self.logger.info(f"   💼 {pos['symbol']} {pos['side'].upper()} {pos.get('leverage', 1)}x @ ${pos.get('entry_price', 0):.2f}")
                        self.logger.info(f"      Amount: ${pos.get('amount', 0):.2f} | SL: ${pos.get('stop_loss', 0):.2f} | TP: ${pos.get('take_profit', 0):.2f}")
                    self.logger.info("=" * 60)
                    self.logger.info(f"⏰ Portfolio review will run every {self.review_interval} seconds")
                    self.logger.info("=" * 60)
            else:
                self.logger.info("📂 No positions file found, starting with empty positions")
        except Exception as e:
            self.logger.error(f"❌ Error loading positions from file: {e}")
            import traceback
            self.logger.error(traceback.format_exc())
    
    async def _check_stop_loss_take_profit(self, enriched_positions: List[Dict[str, Any]]):
        """
        🔥🔥🔥 自动止盈止损检查
        
        检查所有持仓是否触及止盈或止损，如果触及则立即自动关闭仓位
        
        Args:
            enriched_positions: 包含当前价格和盈亏信息的持仓列表
        """
        import json
        
        positions_to_close = []
        
        for pos in enriched_positions:
            symbol = pos.get('symbol')
            side = pos.get('side', 'long').lower()
            current_price = pos.get('current_price', 0)
            entry_price = pos.get('entry_price', 0)
            stop_loss = pos.get('stop_loss', 0)
            take_profit = pos.get('take_profit', 0)
            unrealized_pnl = pos.get('unrealized_pnl', 0)
            amount = pos.get('amount', 0)
            leverage = pos.get('leverage', 1)
            
            # 跳过无效数据
            if not symbol or current_price <= 0 or entry_price <= 0:
                continue
            
            close_reason = None
            close_type = None
            
            # 🔥 检查止损（做多：价格跌破止损；做空：价格涨破止损）
            if stop_loss > 0:
                if side == 'long' and current_price <= stop_loss:
                    close_reason = f"触及止损 (${stop_loss:.8f})"
                    close_type = 'stop_loss'
                elif side == 'short' and current_price >= stop_loss:
                    close_reason = f"触及止损 (${stop_loss:.8f})"
                    close_type = 'stop_loss'
            
            # 🔥 检查止盈（做多：价格涨破止盈；做空：价格跌破止盈）
            if take_profit > 0 and not close_reason:
                if side == 'long' and current_price >= take_profit:
                    close_reason = f"触及止盈 (${take_profit:.8f})"
                    close_type = 'take_profit'
                elif side == 'short' and current_price <= take_profit:
                    close_reason = f"触及止盈 (${take_profit:.8f})"
                    close_type = 'take_profit'
            
            # 🔥 如果触及止盈或止损，标记为需要关闭
            if close_reason:
                positions_to_close.append({
                    'symbol': symbol,
                    'side': side,
                    'entry_price': entry_price,
                    'current_price': current_price,
                    'amount': amount,
                    'leverage': leverage,
                    'unrealized_pnl': unrealized_pnl,
                    'close_reason': close_reason,
                    'close_type': close_type,
                    'stop_loss': stop_loss,
                    'take_profit': take_profit
                })
        
        # 🔥 关闭触及止盈止损的仓位
        if positions_to_close:
            self.logger.info("=" * 80)
            self.logger.info(f"🚨 检测到 {len(positions_to_close)} 个持仓触及止盈/止损，立即自动关闭")
            self.logger.info("=" * 80)
            
            for pos_to_close in positions_to_close:
                await self._auto_close_position(pos_to_close)
    
    async def _auto_close_position(self, position: Dict[str, Any]):
        """
        🔥 自动关闭仓位
        
        Args:
            position: 需要关闭的仓位信息
        """
        import json
        
        symbol = position['symbol']
        side = position['side']
        close_reason = position['close_reason']
        close_type = position['close_type']
        current_price = position['current_price']
        unrealized_pnl = position['unrealized_pnl']
        amount = position['amount']
        entry_price = position['entry_price']
        leverage = position.get('leverage', 1)  # 🔥 提取杠杆倍数
        
        # 🔥 计算盈亏百分比
        pnl_percent = (unrealized_pnl / amount * 100) if amount > 0 else 0
        
        emoji = "🎯" if close_type == 'take_profit' else "🛡️"
        pnl_emoji = "💰" if unrealized_pnl > 0 else "💸"
        
        self.logger.info(f"{emoji} {symbol} {side.upper()}: {close_reason}")
        self.logger.info(f"   入场价: ${entry_price:.8f}")
        self.logger.info(f"   当前价: ${current_price:.8f}")
        self.logger.info(f"   {pnl_emoji} 盈亏: ${unrealized_pnl:+.2f} ({pnl_percent:+.2f}%)")
        
        try:
            # 🔥 从文件和内存中删除仓位
            positions_file = 'data/positions.json'
            positions_list = []
            
            if os.path.exists(positions_file):
                with open(positions_file, 'r', encoding='utf-8') as f:
                    positions_list = json.load(f)
            
            # 过滤掉要关闭的仓位
            positions_list = [
                p for p in positions_list 
                if not (p.get('symbol') == symbol and p.get('side') == side)
            ]
            
            # 保存更新后的仓位列表
            with open(positions_file, 'w', encoding='utf-8') as f:
                json.dump(positions_list, f, indent=2, ensure_ascii=False)
            
            # 从内存中删除
            key = f"{symbol}_{side}"
            if key in self.internal_state['positions']:
                del self.internal_state['positions'][key]
            
            # 更新supervisor的shared_state
            if self.supervisor and hasattr(self.supervisor, 'shared_state'):
                self.supervisor.shared_state['positions'] = positions_list
                # 清空portfolio_review强制重新生成
                self.supervisor.shared_state['portfolio_review'] = None
            
            self.logger.info(f"✅ 仓位已自动关闭: {symbol} {side.upper()}")
            
            # 🔥🔥🔥 将自动平仓记录写入decision_history.json（用于Performance Analytics）
            try:
                decision_history_file = 'data/decision_history.json'
                os.makedirs('data', exist_ok=True)
                
                # 读取现有的交易历史
                decisions = []
                if os.path.exists(decision_history_file):
                    try:
                        with open(decision_history_file, 'r', encoding='utf-8') as f:
                            decisions = json.load(f)
                    except Exception as read_err:
                        self.logger.warning(f"读取decision_history.json失败: {read_err}")
                        decisions = []
                
                # 添加自动平仓记录
                decision_entry = {
                    'symbol': symbol,
                    'side': side,
                    'action': 'auto_close',  # 标记为自动平仓
                    'close_type': close_type,  # 'stop_loss' or 'take_profit'
                    'entry_price': entry_price,
                    'close_price': current_price,
                    'amount': amount,
                    'leverage': leverage,
                    'realized_pnl': unrealized_pnl,
                    'realized_pnl_percent': pnl_percent,
                    'timestamp': datetime.now().isoformat(),
                    'status': 'closed',  # 标记为已平仓（Performance Analytics会统计）
                    'close_reason': close_reason
                }
                decisions.append(decision_entry)
                
                # 保存交易历史
                with open(decision_history_file, 'w', encoding='utf-8') as f:
                    json.dump(decisions, f, indent=2, ensure_ascii=False)
                
                self.logger.info(f"📝 自动平仓记录已保存到decision_history.json: {symbol} {side.upper()} (盈亏: ${unrealized_pnl:+.2f})")
                
            except Exception as history_err:
                self.logger.warning(f"⚠️ 保存自动平仓记录失败（不影响平仓操作）: {history_err}")
                import traceback
                self.logger.warning(traceback.format_exc())
            
            # 🔥 发送Telegram通知
            try:
                from config import config
                if config.TELEGRAM_ENABLED and config.TELEGRAM_NOTIFY_POSITION_ALERT:
                    from utils.telegram_notifier import notify_position_alert
                    
                    # 🔥 准备警报数据（正确格式）
                    alert_data = {
                        'symbol': symbol,
                        'type': '自动止盈止损',
                        'severity': 'high' if close_type == 'stop_loss' else 'medium',
                        'message': f"""{symbol} {side.upper()} {position.get('leverage', 1)}x

{close_reason}

入场价: ${entry_price:.8f}
平仓价: ${current_price:.8f}
{pnl_emoji} 盈亏: ${unrealized_pnl:+.2f} ({pnl_percent:+.2f}%)

仓位已自动关闭"""
                    }
                    
                    success = notify_position_alert(alert_data)
                    
                    if success:
                        self.logger.info(f"✅ Telegram止盈止损通知已发送: {symbol}")
                    else:
                        self.logger.debug(f"⏭️ Telegram通知未发送: {symbol}")
            except Exception as telegram_error:
                self.logger.warning(f"⚠️ Telegram通知发送失败: {telegram_error}")
                import traceback
                self.logger.warning(traceback.format_exc())
            
        except Exception as e:
            self.logger.error(f"❌ 自动关闭仓位失败 {symbol} {side}: {e}")
            import traceback
            self.logger.error(traceback.format_exc())
    
    # ═══════════════════════════════════════════════════════════
    # 🔥 新增方法：增强持仓管理（Rayner Teo风格）
    # ═══════════════════════════════════════════════════════════
    
    async def _enhanced_position_management(self, enriched_positions: List[Dict[str, Any]]):
        """
        增强持仓管理（Rayner Teo风格）
        
        新增检查：
        1. 反转退出检测（Opposite Pin Bar / Break of Structure）
        2. 时间止损（好信号应该快速获利）
        3. Trailing Stop更新（Chandelier Exit / Structure）
        4. 阶梯移动止损（配合分批止盈）
        
        优先级：反转退出 > 时间止损 > Trailing Stop > 传统止盈止损
        """
        try:
            import json
            
            positions_to_close = []
            
            for pos in enriched_positions:
                symbol = pos.get('symbol')
                side = pos.get('side', 'long').lower()
                current_price = pos.get('current_price', 0)
                
                # 获取市场数据
                market_data = self.internal_state['market_data'].get(symbol)
                if not market_data:
                    continue
                
                # ═════════════════════════════════════════
                # 检查1：反转退出（优先级最高）
                # 🔥 修复：基于策略类型判断是否应用反转退出
                # ═════════════════════════════════════════
                
                # 🔥 基于trading_strategy字段判断持仓类型
                trading_strategy = pos.get('trading_strategy', '')
                leverage = pos.get('leverage', 1)
                
                # 短线策略：short_term开头、scalping、超短线等
                is_short_term = (
                    trading_strategy.startswith('short_term') or 
                    trading_strategy.startswith('scalping') or
                    '超短线' in trading_strategy or
                    '日内' in trading_strategy
                )
                
                # 常规策略：smc_hybrid, smc_trend, smc_ranging等
                is_regular = trading_strategy in ['smc_hybrid', 'smc_trend', 'smc_ranging']
                
                if is_short_term:
                    # 短线持仓：应用严格的反转退出逻辑
                    reversal_check = self.short_term_manager._check_reversal_exit(
                        pos, current_price, market_data
                    )
                    
                    if reversal_check.get('should_exit'):
                        self.logger.warning(f"🔄 {symbol} 短线持仓({trading_strategy})检测到反转：{reversal_check['reason']}")
                        positions_to_close.append({
                            'symbol': symbol,
                            'side': side,
                            'entry_price': pos.get('entry_price'),
                            'current_price': current_price,
                            'amount': pos.get('amount'),
                            'leverage': pos.get('leverage'),
                            'unrealized_pnl': pos.get('unrealized_pnl'),
                            'close_reason': f"短线反转退出：{reversal_check['reason']}",
                            'close_type': 'reversal_exit',
                            'stop_loss': pos.get('stop_loss'),
                            'take_profit': pos.get('take_profit'),
                            'urgency': reversal_check.get('urgency', 'high')
                        })
                        continue  # 跳过后续检查
                else:
                    # 🔥 常规持仓和其他策略：不应用短线反转退出
                    if is_regular:
                        self.logger.debug(f"📊 {symbol} 常规持仓({trading_strategy}, 杠杆{leverage}x)，跳过短线反转检测")
                    else:
                        self.logger.debug(f"📊 {symbol} 未知策略({trading_strategy})，跳过短线反转检测")
                
                # ═════════════════════════════════════════
                # 检查2：时间止损
                # ═════════════════════════════════════════
                
                entry_price = pos.get('entry_price', 0)
                open_time = pos.get('open_time')
                
                # 🔥 提前计算pnl_pct（避免UnboundLocalError）
                if side == 'long':
                    pnl_pct = (current_price - entry_price) / entry_price if entry_price > 0 else 0
                else:
                    pnl_pct = (entry_price - current_price) / entry_price if entry_price > 0 else 0
                
                if open_time and entry_price > 0:
                    if isinstance(open_time, str):
                        open_time = datetime.fromisoformat(open_time)
                    
                    holding_minutes = (datetime.now() - open_time).total_seconds() / 60
                    
                    time_check = self.short_term_manager._check_time_based_exit(
                        pos, holding_minutes, pnl_pct
                    )
                    
                    if time_check.get('should_exit'):
                        self.logger.warning(f"⏰ {symbol} 时间止损：{time_check['reason']}")
                        positions_to_close.append({
                            'symbol': symbol,
                            'side': side,
                            'entry_price': entry_price,
                            'current_price': current_price,
                            'amount': pos.get('amount'),
                            'leverage': pos.get('leverage'),
                            'unrealized_pnl': pos.get('unrealized_pnl'),
                            'close_reason': f"时间止损：{time_check['reason']}",
                            'close_type': 'time_stop',
                            'stop_loss': pos.get('stop_loss'),
                            'take_profit': pos.get('take_profit'),
                            'urgency': 'medium'
                        })
                        continue
                
                # ═════════════════════════════════════════
                # 检查3：更新Trailing Stop
                # ═════════════════════════════════════════
                
                # 构建市场数据字典和持仓字典
                market_data_dict = {symbol: market_data}
                positions_dict = {f"{symbol}_{side}": pos}
                
                # 更新移动止损
                self.trailing_manager.update_all_trailing_stops(
                    positions_dict,
                    market_data_dict
                )
                
                # 更新回internal_state
                if f"{symbol}_{side}" in self.internal_state['positions']:
                    self.internal_state['positions'][f"{symbol}_{side}"].update(pos)
                
                # ═════════════════════════════════════════
                # 检查4：分批止盈 + 阶梯移动
                # ═════════════════════════════════════════
                
                tp_check = self.short_term_manager._check_take_profit_levels(
                    pos, current_price, pnl_pct
                )
                
                if tp_check.get('should_close'):
                    close_pct = tp_check.get('close_percentage', 100)
                    
                    self.logger.info(f"🎯 {symbol} 分批止盈：{tp_check['reason']}")
                    
                    if close_pct >= 100:
                        # 全部平仓
                        positions_to_close.append({
                            'symbol': symbol,
                            'side': side,
                            'entry_price': entry_price,
                            'current_price': current_price,
                            'amount': pos.get('amount'),
                            'leverage': pos.get('leverage'),
                            'unrealized_pnl': pos.get('unrealized_pnl'),
                            'close_reason': tp_check['reason'],
                            'close_type': 'take_profit',
                            'stop_loss': pos.get('stop_loss'),
                            'take_profit': pos.get('take_profit'),
                            'urgency': 'low'
                        })
                    else:
                        # 部分平仓（记录但不触发auto_close）
                        self.logger.info(f"📉 {symbol} 部分平仓{close_pct}%，剩余{100-close_pct}%继续持有")
                        # 更新仓位金额
                        pos['amount'] = pos['amount'] * (100 - close_pct) / 100
                        pos['closed_batches'] = pos.get('closed_batches', 0) + 1
                        
                        # 更新到文件
                        await self._update_position_in_file(symbol, side, pos)
            
            # 🔥 执行平仓
            if positions_to_close:
                self.logger.info("=" * 80)
                self.logger.info(f"🚨 增强管理检测到 {len(positions_to_close)} 个持仓需要关闭")
                self.logger.info("=" * 80)
                
                for pos_to_close in positions_to_close:
                    await self._auto_close_position(pos_to_close)
        
        except Exception as e:
            self.logger.error(f"❌ 增强持仓管理检查失败: {e}")
            import traceback
            self.logger.error(traceback.format_exc())
    
    async def _check_pending_orders(self):
        """
        检查并执行挂单
        
        Rayner Teo理念：使用Stop Order避免追高杀跌
        """
        try:
            # 获取所有市场数据
            market_data_dict = self.internal_state.get('market_data', {})
            
            if not market_data_dict:
                return
            
            # 检查挂单
            executed_orders = self.pending_order_manager.check_and_execute_orders(
                market_data_dict
            )
            
            # 执行触发的订单
            for order in executed_orders:
                self.logger.info(f"✅ 执行挂单：{order['symbol']} {order['action'].upper()} @ ${order.get('executed_price', 0):.6f}")
                
                # 转换为持仓
                await self._execute_pending_order(order)
        
        except Exception as e:
            self.logger.error(f"❌ 挂单检查失败: {e}")
            import traceback
            self.logger.error(traceback.format_exc())
    
    async def _execute_pending_order(self, order: Dict):
        """
        执行挂单 → 创建持仓
        
        Args:
            order: 触发的挂单
        """
        try:
            import json
            
            symbol = order['symbol']
            side = order['action']
            entry_price = order.get('executed_price', order.get('limit_price'))
            
            # 创建持仓
            position = {
                'symbol': symbol,
                'side': side,
                'entry_price': entry_price,
                'current_price': entry_price,
                'amount': order.get('position_size', 300),
                'leverage': order.get('leverage', 20),
                'stop_loss': order.get('stop_loss'),
                'take_profit': order.get('take_profit'),
                'trading_strategy': order.get('strategy', 'pending_order'),
                'expected_duration': '1-4h',
                'open_time': datetime.now().isoformat(),
                'from_pending_order': True,
                'order_id': order.get('order_id')
            }
            
            # 保存到positions.json
            positions_file = 'data/positions.json'
            positions_list = []
            
            if os.path.exists(positions_file):
                with open(positions_file, 'r', encoding='utf-8') as f:
                    positions_list = json.load(f)
            
            positions_list.append(position)
            
            with open(positions_file, 'w', encoding='utf-8') as f:
                json.dump(positions_list, f, indent=2, ensure_ascii=False)
            
            # 更新内存
            key = f"{symbol}_{side}"
            self.internal_state['positions'][key] = position
            
            # 从挂单列表中删除
            order_id = order.get('order_id')
            if order_id in self.pending_order_manager.pending_orders:
                del self.pending_order_manager.pending_orders[order_id]
                self.pending_order_manager._save_orders()
            
            self.logger.info(f"✅ 挂单已执行并转为持仓：{symbol} {side.upper()} @ ${entry_price:.6f}")
        
        except Exception as e:
            self.logger.error(f"❌ 执行挂单失败: {e}")
            import traceback
            self.logger.error(traceback.format_exc())
    
    async def _update_position_in_file(self, symbol: str, side: str, updated_pos: Dict):
        """
        更新文件中的持仓数据
        
        用于部分平仓后更新仓位
        """
        try:
            import json
            
            positions_file = 'data/positions.json'
            positions_list = []
            
            if os.path.exists(positions_file):
                with open(positions_file, 'r', encoding='utf-8') as f:
                    positions_list = json.load(f)
            
            # 找到并更新
            for pos in positions_list:
                if pos.get('symbol') == symbol and pos.get('side') == side:
                    pos.update(updated_pos)
                    break
            
            # 保存
            with open(positions_file, 'w', encoding='utf-8') as f:
                json.dump(positions_list, f, indent=2, ensure_ascii=False)
            
            self.logger.info(f"💾 更新持仓文件：{symbol} {side.upper()}")
        
        except Exception as e:
            self.logger.error(f"❌ 更新持仓文件失败: {e}")

