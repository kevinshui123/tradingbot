"""
Debate Coordinator Agent V2 - 辩论协调员 (重构版)

职责：
1. 接收看涨研究员(BullishResearcher)的看涨案例报告
2. 接收看跌研究员(BearishResearcher)的看跌案例报告
3. 组织"辩论"：权衡双方论据
4. 综合所有分析层数据
5. 调用DeepSeek AI进行最终决策
6. 输出最终交易信号

这个版本实现了真正的"辩论"机制
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import asyncio
from typing import Dict, Any, List, Optional
from datetime import datetime, timedelta
from loguru import logger

from agents.base_agent import BaseAgent, MessageType, MessagePriority
from src.ai_analyzer import AIAnalyzer
from src.market_state_analyzer import MarketStateAnalyzer  # 🔥 新增：市场状态判断器


class DebateCoordinatorAgentV2(BaseAgent):
    """
    辩论协调Agent V2
    
    接收看涨/看跌研究报告，组织辩论，生成最终交易信号
    """
    
    def __init__(self, name: str, config: Dict[str, Any], message_bus=None):
        super().__init__(name, config, message_bus)
        
        # AI分析器
        self.ai_analyzer = AIAnalyzer()
        
        # 🔥 市场状态分析器
        self.market_state_analyzer = MarketStateAnalyzer()
        
        # 内部状态
        self.internal_state = {
            'research_reports': {},  # symbol -> {'bullish': report, 'bearish': report}
            'debate_results': {},    # symbol -> debate_result
            'signals': {},           # symbol -> final_signal
            'last_signal_time': {}   # symbol -> timestamp
        }
        
        # 配置
        self.min_confidence = float(config.get('min_confidence', 0.75))  # 🔥 提高到75%确保高质量信号
        self.signal_cooldown = int(config.get('signal_cooldown', 0))  # 🔥 禁用冷却时间，不限制频率
        
        logger.info("🎭 Debate Coordinator Agent V2 initialized")
    
    async def initialize(self):
        """初始化Agent"""
        # 订阅研究报告
        self.message_bus.subscribe(MessageType.RESEARCH_REPORT, self.name)
        # 🔥 短线信号由TechnicalAnalyst直接处理，DebateCoordinator不需要订阅
        # self.message_bus.subscribe(MessageType.SIGNAL_GENERATED, self.name)
        
        # 内部队列：存储从TechnicalAnalyst接收的短线信号
        self.short_term_signals_received = {}  # {symbol: decision}
        
        # 注册消息处理器
        self.register_handler(MessageType.RESEARCH_REPORT, self._handle_research_report)
        # 🔥 注释掉：短线信号由TechnicalAnalyst直接处理，不需要DebateCoordinator
        # self.register_handler(MessageType.SIGNAL_GENERATED, self._handle_short_term_signal)
        
        logger.info(f"🎭 {self.name} initialized and subscribed to RESEARCH_REPORT")
    
    async def main_loop(self):
        """主循环：检查是否可以生成信号（单次执行，由BaseAgent控制循环）"""
        try:
            # 检查每个币种是否收集到看涨和看跌报告
            reports_count = len(self.internal_state['research_reports'])
            if reports_count > 0:
                logger.debug(f"🎯 DebateCoordinator: Checking {reports_count} symbols for complete reports")
            
            for symbol, reports in list(self.internal_state['research_reports'].items()):
                if self._has_both_reports(symbol):
                    logger.info(f"🎯 DebateCoordinator: {symbol} has both reports, starting debate")
                    await self._conduct_debate_and_generate_signal(symbol)
            
        except Exception as e:
            logger.error(f"Error in DebateCoordinator main loop: {e}")
    
    def _has_both_reports(self, symbol: str) -> bool:
        """检查是否同时有看涨和看跌报告"""
        reports = self.internal_state['research_reports'].get(symbol, {})
        return 'bullish' in reports and 'bearish' in reports
    
    async def _conduct_debate_and_generate_signal(self, symbol: str):
        """
        进行辩论并生成最终信号
        
        Args:
            symbol: 交易对
        """
        # 检查冷却时间
        last_time = self.internal_state['last_signal_time'].get(symbol)
        if last_time:
            elapsed = (datetime.now() - last_time).total_seconds()
            if elapsed < self.signal_cooldown:
                logger.info(f"⏰ {symbol} 在冷却中 ({elapsed:.0f}s / {self.signal_cooldown}s)")
                return
        else:
            logger.info(f"✅ {symbol} 首次辩论，无冷却限制")
        
        logger.info(f"🎯 开始辩论 {symbol}...")
        
        # 获取看涨和看跌报告
        reports = self.internal_state['research_reports'].get(symbol, {})
        bullish_report = reports.get('bullish', {})
        bearish_report = reports.get('bearish', {})
        
        # 🎭 辩论阶段：权衡双方论据
        debate_result = self._conduct_debate(symbol, bullish_report, bearish_report)
        
        logger.info(f"🎭 Debate结果 {symbol}:")
        logger.info(f"   看涨评分: {bullish_report.get('score', 0):.0f} ({bullish_report.get('point_count', 0)}个论据)")
        logger.info(f"   看跌评分: {bearish_report.get('score', 0):.0f} ({bearish_report.get('point_count', 0)}个论据)")
        logger.info(f"   辩论结论: {debate_result['conclusion']} (置信度: {debate_result['confidence']:.1%})")
        
        # 如果置信度不足，不生成信号
        if debate_result['confidence'] < self.min_confidence:
            logger.info(f"⚠️ {symbol} 辩论置信度过低 ({debate_result['confidence']:.1%} < {self.min_confidence:.1%})，跳过信号生成")
            # 清空报告，等待下一轮
            del self.internal_state['research_reports'][symbol]
            return
        
        # 🤖 AI决策阶段：调用DeepSeek进行最终决策
        try:
            # 🔥 检查是否已有持仓，如果有则跳过信号生成（多重检查）
            has_position = False
            
            # 方法1：从RiskManagerAgent获取持仓信息
            if hasattr(self, 'supervisor') and hasattr(self.supervisor, 'shared_state'):
                existing_positions = []
                risk_manager = self.supervisor.internal_state.get('agents', {}).get('RiskManagerAgent')
                if risk_manager and hasattr(risk_manager, 'internal_state'):
                    existing_positions = list(risk_manager.internal_state.get('positions', {}).values())
                
                # 检查是否已有该币种的持仓
                for pos in existing_positions:
                    if pos.get('symbol') == symbol:
                        logger.info(f"⏭️ {symbol} 已有持仓（{pos.get('side')}），跳过信号生成，交由持仓AI管理")
                        has_position = True
                        break
            
            # 方法2：从positions.json文件检查（更可靠）
            if not has_position:
                import json
                import os
                positions_file = 'data/positions.json'
                if os.path.exists(positions_file):
                    try:
                        with open(positions_file, 'r', encoding='utf-8') as f:
                            positions = json.load(f)
                            for pos in positions:
                                if pos.get('symbol') == symbol:
                                    logger.info(f"⏭️ {symbol} 已有持仓（从文件检测，{pos.get('side')}），跳过信号生成")
                                    has_position = True
                                    break
                    except Exception as e:
                        logger.warning(f"⚠️ 读取positions.json失败: {e}")
            
            # 如果确认有持仓，清空报告并返回
            if has_position:
                del self.internal_state['research_reports'][symbol]
                return
            
            # 从shared_state获取市场数据（用于AI分析）
            market_data_dict = self.supervisor.shared_state.get('latest_market_data', {})
            market_data = market_data_dict.get(symbol, {})
            
            if not market_data:
                logger.warning(f"⚠️ {symbol} No market data available")
                return
            
            logger.info(f"🤖 {symbol} 调用AI进行最终决策...")
            
            # 🔥 从shared_state获取订单簿分析数据
            orderbook_analysis_dict = self.supervisor.shared_state.get('orderbook_analysis', {})
            orderbook_analysis = orderbook_analysis_dict.get(symbol, None)
            
            if orderbook_analysis:
                logger.info(f"✅ {symbol} 订单簿数据可用: 失衡度={orderbook_analysis.get('imbalance', 0):.1f}%")
            else:
                logger.warning(f"⚠️ {symbol} 订单簿数据不可用，将使用研究报告中的数据")
            
            # 调用AI分析器的综合决策方法
            logger.info(f"🤖 {symbol} 开始调用AI synthesize_signal（完整SMC框架）...")
            
            # 🔥 提取SMC分析数据
            smc_analysis = market_data.get('smc_analysis', None)
            if smc_analysis:
                logger.info(f"✅ {symbol} SMC分析数据可用: 1h结构={smc_analysis.get('structures', {}).get('1h', {}).get('structure', 'unknown')}")
            else:
                logger.warning(f"⚠️ {symbol} SMC分析数据不可用")
            
            # 🔥🔥🔥 新增：市场状态分析（智能路由的核心）
            logger.info(f"🔍 {symbol} 开始分析市场状态（ranging/bullish/bearish/strong_trend）...")
            try:
                btc_data = market_data_dict.get('BTC/USDT', {})
                eth_data = market_data_dict.get('ETH/USDT', {})
                
                market_state = self.market_state_analyzer.analyze(
                    btc_data=btc_data,
                    eth_data=eth_data,
                    symbol_data=market_data,
                    smc_analysis=smc_analysis
                )
                
                logger.info(f"📊 {symbol} 市场状态判定: {market_state.get('state', 'unknown')} (置信度: {market_state.get('confidence', 0):.1%})")
                logger.info(f"📝 {symbol} 判断理由: {market_state.get('reasoning', '')}")
                
            except Exception as market_state_error:
                logger.error(f"❌ {symbol} 市场状态分析失败: {market_state_error}")
                # 失败时默认为ranging（保守）
                market_state = {
                    'state': 'ranging',
                    'confidence': 0.5,
                    'reasoning': f'市场状态分析失败，默认震荡市: {str(market_state_error)}'
                }
            
            # 🔥🔥🔥 根据市场状态重新执行SMC分析（优化OB/FVG识别周期）
            try:
                logger.info(f"🔄 {symbol} 根据市场状态 '{market_state.get('state')}' 重新执行SMC分析...")
                from src.smart_money_analyzer import SmartMoneyAnalyzer
                smc_analyzer_temp = SmartMoneyAnalyzer()
                
                smc_analysis = await smc_analyzer_temp.analyze_all(
                    symbol=symbol,
                    multi_tf_data=market_data.get('multi_timeframe_data', {}),
                    orderbook_data=orderbook_analysis if orderbook_analysis else {},
                    market_state=market_state  # 🔥 关键：传递market_state动态调整OB/FVG周期
                )
                
                ob_bullish = len(smc_analysis.get('order_blocks', {}).get('bullish', []))
                ob_bearish = len(smc_analysis.get('order_blocks', {}).get('bearish', []))
                logger.info(f"✅ {symbol} SMC重新分析完成 (OB={ob_bullish}多/{ob_bearish}空)")
                
            except Exception as smc_reanalysis_error:
                logger.error(f"❌ {symbol} SMC重新分析失败: {smc_reanalysis_error}")
                import traceback
                logger.error(traceback.format_exc())
                # 保持原有的SMC分析结果（DataCollector中计算的）
                pass
            
            final_decision = await self.ai_analyzer.synthesize_signal(
                symbol=symbol,
                technical_analysis=self._format_for_ai(bullish_report, bearish_report, debate_result),
                orderbook_analysis=orderbook_analysis,  # 传递实际的订单簿数据
                market_data=market_data,
                market_data_dict=market_data_dict,  # 🔥 传递所有市场数据用于大盘监控
                smc_analysis=smc_analysis,  # 🔥 传递Smart Money Concepts完整分析
                market_state=market_state  # 🔥🔥🔥 新增：传递市场状态用于智能路由
            )
            logger.info(f"✅ {symbol} AI调用成功! action={final_decision.action}, confidence={final_decision.confidence:.1%}")
            
            # 构建最终信号
            current_time = datetime.now()
            signal_data = {
                'symbol': symbol,
                'signal_type': 'regular',  # 🔥 添加信号类型：普通策略信号
                'action': final_decision.action,
                'entry': final_decision.entry_price,
                'entry_price': final_decision.entry_price,  # 🔥 添加entry_price字段（前端期望）
                'stop_loss': final_decision.stop_loss,
                'take_profit': final_decision.take_profit,
                'position_size': final_decision.position_size,
                'leverage': final_decision.leverage,
                'confidence': final_decision.confidence,
                'time_type': final_decision.trading_strategy,
                'trading_strategy': final_decision.trading_strategy,  # 🔥 添加trading_strategy字段（分类逻辑使用）
                'holding_time': final_decision.expected_duration,
                'expected_duration': final_decision.expected_duration,  # 🔥 添加expected_duration字段（分类逻辑使用）
                'reasoning': final_decision.reasoning,
                'timestamp': current_time.isoformat(),
                'time': current_time.strftime('%Y-%m-%d %H:%M:%S'),  # 🔥 添加time字段供前端使用
                
                # 🎭 辩论详情
                'debate': {
                    'bullish_score': bullish_report.get('score', 0),
                    'bearish_score': bearish_report.get('score', 0),
                    'conclusion': debate_result['conclusion'],
                    'debate_confidence': debate_result['confidence']
                }
            }
            
            # 保存信号（所有信号都保存到内部状态，但只有long/short显示在UI）
            self.internal_state['signals'][symbol] = signal_data
            
            # 🔥 只保存long/short信号到supervisor（hold信号不显示在UI）
            logger.info(f"🔍 检查信号类型: {symbol} action={final_decision.action}")
            if final_decision.action in ['long', 'short']:
                logger.info(f"✅ {symbol} 是开仓信号（{final_decision.action}），准备保存文件和发送Telegram通知")
                # 🔥🔥🔥 只有实际开仓信号（long/short）才记录冷却时间
                # HOLD信号不冷却，允许市场条件改善后立即重新分析
                self.internal_state['last_signal_time'][symbol] = datetime.now()
                logger.info(f"⏰ {symbol} 开仓信号已生成，进入冷却期（{self.signal_cooldown}秒）")
                # 🔥 保存信号到文件系统（用于持仓AI获取原始策略）
                logger.info(f"💾 开始保存{symbol}信号到文件...")
                try:
                    import os
                    import json
                    
                    signals_dir = 'signals'
                    os.makedirs(signals_dir, exist_ok=True)
                    
                    # 文件名格式: YYYYMMDD_HHMMSS_SYMBOL_direction.json
                    timestamp_str = current_time.strftime('%Y%m%d_%H%M%S')
                    symbol_clean = symbol.replace('/', '_').replace('-', '_')
                    filename = f"{timestamp_str}_{symbol_clean}_{final_decision.action}.json"
                    filepath = os.path.join(signals_dir, filename)
                    
                    # 完整信号数据（包含策略信息）
                    full_signal_data = {
                        'symbol': symbol,
                        'timestamp': current_time.isoformat(),
                        'decision': {
                            'action': final_decision.action,
                            'entry_price': final_decision.entry_price,
                            'stop_loss': final_decision.stop_loss,
                            'take_profit': final_decision.take_profit,
                            'position_size': final_decision.position_size,
                            'leverage': final_decision.leverage,
                            'confidence': final_decision.confidence,
                            'strategy_used': getattr(final_decision, 'trading_strategy', 'unknown'),  # 🔥 策略信息（兼容处理）
                            'trading_strategy': final_decision.trading_strategy,
                            'expected_duration': final_decision.expected_duration,
                            'reasoning': final_decision.reasoning,
                            'strategy_details': getattr(final_decision, 'strategy_details', None)  # 🔥 保存完整策略细节
                        },
                        'debate': signal_data.get('debate', {}),
                        'market_context': {
                            'btc_price': market_data_dict.get('BTC/USDT', {}).get('price', {}).get('last', 0),
                            'eth_price': market_data_dict.get('ETH/USDT', {}).get('price', {}).get('last', 0),
                            'symbol_price': final_decision.entry_price,
                            'symbol_change_24h': market_data.get('price', {}).get('change_24h', 0)
                        }
                    }
                    
                    with open(filepath, 'w', encoding='utf-8') as f:
                        json.dump(full_signal_data, f, indent=2, ensure_ascii=False)
                    
                    logger.info(f"💾 信号已保存到文件: {filename}")
                    
                    # 🔔 发送Telegram通知（增量功能，不影响原有流程）
                    try:
                        from config import config
                        logger.info(f"📱 检查Telegram通知配置: ENABLED={config.TELEGRAM_ENABLED}, NOTIFY_NEW_SIGNAL={config.TELEGRAM_NOTIFY_NEW_SIGNAL}")
                        
                        if config.TELEGRAM_ENABLED and config.TELEGRAM_NOTIFY_NEW_SIGNAL:
                            from utils.telegram_notifier import notify_new_signal
                            
                            logger.info(f"📱 准备发送Telegram新信号通知: {symbol} {final_decision.action.upper()} (置信度: {final_decision.confidence*100:.0f}%)")
                            
                            # 准备通知数据
                            notification_data = {
                                'symbol': symbol,
                                'action': final_decision.action,
                                'entry_price': final_decision.entry_price,
                                'stop_loss': final_decision.stop_loss,
                                'take_profit': final_decision.take_profit,
                                'confidence': final_decision.confidence,
                                'leverage': final_decision.leverage,
                                'position_size': final_decision.position_size,
                                'trading_strategy': final_decision.trading_strategy,
                                'reasoning': final_decision.reasoning
                            }
                            
                            # 发送通知（异步，不阻塞主流程）
                            success = notify_new_signal(notification_data)
                            if success:
                                logger.info(f"✅ Telegram新信号通知已发送: {symbol}")
                            else:
                                logger.warning(f"⚠️ Telegram新信号通知未发送: {symbol} (可能因置信度过滤)")
                        else:
                            logger.debug(f"📱 Telegram新信号通知已禁用")
                    except Exception as telegram_error:
                        # 通知失败不影响主流程
                        logger.warning(f"⚠️ Telegram通知发送失败（不影响交易）: {telegram_error}")
                        import traceback
                        logger.warning(traceback.format_exc())
                    
                except Exception as save_error:
                    logger.error(f"Failed to save signal to file: {save_error}")
                
                # 去重：检查是否已存在该币种的信号
                # 🔥 优化：只有在新信号是long/short时才更新，如果是hold则保留原信号
                existing_index = None
                for i, existing_signal in enumerate(self.supervisor.shared_state['signals']):
                    if existing_signal.get('symbol') == symbol:
                        existing_index = i
                        break
                
                if existing_index is not None:
                    # 🔥 如果新信号是hold但旧信号是long/short，保留旧信号（避免覆盖）
                    old_action = self.supervisor.shared_state['signals'][existing_index].get('action', '')
                    if final_decision.action == 'hold' and old_action in ['long', 'short']:
                        logger.info(f"⚪ {symbol} 新分析为HOLD，但保留原信号{old_action.upper()}（避免误删）")
                    else:
                        # 更新现有信号
                        self.supervisor.shared_state['signals'][existing_index] = signal_data
                        logger.info(f"🔄 Signal updated in UI: {symbol} {final_decision.action.upper()}")
                else:
                    # 添加新信号（只添加long/short，不添加hold）
                    if final_decision.action in ['long', 'short']:
                        self.supervisor.shared_state['signals'].insert(0, signal_data)
                        logger.info(f"✅ Signal added to UI: {symbol} {final_decision.action.upper()}")
                    else:
                        logger.info(f"⚪ {symbol} 分析结果为HOLD，不添加到信号列表")
                
                # 保持最新20个信号
                if len(self.supervisor.shared_state['signals']) > 20:
                    self.supervisor.shared_state['signals'] = self.supervisor.shared_state['signals'][:20]
            
            # 输出详细的信号日志
            logger.info("=" * 80)
            logger.info(f"🎯 DebateCoordinator 最终交易信号")
            logger.info("=" * 80)
            logger.info(f"📊 Symbol: {symbol}")
            logger.info(f"🎬 Action: {final_decision.action.upper()}")
            logger.info(f"💰 Entry: ${final_decision.entry_price:.2f}")
            logger.info(f"🛡️ Stop Loss: ${final_decision.stop_loss:.2f} | 🎯 Take Profit: ${final_decision.take_profit:.2f}")
            logger.info(f"📈 Position Size: {final_decision.position_size * 100:.1f}% | 🔧 Leverage: {final_decision.leverage}x")
            logger.info(f"✅ Confidence: {final_decision.confidence * 100:.1f}%")
            logger.info(f"⏰ Strategy: {final_decision.trading_strategy} | Duration: {final_decision.expected_duration}")
            logger.info(f"💡 Reasoning: {final_decision.reasoning[:200]}...")
            logger.info("=" * 80)
            
            # 发送交易信号给RiskManager
            await self.send_message(
                receiver="RiskManagerAgent",
                message_type=MessageType.TRADE_SIGNAL,
                data=signal_data,  # 🔥 修复：使用data参数而不是content
                priority=MessagePriority.HIGH
            )
            
            # 清空该币种的研究报告，等待下一轮
            del self.internal_state['research_reports'][symbol]
            
        except Exception as e:
            logger.error(f"Failed to generate final signal for {symbol}: {e}")
            import traceback
            logger.error(traceback.format_exc())
    
    def _conduct_debate(self, symbol: str, bullish: Dict[str, Any], bearish: Dict[str, Any]) -> Dict[str, Any]:
        """
        组织辩论：权衡看涨和看跌论据
        
        Args:
            symbol: 交易对
            bullish: 看涨报告
            bearish: 看跌报告
        
        Returns:
            辩论结果
        """
        bullish_score = bullish.get('score', 0)
        bearish_score = bearish.get('score', 0)
        
        # 计算评分差距
        score_diff = bullish_score - bearish_score
        total_score = bullish_score + bearish_score
        
        # 判断结论
        if abs(score_diff) < 20:
            # 双方评分接近，判定为HOLD
            conclusion = 'HOLD'
            confidence = 0.3 + (total_score / 200) * 0.2  # 30-50%
            reasoning = f"看涨论据评分{bullish_score:.0f}，看跌论据评分{bearish_score:.0f}，双方势均力敌，建议观望"
        
        elif score_diff > 50:
            # 看涨论据显著强于看跌
            conclusion = 'LONG'
            confidence = min(0.65 + (score_diff - 50) / 100, 0.95)  # 65-95%
            reasoning = f"看涨论据显著强于看跌（{bullish_score:.0f} vs {bearish_score:.0f}），建议做多"
        
        elif score_diff > 20:
            # 看涨论据稍强
            conclusion = 'LONG'
            confidence = 0.55 + (score_diff - 20) / 100  # 55-85%
            reasoning = f"看涨论据略强于看跌（{bullish_score:.0f} vs {bearish_score:.0f}），可考虑做多"
        
        elif score_diff < -50:
            # 看跌论据显著强于看涨
            conclusion = 'SHORT'
            confidence = min(0.65 + (abs(score_diff) - 50) / 100, 0.95)  # 65-95%
            reasoning = f"看跌论据显著强于看涨（{bearish_score:.0f} vs {bullish_score:.0f}），建议做空"
        
        elif score_diff < -20:
            # 看跌论据稍强
            conclusion = 'SHORT'
            confidence = 0.55 + (abs(score_diff) - 20) / 100  # 55-85%
            reasoning = f"看跌论据略强于看涨（{bearish_score:.0f} vs {bullish_score:.0f}），可考虑做空"
        
        else:
            # 默认HOLD
            conclusion = 'HOLD'
            confidence = 0.4
            reasoning = "双方论据评分相近，不确定性较高，建议观望"
        
        return {
            'conclusion': conclusion,
            'confidence': confidence,
            'reasoning': reasoning,
            'bullish_score': bullish_score,
            'bearish_score': bearish_score,
            'score_diff': score_diff
        }
    
    def _format_for_ai(self, bullish: Dict[str, Any], bearish: Dict[str, Any], debate: Dict[str, Any]) -> Dict[str, Any]:
        """
        格式化辩论结果供AI使用
        
        Args:
            bullish: 看涨报告
            bearish: 看跌报告
            debate: 辩论结果
        
        Returns:
            格式化的数据
        """
        return {
            'recommendation': debate['conclusion'],
            'confidence': debate['confidence'],
            'score': debate['score_diff'],
            'reasoning': f"""
【辩论结果】
{debate['reasoning']}

【看涨论据】({bullish.get('point_count', 0)}个)
{bullish.get('summary', 'N/A')}

【看跌论据】({bearish.get('point_count', 0)}个)
{bearish.get('summary', 'N/A')}
"""
        }
    
    async def _handle_research_report(self, message):
        """处理研究报告消息"""
        # message是AgentMessage对象，数据在data字段中
        data = message.data if hasattr(message, 'data') else message
        
        symbol = data.get('symbol')
        stance = data.get('stance')  # 'bullish' or 'bearish'
        report = data.get('report', {})
        
        if symbol and stance:
            if symbol not in self.internal_state['research_reports']:
                self.internal_state['research_reports'][symbol] = {}
            
            self.internal_state['research_reports'][symbol][stance] = report
            
            logger.info(f"📥 Received {stance} report for {symbol}: score={report.get('score', 0):.0f}")
    
    def get_latest_signal(self) -> Dict[str, Any]:
        """
        获取最新的交易信号（供Web UI使用）
        
        🔥 修复：包含超短线信号队列
        
        Returns:
            最新信号字典，key为symbol，value为signal详情
        """
        # 获取常规信号
        all_signals = dict(self.internal_state['signals'])
        
        # 🔥 直接从TechnicalAnalyst的ai_analyzer读取短线信号队列
        # （不通过message_bus，避免MessageType问题）
        try:
            logger.info(f"🔍 开始获取最新信号...")
            
            # 🔥 获取现有持仓，用于过滤已持仓的信号
            existing_positions = []
            risk_manager = None
            if self.message_bus and hasattr(self.message_bus, '_agents'):
                logger.info(f"🔍 从message_bus获取agents...")
                # 从message_bus的注册agents中获取
                risk_manager = self.message_bus._agents.get('RiskManagerAgent')
                if risk_manager:
                    logger.info(f"✅ 找到RiskManagerAgent")
                    if hasattr(risk_manager, 'internal_state'):
                        existing_positions = list(risk_manager.internal_state.get('positions', {}).values())
                        logger.info(f"📊 现有持仓数量: {len(existing_positions)}")
                else:
                    logger.warning(f"⚠️ 未找到RiskManagerAgent")
            
            # 创建已持仓币种的集合
            existing_symbols = set()
            for pos in existing_positions:
                existing_symbols.add(pos.get('symbol', ''))
            
            # 尝试通过message_bus获取TechnicalAnalyst
            technical_analyst = None
            if self.message_bus and hasattr(self.message_bus, '_agents'):
                logger.info(f"🔍 尝试获取TechnicalAnalystAgent...")
                # 从message_bus的注册agents中获取
                technical_analyst = self.message_bus._agents.get('TechnicalAnalystAgent')
                
                if technical_analyst:
                    logger.info(f"✅ 找到TechnicalAnalystAgent")
                    if hasattr(technical_analyst, 'ai_analyzer'):
                        logger.info(f"✅ TechnicalAnalystAgent有ai_analyzer属性")
                        if hasattr(technical_analyst.ai_analyzer, 'short_term_signals_queue'):
                            queue = technical_analyst.ai_analyzer.short_term_signals_queue
                            logger.info(f"🔥 读取短线信号队列: {len(queue)}个信号")
                            logger.info(f"🔥 队列内容: {list(queue.keys())}")
                            
                            for symbol, short_term_decision in queue.items():
                                # 🔥 过滤已有持仓的币种
                                if symbol in existing_symbols:
                                    logger.info(f"⏭️ {symbol} 已有持仓，跳过短线信号显示（交由持仓AI管理）")
                                    continue
                                
                                # 转换TradingDecision为signal字典
                                short_term_signal = {
                                    'symbol': symbol,
                                    'action': short_term_decision.action,
                                    'entry_price': short_term_decision.entry_price,
                                    'entry': short_term_decision.entry_price,
                                    'stop_loss': short_term_decision.stop_loss,
                                    'take_profit': short_term_decision.take_profit,
                                    'confidence': short_term_decision.confidence,
                                    'leverage': getattr(short_term_decision, 'leverage', 15),
                                    'position_size': getattr(short_term_decision, 'position_size', 0.05),
                                    'trading_strategy': short_term_decision.trading_strategy,
                                    'expected_duration': short_term_decision.expected_duration,
                                    'reasoning': short_term_decision.reasoning,
                                    'timestamp': short_term_decision.timestamp.isoformat() if short_term_decision.timestamp else None,
                                    'time': short_term_decision.timestamp.strftime('%Y-%m-%d %H:%M:%S') if short_term_decision.timestamp else None,
                                }
                                all_signals[symbol] = short_term_signal
                                logger.info(f"🔥 合并短线信号到UI: {symbol} - {short_term_decision.trading_strategy}")
                        else:
                            logger.warning(f"⚠️ ai_analyzer没有short_term_signals_queue属性")
                    else:
                        logger.warning(f"⚠️ TechnicalAnalystAgent没有ai_analyzer属性")
                else:
                    logger.warning(f"⚠️ 未找到TechnicalAnalystAgent")
                    logger.info(f"📊 可用的agents: {list(self.message_bus._agents.keys())}")
        except Exception as e:
            logger.warning(f"⚠️ 读取短线信号队列失败: {e}")
        
        return all_signals
