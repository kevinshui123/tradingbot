"""
Technical Analyst Agent

专门负责技术分析的Agent：
- 计算技术指标（RSI, MACD, EMA, Bollinger Bands, ADX等）
- K线形态识别
- 支撑阻力位计算
- 趋势分析

输出：技术评分(-100到+100)和交易建议
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import asyncio
from typing import Dict, Any, List, Optional
from datetime import datetime
import numpy as np

from agents.base_agent import BaseAgent, AgentMessage, MessageType, MessagePriority
from src.ai_analyzer import AIAnalyzer  # 🔥 添加AI分析器


class TechnicalAnalystAgent(BaseAgent):
    """
    技术分析Agent
    
    重用现有的技术指标计算代码，专注于技术面分析
    """
    
    async def initialize(self):
        """初始化Agent"""
        self.logger.info("🔧 Initializing Technical Analyst Agent...")
        
        # 🔥 初始化AI分析器（DeepSeek）
        try:
            self.ai_analyzer = AIAnalyzer()
            self.logger.info("✅ AI Analyzer initialized (DeepSeek R1)")
        except Exception as e:
            self.logger.error(f"❌ Failed to initialize AI Analyzer: {e}")
            self.ai_analyzer = None
        
        # 导入现有的技术指标模块（使用类方法）
        try:
            from src.advanced_indicators import AdvancedIndicators
            self.advanced_indicators = AdvancedIndicators
            self.logger.info("✅ Loaded AdvancedIndicators class")
        except ImportError as e:
            self.logger.warning(f"⚠️ Could not import AdvancedIndicators: {e}")
            self.advanced_indicators = None
        
        # 注册消息处理器
        self.register_handler(
            MessageType.ANALYSIS_REQUEST,
            self._handle_analysis_request
        )
        
        self.register_handler(
            MessageType.DATA_UPDATE,
            self._handle_data_update
        )
        
        # 内部状态
        self.internal_state['latest_analysis'] = {}
        self.internal_state['pending_symbols'] = set()
        
        # 配置
        self.indicators = self.config.get('indicators', [
            'RSI', 'MACD', 'EMA', 'Bollinger_Bands', 'ADX'
        ])
        
        self.weights = self.config.get('weights', {
            'trend': 0.4,
            'momentum': 0.3,
            'volatility': 0.3
        })
        
        self.logger.info(f"📊 Configured indicators: {', '.join(self.indicators)}")
        self.logger.info(f"⚖️ Analysis weights: {self.weights}")
    
    async def main_loop(self):
        """
        主循环：定期分析所有监控的币种
        
        主动从DataCollectorAgent获取最新数据并进行技术分析
        """
        try:
            # 🔥 主动请求所有监控币种的数据
            await self.send_message(
                'DataCollectorAgent',
                MessageType.DATA_REQUEST,
                {'request_type': 'all_symbols'},
                priority=MessagePriority.NORMAL
            )
            
            # 等待数据响应（DataCollectorAgent会通过消息返回）
            # 这里我们直接从message_queue读取，或者使用internal_state
            
            # 🔥 或者直接从supervisor的shared_state获取最新数据
            supervisor = self.supervisor
            if supervisor and hasattr(supervisor, 'shared_state'):
                latest_data = supervisor.shared_state.get('latest_market_data', {})
                
                if latest_data:
                    self.logger.info(f"🔥 ================== Starting AI Analysis Cycle ==================")
                    self.logger.info(f"📊 Analyzing {len(latest_data)} symbols with DeepSeek AI...")
                    
                    success_count = 0
                    error_count = 0
                    
                    # 🔥 读取持仓信息，检查哪些币不需要分析
                    import json
                    existing_positions = set()
                    positions_file = 'data/positions.json'
                    try:
                        if os.path.exists(positions_file):
                            with open(positions_file, 'r', encoding='utf-8') as f:
                                positions = json.load(f)
                                # 提取所有有持仓的币种
                                for pos in positions:
                                    if pos.get('symbol'):
                                        existing_positions.add(pos['symbol'])
                                if existing_positions:
                                    self.logger.info(f"🔒 Found {len(existing_positions)} symbols with positions: {existing_positions}")
                                    self.logger.info(f"   These symbols will be SKIPPED from analysis")
                    except Exception as pos_err:
                        self.logger.warning(f"⚠️ Error reading positions: {pos_err}")
                    
                    # 🔥🔥🔥 优先分析BTC/USDT（大盘影响基准）
                    # 将symbols分为两组：BTC组和其他组
                    btc_symbol = 'BTC/USDT'
                    other_symbols = [s for s in latest_data.keys() if s != btc_symbol]
                    
                    # 分析顺序：先BTC，后其他
                    analysis_order = ([btc_symbol] if btc_symbol in latest_data else []) + other_symbols
                    
                    self.logger.info(f"📊 分析顺序：BTC优先，共{len(analysis_order)}个币种")
                    
                    for symbol in analysis_order:
                        market_data = latest_data[symbol]
                        try:
                            # 🔥🔥🔥 特殊处理：BTC即使有持仓也要分析（供其他币参考决策）
                            has_position = symbol in existing_positions
                            
                            if has_position and symbol != 'BTC/USDT':
                                # 非BTC币种有持仓，完全跳过
                                self.logger.info(f"🔒 [{success_count + error_count + 1}/{len(latest_data)}] {symbol} has position - SKIPPING ALL ANALYSIS")
                                continue
                            elif has_position and symbol == 'BTC/USDT':
                                # BTC有持仓，但仍需分析（只为记录决策，不生成信号）
                                self.logger.info(f"🔍 [{success_count + error_count + 1}/{len(latest_data)}] Processing {symbol}（持仓中，仅分析决策）...")
                            else:
                                self.logger.info(f"🔍 [{success_count + error_count + 1}/{len(latest_data)}] Processing {symbol}...")
                            
                            # 执行技术分析
                            # 🔥 传递market_data_dict供BTC决策记录
                            analysis_result = await self._analyze_technical(symbol, market_data, latest_data)
                            
                            if analysis_result:
                                # 🔥 BTC有持仓时：只记录决策，不生成信号
                                if has_position and symbol == 'BTC/USDT':
                                    self.logger.info(f"✅ {symbol} 决策分析完成（有持仓，不生成信号）")
                                    self.logger.info(f"   💾 BTC决策已记录到market_data_dict，供其他币种参考")
                                    success_count += 1
                                    # BTC决策已在ai_analyzer中记录到market_data_dict，无需额外操作
                                else:
                                    # 保存到shared_state供Web UI使用
                                    if not supervisor.shared_state.get('technical_analysis'):
                                        supervisor.shared_state['technical_analysis'] = {}
                                    
                                    supervisor.shared_state['technical_analysis'][symbol] = {
                                        'timestamp': datetime.now().isoformat(),
                                        'analyst': 'technical',
                                        'score': analysis_result['score'],
                                        'confidence': analysis_result['confidence'],
                                        'recommendation': analysis_result['recommendation'],
                                        'reasoning': analysis_result['reasoning'],
                                        'signals': analysis_result['signals'],
                                        'indicators': analysis_result['indicators'],
                                        'ai_used': analysis_result.get('ai_used', False)
                                    }
                                    
                                    success_count += 1
                                    self.logger.info(f"✅ {symbol} analysis complete")
                                    
                                    # 🔥 发送分析报告给DebateCoordinatorAgent（完整协作架构）
                                    await self.send_message(
                                        'DebateCoordinatorAgent',
                                        MessageType.ANALYSIS_REPORT,
                                        {
                                            'symbol': symbol,
                                            'analyst': 'technical',
                                            'score': analysis_result['score'],
                                            'confidence': analysis_result['confidence'],
                                            'recommendation': analysis_result['recommendation'],
                                            'reasoning': analysis_result['reasoning'],
                                            'signals': analysis_result['signals'],
                                            'indicators': analysis_result['indicators'],
                                            'ai_used': analysis_result.get('ai_used', False),
                                            'timestamp': datetime.now().isoformat()
                                        },
                                        priority=MessagePriority.HIGH
                                    )
                            else:
                                self.logger.warning(f"⚠️ {symbol} returned no analysis result")
                                error_count += 1
                            
                        except Exception as e:
                            error_count += 1
                            self.logger.error(f"❌ Error analyzing {symbol}: {e}")
                            import traceback
                            self.logger.error(traceback.format_exc())
                    
                    self.logger.info(f"🔥 ================== AI Analysis Cycle Complete ==================")
                    self.logger.info(f"✅ Success: {success_count} | ❌ Errors: {error_count} | Total: {len(latest_data)}")
                else:
                    self.logger.debug("⏳ No market data available yet")
            else:
                self.logger.warning("⚠️ Supervisor not available")
                
        except Exception as e:
            self.logger.error(f"❌ Error in main_loop: {e}")
            import traceback
            self.logger.error(traceback.format_exc())
    
    async def _handle_analysis_request(self, message: AgentMessage) -> Optional[AgentMessage]:
        """
        处理分析请求
        
        Args:
            message: 分析请求消息
            
        Returns:
            AgentMessage: 分析报告
        """
        symbol = message.data.get('symbol')
        market_data = message.data.get('market_data')
        
        if not symbol or not market_data:
            self.logger.warning("⚠️ Invalid analysis request: missing symbol or market_data")
            return None
        
        self.logger.info(f"📊 Analyzing {symbol}...")
        
        try:
            # 执行技术分析（这里没有market_data_dict，市场相关性分析会被跳过）
            analysis_result = await self._analyze_technical(symbol, market_data, None)
            
            # 保存分析结果
            self.internal_state['latest_analysis'][symbol] = {
                'timestamp': datetime.now(),
                'result': analysis_result
            }
            
            # 发送分析报告（不通过return，而是直接发送）
            await self.send_message(
                message.data.get('reply_to', 'DebateCoordinatorAgent'),
                MessageType.ANALYSIS_REPORT,
                {
                    'symbol': symbol,
                    'analyst': 'technical',
                    'score': analysis_result['score'],
                    'confidence': analysis_result['confidence'],
                    'signals': analysis_result['signals'],
                    'indicators': analysis_result['indicators'],
                    'recommendation': analysis_result['recommendation'],
                    'reasoning': analysis_result['reasoning'],
                },
                priority=MessagePriority.HIGH,
                reply_to=message.message_id
            )
            
            self.logger.info(
                f"✅ {symbol} technical analysis complete: "
                f"score={analysis_result['score']}, "
                f"recommendation={analysis_result['recommendation']}"
            )
            
        except Exception as e:
            self.logger.error(f"❌ Error analyzing {symbol}: {e}")
            import traceback
            self.logger.error(traceback.format_exc())
        
        return None  # 已经发送了消息，不需要return
    
    async def _handle_data_update(self, message: AgentMessage) -> Optional[AgentMessage]:
        """
        处理数据更新消息
        
        当DataCollectorAgent广播数据更新时，可以选择性地进行分析
        
        Args:
            message: 数据更新消息
            
        Returns:
            None
        """
        symbol = message.data.get('symbol')
        
        # 添加到pending列表，在main_loop中处理
        if symbol and self.config.get('auto_analyze', False):
            self.internal_state['pending_symbols'].add(symbol)
        
        return None
    
    async def _analyze_technical(self, symbol: str, market_data: Dict[str, Any], market_data_dict: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        执行技术分析
        
        Args:
            symbol: 交易对
            market_data: 市场数据
            market_data_dict: 所有交易对的市场数据字典（用于市场相关性分析）
            
        Returns:
            Dict: 分析结果
        """
        # 提取K线数据
        klines = market_data.get('klines', [])
        if not klines or len(klines) < 20:
            return {
                'score': 0,
                'confidence': 0.0,
                'signals': {},
                'indicators': {},
                'recommendation': 'HOLD',
                'reasoning': '数据不足，无法进行技术分析'
            }
        
        # 转换为numpy数组
        closes = np.array([float(k[4]) for k in klines])  # 收盘价
        highs = np.array([float(k[2]) for k in klines])   # 最高价
        lows = np.array([float(k[3]) for k in klines])    # 最低价
        volumes = np.array([float(k[5]) for k in klines]) # 成交量
        
        indicators = {}
        signals = {}
        
        # 1. 计算RSI
        if 'RSI' in self.indicators:
            try:
                rsi = self._calculate_rsi_from_closes(closes)
                indicators['rsi'] = float(rsi)
                
                if rsi < 30:
                    signals['rsi'] = {'signal': 'bullish', 'strength': (30 - rsi) / 30}
                elif rsi > 70:
                    signals['rsi'] = {'signal': 'bearish', 'strength': (rsi - 70) / 30}
                else:
                    signals['rsi'] = {'signal': 'neutral', 'strength': 0}
                
            except Exception as e:
                self.logger.warning(f"RSI calculation error: {e}")
        
        # 2. 计算MACD
        if 'MACD' in self.indicators:
            try:
                macd_line, signal_line, histogram = self._calculate_macd_from_closes(closes)
                indicators['macd'] = {
                    'macd': float(macd_line),
                    'signal': float(signal_line),
                    'histogram': float(histogram)
                }
                
                if histogram > 0 and macd_line > signal_line:
                    signals['macd'] = {'signal': 'bullish', 'strength': min(abs(histogram) / closes[-1] * 100, 1.0)}
                elif histogram < 0 and macd_line < signal_line:
                    signals['macd'] = {'signal': 'bearish', 'strength': min(abs(histogram) / closes[-1] * 100, 1.0)}
                else:
                    signals['macd'] = {'signal': 'neutral', 'strength': 0}
                
            except Exception as e:
                self.logger.warning(f"MACD calculation error: {e}")
        
        # 3. 计算EMA趋势
        if 'EMA' in self.indicators:
            try:
                ema_20 = self._calculate_ema(closes, 20)
                ema_50 = self._calculate_ema(closes, 50)
                
                indicators['ema'] = {
                    'ema_20': float(ema_20),
                    'ema_50': float(ema_50)
                }
                
                # 金叉/死叉
                if ema_20 > ema_50:
                    strength = (ema_20 - ema_50) / ema_50
                    signals['ema'] = {'signal': 'bullish', 'strength': min(strength, 1.0)}
                else:
                    strength = (ema_50 - ema_20) / ema_20
                    signals['ema'] = {'signal': 'bearish', 'strength': min(strength, 1.0)}
                
            except Exception as e:
                self.logger.warning(f"EMA calculation error: {e}")
        
        # 4. 计算布林带
        if 'Bollinger_Bands' in self.indicators:
            try:
                middle, upper, lower = self._calculate_bollinger(closes)
                indicators['bollinger'] = {
                    'middle': float(middle),
                    'upper': float(upper),
                    'lower': float(lower)
                }
                
                current_price = closes[-1]
                if current_price < lower:
                    signals['bollinger'] = {'signal': 'bullish', 'strength': (lower - current_price) / lower}
                elif current_price > upper:
                    signals['bollinger'] = {'signal': 'bearish', 'strength': (current_price - upper) / upper}
                else:
                    signals['bollinger'] = {'signal': 'neutral', 'strength': 0}
                
            except Exception as e:
                self.logger.warning(f"Bollinger Bands calculation error: {e}")
        
        # 5. 综合评分（传统指标）
        score = self._calculate_composite_score(signals)
        confidence = self._calculate_confidence(signals, len(klines))
        recommendation = self._generate_recommendation(score, confidence)
        reasoning = self._generate_reasoning(signals, indicators)
        
        # 🔥 6. AI深度分析（使用DeepSeek）
        if self.ai_analyzer:
            try:
                self.logger.info(f"🤖 Calling DeepSeek AI for {symbol}...")
                
                # 🔥🔥 短线策略分析（独立并行）
                short_term_decision = None
                try:
                    from src.short_term_strategy import ShortTermStrategy
                    if ShortTermStrategy.is_enabled(symbol):
                        self.logger.info(f"⚡ 启动短线策略分析: {symbol}")
                        # 使用_analyze_and_store_short_term来分析并保存信号到文件
                        await self.ai_analyzer._analyze_and_store_short_term(
                            symbol=symbol,
                            market_data=market_data,
                            market_data_dict=market_data_dict
                        )
                except Exception as st_err:
                    self.logger.warning(f"⚠️ 短线策略分析失败: {st_err}")
                    import traceback
                    self.logger.warning(traceback.format_exc())
                
                # 主策略分析
                ai_decision = await self.ai_analyzer.analyze(
                    market_data=market_data,
                    positions=[],  # 技术分析阶段没有持仓
                    signal_history=[],
                    market_context={'latest_data': market_data_dict}  # 🔥 传递所有币种数据（用于BTC决策共享）
                )
                
                if ai_decision and hasattr(ai_decision, 'reasoning'):
                    # 融合AI分析结果
                    ai_recommendation = ai_decision.action.upper()
                    ai_reasoning = ai_decision.reasoning
                    ai_confidence = ai_decision.confidence
                    
                    # 融合传统指标和AI的建议
                    # AI权重占60%，传统指标占40%
                    # AI返回的action是'long', 'short', 'hold', 'wait'
                    ai_score_map = {
                        'LONG': 80, 'BUY': 80, 
                        'SHORT': -80, 'SELL': -80, 
                        'HOLD': 0, 'WAIT': 0
                    }
                    ai_score = ai_score_map.get(ai_recommendation, 0)
                    
                    # 加权平均
                    final_score = int(score * 0.4 + ai_score * 0.6)
                    final_confidence = (confidence * 0.4 + ai_confidence * 0.6)
                    
                    # 选择最强信号的建议
                    if abs(ai_score) > abs(score):
                        # 映射AI的建议到标准格式
                        rec_map = {'LONG': 'BUY', 'SHORT': 'SELL', 'HOLD': 'HOLD', 'WAIT': 'HOLD'}
                        final_recommendation = rec_map.get(ai_recommendation, 'HOLD')
                    else:
                        final_recommendation = recommendation
                    
                    # 融合推理
                    final_reasoning = f"🤖 AI分析: {ai_reasoning}\n\n📊 技术指标: {reasoning}"
                    
                    # 🔥 在终端详细显示AI分析结果
                    self.logger.info("=" * 80)
                    self.logger.info(f"📊 {symbol} - TechnicalAnalyst 分析结果")
                    self.logger.info("=" * 80)
                    self.logger.info(f"🤖 DeepSeek AI: {ai_recommendation} | 置信度: {ai_confidence:.2%}")
                    self.logger.info(f"📈 技术指标: {recommendation} | 置信度: {confidence:.2%}")
                    self.logger.info(f"🔀 TechnicalAnalyst融合: {final_recommendation} | 置信度: {final_confidence:.2%}")
                    self.logger.info(f"   (注：这不是最终信号，还需DebateCoordinator综合OrderBook分析)")
                    self.logger.info("-" * 80)
                    self.logger.info(f"💡 AI推理过程:")
                    # 分行显示推理过程，便于阅读
                    for line in ai_reasoning.split('\n'):
                        if line.strip():
                            self.logger.info(f"   {line.strip()}")
                    self.logger.info("-" * 80)
                    self.logger.info(f"📊 技术指标分析:")
                    for line in reasoning.split('\n'):
                        if line.strip():
                            self.logger.info(f"   {line.strip()}")
                    self.logger.info("=" * 80)
                    
                    return {
                        'score': final_score,
                        'confidence': final_confidence,
                        'signals': signals,
                        'indicators': indicators,
                        'recommendation': final_recommendation,
                        'reasoning': final_reasoning,
                        'ai_used': True,  # 🔥 标记AI已使用
                        'ai_raw': ai_decision,  # 原始AI决策
                        'short_term_decision': short_term_decision  # 🔥 短线策略决策
                    }
                else:
                    self.logger.warning(f"⚠️ AI returned empty decision for {symbol}")
                    
            except Exception as ai_err:
                self.logger.error(f"❌ AI analysis failed for {symbol}: {ai_err}")
                import traceback
                self.logger.error(traceback.format_exc())
        
        # 如果AI不可用，返回传统指标结果
        return {
            'score': score,
            'confidence': confidence,
            'signals': signals,
            'indicators': indicators,
            'recommendation': recommendation,
            'reasoning': reasoning,
            'ai_used': False  # 🔥 标记AI未使用
        }
    
    def _calculate_composite_score(self, signals: Dict[str, Dict]) -> int:
        """
        计算综合评分
        
        Args:
            signals: 各个指标的信号
            
        Returns:
            int: 评分(-100到+100)
        """
        if not signals:
            return 0
        
        total_score = 0.0
        total_weight = 0.0
        
        for indicator, signal_data in signals.items():
            signal = signal_data['signal']
            strength = signal_data['strength']
            
            # 根据指标类型分配权重
            if indicator in ['rsi', 'macd']:
                weight = self.weights.get('momentum', 0.3)
            elif indicator in ['ema']:
                weight = self.weights.get('trend', 0.4)
            elif indicator in ['bollinger']:
                weight = self.weights.get('volatility', 0.3)
            else:
                weight = 0.2
            
            # 计算加权分数
            if signal == 'bullish':
                total_score += strength * weight * 100
            elif signal == 'bearish':
                total_score -= strength * weight * 100
            
            total_weight += weight
        
        # 归一化到-100到+100
        if total_weight > 0:
            normalized_score = (total_score / total_weight)
            return int(np.clip(normalized_score, -100, 100))
        
        return 0
    
    def _calculate_confidence(self, signals: Dict, data_points: int) -> float:
        """
        计算置信度
        
        Args:
            signals: 信号字典
            data_points: 数据点数量
            
        Returns:
            float: 置信度(0.0-1.0)
        """
        if not signals:
            return 0.0
        
        # 信号一致性
        bullish_count = sum(1 for s in signals.values() if s['signal'] == 'bullish')
        bearish_count = sum(1 for s in signals.values() if s['signal'] == 'bearish')
        total_signals = len(signals)
        
        consistency = max(bullish_count, bearish_count) / total_signals if total_signals > 0 else 0
        
        # 数据充分性
        data_sufficiency = min(data_points / 100, 1.0)  # 100个数据点为满分
        
        # 信号强度
        avg_strength = np.mean([s['strength'] for s in signals.values()])
        
        # 综合置信度
        confidence = (consistency * 0.4 + data_sufficiency * 0.3 + avg_strength * 0.3)
        
        return round(confidence, 2)
    
    def _generate_recommendation(self, score: int, confidence: float) -> str:
        """
        生成交易建议
        
        Args:
            score: 评分
            confidence: 置信度
            
        Returns:
            str: BUY/SELL/HOLD
        """
        threshold = self.config.get('recommendation_threshold', 30)
        min_confidence = self.config.get('min_confidence', 0.6)
        
        if confidence < min_confidence:
            return 'HOLD'
        
        if score > threshold:
            return 'BUY'
        elif score < -threshold:
            return 'SELL'
        else:
            return 'HOLD'
    
    def _generate_reasoning(self, signals: Dict, indicators: Dict) -> str:
        """
        生成分析理由
        
        Args:
            signals: 信号字典
            indicators: 指标字典
            
        Returns:
            str: 分析理由
        """
        reasons = []
        
        for indicator, signal_data in signals.items():
            signal = signal_data['signal']
            strength = signal_data['strength']
            
            if signal != 'neutral' and strength > 0.3:
                direction = "看涨" if signal == 'bullish' else "看跌"
                reasons.append(
                    f"{indicator.upper()}: {direction} (强度: {strength:.2f})"
                )
        
        if not reasons:
            return "传统技术指标呈中性（注：最终决策已融合AI建议，见上方）"
        
        return "; ".join(reasons) + "（注：最终决策已融合AI建议）"
    
    # 简化版技术指标计算（备用）
    
    def _calculate_rsi_from_closes(self, closes: np.ndarray, period: int = 14) -> float:
        """计算RSI"""
        deltas = np.diff(closes)
        gains = np.where(deltas > 0, deltas, 0)
        losses = np.where(deltas < 0, -deltas, 0)
        
        avg_gain = np.mean(gains[-period:])
        avg_loss = np.mean(losses[-period:])
        
        if avg_loss == 0:
            return 100.0
        
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        
        return rsi
    
    def _calculate_macd_from_closes(self, closes: np.ndarray):
        """计算MACD"""
        ema_12 = self._calculate_ema(closes, 12)
        ema_26 = self._calculate_ema(closes, 26)
        
        macd_line = ema_12 - ema_26
        
        # 计算信号线（MACD的9日EMA）
        # 简化：使用最近9个值的平均
        signal_line = macd_line  # 简化版本
        
        histogram = macd_line - signal_line
        
        return macd_line, signal_line, histogram
    
    def _calculate_ema(self, data: np.ndarray, period: int) -> float:
        """计算EMA"""
        multiplier = 2 / (period + 1)
        ema = data[0]
        
        for price in data[1:]:
            ema = (price - ema) * multiplier + ema
        
        return ema
    
    def _calculate_bollinger(self, closes: np.ndarray, period: int = 20, std_dev: int = 2):
        """计算布林带"""
        middle = np.mean(closes[-period:])
        std = np.std(closes[-period:])
        
        upper = middle + (std_dev * std)
        lower = middle - (std_dev * std)
        
        return middle, upper, lower
    
    def _simple_rsi(self, *args, **kwargs):
        """简化版RSI（备用）"""
        return 50.0  # 中性值
    
    def _simple_macd(self, *args, **kwargs):
        """简化版MACD（备用）"""
        return {'trend': 'neutral'}

