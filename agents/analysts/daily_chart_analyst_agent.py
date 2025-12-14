"""
Daily Chart Analyst Agent
日线级别图表分析师

专门负责日线级别的分析：
- 生成日线图表
- 分析日线级别的趋势、动能、关键位置
- 识别关键支撑/阻力位
- 评估整体市场结构
- 为短线交易提供日线级别的过滤条件

设计理念：
- 指标作为参考，但不完全依赖
- AI综合分析价格行为、市场结构、动能等多维度信息
- 避免在日线级别不利时做逆势单
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import asyncio
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle
import io
import base64

from agents.base_agent import BaseAgent, AgentMessage, MessageType, MessagePriority
from src.ai_analyzer import AIAnalyzer


class DailyChartAnalystAgent(BaseAgent):
    """
    日线级别图表分析师
    
    核心功能：
    1. 获取日线K线数据
    2. 计算关键指标（作为参考）
    3. 识别关键位置（支撑/阻力、趋势线）
    4. 评估动能和趋势强度
    5. 生成可视化图表
    6. AI综合分析
    7. 输出交易过滤建议
    """
    
    async def initialize(self):
        """初始化Agent"""
        self.logger.info("📈 Initializing Daily Chart Analyst Agent...")
        
        # 初始化AI分析器
        try:
            self.ai_analyzer = AIAnalyzer()
            self.logger.info("✅ AI Analyzer initialized for daily chart analysis")
        except Exception as e:
            self.logger.error(f"❌ Failed to initialize AI Analyzer: {e}")
            self.ai_analyzer = None
        
        # 注册消息处理器
        self.register_handler(
            MessageType.ANALYSIS_REQUEST,
            self._handle_daily_analysis_request
        )
        
        self.register_handler(
            MessageType.DATA_UPDATE,
            self._handle_data_update
        )
        
        # 内部状态
        self.internal_state['daily_charts'] = {}  # 存储生成的图表
        self.internal_state['daily_analysis'] = {}  # 存储分析结果
        self.internal_state['key_levels'] = {}  # 关键位置
        
        # 配置
        self.lookback_days = self.config.get('lookback_days', 60)  # 回看60天
        self.ema_periods = self.config.get('ema_periods', [20, 50, 200])  # EMA周期
        self.rsi_period = self.config.get('rsi_period', 14)
        self.volume_ma_period = self.config.get('volume_ma_period', 20)
        
        self.logger.info(f"📊 Daily chart analysis configured: {self.lookback_days} days lookback")
    
    async def _handle_daily_analysis_request(self, message: AgentMessage):
        """处理日线分析请求"""
        try:
            symbol = message.data.get('symbol')
            if not symbol:
                self.logger.warning("⚠️ No symbol in daily analysis request")
                return
            
            self.logger.info(f"📈 Starting daily chart analysis for {symbol}")
            
            # 获取日线数据
            daily_data = await self._get_daily_data(symbol)
            if daily_data is None or len(daily_data) == 0:
                self.logger.warning(f"⚠️ No daily data available for {symbol}")
                return
            
            # 计算指标
            indicators = self._calculate_indicators(daily_data)
            
            # 识别关键位置
            key_levels = self._identify_key_levels(daily_data)
            
            # 评估趋势和动能
            trend_analysis = self._analyze_trend_and_momentum(daily_data, indicators)
            
            # 生成图表
            chart_image = self._generate_chart(symbol, daily_data, indicators, key_levels)
            
            # AI综合分析
            ai_analysis = await self._ai_comprehensive_analysis(
                symbol, daily_data, indicators, key_levels, trend_analysis
            )
            
            # 生成交易过滤建议
            trading_filter = self._generate_trading_filter(trend_analysis, ai_analysis)
            
            # 存储结果
            analysis_result = {
                'symbol': symbol,
                'timestamp': datetime.now().isoformat(),
                'indicators': indicators,
                'key_levels': key_levels,
                'trend_analysis': trend_analysis,
                'ai_analysis': ai_analysis,
                'trading_filter': trading_filter,
                'chart_image': chart_image
            }
            
            self.internal_state['daily_analysis'][symbol] = analysis_result
            self.internal_state['daily_charts'][symbol] = chart_image
            
            # 发送分析结果
            await self.send_message(
                'SupervisorAgent',
                MessageType.ANALYSIS_RESULT,
                {
                    'analyst': 'DailyChartAnalyst',
                    'symbol': symbol,
                    'result': analysis_result
                },
                priority=MessagePriority.HIGH
            )
            
            self.logger.info(f"✅ Daily chart analysis completed for {symbol}")
            
        except Exception as e:
            self.logger.error(f"❌ Error in daily chart analysis: {e}", exc_info=True)
    
    async def _get_daily_data(self, symbol: str) -> Optional[pd.DataFrame]:
        """获取日线K线数据"""
        try:
            # 请求数据收集器获取日线数据
            response = await self.send_message(
                'DataCollectorAgent',
                MessageType.DATA_REQUEST,
                {
                    'symbol': symbol,
                    'timeframe': '1d',  # 日线
                    'limit': self.lookback_days
                },
                priority=MessagePriority.HIGH,
                wait_for_response=True,
                timeout=10
            )
            
            if response and 'data' in response.data:
                df = pd.DataFrame(response.data['data'])
                if len(df) > 0:
                    df['timestamp'] = pd.to_datetime(df['timestamp'])
                    df.set_index('timestamp', inplace=True)
                    return df
            
            return None
            
        except Exception as e:
            self.logger.error(f"❌ Error getting daily data for {symbol}: {e}")
            return None
    
    def _calculate_indicators(self, df: pd.DataFrame) -> Dict[str, Any]:
        """计算技术指标（作为参考，不完全依赖）"""
        indicators = {}
        
        try:
            # EMA（趋势参考）
            for period in self.ema_periods:
                indicators[f'ema_{period}'] = df['close'].ewm(span=period, adjust=False).mean().values
            
            # RSI（动能参考）
            delta = df['close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=self.rsi_period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=self.rsi_period).mean()
            rs = gain / loss
            indicators['rsi'] = (100 - (100 / (1 + rs))).values
            
            # 成交量均线（流动性参考）
            indicators['volume_ma'] = df['volume'].rolling(window=self.volume_ma_period).mean().values
            
            # ATR（波动性参考）
            high_low = df['high'] - df['low']
            high_close = np.abs(df['high'] - df['close'].shift())
            low_close = np.abs(df['low'] - df['close'].shift())
            tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
            indicators['atr'] = tr.rolling(window=14).mean().values
            
            # 价格位置（相对于最近N天的范围）
            lookback = 20
            indicators['price_position'] = (
                (df['close'] - df['low'].rolling(lookback).min()) / 
                (df['high'].rolling(lookback).max() - df['low'].rolling(lookback).min())
            ).values
            
        except Exception as e:
            self.logger.error(f"❌ Error calculating indicators: {e}")
        
        return indicators
    
    def _identify_key_levels(self, df: pd.DataFrame) -> Dict[str, Any]:
        """识别关键位置（支撑/阻力、趋势线）"""
        key_levels = {
            'support_levels': [],
            'resistance_levels': [],
            'trend_lines': []
        }
        
        try:
            # 识别支撑位（最近的低点，被多次触及）
            lookback = 30
            recent_data = df.tail(lookback)
            
            # 找到局部低点
            lows = recent_data['low'].values
            for i in range(2, len(lows) - 2):
                if lows[i] < lows[i-1] and lows[i] < lows[i-2] and \
                   lows[i] < lows[i+1] and lows[i] < lows[i+2]:
                    # 检查是否被多次触及（允许一定误差）
                    tolerance = lows[i] * 0.01  # 1%容差
                    touches = np.sum(np.abs(recent_data['low'].values - lows[i]) < tolerance)
                    if touches >= 2:
                        key_levels['support_levels'].append({
                            'price': float(lows[i]),
                            'strength': touches,
                            'index': len(df) - lookback + i
                        })
            
            # 识别阻力位（最近的高点，被多次触及）
            highs = recent_data['high'].values
            for i in range(2, len(highs) - 2):
                if highs[i] > highs[i-1] and highs[i] > highs[i-2] and \
                   highs[i] > highs[i+1] and highs[i] > highs[i+2]:
                    tolerance = highs[i] * 0.01
                    touches = np.sum(np.abs(recent_data['high'].values - highs[i]) < tolerance)
                    if touches >= 2:
                        key_levels['resistance_levels'].append({
                            'price': float(highs[i]),
                            'strength': touches,
                            'index': len(df) - lookback + i
                        })
            
            # 识别趋势线（简化版：使用EMA作为趋势参考）
            # 实际应用中可以使用更复杂的趋势线算法
            
        except Exception as e:
            self.logger.error(f"❌ Error identifying key levels: {e}")
        
        return key_levels
    
    def _analyze_trend_and_momentum(self, df: pd.DataFrame, indicators: Dict) -> Dict[str, Any]:
        """分析趋势和动能"""
        analysis = {
            'trend_direction': 'neutral',  # 'up', 'down', 'neutral'
            'trend_strength': 0.0,  # 0-100
            'momentum': 'neutral',  # 'strong_up', 'up', 'neutral', 'down', 'strong_down'
            'momentum_strength': 0.0,  # 0-100
            'price_position': 'middle',  # 'high', 'middle', 'low'
            'key_observations': []
        }
        
        try:
            if len(df) < 20:
                return analysis
            
            current_price = df['close'].iloc[-1]
            recent_high = df['high'].tail(20).max()
            recent_low = df['low'].tail(20).min()
            price_range = recent_high - recent_low
            
            # 价格位置
            if current_price > recent_high * 0.8:
                analysis['price_position'] = 'high'
            elif current_price < recent_low * 1.2:
                analysis['price_position'] = 'low'
            else:
                analysis['price_position'] = 'middle'
            
            # 趋势方向（基于EMA）
            if 'ema_20' in indicators and 'ema_50' in indicators:
                ema20 = indicators['ema_20'][-1]
                ema50 = indicators['ema_50'][-1]
                
                if ema20 > ema50:
                    analysis['trend_direction'] = 'up'
                    analysis['trend_strength'] = min(100, ((ema20 - ema50) / ema50) * 10000)
                elif ema20 < ema50:
                    analysis['trend_direction'] = 'down'
                    analysis['trend_strength'] = min(100, ((ema50 - ema20) / ema50) * 10000)
            
            # 动能（基于RSI和价格变化）
            if 'rsi' in indicators:
                rsi = indicators['rsi'][-1]
                if not np.isnan(rsi):
                    if rsi > 70:
                        analysis['momentum'] = 'strong_up'
                        analysis['momentum_strength'] = rsi
                    elif rsi > 55:
                        analysis['momentum'] = 'up'
                        analysis['momentum_strength'] = (rsi - 50) * 2
                    elif rsi < 30:
                        analysis['momentum'] = 'strong_down'
                        analysis['momentum_strength'] = 100 - rsi
                    elif rsi < 45:
                        analysis['momentum'] = 'down'
                        analysis['momentum_strength'] = (50 - rsi) * 2
            
            # 关键观察
            # 1. 价格是否接近关键位置
            if analysis['price_position'] == 'high':
                analysis['key_observations'].append("价格处于近期高位，可能面临阻力")
            elif analysis['price_position'] == 'low':
                analysis['key_observations'].append("价格处于近期低位，可能获得支撑")
            
            # 2. 动能是否减弱
            if len(indicators.get('rsi', [])) >= 2:
                rsi_current = indicators['rsi'][-1]
                rsi_prev = indicators['rsi'][-2]
                if not (np.isnan(rsi_current) or np.isnan(rsi_prev)):
                    if analysis['trend_direction'] == 'up' and rsi_current < rsi_prev:
                        analysis['key_observations'].append("上涨趋势中动能减弱，可能出现回调")
                    elif analysis['trend_direction'] == 'down' and rsi_current > rsi_prev:
                        analysis['key_observations'].append("下跌趋势中动能减弱，可能出现反弹")
            
            # 3. 成交量分析
            if 'volume_ma' in indicators and len(df) > 0:
                current_volume = df['volume'].iloc[-1]
                volume_ma = indicators['volume_ma'][-1]
                if not np.isnan(volume_ma) and volume_ma > 0:
                    volume_ratio = current_volume / volume_ma
                    if volume_ratio < 0.7:
                        analysis['key_observations'].append("成交量萎缩，市场参与度降低")
                    elif volume_ratio > 1.5:
                        analysis['key_observations'].append("成交量放大，市场活跃度增加")
            
        except Exception as e:
            self.logger.error(f"❌ Error analyzing trend and momentum: {e}")
        
        return analysis
    
    def _generate_chart(self, symbol: str, df: pd.DataFrame, indicators: Dict, 
                       key_levels: Dict) -> str:
        """生成日线图表（Base64编码的图片）"""
        try:
            fig, axes = plt.subplots(3, 1, figsize=(16, 12), height_ratios=[3, 1, 1])
            fig.suptitle(f'{symbol} - Daily Chart Analysis', fontsize=16, fontweight='bold')
            
            # 主图：K线 + EMA + 关键位置
            ax1 = axes[0]
            
            # 绘制K线
            dates = df.index
            for i in range(len(df)):
                row = df.iloc[i]
                color = 'green' if row['close'] >= row['open'] else 'red'
                ax1.plot([dates[i], dates[i]], [row['low'], row['high']], color='gray', linewidth=0.5)
                rect = Rectangle((mdates.date2num(dates[i]) - 0.3, min(row['open'], row['close'])), 
                               0.6, abs(row['close'] - row['open']), 
                               facecolor=color, edgecolor='black', linewidth=0.5, alpha=0.8)
                ax1.add_patch(rect)
            
            # 绘制EMA
            if 'ema_20' in indicators:
                ax1.plot(dates, indicators['ema_20'], label='EMA 20', color='blue', linewidth=1.5, alpha=0.7)
            if 'ema_50' in indicators:
                ax1.plot(dates, indicators['ema_50'], label='EMA 50', color='orange', linewidth=1.5, alpha=0.7)
            if 'ema_200' in indicators:
                ax1.plot(dates, indicators['ema_200'], label='EMA 200', color='red', linewidth=1.5, alpha=0.7)
            
            # 绘制关键位置
            for level in key_levels.get('support_levels', []):
                ax1.axhline(y=level['price'], color='green', linestyle='--', linewidth=1.5, alpha=0.6, 
                           label='Support' if level == key_levels['support_levels'][0] else '')
            
            for level in key_levels.get('resistance_levels', []):
                ax1.axhline(y=level['price'], color='red', linestyle='--', linewidth=1.5, alpha=0.6,
                           label='Resistance' if level == key_levels['resistance_levels'][0] else '')
            
            ax1.set_ylabel('Price', fontsize=12)
            ax1.legend(loc='upper left', fontsize=9)
            ax1.grid(True, alpha=0.3)
            ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
            plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)
            
            # RSI图
            ax2 = axes[1]
            if 'rsi' in indicators:
                ax2.plot(dates, indicators['rsi'], label='RSI', color='purple', linewidth=1.5)
                ax2.axhline(y=70, color='red', linestyle='--', alpha=0.5, label='Overbought')
                ax2.axhline(y=30, color='green', linestyle='--', alpha=0.5, label='Oversold')
                ax2.axhline(y=50, color='gray', linestyle='--', alpha=0.3)
            ax2.set_ylabel('RSI', fontsize=12)
            ax2.set_ylim(0, 100)
            ax2.legend(loc='upper left', fontsize=9)
            ax2.grid(True, alpha=0.3)
            ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
            plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)
            
            # 成交量图
            ax3 = axes[2]
            colors = ['green' if df.iloc[i]['close'] >= df.iloc[i]['open'] else 'red' 
                     for i in range(len(df))]
            ax3.bar(dates, df['volume'], color=colors, alpha=0.6, label='Volume')
            if 'volume_ma' in indicators:
                ax3.plot(dates, indicators['volume_ma'], label='Volume MA', color='blue', linewidth=1.5)
            ax3.set_ylabel('Volume', fontsize=12)
            ax3.legend(loc='upper left', fontsize=9)
            ax3.grid(True, alpha=0.3)
            ax3.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
            plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45)
            
            plt.tight_layout()
            
            # 转换为Base64
            buffer = io.BytesIO()
            plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
            buffer.seek(0)
            image_base64 = base64.b64encode(buffer.read()).decode('utf-8')
            plt.close()
            
            return image_base64
            
        except Exception as e:
            self.logger.error(f"❌ Error generating chart: {e}")
            return ""
    
    async def _ai_comprehensive_analysis(self, symbol: str, df: pd.DataFrame, 
                                        indicators: Dict, key_levels: Dict,
                                        trend_analysis: Dict) -> Dict[str, Any]:
        """AI综合分析日线图表"""
        if self.ai_analyzer is None:
            return {'error': 'AI analyzer not available'}
        
        try:
            # 准备分析数据
            recent_data = df.tail(20)
            current_price = df['close'].iloc[-1]
            
            # 构建AI提示词
            prompt = f"""
作为专业的日线级别图表分析师，请分析以下{symbol}的日线图表情况：

【当前市场状态】
- 当前价格: {current_price:.2f}
- 最近20天最高价: {recent_data['high'].max():.2f}
- 最近20天最低价: {recent_data['low'].min():.2f}
- 价格位置: {trend_analysis.get('price_position', 'unknown')}

【趋势分析】
- 趋势方向: {trend_analysis.get('trend_direction', 'unknown')}
- 趋势强度: {trend_analysis.get('trend_strength', 0):.1f}/100

【动能分析】
- 动能状态: {trend_analysis.get('momentum', 'unknown')}
- 动能强度: {trend_analysis.get('momentum_strength', 0):.1f}/100

【关键观察】
{chr(10).join('- ' + obs for obs in trend_analysis.get('key_observations', []))}

【技术指标参考】（仅供参考，不要完全依赖）
- RSI: {indicators.get('rsi', [0])[-1]:.1f} (如果可用)
- EMA20 vs EMA50: {'EMA20 > EMA50' if indicators.get('ema_20', [0])[-1] > indicators.get('ema_50', [0])[-1] else 'EMA20 < EMA50'}

【关键位置】
- 支撑位数量: {len(key_levels.get('support_levels', []))}
- 阻力位数量: {len(key_levels.get('resistance_levels', []))}

请从以下维度进行综合分析：
1. **整体市场结构**：当前处于什么阶段？（上升趋势、下降趋势、震荡、关键转折点）
2. **动能评估**：上涨/下跌动能是否充足？是否有衰竭迹象？
3. **关键位置**：价格是否接近重要的支撑/阻力位？这些位置的有效性如何？
4. **风险提示**：是否存在明显的风险信号？（如：上涨动能不足但价格在高位、接近强阻力位等）
5. **交易建议**：对于短线交易（5分钟级别），日线级别提供了什么过滤条件？

请用专业、客观的语言分析，避免过度依赖指标，重点关注价格行为和市场结构。
"""
            
            # 调用AI分析
            ai_response = await self.ai_analyzer.analyze(prompt)
            
            return {
                'analysis': ai_response,
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            self.logger.error(f"❌ Error in AI analysis: {e}")
            return {'error': str(e)}
    
    def _generate_trading_filter(self, trend_analysis: Dict, ai_analysis: Dict) -> Dict[str, Any]:
        """生成交易过滤建议"""
        filter_result = {
            'allow_long': True,
            'allow_short': True,
            'confidence': 'medium',  # 'high', 'medium', 'low'
            'reasoning': [],
            'warnings': []
        }
        
        try:
            # 基于趋势分析
            trend_dir = trend_analysis.get('trend_direction', 'neutral')
            momentum = trend_analysis.get('momentum', 'neutral')
            price_pos = trend_analysis.get('price_position', 'middle')
            
            # 如果日线级别是强下跌趋势，且动能强劲，限制做多
            if trend_dir == 'down' and momentum in ['down', 'strong_down']:
                if trend_analysis.get('trend_strength', 0) > 50:
                    filter_result['allow_long'] = False
                    filter_result['reasoning'].append("日线级别处于强下跌趋势，动能强劲，不建议做多")
                    filter_result['confidence'] = 'high'
            
            # 如果价格在高位，且上涨动能不足，警告做多风险
            if price_pos == 'high' and momentum in ['neutral', 'down']:
                filter_result['warnings'].append("价格处于近期高位，但上涨动能不足，做多需谨慎")
                if trend_dir == 'down':
                    filter_result['allow_long'] = False
                    filter_result['reasoning'].append("价格在高位但趋势转跌，避免做多")
            
            # 如果日线级别是强上涨趋势，且动能强劲，限制做空
            if trend_dir == 'up' and momentum in ['up', 'strong_up']:
                if trend_analysis.get('trend_strength', 0) > 50:
                    filter_result['allow_short'] = False
                    filter_result['reasoning'].append("日线级别处于强上涨趋势，动能强劲，不建议做空")
                    filter_result['confidence'] = 'high'
            
            # 如果价格在低位，且下跌动能不足，警告做空风险
            if price_pos == 'low' and momentum in ['neutral', 'up']:
                filter_result['warnings'].append("价格处于近期低位，但下跌动能不足，做空需谨慎")
                if trend_dir == 'up':
                    filter_result['allow_short'] = False
                    filter_result['reasoning'].append("价格在低位但趋势转涨，避免做空")
            
            # 基于AI分析（如果有）
            if 'analysis' in ai_analysis and isinstance(ai_analysis['analysis'], str):
                ai_text = ai_analysis['analysis'].lower()
                if '避免做多' in ai_text or '不建议做多' in ai_text or '做多风险' in ai_text:
                    filter_result['allow_long'] = False
                    filter_result['reasoning'].append("AI分析建议避免做多")
                if '避免做空' in ai_text or '不建议做空' in ai_text or '做空风险' in ai_text:
                    filter_result['allow_short'] = False
                    filter_result['reasoning'].append("AI分析建议避免做空")
            
        except Exception as e:
            self.logger.error(f"❌ Error generating trading filter: {e}")
        
        return filter_result
    
    async def _handle_data_update(self, message: AgentMessage):
        """处理数据更新（可选：自动触发日线分析）"""
        # 可以根据需要实现自动分析逻辑
        pass
    
    async def main_loop(self):
        """主循环"""
        # 可以定期分析所有监控的币种
        await asyncio.sleep(1)
    
    def get_daily_analysis(self, symbol: str) -> Optional[Dict]:
        """获取指定币种的日线分析结果"""
        return self.internal_state.get('daily_analysis', {}).get(symbol)
    
    def get_daily_chart(self, symbol: str) -> Optional[str]:
        """获取指定币种的日线图表（Base64）"""
        return self.internal_state.get('daily_charts', {}).get(symbol)

