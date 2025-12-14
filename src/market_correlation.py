"""
市场相关性分析模块
用于分析其他币种与BTC的相关性，并提供大盘保护建议
"""
import numpy as np
import logging
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime

logger = logging.getLogger(__name__)

class MarketCorrelation:
    """市场相关性分析器"""
    
    def __init__(self):
        """初始化市场相关性分析器"""
        # 相关性分析参数
        self.correlation_thresholds = {
            'high': 0.7,      # 高相关性阈值
            'medium': 0.5,    # 中等相关性阈值
            'low': 0.3        # 低相关性阈值
        }
        
        # BTC市场状态参数
        self.btc_regime_thresholds = {
            'strong_bear': -0.05,    # 强熊市：日跌幅超过5%
            'bear': -0.02,           # 熊市：日跌幅超过2%
            'neutral': 0.02,         # 中性：日涨跌幅在±2%内
            'bull': 0.05,            # 牛市：日涨幅超过2%
            'strong_bull': 0.08      # 强牛市：日涨幅超过5%
        }
    
    def calculate_btc_correlation(
        self,
        symbol: str,
        symbol_klines: List,
        btc_klines: List,
        period: int = 30,
        multi_timeframe_data: Dict[str, List] = None
    ) -> Dict[str, Any]:
        """
        计算币种与BTC的相关性
        
        Args:
            symbol: 交易对符号
            symbol_klines: 币种K线数据
            btc_klines: BTC K线数据
            period: 计算周期（K线数量）
            
        Returns:
            相关性分析结果
        """
        try:
            # 确保有足够的数据
            if len(symbol_klines) < period or len(btc_klines) < period:
                logger.warning(f"数据不足，无法计算{symbol}与BTC的相关性")
                return {
                    'correlation': 0.0,
                    'interpretation': 'unknown',
                    'beta': 1.0,
                    'relative_strength': 0.0
                }
            
            # 提取收盘价
            symbol_closes = np.array([float(k[4]) for k in symbol_klines[-period:]])
            btc_closes = np.array([float(k[4]) for k in btc_klines[-period:]])
            
            # 计算收益率
            symbol_returns = np.diff(symbol_closes) / symbol_closes[:-1]
            btc_returns = np.diff(btc_closes) / btc_closes[:-1]
            
            # 计算相关系数
            correlation = np.corrcoef(symbol_returns, btc_returns)[0, 1]
            
            # 计算Beta系数（相对于BTC的波动性）
            if np.std(btc_returns) > 0:
                beta = np.cov(symbol_returns, btc_returns)[0, 1] / np.var(btc_returns)
            else:
                beta = 1.0
            
            # 计算相对强度（相对于BTC的表现）
            symbol_total_return = (symbol_closes[-1] - symbol_closes[0]) / symbol_closes[0]
            btc_total_return = (btc_closes[-1] - btc_closes[0]) / btc_closes[0]
            relative_strength = symbol_total_return - btc_total_return
            
            # 🔥 短线策略：计算多时间周期相对强度（日内2小时专用）
            rs_multi_tf = {}
            btc_changes = {}  # 🔥 记录BTC各周期涨跌幅
            
            if multi_timeframe_data:
                for tf, count in [('15m', 20), ('1h', 10)]:  # 15m取20根（5小时），1h取10根（10小时）
                    symbol_tf_klines = multi_timeframe_data.get(f'symbol_{tf}', [])
                    btc_tf_klines = multi_timeframe_data.get(f'btc_{tf}', [])
                    
                    if len(symbol_tf_klines) >= count and len(btc_tf_klines) >= count:
                        symbol_tf_closes = [float(k[4]) for k in symbol_tf_klines[-count:]]
                        btc_tf_closes = [float(k[4]) for k in btc_tf_klines[-count:]]
                        
                        symbol_tf_return = (symbol_tf_closes[-1] - symbol_tf_closes[0]) / symbol_tf_closes[0]
                        btc_tf_return = (btc_tf_closes[-1] - btc_tf_closes[0]) / btc_tf_closes[0]
                        
                        rs_multi_tf[tf] = symbol_tf_return - btc_tf_return
                        btc_changes[tf] = btc_tf_return  # 记录BTC涨跌幅
            
            # 🔥 短线专用：1h（80%）+ 15m（20%）加权
            if rs_multi_tf:
                rs_15m = rs_multi_tf.get('15m', 0)
                rs_1h = rs_multi_tf.get('1h', 0)
                # 短线策略：1h为主，15m捕捉反转
                relative_strength_short = rs_1h * 0.8 + rs_15m * 0.2
                
                logger.info(f"   短线RS：1h={rs_1h:+.2%}(80%) + 15m={rs_15m:+.2%}(20%) = {relative_strength_short:+.2%}")
            else:
                relative_strength_short = relative_strength  # 回退到长周期
            
            # 解释相关性
            if correlation >= self.correlation_thresholds['high']:
                interpretation = 'high_positive'
            elif correlation >= self.correlation_thresholds['medium']:
                interpretation = 'medium_positive'
            elif correlation >= self.correlation_thresholds['low']:
                interpretation = 'low_positive'
            elif correlation >= -self.correlation_thresholds['low']:
                interpretation = 'neutral'
            elif correlation >= -self.correlation_thresholds['medium']:
                interpretation = 'low_negative'
            elif correlation >= -self.correlation_thresholds['high']:
                interpretation = 'medium_negative'
            else:
                interpretation = 'high_negative'
            
            result = {
                'correlation': correlation,
                'interpretation': interpretation,
                'beta': beta,
                'relative_strength': relative_strength,
                'relative_strength_short': relative_strength_short if rs_multi_tf else relative_strength,
                'rs_detail': rs_multi_tf,
                'btc_changes': btc_changes,  # 🔥 新增：BTC各周期涨跌幅
                'period': period,
                'trading_suggestion': self._generate_trading_suggestion(
                    correlation, beta, relative_strength, interpretation
                )
            }
            
            logger.info(f"{symbol} 与 BTC 相关性分析: "
                       f"相关系数={correlation:.3f}, Beta={beta:.2f}, "
                       f"相对强度={relative_strength:.3%}")
            
            return result
            
        except Exception as e:
            logger.error(f"计算{symbol}与BTC相关性时出错: {e}")
            return {
                'correlation': 0.0,
                'interpretation': 'error',
                'beta': 1.0,
                'relative_strength': 0.0,
                'error': str(e)
            }
    
    def _generate_trading_suggestion(
        self,
        correlation: float,
        beta: float,
        relative_strength: float,
        interpretation: str
    ) -> str:
        """
        根据相关性分析生成交易建议
        
        Args:
            correlation: 相关系数
            beta: Beta系数
            relative_strength: 相对强度
            interpretation: 相关性解释
            
        Returns:
            交易建议文本
        """
        suggestions = []
        
        # 高相关性情况
        if abs(correlation) >= self.correlation_thresholds['high']:
            if correlation > 0:
                suggestions.append("高度正相关，需密切关注BTC走势")
                if beta > 1.5:
                    suggestions.append("Beta>1.5，波动性高于BTC，注意风险")
                elif beta < 0.7:
                    suggestions.append("Beta<0.7，波动性低于BTC，相对稳定")
            else:
                suggestions.append("高度负相关，可作为BTC对冲")
        
        # 相对强度分析
        if relative_strength > 0.1:
            suggestions.append(f"相对BTC强势{relative_strength:.1%}")
        elif relative_strength < -0.1:
            suggestions.append(f"相对BTC弱势{relative_strength:.1%}")
        
        return " | ".join(suggestions) if suggestions else "相关性中等，独立判断"
    
    def analyze_market_regime(
        self,
        btc_klines: List,
        period_4h: int = 42,  # 7天的4小时K线
        period_1h: int = 24   # 24小时的1小时K线
    ) -> Dict[str, Any]:
        """
        分析BTC市场状态（趋势、阶段、关键形态）
        
        Args:
            btc_klines: BTC K线数据
            period_4h: 4小时周期长度
            period_1h: 1小时周期长度
            
        Returns:
            市场状态分析结果
        """
        try:
            if not btc_klines or len(btc_klines) < period_4h:
                return {
                    'trend': 'unknown',
                    'strength': 0.0,
                    'phase': 'unknown',
                    'warnings': []
                }
            
            # 获取当前价格和历史数据
            current_price = float(btc_klines[-1][4])
            
            # 计算不同周期的趋势
            # 4小时趋势
            high_4h = max(float(k[2]) for k in btc_klines[-period_4h:])
            low_4h = min(float(k[3]) for k in btc_klines[-period_4h:])
            close_4h_start = float(btc_klines[-period_4h][4])
            trend_4h = (current_price - close_4h_start) / close_4h_start
            
            # 1小时趋势
            high_1h = max(float(k[2]) for k in btc_klines[-period_1h:])
            low_1h = min(float(k[3]) for k in btc_klines[-period_1h:])
            close_1h_start = float(btc_klines[-period_1h][4])
            trend_1h = (current_price - close_1h_start) / close_1h_start
            
            # 24小时变化
            close_24h = float(btc_klines[-24][4]) if len(btc_klines) >= 24 else close_1h_start
            change_24h = (current_price - close_24h) / close_24h
            
            # 判断整体趋势
            if change_24h < self.btc_regime_thresholds['strong_bear']:
                trend = 'strong_bear'
                strength = -1.0
            elif change_24h < self.btc_regime_thresholds['bear']:
                trend = 'bear'
                strength = -0.7
            elif change_24h > self.btc_regime_thresholds['strong_bull']:
                trend = 'strong_bull'
                strength = 1.0
            elif change_24h > self.btc_regime_thresholds['bull']:
                trend = 'bull'
                strength = 0.7
            else:
                trend = 'neutral'
                strength = change_24h / self.btc_regime_thresholds['neutral']
            
            # 判断市场阶段和警告
            warnings = []
            phase = 'normal'
            
            # 检查双底形态
            if self._check_double_bottom(btc_klines, period_4h):
                phase = 'potential_bottom'
                warnings.append('BTC可能形成双底')
            
            # 检查V型反转
            if self._check_v_reversal(btc_klines, period_1h):
                phase = 'v_reversal_up' if trend_1h > 0 else 'v_reversal_down'
                warnings.append(f'BTC出现V型{"反转" if trend_1h > 0 else "下跌"}')
            
            # 极端位置警告
            position_4h = (current_price - low_4h) / (high_4h - low_4h) if high_4h > low_4h else 0.5
            if position_4h > 0.9:
                warnings.append('BTC处于4小时高位')
            elif position_4h < 0.1:
                warnings.append('BTC处于4小时低位')
            
            # 构建结果
            result = {
                'trend': trend,
                'strength': strength,
                'phase': phase,
                'change_24h': change_24h,
                'change_4h': trend_4h,
                'change_1h': trend_1h,
                'position_4h': position_4h,
                'warnings': warnings,
                'key_levels': {
                    'high_4h': high_4h,
                    'low_4h': low_4h,
                    'high_1h': high_1h,
                    'low_1h': low_1h,
                    'current': current_price
                }
            }
            
            logger.info(f"BTC市场状态: 趋势={trend}, 强度={strength:.2f}, "
                       f"24h变化={change_24h:.2%}, 警告={warnings}")
            
            return result
            
        except Exception as e:
            logger.error(f"分析BTC市场状态时出错: {e}")
            return {
                'trend': 'error',
                'strength': 0.0,
                'phase': 'error',
                'warnings': [str(e)]
            }
    
    def _check_double_bottom(self, klines: List, lookback: int = 42) -> bool:
        """
        检查是否存在双底形态
        
        Args:
            klines: K线数据
            lookback: 回看周期
            
        Returns:
            是否存在双底
        """
        try:
            if len(klines) < lookback:
                return False
            
            # 获取最近的低点
            lows = [(i, float(k[3])) for i, k in enumerate(klines[-lookback:])]
            lows.sort(key=lambda x: x[1])
            
            if len(lows) < 2:
                return False
            
            # 找到两个最低点
            first_low = lows[0]
            second_low = None
            
            # 第二个低点必须距离第一个至少10根K线
            for low in lows[1:]:
                if abs(low[0] - first_low[0]) >= 10:
                    second_low = low
                    break
            
            if not second_low:
                return False
            
            # 检查两个低点是否相近（容差2%）
            price_diff = abs(second_low[1] - first_low[1]) / first_low[1]
            if price_diff > 0.02:
                return False
            
            # 检查中间是否有反弹
            start_idx = min(first_low[0], second_low[0])
            end_idx = max(first_low[0], second_low[0])
            middle_high = max(float(klines[-lookback:][i][2]) for i in range(start_idx+1, end_idx))
            
            # 反弹幅度至少要有3%
            bounce_ratio = (middle_high - first_low[1]) / first_low[1]
            return bounce_ratio >= 0.03
            
        except Exception as e:
            logger.error(f"检查双底形态时出错: {e}")
            return False
    
    def _check_v_reversal(self, klines: List, lookback: int = 24) -> bool:
        """
        检查是否存在V型反转
        
        Args:
            klines: K线数据
            lookback: 回看周期
            
        Returns:
            是否存在V型反转
        """
        try:
            if len(klines) < lookback:
                return False
            
            # 获取最近的数据
            recent_klines = klines[-lookback:]
            
            # 找到最低点和最高点
            low_idx = min(range(len(recent_klines)), 
                         key=lambda i: float(recent_klines[i][3]))
            high_idx = max(range(len(recent_klines)), 
                          key=lambda i: float(recent_klines[i][2]))
            
            # V型反转：先跌后涨
            if low_idx < high_idx and high_idx > len(recent_klines) * 0.6:
                # 计算反转幅度
                low_price = float(recent_klines[low_idx][3])
                high_price = float(recent_klines[high_idx][2])
                reversal_ratio = (high_price - low_price) / low_price
                
                # 反转幅度超过5%认为是V型反转
                return reversal_ratio >= 0.05
            
            return False
            
        except Exception as e:
            logger.error(f"检查V型反转时出错: {e}")
            return False
    
    def calculate_confidence_adjustment(
        self,
        action: str,
        correlation_result: Dict[str, Any],
        btc_regime: Dict[str, Any],
        base_confidence: float,
        price_position: float = 0.5,
        btc_decision: Dict[str, Any] = None  # 🔥 新增：BTC系统决策
    ) -> Tuple[float, List[str]]:
        """
        🔥 短线专用：根据相对强度 + BTC状态计算置信度调整
        
        核心逻辑：
        1. 计算短期相对强度（1h 80% + 15m 20%）
        2. 根据RS评分（强势/弱势）
        3. 叠加BTC短期状态（上涨/下跌/盘整）
        4. 检测极端场景（背离/反转）
        
        Args:
            action: 交易方向 ('long' or 'short')
            correlation_result: 相关性分析结果
            btc_regime: BTC市场状态
            base_confidence: 基础置信度
            price_position: 山寨币价格位置（0-1）
            
        Returns:
            (调整后的置信度, 调整原因列表)
        """
        adjusted_confidence = base_confidence
        adjustments = []
        
        # ═══════════════════════════════════════════════════════════════
        # 步骤1：获取相对强度（1h 80% + 15m 20%）
        # ═══════════════════════════════════════════════════════════════
        correlation = correlation_result.get('correlation', 0)
        rs_short = correlation_result.get('relative_strength_short', 0)  # 综合RS
        rs_detail = correlation_result.get('rs_detail', {})
        btc_changes = correlation_result.get('btc_changes', {})
        
        rs_1h = rs_detail.get('1h', 0)
        rs_15m = rs_detail.get('15m', 0)
        btc_1h = btc_changes.get('1h', 0)
        btc_15m = btc_changes.get('15m', 0)
        
        logger.info(f"   短线RS分析：综合RS={rs_short:+.2%}（1h:{rs_1h:+.2%}, 15m:{rs_15m:+.2%}）")
        logger.info(f"   BTC短期状态：1h={btc_1h:+.2%}, 15m={btc_15m:+.2%}")
        
        # ═══════════════════════════════════════════════════════════════
        # 步骤2：相对强度基础评分（核心！）
        # ═══════════════════════════════════════════════════════════════
        rs_adjustment = 0
        
        if rs_short > 0.02:  # 强势 > +2%
            if action == 'long':
                rs_adjustment = 0.15  # 做多强势币 +15%
                adjustments.append(f"RS强势{rs_short:+.1%}，做多加成 +15%")
            else:  # short
                rs_adjustment = -0.20  # 做空强势币 -20%
                adjustments.append(f"RS强势{rs_short:+.1%}，逆势做空 -20%")
        
        elif rs_short > 0.01:  # 轻微强势 +1% ~ +2%
            if action == 'long':
                rs_adjustment = 0.10
                adjustments.append(f"RS轻微强势{rs_short:+.1%} +10%")
            else:
                rs_adjustment = -0.10
                adjustments.append(f"RS轻微强势{rs_short:+.1%} -10%")
        
        elif rs_short < -0.02:  # 弱势 < -2%
            if action == 'long':
                rs_adjustment = -0.20  # 做多弱势币 -20%
                adjustments.append(f"RS弱势{rs_short:+.1%}，做多风险 -20%")
            else:
                rs_adjustment = 0.15  # 做空弱势币 +15%
                adjustments.append(f"RS弱势{rs_short:+.1%}，做空加成 +15%")
        
        elif rs_short < -0.01:  # 轻微弱势 -2% ~ -1%
            if action == 'long':
                rs_adjustment = -0.10
                adjustments.append(f"RS轻微弱势{rs_short:+.1%} -10%")
            else:
                rs_adjustment = 0.10
                adjustments.append(f"RS轻微弱势{rs_short:+.1%} +10%")
        
        else:  # 中性 -1% ~ +1%
            adjustments.append(f"RS中性{rs_short:+.1%}，跟随大盘")
        
        adjusted_confidence *= (1 + rs_adjustment)
        
        # ═══════════════════════════════════════════════════════════════
        # 步骤3：BTC方向叠加（基于系统决策）🔥🔥🔥
        # ═══════════════════════════════════════════════════════════════
        btc_adjustment = 0
        warnings = btc_regime.get('warnings', [])
        
        # 3.1 获取BTC方向（优先用系统决策，其次用涨跌幅）
        if btc_decision and btc_decision.get('action') in ['long', 'short']:
            btc_direction = btc_decision['action']
            btc_confidence = btc_decision.get('confidence', 0)
            btc_clarity = btc_decision.get('trend_clarity', 0)
            
            logger.info(f"   🔥 BTC系统决策：{btc_direction}，置信度{btc_confidence:.0%}，清晰度{btc_clarity:.0%}")
        else:
            # 回退逻辑：根据1h涨跌幅判断
            if btc_1h > 0.02:
                btc_direction = 'long'
            elif btc_1h < -0.02:
                btc_direction = 'short'
            else:
                btc_direction = 'neutral'
            
            btc_confidence = 0.5
            logger.info(f"   ⚪ BTC无决策，根据1h涨跌({btc_1h:+.1%})判断：{btc_direction}")
        
        # 3.2 根据BTC方向 + 山寨币RS 综合评分（修正逻辑）
        if btc_direction == 'short':  # BTC看跌 → 大盘环境不好
            logger.info(f"   BTC看跌方向（大盘环境不好）")
            
            if action == 'long':  # 做多山寨币 = 逆大盘，基本不支持
                if rs_short > 0.02:  # 山寨币强势（抗跌）
                    btc_adjustment = -0.05  # 虽抗跌，但大盘不好，轻微扣分
                    adjustments.append(f"BTC看跌，山寨币抗跌RS{rs_short:+.1%}，逆势做多 -5%")
                    logger.info(f"   山寨币抗跌，但大盘环境不好，谨慎做多")
                elif rs_short > -0.02:  # 山寨币中性（跟跌）
                    btc_adjustment = -0.15  # 跟跌，更不支持
                    adjustments.append(f"BTC看跌，山寨币跟跌，逆势做多 -15%")
                else:  # 山寨币弱势（跌更多）
                    btc_adjustment = -0.25  # 双重利空
                    adjustments.append(f"BTC看跌，山寨币更弱RS{rs_short:+.1%}，逆势做多 -25%（双重利空）")
                    logger.error(f"   ❌ 双重利空：BTC看跌+山寨币弱势，做多高危")
            
            else:  # 做空山寨币 = 顺大盘，支持
                if rs_short < -0.02:  # 山寨币弱势（跌更多）
                    btc_adjustment = 0.20  # 黄金做空
                    adjustments.append(f"BTC看跌，山寨币更弱RS{rs_short:+.1%}，顺势做空 +20%（黄金做空）")
                    logger.info(f"   🔥 黄金做空：BTC看跌+山寨币弱势")
                elif rs_short < 0.02:  # 山寨币中性（跟跌）
                    btc_adjustment = 0.10  # 正常做空
                    adjustments.append(f"BTC看跌，山寨币跟跌，顺势做空 +10%")
                else:  # 山寨币强势（抗跌）
                    btc_adjustment = 0.00  # 强势别空
                    adjustments.append(f"BTC看跌，山寨币抗跌RS{rs_short:+.1%}，做空中性 +0%")
                    logger.warning(f"   ⚠️ 山寨币抗跌，做空机会不大")
        
        elif btc_direction == 'long':  # BTC看涨 → 大盘环境好
            logger.info(f"   BTC看涨方向（大盘环境好）")
            
            if action == 'long':  # 做多山寨币 = 顺大盘，支持
                if rs_short > 0.02:  # 山寨币强势（涨更多）
                    btc_adjustment = 0.20  # 双重利好
                    adjustments.append(f"BTC看涨，山寨币更强RS{rs_short:+.1%}，顺势做多 +20%（双重利好）")
                    logger.info(f"   🔥 双重利好：BTC看涨+山寨币强势")
                elif rs_short > -0.02:  # 山寨币中性（跟涨）
                    btc_adjustment = 0.10  # 正常做多
                    adjustments.append(f"BTC看涨，山寨币跟涨，顺势做多 +10%")
                else:  # 山寨币弱势（涨少/跌）
                    btc_adjustment = 0.00  # 弱势，不加分
                    adjustments.append(f"BTC看涨，山寨币不涨RS{rs_short:+.1%}，做多中性 +0%")
                    logger.warning(f"   ⚠️ 山寨币弱势，做多机会不大")
            
            else:  # 做空山寨币 = 逆大盘，基本不支持
                if rs_short < -0.02:  # 山寨币弱势（涨少/跌）
                    btc_adjustment = -0.05  # 虽弱势，但大盘在涨，轻微扣分
                    adjustments.append(f"BTC看涨，山寨币相对弱RS{rs_short:+.1%}，逆势做空 -5%")
                    logger.info(f"   山寨币相对弱，但大盘环境好，谨慎做空")
                elif rs_short < 0.02:  # 山寨币中性（跟涨）
                    btc_adjustment = -0.15  # 跟涨，更不支持
                    adjustments.append(f"BTC看涨，山寨币跟涨，逆势做空 -15%")
                else:  # 山寨币强势（涨更多）
                    btc_adjustment = -0.25  # 双重逆势
                    adjustments.append(f"BTC看涨，山寨币更强RS{rs_short:+.1%}，逆势做空 -25%（双重逆势）")
                    logger.error(f"   ❌ 双重逆势：BTC看涨+山寨币强势，做空高危")
        
        else:  # BTC盘整/无方向
            logger.info(f"   BTC盘整，纯看RS")
            # 不额外调整，已在步骤2处理
        
        # 3.3 根据BTC置信度调整权重
        if btc_confidence >= 0.80:
            btc_weight = 1.0
            logger.info(f"   BTC高置信度({btc_confidence:.0%})，全权重")
        elif btc_confidence >= 0.65:
            btc_weight = 0.7
            logger.info(f"   BTC中等置信度({btc_confidence:.0%})，70%权重")
        else:
            btc_weight = 0.5
            logger.info(f"   BTC低置信度({btc_confidence:.0%})，50%权重")
        
        btc_adjustment *= btc_weight
        adjusted_confidence *= (1 + btc_adjustment)
        
        # ═══════════════════════════════════════════════════════════════
        # 步骤4：极端场景额外调整
        # ═══════════════════════════════════════════════════════════════
        
        # 🔥 场景1：BTC形态作为辅助参考（权重降低，因为决策已考虑）
        # 只在无BTC决策时才使用形态判断
        if not btc_decision:
            if 'BTC可能形成双底' in warnings and btc_direction != 'long':
                # BTC形态看涨，但系统判断不是看涨，谨慎处理
                if action == 'short':
                    penalty = 0.10  # 形态与决策不一致，降低做空置信度
                    adjusted_confidence *= (1 - penalty)
                    adjustments.append(f"BTC双底形态提示 -10%")
            
            elif 'BTC可能形成双顶' in warnings and btc_direction != 'short':
                # BTC形态看跌，但系统判断不是看跌
                if action == 'long':
                    penalty = 0.10
                    adjusted_confidence *= (1 - penalty)
                    adjustments.append(f"BTC双顶形态提示 -10%")
        
        # ═══════════════════════════════════════════════════════════════
        # 步骤5：极端场景检测
        # ═══════════════════════════════════════════════════════════════
        
        # 场景1：极端背离（BTC暴跌，山寨币大涨）
        if btc_1h < -0.03 and rs_short > 0.03:
            logger.warning(f"   🔥 极端背离：BTC暴跌{btc_1h:+.1%}，山寨币逆涨RS{rs_short:+.1%}！")
            if action == 'long':
                bonus = 0.20
                adjusted_confidence *= (1 + bonus)
                adjustments.append(f"极端背离，资金轮动 +20%（龙头行情）")
            else:
                penalty = 0.25
                adjusted_confidence *= (1 - penalty)
                adjustments.append(f"极端背离，逆势做空龙头 -25%（危险）")
        
        # 场景2：15m反转预警
        if abs(rs_15m - rs_1h) > 0.03:
            if rs_1h > 0.01 and rs_15m < -0.02:
                logger.warning(f"   ⚠️ 15m反转预警：1h强势但15m开始走弱")
                if action == 'long':
                    adjusted_confidence *= 0.92  # -8%
                    adjustments.append(f"15m反转预警 -8%")
            elif rs_1h < -0.01 and rs_15m > 0.02:
                logger.info(f"   ✅ 15m反转机会：1h弱势但15m开始走强")
                if action == 'long':
                    adjusted_confidence *= 1.08  # +8%
                    adjustments.append(f"15m反转机会 +8%")
        
        # ═══════════════════════════════════════════════════════════════
        # 返回最终结果
        # ═══════════════════════════════════════════════════════════════
        logger.info(f"   最终大盘调整：{base_confidence:.0%} → {adjusted_confidence:.0%}")
        return adjusted_confidence, adjustments
