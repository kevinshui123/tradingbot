# 🔥 Pin Bar增强功能扩展
# 这些是新增的Pin Bar高级检测功能，可以集成到主文件中

from typing import Dict, List, Any, Optional
import logging

logger = logging.getLogger(__name__)

class PinBarEnhanced:
    """
    🔥 Pin Bar增强检测类
    包含所有高级Pin Bar检测功能
    """
    
    @staticmethod
    def detect_double_pin_bar(klines: List) -> Dict[str, Any]:
        """
        🔥 检测双Pin Bar（Double Pin Bar）
        连续两根同方向Pin Bar = 超强反转信号
        
        Args:
            klines: K线数据列表（至少需要2根）
            
        Returns:
            {
                'is_double_pin_bar': bool,
                'type': 'bullish'/'bearish',
                'pin_bars': [pin_bar1, pin_bar2],
                'strength': float,  # 组合强度
                'score_boost': int,  # 额外加分30-40
                'notes': str
            }
        """
        try:
            from src.price_action_analyzer import PriceActionAnalyzer
            
            if not klines or len(klines) < 2:
                return {
                    'is_double_pin_bar': False,
                    'type': None,
                    'pin_bars': [],
                    'strength': 0,
                    'score_boost': 0,
                    'notes': '数据不足，无法检测双Pin Bar'
                }
            
            # 检测最后两根K线
            pin_bar_1 = PriceActionAnalyzer.detect_pin_bar(klines[-2])
            pin_bar_2 = PriceActionAnalyzer.detect_pin_bar(klines[-1])
            
            # 判断是否都是Pin Bar且方向相同
            if (pin_bar_1['is_pin_bar'] and pin_bar_2['is_pin_bar'] and 
                pin_bar_1['type'] == pin_bar_2['type'] and 
                pin_bar_1['type'] is not None):
                
                pin_type = pin_bar_1['type']
                
                # 计算组合强度
                avg_strength = (pin_bar_1['strength'] + pin_bar_2['strength']) / 2
                quality_boost = 0
                
                # 质量加成
                if pin_bar_1['quality'] == 'excellent' and pin_bar_2['quality'] == 'excellent':
                    quality_boost = 10  # 双excellent
                elif pin_bar_1['quality'] in ['excellent', 'good'] and pin_bar_2['quality'] in ['excellent', 'good']:
                    quality_boost = 5  # 至少good
                
                # 基础35分 + 质量加成
                score_boost = 35 + quality_boost
                
                return {
                    'is_double_pin_bar': True,
                    'type': pin_type,
                    'pin_bars': [pin_bar_1, pin_bar_2],
                    'strength': avg_strength,
                    'score_boost': score_boost,
                    'notes': f"双{pin_type} Pin Bar检测 - 超强反转信号！平均强度{avg_strength*100:.0f}%，+{score_boost}分"
                }
            
            return {
                'is_double_pin_bar': False,
                'type': None,
                'pin_bars': [],
                'strength': 0,
                'score_boost': 0,
                'notes': '未检测到双Pin Bar'
            }
            
        except Exception as e:
            logger.error(f"❌ 双Pin Bar检测失败: {e}")
            return {
                'is_double_pin_bar': False,
                'type': None,
                'pin_bars': [],
                'strength': 0,
                'score_boost': 0,
                'notes': f'检测失败: {str(e)}'
            }
    
    @staticmethod
    def detect_inside_pin_bar(current_kline: Dict, prev_kline: Dict) -> Dict[str, Any]:
        """
        🔥 检测Inside Pin Bar（内包Pin Bar）
        Pin Bar的整体范围在前一根K线内部 = 突破信号
        
        Args:
            current_kline: 当前K线
            prev_kline: 前一根K线
            
        Returns:
            {
                'is_inside_pin_bar': bool,
                'pin_bar_info': dict,
                'breakout_levels': {'high': float, 'low': float},
                'score_boost': int,
                'notes': str
            }
        """
        try:
            from src.price_action_analyzer import PriceActionAnalyzer
            
            # 先检测是否是Pin Bar
            pin_bar = PriceActionAnalyzer.detect_pin_bar(current_kline)
            
            if not pin_bar['is_pin_bar']:
                return {
                    'is_inside_pin_bar': False,
                    'pin_bar_info': None,
                    'breakout_levels': None,
                    'score_boost': 0,
                    'notes': '当前K线不是Pin Bar'
                }
            
            # 提取价格
            curr_h = float(current_kline['high'])
            curr_l = float(current_kline['low'])
            prev_h = float(prev_kline['high'])
            prev_l = float(prev_kline['low'])
            
            # 判断是否在前一根K线内部
            is_inside = curr_h <= prev_h and curr_l >= prev_l
            
            if is_inside:
                score_boost = 25  # Inside Pin Bar额外加分
                if pin_bar['quality'] == 'excellent':
                    score_boost += 5
                
                return {
                    'is_inside_pin_bar': True,
                    'pin_bar_info': pin_bar,
                    'breakout_levels': {
                        'high': prev_h,  # 突破前高做多
                        'low': prev_l    # 突破前低做空
                    },
                    'score_boost': score_boost,
                    'notes': f"Inside {pin_bar['type']} Pin Bar - 等待突破${prev_h:.2f}或${prev_l:.2f}，+{score_boost}分"
                }
            
            return {
                'is_inside_pin_bar': False,
                'pin_bar_info': pin_bar,
                'breakout_levels': None,
                'score_boost': 0,
                'notes': 'Pin Bar但不在内包形态'
            }
            
        except Exception as e:
            logger.error(f"❌ Inside Pin Bar检测失败: {e}")
            return {
                'is_inside_pin_bar': False,
                'pin_bar_info': None,
                'breakout_levels': None,
                'score_boost': 0,
                'notes': f'检测失败: {str(e)}'
            }
    
    @staticmethod
    def detect_psychological_level(price: float) -> Dict[str, Any]:
        """
        🔥 检测心理关口
        整数关口（100, 1000等）是重要支撑/阻力
        
        Args:
            price: 当前价格
            
        Returns:
            {
                'is_near_psychological': bool,
                'nearest_level': float,
                'distance_pct': float,
                'level_strength': str,  # 'major'/'minor'
                'notes': str
            }
        """
        try:
            # 根据价格量级确定心理关口
            if price < 1:
                levels = [0.1, 0.25, 0.5, 0.75, 1.0]
                major_levels = [0.5, 1.0]
            elif price < 10:
                levels = [1, 2, 5, 10]
                major_levels = [5, 10]
            elif price < 100:
                levels = [10, 25, 50, 75, 100]
                major_levels = [50, 100]
            elif price < 1000:
                levels = [100, 250, 500, 750, 1000]
                major_levels = [500, 1000]
            elif price < 10000:
                levels = [1000, 2500, 5000, 7500, 10000]
                major_levels = [5000, 10000]
            else:
                levels = [10000, 25000, 50000, 75000, 100000]
                major_levels = [50000, 100000]
            
            # 找最近的心理关口
            nearest_level = min(levels, key=lambda x: abs(x - price))
            distance = abs(price - nearest_level)
            distance_pct = (distance / price) * 100
            
            # 判断是否接近（2%以内）
            is_near = distance_pct < 2.0
            
            # 判断级别
            level_strength = 'major' if nearest_level in major_levels else 'minor'
            
            if is_near:
                notes = f"接近{level_strength}心理关口${nearest_level:.2f}（距离{distance_pct:.2f}%）"
            else:
                notes = f"最近心理关口${nearest_level:.2f}（距离{distance_pct:.2f}%）"
            
            return {
                'is_near_psychological': is_near,
                'nearest_level': nearest_level,
                'distance_pct': distance_pct,
                'level_strength': level_strength,
                'notes': notes
            }
            
        except Exception as e:
            logger.error(f"❌ 心理关口检测失败: {e}")
            return {
                'is_near_psychological': False,
                'nearest_level': 0,
                'distance_pct': 0,
                'level_strength': None,
                'notes': f'检测失败: {str(e)}'
            }
    
    @staticmethod
    def analyze_pin_bar_with_volume(
        pin_bar: Dict[str, Any],
        volume_ratio: float,
        market_position: float = 0.5
    ) -> Dict[str, Any]:
        """
        🔥 Pin Bar与成交量结合分析
        
        Args:
            pin_bar: Pin Bar检测结果
            volume_ratio: 成交量比率（当前/平均）
            market_position: 市场位置（0-1）
            
        Returns:
            {
                'combined_score': float,
                'volume_confirmation': str,
                'adjusted_quality': str,
                'win_rate_estimate': float,
                'notes': str
            }
        """
        try:
            if not pin_bar.get('is_pin_bar'):
                return {
                    'combined_score': 0,
                    'volume_confirmation': None,
                    'adjusted_quality': None,
                    'win_rate_estimate': 0,
                    'notes': '无Pin Bar'
                }
            
            base_score = pin_bar.get('score_boost', 20)
            volume_confirmation = 'neutral'
            win_rate = 50  # 基础胜率
            
            # 成交量确认
            if volume_ratio > 1.5:
                volume_confirmation = 'strong'
                base_score += 10
                win_rate += 15
            elif volume_ratio > 1.2:
                volume_confirmation = 'moderate'
                base_score += 5
                win_rate += 10
            elif volume_ratio < 0.5:
                # 缩量Pin Bar的情境化解读
                if pin_bar['type'] == 'bullish' and market_position < 0.25:
                    # 底部缩量锤子 = 抛压衰竭
                    volume_confirmation = 'exhaustion_buy'
                    base_score += 8
                    win_rate += 12
                elif pin_bar['type'] == 'bearish' and market_position > 0.75:
                    # 顶部缩量射击之星 = 买压衰竭
                    volume_confirmation = 'exhaustion_sell'
                    base_score += 8
                    win_rate += 12
                else:
                    volume_confirmation = 'weak'
                    base_score -= 5
                    win_rate -= 10
            
            # 位置加成
            if pin_bar['type'] == 'bullish' and market_position < 0.20:
                win_rate += 20  # 极端超卖区的看涨Pin Bar
                base_score += 10
            elif pin_bar['type'] == 'bearish' and market_position > 0.80:
                win_rate += 20  # 极端超买区的看跌Pin Bar
                base_score += 10
            elif pin_bar['type'] == 'bullish' and market_position > 0.70:
                win_rate -= 20  # 溢价区的看涨Pin Bar（逆势）
                base_score -= 10
            elif pin_bar['type'] == 'bearish' and market_position < 0.30:
                win_rate -= 20  # 折扣区的看跌Pin Bar（逆势）
                base_score -= 10
            
            # 质量调整
            adjusted_quality = pin_bar.get('quality', 'weak')
            if pin_bar['quality'] == 'excellent':
                win_rate += 10
            elif pin_bar['quality'] == 'good':
                win_rate += 5
            
            # 限制胜率范围
            win_rate = max(20, min(90, win_rate))
            
            notes = f"{pin_bar['type']} Pin Bar + 成交量{volume_ratio:.1f}x({volume_confirmation}) + 位置{market_position*100:.0f}% = 胜率{win_rate}%"
            
            return {
                'combined_score': base_score,
                'volume_confirmation': volume_confirmation,
                'adjusted_quality': adjusted_quality,
                'win_rate_estimate': win_rate,
                'notes': notes
            }
            
        except Exception as e:
            logger.error(f"❌ Pin Bar成交量分析失败: {e}")
            return {
                'combined_score': 0,
                'volume_confirmation': None,
                'adjusted_quality': None,
                'win_rate_estimate': 0,
                'notes': f'分析失败: {str(e)}'
            }
    
    @staticmethod
    def evaluate_pin_bar_combo(
        pin_bar: Dict[str, Any],
        support_resistance: Optional[Dict] = None,
        trend_line: Optional[Dict] = None,
        fibonacci: Optional[Dict] = None,
        divergence: Optional[Dict] = None,
        volume_analysis: Optional[Dict] = None,
        market_position: float = 0.5
    ) -> Dict[str, Any]:
        """
        🔥 Pin Bar组合评分系统
        综合所有因素计算Pin Bar的最终得分和胜率
        
        Args:
            pin_bar: Pin Bar检测结果
            support_resistance: 支撑阻力信息
            trend_line: 趋势线信息
            fibonacci: 斐波那契信息
            divergence: 背离信息
            volume_analysis: 成交量分析
            market_position: 市场位置（0-1）
            
        Returns:
            {
                'final_score': int,
                'win_rate': float,
                'combo_type': str,
                'strength_level': str,  # 'extreme'/'strong'/'moderate'/'weak'
                'trade_recommendation': str,
                'notes': str
            }
        """
        try:
            if not pin_bar.get('is_pin_bar'):
                return {
                    'final_score': 0,
                    'win_rate': 0,
                    'combo_type': None,
                    'strength_level': None,
                    'trade_recommendation': 'NO_TRADE',
                    'notes': '无Pin Bar信号'
                }
            
            # 基础分数
            base_score = pin_bar.get('score_boost', 20)
            win_rate = 50
            combo_factors = []
            
            # 1. 位置因素（最重要）
            if pin_bar['type'] == 'bullish':
                if market_position < 0.20:
                    base_score += 15
                    win_rate += 20
                    combo_factors.append('极端超卖')
                elif market_position < 0.30:
                    base_score += 10
                    win_rate += 15
                    combo_factors.append('折扣区')
                elif market_position > 0.70:
                    base_score -= 10
                    win_rate -= 15
                    combo_factors.append('溢价区逆势')
            else:  # bearish
                if market_position > 0.80:
                    base_score += 15
                    win_rate += 20
                    combo_factors.append('极端超买')
                elif market_position > 0.70:
                    base_score += 10
                    win_rate += 15
                    combo_factors.append('溢价区')
                elif market_position < 0.30:
                    base_score -= 10
                    win_rate -= 15
                    combo_factors.append('折扣区逆势')
            
            # 2. 支撑阻力确认
            if support_resistance:
                if support_resistance.get('is_near_support') and pin_bar['type'] == 'bullish':
                    base_score += 10
                    win_rate += 15
                    combo_factors.append('支撑位')
                elif support_resistance.get('is_near_resistance') and pin_bar['type'] == 'bearish':
                    base_score += 10
                    win_rate += 15
                    combo_factors.append('阻力位')
            
            # 3. 斐波那契位置
            if fibonacci:
                fib_level = fibonacci.get('nearest_level')
                if fib_level in [0.618, 0.5]:  # 黄金分割
                    base_score += 12
                    win_rate += 18
                    combo_factors.append(f'Fib {fib_level}')
                elif fib_level in [0.382, 0.786]:
                    base_score += 8
                    win_rate += 12
                    combo_factors.append(f'Fib {fib_level}')
            
            # 4. 背离确认
            if divergence:
                if divergence.get('type') == 'bullish' and pin_bar['type'] == 'bullish':
                    base_score += 15
                    win_rate += 20
                    combo_factors.append('底背离')
                elif divergence.get('type') == 'bearish' and pin_bar['type'] == 'bearish':
                    base_score += 15
                    win_rate += 20
                    combo_factors.append('顶背离')
            
            # 5. 成交量确认
            if volume_analysis:
                volume_ratio = volume_analysis.get('volume_ratio', 1.0)
                if volume_ratio > 1.5:
                    base_score += 8
                    win_rate += 10
                    combo_factors.append('放量确认')
                elif volume_ratio < 0.5:
                    # 情境化解读
                    if (pin_bar['type'] == 'bullish' and market_position < 0.30) or \
                       (pin_bar['type'] == 'bearish' and market_position > 0.70):
                        base_score += 5
                        win_rate += 8
                        combo_factors.append('衰竭信号')
                    else:
                        base_score -= 5
                        win_rate -= 8
                        combo_factors.append('缩量警告')
            
            # 6. Pin Bar质量调整
            if pin_bar.get('quality') == 'excellent':
                win_rate += 10
            elif pin_bar.get('quality') == 'good':
                win_rate += 5
            elif pin_bar.get('quality') == 'weak':
                win_rate -= 5
            
            # 限制范围
            base_score = max(0, min(100, base_score))
            win_rate = max(20, min(90, win_rate))
            
            # 确定强度级别
            if win_rate >= 75:
                strength_level = 'extreme'
                trade_recommendation = 'STRONG_ENTRY'
            elif win_rate >= 65:
                strength_level = 'strong'
                trade_recommendation = 'ENTRY'
            elif win_rate >= 55:
                strength_level = 'moderate'
                trade_recommendation = 'CAUTIOUS_ENTRY'
            else:
                strength_level = 'weak'
                trade_recommendation = 'WAIT'
            
            # 组合类型
            combo_type = f"{pin_bar['type']} Pin Bar"
            if len(combo_factors) > 0:
                combo_type += f" + {' + '.join(combo_factors[:3])}"  # 最多显示3个因素
            
            notes = f"{combo_type} | 得分:{base_score} | 胜率:{win_rate}% | 建议:{trade_recommendation}"
            
            return {
                'final_score': base_score,
                'win_rate': win_rate,
                'combo_type': combo_type,
                'strength_level': strength_level,
                'trade_recommendation': trade_recommendation,
                'combo_factors': combo_factors,
                'notes': notes
            }
            
        except Exception as e:
            logger.error(f"❌ Pin Bar组合评分失败: {e}")
            return {
                'final_score': 0,
                'win_rate': 0,
                'combo_type': None,
                'strength_level': None,
                'trade_recommendation': 'ERROR',
                'notes': f'评分失败: {str(e)}'
            }
