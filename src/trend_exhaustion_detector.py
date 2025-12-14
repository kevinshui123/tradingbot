# -*- coding: utf-8 -*-
"""
趋势疲劳检测器 - 精确识别趋势到震荡的转换
"""

from typing import Dict, List, Any, Optional, Tuple
import numpy as np
from loguru import logger


class TrendExhaustionDetector:
    """
    趋势疲劳检测器
    
    核心功能：
    1. 检测趋势是否已经停止（而不仅仅是历史趋势）
    2. 识别趋势到震荡的转换信号
    3. 评估趋势的"新鲜度"
    """
    
    @staticmethod
    def detect_exhaustion(
        market_data: Dict[str, Any],
        action: str,
        entry_timeframe: str = None,
        mode: str = 'short_term'  # 🔥 默认使用短线模式
    ) -> Dict[str, Any]:
        """
        检测趋势疲劳的增强版
        
        Args:
            market_data: 市场数据
            action: 交易方向 ('long'/'short')
            entry_timeframe: 入场时间框架
            mode: 'short_term'(短线，2小时内) 或 'normal'(常规)
        
        Returns:
            {
                'is_exhausted': bool,
                'reason': str,
                'severity': 'high'/'medium'/'low',
                'suggested_action': 'hold'/'reduce_size'/'reverse',
                'trend_age': int,  # 趋势年龄（K线数）
                'momentum_loss': float,  # 动量损失百分比
                'range_formation': bool,  # 是否形成区间
                'reversal_signals': List[str]  # 反转信号列表
            }
        """
        try:
            multi_tf = market_data.get('multi_timeframe', {})
            
            # 获取各周期K线
            klines_4h = multi_tf.get('4h', [])
            klines_1h = multi_tf.get('1h', [])
            klines_15m = multi_tf.get('15m', [])
            klines_5m = multi_tf.get('5m', [])
            
            exhaustion_signals = []
            reversal_signals = []
            
            # 🔥 根据模式选择不同的检测标准
            if mode == 'short_term':
                # ═══════════════════════════════════════
                # 短线模式：重点关注1h和15m
                # ═══════════════════════════════════════
                
                trend_age_4h = 0  # 短线模式不关注4h，设为0
                trend_age_1h = TrendExhaustionDetector._calculate_trend_age(klines_1h)
                trend_age_15m = TrendExhaustionDetector._calculate_trend_age(klines_15m)
                trend_age_5m = TrendExhaustionDetector._calculate_trend_age(klines_5m)
                
                # 短线标准：大幅放宽
                if trend_age_1h > 24:  # 1天（原来是72）
                    exhaustion_signals.append(f"1h趋势已持续{trend_age_1h}根K线（>1天）")
                
                if trend_age_15m > 32:  # 8小时
                    exhaustion_signals.append(f"15m趋势已持续{trend_age_15m}根K线（>8小时）")
                
                # 5m只在极端情况下才考虑
                if trend_age_5m > 48:  # 4小时
                    exhaustion_signals.append(f"5m趋势已持续{trend_age_5m}根K线（>4小时）")
            else:
                # ═══════════════════════════════════════
                # 常规模式：原有标准
                # ═══════════════════════════════════════
                
                trend_age_4h = TrendExhaustionDetector._calculate_trend_age(klines_4h)
                trend_age_1h = TrendExhaustionDetector._calculate_trend_age(klines_1h)
                
                # 如果4h趋势超过48根K线（8天），视为老趋势
                if trend_age_4h > 48:
                    exhaustion_signals.append(f"4h趋势已持续{trend_age_4h}根K线（老趋势）")
                
                # 如果1h趋势超过72根K线（3天），视为疲劳
                if trend_age_1h > 72:
                    exhaustion_signals.append(f"1h趋势已持续{trend_age_1h}根K线")
            
            # ═══════════════════════════════════════
            # 2. 检测动量衰减
            # ═══════════════════════════════════════
            
            if mode == 'short_term':
                # 短线模式：重点看15m和5m的动量
                momentum_loss_1h = TrendExhaustionDetector._calculate_momentum_loss(klines_1h[-12:])  # 只看12根
                momentum_loss_15m = TrendExhaustionDetector._calculate_momentum_loss(klines_15m[-12:])
                momentum_loss_5m = TrendExhaustionDetector._calculate_momentum_loss(klines_5m[-24:])
                
                momentum_loss_4h = 0  # 短线模式不计算4h动量
                
                # 短线标准：更高的阈值
                if momentum_loss_1h > 0.7:  # 70%（原来是60%）
                    exhaustion_signals.append(f"1h动量衰减{momentum_loss_1h:.0%}")
                
                if momentum_loss_15m > 0.6:  # 15m衰减60%
                    exhaustion_signals.append(f"15m动量衰减{momentum_loss_15m:.0%}")
                
                if momentum_loss_5m > 0.5:  # 5m衰减50%
                    exhaustion_signals.append(f"5m短期动量衰减{momentum_loss_5m:.0%}")
                
                # 🔥 忽略4h动量衰减（对短线无意义）
            else:
                # 常规模式：原有标准
                momentum_loss_4h = TrendExhaustionDetector._calculate_momentum_loss(klines_4h)
                momentum_loss_1h = TrendExhaustionDetector._calculate_momentum_loss(klines_1h)
                
                if momentum_loss_4h > 0.5:
                    exhaustion_signals.append(f"4h动量衰减{momentum_loss_4h:.0%}")
                
                if momentum_loss_1h > 0.6:
                    exhaustion_signals.append(f"1h动量衰减{momentum_loss_1h:.0%}")
            
            # ═══════════════════════════════════════
            # 3. 检测区间形成（短线模式下权重降低）
            # ═══════════════════════════════════════
            
            range_formation_15m = TrendExhaustionDetector._detect_range_formation(klines_15m)
            range_formation_5m = TrendExhaustionDetector._detect_range_formation(klines_5m)
            
            if mode == 'short_term':
                # 🔥 短线模式：区间形成不是坏事，可能是交易机会
                # 只有触碰次数很多时才算疲劳信号
                if range_formation_15m['is_ranging'] and range_formation_15m['touches'] >= 8:
                    exhaustion_signals.append(f"15m长期区间（触碰{range_formation_15m['touches']}次）")
                
                if range_formation_5m['is_ranging'] and range_formation_5m['touches'] >= 10:
                    exhaustion_signals.append(f"5m密集震荡（触碰{range_formation_5m['touches']}次）")
            else:
                # 常规模式：原有标准
                if range_formation_15m['is_ranging']:
                    exhaustion_signals.append(f"15m形成区间（触碰{range_formation_15m['touches']}次）")
                    if range_formation_15m['touches'] >= 4:
                        reversal_signals.append("15m多次测试同一水平")
                
                if range_formation_5m['is_ranging']:
                    exhaustion_signals.append(f"5m形成区间（触碰{range_formation_5m['touches']}次）")
            
            # ═══════════════════════════════════════
            # 4. 检测趋势停滞（没有新高/新低）
            # ═══════════════════════════════════════
            
            no_new_high_low = TrendExhaustionDetector._check_no_new_extremes(
                klines_15m, lookback=20, action=action
            )
            
            if no_new_high_low:
                exhaustion_signals.append("15m已20根K线无新高/新低")
                reversal_signals.append("趋势停滞")
            
            # ═══════════════════════════════════════
            # 5. 检测斜率递减
            # ═══════════════════════════════════════
            
            slope_decreasing = TrendExhaustionDetector._check_slope_decrease(klines_1h)
            if slope_decreasing:
                exhaustion_signals.append("1h趋势斜率递减")
            
            # ═══════════════════════════════════════
            # 6. 检测成交量萎缩
            # ═══════════════════════════════════════
            
            volume_shrinking = TrendExhaustionDetector._check_volume_shrinking(klines_15m)
            if volume_shrinking:
                exhaustion_signals.append("15m成交量持续萎缩")
                reversal_signals.append("量能衰竭")
            
            # ═══════════════════════════════════════
            # 综合判断
            # ═══════════════════════════════════════
            
            if mode == 'short_term':
                # 🔥 短线模式：更宽松的评分和阈值
                # 区间形成的分数权重降低
                range_signals = [s for s in exhaustion_signals if '区间' in s or '震荡' in s]
                other_signals = [s for s in exhaustion_signals if s not in range_signals]
                
                # 区间信号权重降低50%
                exhaustion_score = len(other_signals) * 20 + len(range_signals) * 10 + len(reversal_signals) * 10
                
                # 短线阈值（更高）
                if exhaustion_score >= 100:  # 原来是80
                    severity = 'high'
                    suggested_action = 'reduce_size'  # 不再是hold
                    is_exhausted = True
                    reason = "严重趋势疲劳：" + "；".join(exhaustion_signals[:3])
                elif exhaustion_score >= 60:  # 原来是50
                    severity = 'medium'
                    suggested_action = 'reduce_size'
                    is_exhausted = True
                    reason = "中等趋势疲劳：" + "；".join(exhaustion_signals[:2])
                elif exhaustion_score >= 30:  # 保持30
                    severity = 'low'
                    suggested_action = 'caution'
                    is_exhausted = True
                    reason = "轻度趋势疲劳：" + exhaustion_signals[0] if exhaustion_signals else "动量减弱"
                else:
                    severity = None
                    suggested_action = None
                    is_exhausted = False
                    reason = "趋势健康"
            else:
                # 常规模式：原有评分
                exhaustion_score = len(exhaustion_signals) * 20 + len(reversal_signals) * 15
                
                # 判断严重程度
                if exhaustion_score >= 80:
                    severity = 'high'
                    suggested_action = 'hold'
                    is_exhausted = True
                    reason = "强烈趋势疲劳：" + "；".join(exhaustion_signals[:3])
                elif exhaustion_score >= 50:
                    severity = 'medium'
                    suggested_action = 'reduce_size'
                    is_exhausted = True
                    reason = "中等趋势疲劳：" + "；".join(exhaustion_signals[:2])
                elif exhaustion_score >= 30:
                    severity = 'low'
                    suggested_action = 'caution'
                    is_exhausted = True
                    reason = "轻度趋势疲劳：" + exhaustion_signals[0] if exhaustion_signals else "动量减弱"
                else:
                    severity = None
                    suggested_action = None
                    is_exhausted = False
                    reason = "趋势健康"
            
            # 计算最终的趋势年龄和动量损失
            if mode == 'short_term':
                final_trend_age = max(trend_age_1h, trend_age_15m // 2)  # 短线用1h和15m
                final_momentum_loss = momentum_loss_1h  # 短线主要看1h动量
            else:
                final_trend_age = max(trend_age_4h, trend_age_1h // 4)  # 常规用4h和1h
                final_momentum_loss = max(momentum_loss_4h, momentum_loss_1h)  # 常规看两者最大值
            
            return {
                'is_exhausted': is_exhausted,
                'reason': reason,
                'severity': severity,
                'suggested_action': suggested_action,
                'trend_age': final_trend_age,
                'momentum_loss': final_momentum_loss,
                'range_formation': range_formation_15m['is_ranging'] or range_formation_5m['is_ranging'],
                'reversal_signals': reversal_signals,
                'exhaustion_signals': exhaustion_signals,
                'score': exhaustion_score
            }
            
        except Exception as e:
            logger.error(f"❌ 趋势疲劳检测失败: {e}")
            return {
                'is_exhausted': False,
                'reason': f'检测失败: {e}',
                'severity': None,
                'suggested_action': None
            }
    
    @staticmethod
    def _calculate_trend_age(klines: List) -> int:
        """
        计算趋势年龄（从最近一次趋势开始算）
        """
        if len(klines) < 10:
            return 0
        
        # 找到最近的趋势起点
        closes = [float(k[4]) for k in klines]
        
        # 从后往前找趋势起点
        trend_start_idx = len(closes) - 1
        current_trend_dir = 0  # 0=未知, 1=上升, -1=下降
        
        for i in range(len(closes) - 2, max(0, len(closes) - 100), -1):
            if closes[i] > closes[i + 1] * 1.005:  # 上涨0.5%
                if current_trend_dir == -1:  # 趋势反转
                    trend_start_idx = i + 1
                    break
                current_trend_dir = 1
            elif closes[i] < closes[i + 1] * 0.995:  # 下跌0.5%
                if current_trend_dir == 1:  # 趋势反转
                    trend_start_idx = i + 1
                    break
                current_trend_dir = -1
        
        return len(closes) - trend_start_idx
    
    @staticmethod
    def _calculate_momentum_loss(klines: List) -> float:
        """
        计算动量损失（比较前期和近期的变化率）
        """
        if len(klines) < 20:
            return 0
        
        closes = [float(k[4]) for k in klines[-20:]]
        
        # 前半段动量
        early_momentum = abs(closes[10] - closes[0]) / closes[0] if closes[0] > 0 else 0
        
        # 后半段动量
        late_momentum = abs(closes[-1] - closes[10]) / closes[10] if closes[10] > 0 else 0
        
        # 动量损失百分比
        if early_momentum > 0:
            momentum_loss = max(0, (early_momentum - late_momentum) / early_momentum)
        else:
            momentum_loss = 0
        
        return momentum_loss
    
    @staticmethod
    def _detect_range_formation(klines: List) -> Dict[str, Any]:
        """
        检测是否形成区间
        """
        if len(klines) < 20:
            return {'is_ranging': False, 'touches': 0}
        
        highs = [float(k[2]) for k in klines[-20:]]
        lows = [float(k[3]) for k in klines[-20:]]
        
        # 找到最高和最低点
        max_high = max(highs)
        min_low = min(lows)
        range_size = (max_high - min_low) / min_low if min_low > 0 else 0
        
        # 如果区间太小（< 2%），可能是震荡
        if range_size < 0.02:
            return {'is_ranging': True, 'touches': 10, 'range': (min_low, max_high)}
        
        # 计算触碰次数
        resistance_touches = sum(1 for h in highs if h > max_high * 0.995)
        support_touches = sum(1 for l in lows if l < min_low * 1.005)
        
        # 如果多次触碰同一水平，说明形成区间
        total_touches = resistance_touches + support_touches
        is_ranging = total_touches >= 4
        
        return {
            'is_ranging': is_ranging,
            'touches': total_touches,
            'range': (min_low, max_high),
            'resistance_touches': resistance_touches,
            'support_touches': support_touches
        }
    
    @staticmethod
    def _check_no_new_extremes(klines: List, lookback: int, action: str) -> bool:
        """
        检查是否长时间没有新高/新低
        """
        if len(klines) < lookback + 5:
            return False
        
        # 获取早期的极值
        early_klines = klines[-(lookback + 5):-lookback]
        recent_klines = klines[-lookback:]
        
        if action == 'long':
            # 做多时检查是否没有新高
            early_high = max(float(k[2]) for k in early_klines)
            recent_high = max(float(k[2]) for k in recent_klines)
            return recent_high <= early_high * 1.002  # 没有明显新高
        else:
            # 做空时检查是否没有新低
            early_low = min(float(k[3]) for k in early_klines)
            recent_low = min(float(k[3]) for k in recent_klines)
            return recent_low >= early_low * 0.998  # 没有明显新低
    
    @staticmethod
    def _check_slope_decrease(klines: List) -> bool:
        """
        检查趋势斜率是否递减
        """
        if len(klines) < 30:
            return False
        
        closes = [float(k[4]) for k in klines[-30:]]
        
        # 计算三段斜率
        slope1 = (closes[10] - closes[0]) / 10
        slope2 = (closes[20] - closes[10]) / 10
        slope3 = (closes[-1] - closes[20]) / 10
        
        # 检查斜率是否递减
        if abs(slope1) > abs(slope2) > abs(slope3):
            # 同时检查斜率是否已经很小
            if abs(slope3) < abs(slope1) * 0.3:
                return True
        
        return False
    
    @staticmethod
    def _check_volume_shrinking(klines: List) -> bool:
        """
        检查成交量是否持续萎缩
        """
        if len(klines) < 20:
            return False
        
        volumes = [float(k[5]) for k in klines[-20:]]
        
        # 计算前后两段的平均成交量
        early_avg = np.mean(volumes[:10])
        late_avg = np.mean(volumes[10:])
        
        # 如果后期成交量明显小于前期，说明萎缩
        return late_avg < early_avg * 0.7
