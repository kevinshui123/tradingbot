# -*- coding: utf-8 -*-
"""
经典图表形态识别模块（Chart Pattern Analyzer）

核心功能：
1. 双顶/双底 (Double Top/Bottom) - 反转信号
2. 头肩顶/头肩底 (Head & Shoulders) - 强反转信号
3. 三角形整理 (Triangle) - 突破信号
4. 旗形/旗杆 (Flag/Pennant) - 延续信号
5. 矩形整理 (Rectangle) - 突破信号
6. 圆弧顶/底 (Rounding Top/Bottom) - 趋势反转

设计理念：
- 识别人类交易员最关注的图表形态
- 量化形态特征，便于AI决策
- 与现有SMC和Price Action协同
- 提供形态质量评级（A+/A/B/C）

作者：AI Trading System
日期：2024
"""

from typing import Dict, List, Any, Optional, Tuple
from loguru import logger
import numpy as np
from dataclasses import dataclass


@dataclass
class PatternMatch:
    """形态匹配结果"""
    pattern_type: str  # 形态类型
    direction: str  # 'bullish' or 'bearish'
    grade: str  # 'A+', 'A', 'B', 'C'
    confidence: float  # 0.0-1.0
    entry_zone: Tuple[float, float]  # (min_price, max_price)
    target_zone: Tuple[float, float]  # (min_target, max_target)
    stop_loss: float  # 止损价位
    neckline: Optional[float] = None  # 颈线价位（头肩顶/底）
    breakout_price: Optional[float] = None  # 突破价位
    measured_move: Optional[float] = None  # 预期移动距离
    description: str = ""  # 形态描述
    key_levels: Dict[str, float] = None  # 关键价位
    timeframe: Optional[str] = None  # 时间周期（5m/15m/1h/4h等）
    pattern_age: int = 0  # 形态年龄（K线数）
    freshness: str = "new"  # 新鲜度（new/recent/medium/old）
    nested_patterns: List = None  # 嵌套形态（大周期包含的小周期形态）
    parent_pattern: Optional[str] = None  # 父形态（被大周期形态包含）
    trading_type: Optional[str] = None  # 交易类型（scalping/intraday/swing/position）


class ChartPatternAnalyzer:
    """
    经典图表形态识别器
    
    识别人类交易员最关注的图表形态，弥补系统"只看指标"的不足
    """
    
    # 形态识别参数
    DOUBLE_TOP_BOTTOM_TOLERANCE = 0.015  # 双顶/底价格容差1.5%
    HEAD_SHOULDERS_TOLERANCE = 0.02  # 头肩形态容差2%
    TRIANGLE_MIN_TOUCHES = 4  # 三角形最少触碰点
    FLAG_POLE_MIN_SIZE = 0.03  # 旗杆最小幅度3%
    RECTANGLE_TOLERANCE = 0.02  # 矩形边界容差2%
    WEDGE_MIN_TOUCHES = 4  # 楔形最少触碰点
    PENNANT_MIN_TOUCHES = 4  # 三角旗最少触碰点
    CHANNEL_MIN_TOUCHES = 4  # 通道最少触碰点
    TRIPLE_TOP_BOTTOM_TOLERANCE = 0.02  # 三重顶/底容差2%
    
    def __init__(self):
        """初始化"""
        logger.info("✅ ChartPatternAnalyzer initialized - 经典图表形态识别器")
    
    @staticmethod
    def _calculate_pattern_freshness(pattern_index: int, total_klines: int, timeframe: str = '15m') -> Tuple[int, str, float]:
        """
        🔥 新增：计算形态新鲜度（根据时间框架动态调整）
        
        Args:
            pattern_index: 形态形成的K线位置
            total_klines: 总K线数
            timeframe: 时间框架
            
        Returns:
            (pattern_age, freshness_category, freshness_score)
        """
        pattern_age = total_klines - pattern_index
        
        # 🔥 根据时间框架使用不同的新鲜度标准
        if timeframe == '4h':
            # 4h形态的新鲜度标准
            if pattern_age <= 6:  # 24小时内
                freshness = "new"
                freshness_score = 1.0
            elif pattern_age <= 12:  # 2天内
                freshness = "recent"
                freshness_score = 0.85
            elif pattern_age <= 36:  # 6天内
                freshness = "medium"
                freshness_score = 0.6
            else:
                freshness = "old"
                freshness_score = 0.3
        elif timeframe == '1h':
            # 1h形态的新鲜度标准
            if pattern_age <= 6:  # 6小时内
                freshness = "new"
                freshness_score = 1.0
            elif pattern_age <= 12:  # 12小时内
                freshness = "recent"
                freshness_score = 0.85
            elif pattern_age <= 36:  # 36小时内
                freshness = "medium"
                freshness_score = 0.6
            else:
                freshness = "old"
                freshness_score = 0.3
        elif timeframe == '5m':
            # 5m形态的新鲜度标准
            if pattern_age <= 12:  # 1小时内
                freshness = "new"
                freshness_score = 1.0
            elif pattern_age <= 36:  # 3小时内
                freshness = "recent"
                freshness_score = 0.8
            elif pattern_age <= 72:  # 6小时内
                freshness = "medium"
                freshness_score = 0.5
            else:
                freshness = "old"
                freshness_score = 0.2
        else:  # 默认15m
            # 15m形态的新鲜度标准
            if pattern_age <= 8:  # 2小时内
                freshness = "new"
                freshness_score = 1.0
            elif pattern_age <= 24:  # 6小时内
                freshness = "recent"
                freshness_score = 0.8
            elif pattern_age <= 48:  # 12小时内
                freshness = "medium"
                freshness_score = 0.5
            else:
                freshness = "old"
                freshness_score = 0.2
            
        return pattern_age, freshness, freshness_score
    
    # ═══════════════════════════════════════════════════════════
    # 1. 双顶/双底 (Double Top/Bottom) - 最经典的反转形态
    # ═══════════════════════════════════════════════════════════
    
    def detect_double_top(self, klines: List, min_distance: int = 10, timeframe: str = '15m') -> Optional[PatternMatch]:
        """
        识别双顶形态（看跌反转）
        
        特征：
        1. 两个高点价格相近（容差1.5%）
        2. 两个高点间隔至少min_distance根K线
        3. 中间有明显回调（至少3%）
        4. 颈线：两个高点之间的最低点
        5. 突破确认：价格跌破颈线
        
        Args:
            klines: K线数据
            min_distance: 两个高点最小间隔
        
        Returns:
            PatternMatch对象，如果未识别到则返回None
        """
        try:
            if not klines or len(klines) < min_distance * 2 + 5:
                return None
            
            # 提取高点和低点
            highs = [float(k[2]) for k in klines]
            lows = [float(k[3]) for k in klines]
            closes = [float(k[4]) for k in klines]
            
            # 找摆动高点（局部最高点）
            swing_highs = self._find_swing_highs(klines, lookback=5)
            
            if len(swing_highs) < 2:
                return None
            
            # 检查最近两个摆动高点是否形成双顶
            for i in range(len(swing_highs) - 1):
                first_high = swing_highs[i]
                second_high = swing_highs[i + 1]
                
                # 检查间隔
                distance = second_high['index'] - first_high['index']
                if distance < min_distance:
                    continue
                
                # 检查价格相近（容差1.5%）
                price_diff = abs(second_high['price'] - first_high['price']) / first_high['price']
                if price_diff > self.DOUBLE_TOP_BOTTOM_TOLERANCE:
                    continue
                
                # 找颈线（两个高点之间的最低点）
                mid_section = lows[first_high['index']:second_high['index']+1]
                neckline = min(mid_section)
                
                # 检查回调幅度（至少3%）
                pullback = (first_high['price'] - neckline) / first_high['price']
                if pullback < 0.03:
                    continue
                
                # 检查是否已突破颈线
                current_price = closes[-1]
                breakout_confirmed = current_price < neckline * 0.995  # 跌破0.5%确认
                
                # 计算目标价位（Measured Move）
                pattern_height = first_high['price'] - neckline
                target_price = neckline - pattern_height
                
                # 计算形态质量
                grade, confidence = self._grade_double_pattern(
                    price_diff, pullback, breakout_confirmed, 
                    second_high['index'], len(klines)
                )
                
                # 🔥 计算形态新鲜度
                pattern_age, freshness, freshness_score = self._calculate_pattern_freshness(
                    second_high['index'], len(klines), timeframe
                )
                
                # 🔥 根据新鲜度调整置信度
                adjusted_confidence = confidence * freshness_score
                
                # 形态描述
                avg_high_price = (first_high['price'] + second_high['price']) / 2
                description = (
                    f"双顶形态 @ ${avg_high_price:.2f} "
                    f"(颈线: ${neckline:.2f}, 目标: ${target_price:.2f}) "
                    f"[{freshness}形态,{pattern_age}根K线前]"
                )
                if breakout_confirmed:
                    description += " ✅已突破"
                else:
                    description += " ⏳待突破"
                
                return PatternMatch(
                    pattern_type='double_top',
                    direction='bearish',
                    grade=grade,
                    confidence=adjusted_confidence,  # 🔥 使用调整后的置信度
                    entry_zone=(neckline * 0.995, neckline * 1.005),  # 颈线附近入场
                    target_zone=(target_price * 0.95, target_price * 1.05),
                    stop_loss=avg_high_price * 1.02,  # 止损设在双顶上方2%
                    neckline=neckline,
                    breakout_price=neckline,
                    measured_move=pattern_height,
                    description=description,
                    key_levels={
                        'first_high': first_high['price'],
                        'second_high': second_high['price'],
                        'neckline': neckline,
                        'target': target_price
                    },
                    pattern_age=pattern_age,  # 🔥 新增
                    freshness=freshness  # 🔥 新增
                )
            
            return None
        
        except Exception as e:
            logger.error(f"❌ 双顶识别失败: {e}")
            return None
    
    def detect_double_bottom(self, klines: List, min_distance: int = 10) -> Optional[PatternMatch]:
        """
        识别双底形态（看涨反转）
        
        特征：类似双顶，但是底部反转
        """
        try:
            if not klines or len(klines) < min_distance * 2 + 5:
                return None
            
            highs = [float(k[2]) for k in klines]
            lows = [float(k[3]) for k in klines]
            closes = [float(k[4]) for k in klines]
            
            # 找摆动低点
            swing_lows = self._find_swing_lows(klines, lookback=5)
            
            if len(swing_lows) < 2:
                return None
            
            # 检查最近两个摆动低点
            for i in range(len(swing_lows) - 1):
                first_low = swing_lows[i]
                second_low = swing_lows[i + 1]
                
                distance = second_low['index'] - first_low['index']
                if distance < min_distance:
                    continue
                
                price_diff = abs(second_low['price'] - first_low['price']) / first_low['price']
                if price_diff > self.DOUBLE_TOP_BOTTOM_TOLERANCE:
                    continue
                
                # 颈线（两个低点之间的最高点）
                mid_section = highs[first_low['index']:second_low['index']+1]
                neckline = max(mid_section)
                
                pullback = (neckline - first_low['price']) / first_low['price']
                if pullback < 0.03:
                    continue
                
                current_price = closes[-1]
                breakout_confirmed = current_price > neckline * 1.005
                
                pattern_height = neckline - first_low['price']
                target_price = neckline + pattern_height
                
                grade, confidence = self._grade_double_pattern(
                    price_diff, pullback, breakout_confirmed,
                    second_low['index'], len(klines)
                )
                
                avg_low_price = (first_low['price'] + second_low['price']) / 2
                description = (
                    f"双底形态 @ ${avg_low_price:.2f} "
                    f"(颈线: ${neckline:.2f}, 目标: ${target_price:.2f})"
                )
                if breakout_confirmed:
                    description += " ✅已突破"
                else:
                    description += " ⏳待突破"
                
                return PatternMatch(
                    pattern_type='double_bottom',
                    direction='bullish',
                    grade=grade,
                    confidence=confidence,
                    entry_zone=(neckline * 0.995, neckline * 1.005),
                    target_zone=(target_price * 0.95, target_price * 1.05),
                    stop_loss=avg_low_price * 0.98,
                    neckline=neckline,
                    breakout_price=neckline,
                    measured_move=pattern_height,
                    description=description,
                    key_levels={
                        'first_low': first_low['price'],
                        'second_low': second_low['price'],
                        'neckline': neckline,
                        'target': target_price
                    }
                )
            
            return None
        
        except Exception as e:
            logger.error(f"❌ 双底识别失败: {e}")
            return None
    
    def _grade_double_pattern(
        self, 
        price_diff: float, 
        pullback: float, 
        breakout_confirmed: bool,
        pattern_index: int,
        total_klines: int
    ) -> Tuple[str, float]:
        """
        评级双顶/双底形态质量
        
        Returns:
            (grade, confidence)
        """
        score = 0
        
        # 1. 两个高点/低点相似度（最高40分）
        similarity = 1 - (price_diff / self.DOUBLE_TOP_BOTTOM_TOLERANCE)
        score += max(0, similarity * 40)
        
        # 2. 回调幅度（最高30分）
        pullback_score = min(30, pullback * 1000)  # 3%回调=30分
        score += pullback_score
        
        # 3. 突破确认（20分）
        if breakout_confirmed:
            score += 20
        
        # 4. 形态新鲜度（10分）
        recency = 1 - ((total_klines - pattern_index) / total_klines)
        score += recency * 10
        
        # 转换为等级
        if score >= 85:
            grade = 'A+'
            confidence = 0.9
        elif score >= 75:
            grade = 'A'
            confidence = 0.8
        elif score >= 60:
            grade = 'B'
            confidence = 0.65
        else:
            grade = 'C'
            confidence = 0.5
        
        return grade, confidence
    
    # ═══════════════════════════════════════════════════════════
    # 2. 头肩顶/头肩底 (Head & Shoulders) - 强反转信号
    # ═══════════════════════════════════════════════════════════
    
    def detect_head_and_shoulders_top(self, klines: List) -> Optional[PatternMatch]:
        """
        识别头肩顶形态（看跌反转）
        
        特征：
        1. 左肩 < 头部 > 右肩
        2. 左肩 ≈ 右肩（容差2%）
        3. 头部明显高于双肩（至少5%）
        4. 颈线：连接左肩底和右肩底
        5. 突破确认：跌破颈线
        
        Returns:
            PatternMatch对象
        """
        try:
            if not klines or len(klines) < 30:
                return None
            
            lows = [float(k[3]) for k in klines]
            closes = [float(k[4]) for k in klines]
            
            # 找摆动高点
            swing_highs = self._find_swing_highs(klines, lookback=5)
            
            if len(swing_highs) < 3:
                return None
            
            # 检查最近3个摆动高点是否形成头肩顶
            for i in range(len(swing_highs) - 2):
                left_shoulder = swing_highs[i]
                head = swing_highs[i + 1]
                right_shoulder = swing_highs[i + 2]
                
                # 检查头部是否高于双肩
                if head['price'] <= left_shoulder['price'] or head['price'] <= right_shoulder['price']:
                    continue
                
                # 检查头部显著性（至少高5%）
                head_prominence = (head['price'] - max(left_shoulder['price'], right_shoulder['price'])) / head['price']
                if head_prominence < 0.05:
                    continue
                
                # 检查双肩相似度
                shoulder_diff = abs(left_shoulder['price'] - right_shoulder['price']) / left_shoulder['price']
                if shoulder_diff > self.HEAD_SHOULDERS_TOLERANCE:
                    continue
                
                # 计算颈线（左肩底和右肩底的连线）
                left_shoulder_bottom_idx = self._find_local_min_between(
                    lows, left_shoulder['index'], head['index']
                )
                right_shoulder_bottom_idx = self._find_local_min_between(
                    lows, head['index'], right_shoulder['index']
                )
                
                if left_shoulder_bottom_idx is None or right_shoulder_bottom_idx is None:
                    continue
                
                left_bottom_price = lows[left_shoulder_bottom_idx]
                right_bottom_price = lows[right_shoulder_bottom_idx]
                
                # 颈线（简化为平均值）
                neckline = (left_bottom_price + right_bottom_price) / 2
                
                # 检查突破
                current_price = closes[-1]
                breakout_confirmed = current_price < neckline * 0.995
                
                # 目标价位（头部到颈线的距离）
                pattern_height = head['price'] - neckline
                target_price = neckline - pattern_height
                
                # 评级
                grade, confidence = self._grade_head_shoulders(
                    head_prominence, shoulder_diff, breakout_confirmed,
                    right_shoulder['index'], len(klines)
                )
                
                description = (
                    f"头肩顶形态: 左肩${left_shoulder['price']:.2f} | "
                    f"头${head['price']:.2f} | 右肩${right_shoulder['price']:.2f} | "
                    f"颈线${neckline:.2f} → 目标${target_price:.2f}"
                )
                if breakout_confirmed:
                    description += " ✅已突破"
                
                return PatternMatch(
                    pattern_type='head_and_shoulders_top',
                    direction='bearish',
                    grade=grade,
                    confidence=confidence,
                    entry_zone=(neckline * 0.995, neckline * 1.005),
                    target_zone=(target_price * 0.95, target_price * 1.05),
                    stop_loss=right_shoulder['price'] * 1.02,
                    neckline=neckline,
                    breakout_price=neckline,
                    measured_move=pattern_height,
                    description=description,
                    key_levels={
                        'left_shoulder': left_shoulder['price'],
                        'head': head['price'],
                        'right_shoulder': right_shoulder['price'],
                        'neckline': neckline,
                        'target': target_price
                    }
                )
            
            return None
        
        except Exception as e:
            logger.error(f"❌ 头肩顶识别失败: {e}")
            return None
    
    def detect_head_and_shoulders_bottom(self, klines: List) -> Optional[PatternMatch]:
        """
        识别头肩底形态（看涨反转）
        
        特征：类似头肩顶，但是底部反转
        """
        try:
            if not klines or len(klines) < 30:
                return None
            
            highs = [float(k[2]) for k in klines]
            closes = [float(k[4]) for k in klines]
            
            swing_lows = self._find_swing_lows(klines, lookback=5)
            
            if len(swing_lows) < 3:
                return None
            
            for i in range(len(swing_lows) - 2):
                left_shoulder = swing_lows[i]
                head = swing_lows[i + 1]
                right_shoulder = swing_lows[i + 2]
                
                # 头部必须低于双肩
                if head['price'] >= left_shoulder['price'] or head['price'] >= right_shoulder['price']:
                    continue
                
                head_prominence = (min(left_shoulder['price'], right_shoulder['price']) - head['price']) / head['price']
                if head_prominence < 0.05:
                    continue
                
                shoulder_diff = abs(left_shoulder['price'] - right_shoulder['price']) / left_shoulder['price']
                if shoulder_diff > self.HEAD_SHOULDERS_TOLERANCE:
                    continue
                
                # 颈线（左肩顶和右肩顶）
                left_shoulder_top_idx = self._find_local_max_between(
                    highs, left_shoulder['index'], head['index']
                )
                right_shoulder_top_idx = self._find_local_max_between(
                    highs, head['index'], right_shoulder['index']
                )
                
                if left_shoulder_top_idx is None or right_shoulder_top_idx is None:
                    continue
                
                left_top_price = highs[left_shoulder_top_idx]
                right_top_price = highs[right_shoulder_top_idx]
                neckline = (left_top_price + right_top_price) / 2
                
                current_price = closes[-1]
                breakout_confirmed = current_price > neckline * 1.005
                
                pattern_height = neckline - head['price']
                target_price = neckline + pattern_height
                
                grade, confidence = self._grade_head_shoulders(
                    head_prominence, shoulder_diff, breakout_confirmed,
                    right_shoulder['index'], len(klines)
                )
                
                description = (
                    f"头肩底形态: 左肩${left_shoulder['price']:.2f} | "
                    f"头${head['price']:.2f} | 右肩${right_shoulder['price']:.2f} | "
                    f"颈线${neckline:.2f} → 目标${target_price:.2f}"
                )
                if breakout_confirmed:
                    description += " ✅已突破"
                
                return PatternMatch(
                    pattern_type='head_and_shoulders_bottom',
                    direction='bullish',
                    grade=grade,
                    confidence=confidence,
                    entry_zone=(neckline * 0.995, neckline * 1.005),
                    target_zone=(target_price * 0.95, target_price * 1.05),
                    stop_loss=right_shoulder['price'] * 0.98,
                    neckline=neckline,
                    breakout_price=neckline,
                    measured_move=pattern_height,
                    description=description,
                    key_levels={
                        'left_shoulder': left_shoulder['price'],
                        'head': head['price'],
                        'right_shoulder': right_shoulder['price'],
                        'neckline': neckline,
                        'target': target_price
                    }
                )
            
            return None
        
        except Exception as e:
            logger.error(f"❌ 头肩底识别失败: {e}")
            return None
    
    def _grade_head_shoulders(
        self,
        head_prominence: float,
        shoulder_diff: float,
        breakout_confirmed: bool,
        pattern_index: int,
        total_klines: int
    ) -> Tuple[str, float]:
        """评级头肩形态质量"""
        score = 0
        
        # 头部显著性（最高35分）
        score += min(35, head_prominence * 700)  # 5%=35分
        
        # 双肩对称性（最高35分）
        symmetry = 1 - (shoulder_diff / self.HEAD_SHOULDERS_TOLERANCE)
        score += max(0, symmetry * 35)
        
        # 突破确认（20分）
        if breakout_confirmed:
            score += 20
        
        # 新鲜度（10分）
        recency = 1 - ((total_klines - pattern_index) / total_klines)
        score += recency * 10
        
        if score >= 85:
            return 'A+', 0.95
        elif score >= 75:
            return 'A', 0.85
        elif score >= 60:
            return 'B', 0.70
        else:
            return 'C', 0.55
    
    # ═══════════════════════════════════════════════════════════
    # 3. 三角形整理 (Triangle) - 突破信号
    # ═══════════════════════════════════════════════════════════
    
    def detect_ascending_triangle(self, klines: List) -> Optional[PatternMatch]:
        """
        识别上升三角形（看涨整理）
        
        特征：
        1. 阻力线水平（多次触及同一高点）
        2. 支撑线上升（Higher Lows）
        3. 至少4个触碰点（2个高点+2个低点）
        4. 突破确认：突破阻力线
        """
        try:
            if not klines or len(klines) < 20:
                return None
            
            highs = [float(k[2]) for k in klines]
            lows = [float(k[3]) for k in klines]
            closes = [float(k[4]) for k in klines]
            
            swing_highs = self._find_swing_highs(klines, lookback=3)
            swing_lows = self._find_swing_lows(klines, lookback=3)
            
            if len(swing_highs) < 2 or len(swing_lows) < 2:
                return None
            
            # 检查阻力线是否水平（最近2-3个高点相近）
            recent_highs = swing_highs[-3:] if len(swing_highs) >= 3 else swing_highs[-2:]
            resistance_prices = [h['price'] for h in recent_highs]
            resistance_avg = np.mean(resistance_prices)
            resistance_std = np.std(resistance_prices)
            
            # 阻力线容差2%
            if resistance_std / resistance_avg > 0.02:
                return None
            
            # 检查支撑线是否上升（Higher Lows）
            recent_lows = swing_lows[-3:] if len(swing_lows) >= 3 else swing_lows[-2:]
            is_higher_lows = all(
                recent_lows[i]['price'] < recent_lows[i+1]['price']
                for i in range(len(recent_lows) - 1)
            )
            
            if not is_higher_lows:
                return None
            
            # 计算支撑线斜率
            low_prices = [l['price'] for l in recent_lows]
            low_indices = [l['index'] for l in recent_lows]
            support_slope, support_intercept = np.polyfit(low_indices, low_prices, 1)
            
            # 检查突破
            current_price = closes[-1]
            resistance = resistance_avg
            breakout_confirmed = current_price > resistance * 1.005
            
            # 目标价位（三角形高度）
            triangle_height = resistance - low_prices[0]
            target_price = resistance + triangle_height
            
            # 评级
            touches = len(recent_highs) + len(recent_lows)
            grade, confidence = self._grade_triangle(
                touches, support_slope, breakout_confirmed,
                recent_highs[-1]['index'], len(klines)
            )
            
            description = (
                f"上升三角形: 阻力${resistance:.2f}, "
                f"支撑上升, {touches}次触碰 → 目标${target_price:.2f}"
            )
            if breakout_confirmed:
                description += " ✅已突破"
            
            return PatternMatch(
                pattern_type='ascending_triangle',
                direction='bullish',
                grade=grade,
                confidence=confidence,
                entry_zone=(resistance * 0.995, resistance * 1.005),
                target_zone=(target_price * 0.95, target_price * 1.05),
                stop_loss=low_prices[-1] * 0.98,
                neckline=resistance,
                breakout_price=resistance,
                measured_move=triangle_height,
                description=description,
                key_levels={
                    'resistance': resistance,
                    'support_slope': support_slope,
                    'target': target_price,
                    'touches': touches
                }
            )
        
        except Exception as e:
            logger.error(f"❌ 上升三角形识别失败: {e}")
            return None
    
    def detect_descending_triangle(self, klines: List) -> Optional[PatternMatch]:
        """
        识别下降三角形（看跌整理）
        
        特征：支撑线水平，阻力线下降（Lower Highs）
        """
        try:
            if not klines or len(klines) < 20:
                return None
            
            highs = [float(k[2]) for k in klines]
            lows = [float(k[3]) for k in klines]
            closes = [float(k[4]) for k in klines]
            
            swing_highs = self._find_swing_highs(klines, lookback=3)
            swing_lows = self._find_swing_lows(klines, lookback=3)
            
            if len(swing_highs) < 2 or len(swing_lows) < 2:
                return None
            
            # 支撑线水平
            recent_lows = swing_lows[-3:] if len(swing_lows) >= 3 else swing_lows[-2:]
            support_prices = [l['price'] for l in recent_lows]
            support_avg = np.mean(support_prices)
            support_std = np.std(support_prices)
            
            if support_std / support_avg > 0.02:
                return None
            
            # 阻力线下降（Lower Highs）
            recent_highs = swing_highs[-3:] if len(swing_highs) >= 3 else swing_highs[-2:]
            is_lower_highs = all(
                recent_highs[i]['price'] > recent_highs[i+1]['price']
                for i in range(len(recent_highs) - 1)
            )
            
            if not is_lower_highs:
                return None
            
            high_prices = [h['price'] for h in recent_highs]
            high_indices = [h['index'] for h in recent_highs]
            resistance_slope, resistance_intercept = np.polyfit(high_indices, high_prices, 1)
            
            current_price = closes[-1]
            support = support_avg
            breakout_confirmed = current_price < support * 0.995
            
            triangle_height = high_prices[0] - support
            target_price = support - triangle_height
            
            touches = len(recent_highs) + len(recent_lows)
            grade, confidence = self._grade_triangle(
                touches, abs(resistance_slope), breakout_confirmed,
                recent_lows[-1]['index'], len(klines)
            )
            
            description = (
                f"下降三角形: 支撑${support:.2f}, "
                f"阻力下降, {touches}次触碰 → 目标${target_price:.2f}"
            )
            if breakout_confirmed:
                description += " ✅已突破"
            
            return PatternMatch(
                pattern_type='descending_triangle',
                direction='bearish',
                grade=grade,
                confidence=confidence,
                entry_zone=(support * 0.995, support * 1.005),
                target_zone=(target_price * 0.95, target_price * 1.05),
                stop_loss=high_prices[-1] * 1.02,
                neckline=support,
                breakout_price=support,
                measured_move=triangle_height,
                description=description,
                key_levels={
                    'support': support,
                    'resistance_slope': resistance_slope,
                    'target': target_price,
                    'touches': touches
                }
            )
        
        except Exception as e:
            logger.error(f"❌ 下降三角形识别失败: {e}")
            return None
    
    def _grade_triangle(
        self,
        touches: int,
        slope: float,
        breakout_confirmed: bool,
        pattern_index: int,
        total_klines: int
    ) -> Tuple[str, float]:
        """评级三角形质量"""
        score = 0
        
        # 触碰次数（最高40分，4次=40分）
        score += min(40, (touches - 2) * 20)
        
        # 趋势线斜率（最高30分，斜率越明显越好）
        score += min(30, slope * 1000)
        
        # 突破确认（20分）
        if breakout_confirmed:
            score += 20
        
        # 新鲜度（10分）
        recency = 1 - ((total_klines - pattern_index) / total_klines)
        score += recency * 10
        
        if score >= 80:
            return 'A+', 0.90
        elif score >= 70:
            return 'A', 0.80
        elif score >= 55:
            return 'B', 0.65
        else:
            return 'C', 0.50
    
    # ═══════════════════════════════════════════════════════════
    # 4. 旗形/旗杆 (Flag/Pennant) - 延续信号
    # ═══════════════════════════════════════════════════════════
    
    def detect_bull_flag(self, klines: List) -> Optional[PatternMatch]:
        """
        识别看涨旗形（上涨延续）
        
        特征：
        1. 旗杆：急速上涨（至少3%）
        2. 旗面：小幅回调整理（矩形或下降通道）
        3. 突破：向上突破旗面上沿
        """
        try:
            if not klines or len(klines) < 15:
                return None
            
            closes = [float(k[4]) for k in klines]
            highs = [float(k[2]) for k in klines]
            lows = [float(k[3]) for k in klines]
            
            # 寻找旗杆（急速上涨段）
            for i in range(len(klines) - 10, 5, -1):
                # 检查前5-8根K线的涨幅
                pole_start = i - 7
                pole_end = i
                
                if pole_start < 0:
                    continue
                
                pole_move = (closes[pole_end] - closes[pole_start]) / closes[pole_start]
                
                # 旗杆必须上涨至少3%
                if pole_move < self.FLAG_POLE_MIN_SIZE:
                    continue
                
                # 检查旗面（小幅回调整理）
                flag_section = klines[pole_end:pole_end+10]
                if len(flag_section) < 5:
                    continue
                
                flag_highs = [float(k[2]) for k in flag_section]
                flag_lows = [float(k[3]) for k in flag_section]
                flag_closes = [float(k[4]) for k in flag_section]
                
                # 旗面特征：回调幅度小（<50%旗杆高度）
                flag_pullback = (max(flag_highs) - min(flag_lows)) / (closes[pole_end] - closes[pole_start])
                if flag_pullback > 0.5:
                    continue
                
                # 旗面上沿和下沿
                flag_upper = max(flag_highs)
                flag_lower = min(flag_lows)
                
                # 检查突破
                current_price = closes[-1]
                breakout_confirmed = current_price > flag_upper * 1.005
                
                # 目标价位（旗杆长度）
                pole_height = closes[pole_end] - closes[pole_start]
                target_price = flag_upper + pole_height
                
                # 评级
                grade, confidence = self._grade_flag(
                    pole_move, flag_pullback, breakout_confirmed,
                    pole_end + len(flag_section), len(klines)
                )
                
                description = (
                    f"看涨旗形: 旗杆涨幅{pole_move*100:.1f}%, "
                    f"旗面整理 → 目标${target_price:.2f}"
                )
                if breakout_confirmed:
                    description += " ✅已突破"
                
                return PatternMatch(
                    pattern_type='bull_flag',
                    direction='bullish',
                    grade=grade,
                    confidence=confidence,
                    entry_zone=(flag_upper * 0.995, flag_upper * 1.005),
                    target_zone=(target_price * 0.95, target_price * 1.05),
                    stop_loss=flag_lower * 0.98,
                    neckline=flag_upper,
                    breakout_price=flag_upper,
                    measured_move=pole_height,
                    description=description,
                    key_levels={
                        'pole_start': closes[pole_start],
                        'pole_end': closes[pole_end],
                        'flag_upper': flag_upper,
                        'flag_lower': flag_lower,
                        'target': target_price
                    }
                )
            
            return None
        
        except Exception as e:
            logger.error(f"❌ 看涨旗形识别失败: {e}")
            return None
    
    def detect_bear_flag(self, klines: List) -> Optional[PatternMatch]:
        """
        识别看跌旗形（下跌延续）
        
        特征：旗杆急跌，旗面小幅反弹整理
        """
        try:
            if not klines or len(klines) < 15:
                return None
            
            closes = [float(k[4]) for k in klines]
            highs = [float(k[2]) for k in klines]
            lows = [float(k[3]) for k in klines]
            
            # 寻找旗杆（急速下跌段）
            for i in range(len(klines) - 10, 5, -1):
                pole_start = i - 7
                pole_end = i
                
                if pole_start < 0:
                    continue
                
                pole_move = (closes[pole_start] - closes[pole_end]) / closes[pole_start]
                
                if pole_move < self.FLAG_POLE_MIN_SIZE:
                    continue
                
                flag_section = klines[pole_end:pole_end+10]
                if len(flag_section) < 5:
                    continue
                
                flag_highs = [float(k[2]) for k in flag_section]
                flag_lows = [float(k[3]) for k in flag_section]
                flag_closes = [float(k[4]) for k in flag_section]
                
                flag_pullback = (max(flag_highs) - min(flag_lows)) / (closes[pole_start] - closes[pole_end])
                if flag_pullback > 0.5:
                    continue
                
                flag_upper = max(flag_highs)
                flag_lower = min(flag_lows)
                
                current_price = closes[-1]
                breakout_confirmed = current_price < flag_lower * 0.995
                
                pole_height = closes[pole_start] - closes[pole_end]
                target_price = flag_lower - pole_height
                
                grade, confidence = self._grade_flag(
                    pole_move, flag_pullback, breakout_confirmed,
                    pole_end + len(flag_section), len(klines)
                )
                
                description = (
                    f"看跌旗形: 旗杆跌幅{pole_move*100:.1f}%, "
                    f"旗面整理 → 目标${target_price:.2f}"
                )
                if breakout_confirmed:
                    description += " ✅已突破"
                
                return PatternMatch(
                    pattern_type='bear_flag',
                    direction='bearish',
                    grade=grade,
                    confidence=confidence,
                    entry_zone=(flag_lower * 0.995, flag_lower * 1.005),
                    target_zone=(target_price * 0.95, target_price * 1.05),
                    stop_loss=flag_upper * 1.02,
                    neckline=flag_lower,
                    breakout_price=flag_lower,
                    measured_move=pole_height,
                    description=description,
                    key_levels={
                        'pole_start': closes[pole_start],
                        'pole_end': closes[pole_end],
                        'flag_upper': flag_upper,
                        'flag_lower': flag_lower,
                        'target': target_price
                    }
                )
            
            return None
        
        except Exception as e:
            logger.error(f"❌ 看跌旗形识别失败: {e}")
            return None
    
    def _grade_flag(
        self,
        pole_move: float,
        flag_pullback: float,
        breakout_confirmed: bool,
        pattern_index: int,
        total_klines: int
    ) -> Tuple[str, float]:
        """评级旗形质量"""
        score = 0
        
        # 旗杆强度（最高40分）
        score += min(40, pole_move * 1000)  # 4%=40分
        
        # 旗面质量（回调越小越好，最高30分）
        score += max(0, 30 * (1 - flag_pullback / 0.5))
        
        # 突破确认（20分）
        if breakout_confirmed:
            score += 20
        
        # 新鲜度（10分）
        recency = 1 - ((total_klines - pattern_index) / total_klines)
        score += recency * 10
        
        if score >= 80:
            return 'A+', 0.90
        elif score >= 70:
            return 'A', 0.80
        elif score >= 55:
            return 'B', 0.65
        else:
            return 'C', 0.50
    
    # ═══════════════════════════════════════════════════════════
    # 5. 矩形整理 (Rectangle) - 突破信号
    # ═══════════════════════════════════════════════════════════
    
    def detect_rectangle(self, klines: List) -> Optional[PatternMatch]:
        """
        识别矩形整理形态（Ranging Box）
        
        特征：
        1. 上沿和下沿均水平
        2. 多次触碰上下沿（至少各2次）
        3. 突破上沿=看涨，突破下沿=看跌
        """
        try:
            if not klines or len(klines) < 20:
                return None
            
            highs = [float(k[2]) for k in klines]
            lows = [float(k[3]) for k in klines]
            closes = [float(k[4]) for k in klines]
            
            swing_highs = self._find_swing_highs(klines, lookback=3)
            swing_lows = self._find_swing_lows(klines, lookback=3)
            
            if len(swing_highs) < 2 or len(swing_lows) < 2:
                return None
            
            # 检查上沿水平
            recent_highs = swing_highs[-4:] if len(swing_highs) >= 4 else swing_highs[-2:]
            high_prices = [h['price'] for h in recent_highs]
            resistance_avg = np.mean(high_prices)
            resistance_std = np.std(high_prices)
            
            if resistance_std / resistance_avg > self.RECTANGLE_TOLERANCE:
                return None
            
            # 检查下沿水平
            recent_lows = swing_lows[-4:] if len(swing_lows) >= 4 else swing_lows[-2:]
            low_prices = [l['price'] for l in recent_lows]
            support_avg = np.mean(low_prices)
            support_std = np.std(low_prices)
            
            if support_std / support_avg > self.RECTANGLE_TOLERANCE:
                return None
            
            # 矩形高度
            rectangle_height = resistance_avg - support_avg
            
            # 检查突破
            current_price = closes[-1]
            
            if current_price > resistance_avg * 1.005:
                # 向上突破
                breakout_direction = 'bullish'
                target_price = resistance_avg + rectangle_height
                stop_loss = support_avg * 0.98
            elif current_price < support_avg * 0.995:
                # 向下突破
                breakout_direction = 'bearish'
                target_price = support_avg - rectangle_height
                stop_loss = resistance_avg * 1.02
            else:
                # 尚未突破
                breakout_direction = 'pending'
                target_price = None
                stop_loss = None
            
            # 评级
            touches = len(recent_highs) + len(recent_lows)
            grade, confidence = self._grade_rectangle(
                touches, rectangle_height, resistance_avg, breakout_direction != 'pending',
                max(recent_highs[-1]['index'], recent_lows[-1]['index']), len(klines)
            )
            
            description = (
                f"矩形整理: 阻力${resistance_avg:.2f}, 支撑${support_avg:.2f}, "
                f"{touches}次触碰"
            )
            if breakout_direction != 'pending':
                description += f" → {breakout_direction}突破, 目标${target_price:.2f}"
            
            return PatternMatch(
                pattern_type='rectangle',
                direction=breakout_direction,
                grade=grade,
                confidence=confidence,
                entry_zone=(
                    (resistance_avg * 0.995, resistance_avg * 1.005) if breakout_direction == 'bullish' 
                    else (support_avg * 0.995, support_avg * 1.005) if breakout_direction == 'bearish'
                    else (support_avg, resistance_avg)
                ),
                target_zone=(target_price * 0.95, target_price * 1.05) if target_price else (0, 0),
                stop_loss=stop_loss if stop_loss else support_avg,
                neckline=resistance_avg if breakout_direction == 'bullish' else support_avg,
                breakout_price=resistance_avg if breakout_direction == 'bullish' else support_avg,
                measured_move=rectangle_height,
                description=description,
                key_levels={
                    'resistance': resistance_avg,
                    'support': support_avg,
                    'rectangle_height': rectangle_height,
                    'touches': touches,
                    'target': target_price
                }
            )
        
        except Exception as e:
            logger.error(f"❌ 矩形识别失败: {e}")
            return None
    
    def _grade_rectangle(
        self,
        touches: int,
        height: float,
        resistance: float,
        breakout_confirmed: bool,
        pattern_index: int,
        total_klines: int
    ) -> Tuple[str, float]:
        """评级矩形质量"""
        score = 0
        
        # 触碰次数（最高35分）
        score += min(35, (touches - 2) * 8.75)
        
        # 矩形高度合理性（3-8%为最佳，最高35分）
        height_pct = height / resistance
        if 0.03 <= height_pct <= 0.08:
            score += 35
        elif 0.02 <= height_pct < 0.03 or 0.08 < height_pct <= 0.10:
            score += 25
        else:
            score += 15
        
        # 突破确认（20分）
        if breakout_confirmed:
            score += 20
        
        # 新鲜度（10分）
        recency = 1 - ((total_klines - pattern_index) / total_klines)
        score += recency * 10
        
        if score >= 80:
            return 'A+', 0.85
        elif score >= 70:
            return 'A', 0.75
        elif score >= 55:
            return 'B', 0.60
        else:
            return 'C', 0.45
    
    # ═══════════════════════════════════════════════════════════
    # 综合分析：检测所有图表形态
    # ═══════════════════════════════════════════════════════════
    
    def analyze_all_patterns(self, klines_dict: Dict[str, List]) -> Dict[str, List[PatternMatch]]:
        """
        综合分析所有图表形态（多时间周期）
        
        Args:
            klines_dict: 多时间周期K线数据 {'5m': [...], '15m': [...], '1h': [...], '4h': [...]}
        
        Returns:
            {
                'bullish_patterns': [PatternMatch, ...],
                'bearish_patterns': [PatternMatch, ...]
            }
        """
        all_bullish = []
        all_bearish = []
        
        for timeframe, klines in klines_dict.items():
            if not klines or len(klines) < 15:
                continue
            
            logger.debug(f"🔍 分析 {timeframe} 周期图表形态...")
            
            # 1. 双顶/双底
            double_top = self.detect_double_top(klines, timeframe=timeframe)
            if double_top:
                double_top.timeframe = timeframe
                logger.info(f"✅ {timeframe} - {double_top.description}")
                all_bearish.append(double_top)
            
            double_bottom = self.detect_double_bottom(klines)
            if double_bottom:
                double_bottom.timeframe = timeframe
                logger.info(f"✅ {timeframe} - {double_bottom.description}")
                all_bullish.append(double_bottom)
            
            # 2. 头肩顶/头肩底
            hs_top = self.detect_head_and_shoulders_top(klines)
            if hs_top:
                hs_top.timeframe = timeframe
                logger.info(f"✅ {timeframe} - {hs_top.description}")
                all_bearish.append(hs_top)
            
            hs_bottom = self.detect_head_and_shoulders_bottom(klines)
            if hs_bottom:
                hs_bottom.timeframe = timeframe
                logger.info(f"✅ {timeframe} - {hs_bottom.description}")
                all_bullish.append(hs_bottom)
            
            # 3. 三角形
            asc_triangle = self.detect_ascending_triangle(klines)
            if asc_triangle:
                asc_triangle.timeframe = timeframe
                logger.info(f"✅ {timeframe} - {asc_triangle.description}")
                all_bullish.append(asc_triangle)
            
            desc_triangle = self.detect_descending_triangle(klines)
            if desc_triangle:
                desc_triangle.timeframe = timeframe
                logger.info(f"✅ {timeframe} - {desc_triangle.description}")
                all_bearish.append(desc_triangle)
            
            # 4. 旗形
            bull_flag = self.detect_bull_flag(klines)
            if bull_flag:
                bull_flag.timeframe = timeframe
                logger.info(f"✅ {timeframe} - {bull_flag.description}")
                all_bullish.append(bull_flag)
            
            bear_flag = self.detect_bear_flag(klines)
            if bear_flag:
                bear_flag.timeframe = timeframe
                logger.info(f"✅ {timeframe} - {bear_flag.description}")
                all_bearish.append(bear_flag)
            
            # 5. 矩形
            rectangle = self.detect_rectangle(klines)
            if rectangle:
                rectangle.timeframe = timeframe
                logger.info(f"✅ {timeframe} - {rectangle.description}")
                if rectangle.direction == 'bullish':
                    all_bullish.append(rectangle)
                elif rectangle.direction == 'bearish':
                    all_bearish.append(rectangle)
            
            # 6. 楔形
            rising_wedge = self.detect_rising_wedge(klines)
            if rising_wedge:
                rising_wedge.timeframe = timeframe
                logger.info(f"✅ {timeframe} - {rising_wedge.description}")
                all_bearish.append(rising_wedge)
            
            falling_wedge = self.detect_falling_wedge(klines)
            if falling_wedge:
                falling_wedge.timeframe = timeframe
                logger.info(f"✅ {timeframe} - {falling_wedge.description}")
                all_bullish.append(falling_wedge)
            
            # 7. 三角旗
            bull_pennant = self.detect_bullish_pennant(klines)
            if bull_pennant:
                bull_pennant.timeframe = timeframe
                logger.info(f"✅ {timeframe} - {bull_pennant.description}")
                all_bullish.append(bull_pennant)
            
            bear_pennant = self.detect_bearish_pennant(klines)
            if bear_pennant:
                bear_pennant.timeframe = timeframe
                logger.info(f"✅ {timeframe} - {bear_pennant.description}")
                all_bearish.append(bear_pennant)
            
            # 8. 三重顶/底
            triple_top = self.detect_triple_top(klines)
            if triple_top:
                triple_top.timeframe = timeframe
                logger.info(f"✅ {timeframe} - {triple_top.description}")
                all_bearish.append(triple_top)
            
            triple_bottom = self.detect_triple_bottom(klines)
            if triple_bottom:
                triple_bottom.timeframe = timeframe
                logger.info(f"✅ {timeframe} - {triple_bottom.description}")
                all_bullish.append(triple_bottom)
            
            # 9. 通道
            asc_channel = self.detect_ascending_channel(klines)
            if asc_channel:
                asc_channel.timeframe = timeframe
                logger.info(f"✅ {timeframe} - {asc_channel.description}")
                if asc_channel.direction == 'bullish':
                    all_bullish.append(asc_channel)
                else:
                    all_bearish.append(asc_channel)
            
            desc_channel = self.detect_descending_channel(klines)
            if desc_channel:
                desc_channel.timeframe = timeframe
                logger.info(f"✅ {timeframe} - {desc_channel.description}")
                if desc_channel.direction == 'bearish':
                    all_bearish.append(desc_channel)
                else:
                    all_bullish.append(desc_channel)
        
        # 按置信度排序
        all_bullish.sort(key=lambda x: x.confidence, reverse=True)
        all_bearish.sort(key=lambda x: x.confidence, reverse=True)
        
        logger.info(
            f"📊 图表形态识别完成: {len(all_bullish)}个看涨形态, "
            f"{len(all_bearish)}个看跌形态"
        )
        
        return {
            'bullish_patterns': all_bullish,
            'bearish_patterns': all_bearish
        }
    
    # ═══════════════════════════════════════════════════════════
    # 6. 楔形 (Wedge) - 反转/延续信号
    # ═══════════════════════════════════════════════════════════
    
    def detect_rising_wedge(self, klines: List) -> Optional[PatternMatch]:
        """
        识别上升楔形（通常看跌反转）
        
        特征：
        1. 上升的支撑线和阻力线
        2. 两条线逐渐收敛
        3. 阻力线斜率 < 支撑线斜率
        4. 突破下沿=看跌
        """
        try:
            if not klines or len(klines) < 20:
                return None
            
            highs = [float(k[2]) for k in klines]
            lows = [float(k[3]) for k in klines]
            closes = [float(k[4]) for k in klines]
            
            swing_highs = self._find_swing_highs(klines, lookback=3)
            swing_lows = self._find_swing_lows(klines, lookback=3)
            
            if len(swing_highs) < 3 or len(swing_lows) < 3:
                return None
            
            # 获取最近的高低点
            recent_highs = swing_highs[-4:] if len(swing_highs) >= 4 else swing_highs
            recent_lows = swing_lows[-4:] if len(swing_lows) >= 4 else swing_lows
            
            # 计算趋势线
            high_prices = [h['price'] for h in recent_highs]
            high_indices = [h['index'] for h in recent_highs]
            low_prices = [l['price'] for l in recent_lows]
            low_indices = [l['index'] for l in recent_lows]
            
            # 拟合趋势线
            resistance_slope, resistance_intercept = np.polyfit(high_indices, high_prices, 1)
            support_slope, support_intercept = np.polyfit(low_indices, low_prices, 1)
            
            # 检查是否都上升且收敛
            if resistance_slope <= 0 or support_slope <= 0:
                return None
            
            if resistance_slope >= support_slope:
                return None  # 不收敛或发散
            
            # 计算当前位置的楔形边界
            current_idx = len(klines) - 1
            current_resistance = resistance_slope * current_idx + resistance_intercept
            current_support = support_slope * current_idx + support_intercept
            
            # 检查突破
            current_price = closes[-1]
            breakout_confirmed = current_price < current_support * 0.995
            
            # 目标价位（楔形高度）
            wedge_height = current_resistance - current_support
            target_price = current_support - wedge_height
            
            # 评级
            touches = len(recent_highs) + len(recent_lows)
            convergence_rate = (support_slope - resistance_slope) / support_slope
            grade, confidence = self._grade_wedge(
                touches, convergence_rate, breakout_confirmed,
                max(recent_highs[-1]['index'], recent_lows[-1]['index']), len(klines)
            )
            
            description = (
                f"上升楔形: 收敛中, {touches}次触碰 → "
                f"目标${target_price:.2f}"
            )
            if breakout_confirmed:
                description += " ✅已突破"
            
            return PatternMatch(
                pattern_type='rising_wedge',
                direction='bearish',
                grade=grade,
                confidence=confidence,
                entry_zone=(current_support * 0.995, current_support * 1.005),
                target_zone=(target_price * 0.95, target_price * 1.05),
                stop_loss=current_resistance * 1.02,
                breakout_price=current_support,
                measured_move=wedge_height,
                description=description,
                key_levels={
                    'resistance_slope': resistance_slope,
                    'support_slope': support_slope,
                    'current_resistance': current_resistance,
                    'current_support': current_support,
                    'target': target_price
                }
            )
            
        except Exception as e:
            logger.error(f"❌ 上升楔形识别失败: {e}")
            return None
    
    def detect_falling_wedge(self, klines: List) -> Optional[PatternMatch]:
        """
        识别下降楔形（通常看涨反转）
        
        特征：
        1. 下降的支撑线和阻力线
        2. 两条线逐渐收敛
        3. 支撑线斜率 > 阻力线斜率（绝对值）
        4. 突破上沿=看涨
        """
        try:
            if not klines or len(klines) < 20:
                return None
            
            highs = [float(k[2]) for k in klines]
            lows = [float(k[3]) for k in klines]
            closes = [float(k[4]) for k in klines]
            
            swing_highs = self._find_swing_highs(klines, lookback=3)
            swing_lows = self._find_swing_lows(klines, lookback=3)
            
            if len(swing_highs) < 3 or len(swing_lows) < 3:
                return None
            
            recent_highs = swing_highs[-4:] if len(swing_highs) >= 4 else swing_highs
            recent_lows = swing_lows[-4:] if len(swing_lows) >= 4 else swing_lows
            
            high_prices = [h['price'] for h in recent_highs]
            high_indices = [h['index'] for h in recent_highs]
            low_prices = [l['price'] for l in recent_lows]
            low_indices = [l['index'] for l in recent_lows]
            
            resistance_slope, resistance_intercept = np.polyfit(high_indices, high_prices, 1)
            support_slope, support_intercept = np.polyfit(low_indices, low_prices, 1)
            
            # 检查是否都下降且收敛
            if resistance_slope >= 0 or support_slope >= 0:
                return None
            
            if abs(support_slope) >= abs(resistance_slope):
                return None  # 不收敛
            
            current_idx = len(klines) - 1
            current_resistance = resistance_slope * current_idx + resistance_intercept
            current_support = support_slope * current_idx + support_intercept
            
            current_price = closes[-1]
            breakout_confirmed = current_price > current_resistance * 1.005
            
            wedge_height = current_resistance - current_support
            target_price = current_resistance + wedge_height
            
            touches = len(recent_highs) + len(recent_lows)
            convergence_rate = abs((resistance_slope - support_slope) / resistance_slope)
            grade, confidence = self._grade_wedge(
                touches, convergence_rate, breakout_confirmed,
                max(recent_highs[-1]['index'], recent_lows[-1]['index']), len(klines)
            )
            
            description = (
                f"下降楔形: 收敛中, {touches}次触碰 → "
                f"目标${target_price:.2f}"
            )
            if breakout_confirmed:
                description += " ✅已突破"
            
            return PatternMatch(
                pattern_type='falling_wedge',
                direction='bullish',
                grade=grade,
                confidence=confidence,
                entry_zone=(current_resistance * 0.995, current_resistance * 1.005),
                target_zone=(target_price * 0.95, target_price * 1.05),
                stop_loss=current_support * 0.98,
                breakout_price=current_resistance,
                measured_move=wedge_height,
                description=description,
                key_levels={
                    'resistance_slope': resistance_slope,
                    'support_slope': support_slope,
                    'current_resistance': current_resistance,
                    'current_support': current_support,
                    'target': target_price
                }
            )
            
        except Exception as e:
            logger.error(f"❌ 下降楔形识别失败: {e}")
            return None
    
    def _grade_wedge(
        self,
        touches: int,
        convergence_rate: float,
        breakout_confirmed: bool,
        pattern_index: int,
        total_klines: int
    ) -> Tuple[str, float]:
        """评级楔形质量"""
        score = 0
        
        # 触碰次数（最高35分）
        score += min(35, (touches - 2) * 8.75)
        
        # 收敛率（最高35分）
        score += min(35, convergence_rate * 100)
        
        # 突破确认（20分）
        if breakout_confirmed:
            score += 20
        
        # 新鲜度（10分）
        recency = 1 - ((total_klines - pattern_index) / total_klines)
        score += recency * 10
        
        if score >= 80:
            return 'A+', 0.85
        elif score >= 70:
            return 'A', 0.75
        elif score >= 55:
            return 'B', 0.60
        else:
            return 'C', 0.45
    
    # ═══════════════════════════════════════════════════════════
    # 7. 三角旗 (Pennant) - 延续信号
    # ═══════════════════════════════════════════════════════════
    
    def detect_bullish_pennant(self, klines: List) -> Optional[PatternMatch]:
        """
        识别看涨三角旗（上涨延续）
        
        特征：
        1. 旗杆：急速上涨
        2. 三角旗：收敛的小三角形整理
        3. 突破：向上突破
        """
        try:
            if not klines or len(klines) < 15:
                return None
            
            closes = [float(k[4]) for k in klines]
            highs = [float(k[2]) for k in klines]
            lows = [float(k[3]) for k in klines]
            
            # 寻找旗杆
            for i in range(len(klines) - 10, 5, -1):
                pole_start = i - 7
                pole_end = i
                
                if pole_start < 0:
                    continue
                
                pole_move = (closes[pole_end] - closes[pole_start]) / closes[pole_start]
                
                if pole_move < self.FLAG_POLE_MIN_SIZE:
                    continue
                
                # 检查三角旗（收敛形态）
                pennant_section = klines[pole_end:min(pole_end+12, len(klines))]
                if len(pennant_section) < 5:
                    continue
                
                # 找三角旗的高低点
                pennant_swing_highs = self._find_swing_highs(pennant_section, lookback=2)
                pennant_swing_lows = self._find_swing_lows(pennant_section, lookback=2)
                
                if len(pennant_swing_highs) < 2 or len(pennant_swing_lows) < 2:
                    continue
                
                # 检查收敛
                high_prices = [h['price'] for h in pennant_swing_highs]
                low_prices = [l['price'] for l in pennant_swing_lows]
                
                # 高点递减，低点递增=收敛
                is_converging = (
                    all(high_prices[i] >= high_prices[i+1] for i in range(len(high_prices)-1)) and
                    all(low_prices[i] <= low_prices[i+1] for i in range(len(low_prices)-1))
                )
                
                if not is_converging:
                    continue
                
                # 三角旗顶点
                apex_price = (high_prices[-1] + low_prices[-1]) / 2
                
                # 检查突破
                current_price = closes[-1]
                breakout_confirmed = current_price > high_prices[-1] * 1.005
                
                # 目标价位
                pole_height = closes[pole_end] - closes[pole_start]
                target_price = apex_price + pole_height
                
                # 评级
                touches = len(pennant_swing_highs) + len(pennant_swing_lows)
                grade, confidence = self._grade_pennant(
                    pole_move, touches, breakout_confirmed,
                    pole_end + len(pennant_section) - 1, len(klines)
                )
                
                description = (
                    f"看涨三角旗: 旗杆涨{pole_move*100:.1f}%, "
                    f"三角旗收敛 → 目标${target_price:.2f}"
                )
                if breakout_confirmed:
                    description += " ✅已突破"
                
                return PatternMatch(
                    pattern_type='bullish_pennant',
                    direction='bullish',
                    grade=grade,
                    confidence=confidence,
                    entry_zone=(high_prices[-1] * 0.995, high_prices[-1] * 1.005),
                    target_zone=(target_price * 0.95, target_price * 1.05),
                    stop_loss=low_prices[-1] * 0.98,
                    breakout_price=high_prices[-1],
                    measured_move=pole_height,
                    description=description,
                    key_levels={
                        'pole_height': pole_height,
                        'apex': apex_price,
                        'target': target_price
                    }
                )
            
            return None
            
        except Exception as e:
            logger.error(f"❌ 看涨三角旗识别失败: {e}")
            return None
    
    def detect_bearish_pennant(self, klines: List) -> Optional[PatternMatch]:
        """
        识别看跌三角旗（下跌延续）
        """
        try:
            if not klines or len(klines) < 15:
                return None
            
            closes = [float(k[4]) for k in klines]
            highs = [float(k[2]) for k in klines]
            lows = [float(k[3]) for k in klines]
            
            for i in range(len(klines) - 10, 5, -1):
                pole_start = i - 7
                pole_end = i
                
                if pole_start < 0:
                    continue
                
                pole_move = (closes[pole_start] - closes[pole_end]) / closes[pole_start]
                
                if pole_move < self.FLAG_POLE_MIN_SIZE:
                    continue
                
                pennant_section = klines[pole_end:min(pole_end+12, len(klines))]
                if len(pennant_section) < 5:
                    continue
                
                pennant_swing_highs = self._find_swing_highs(pennant_section, lookback=2)
                pennant_swing_lows = self._find_swing_lows(pennant_section, lookback=2)
                
                if len(pennant_swing_highs) < 2 or len(pennant_swing_lows) < 2:
                    continue
                
                high_prices = [h['price'] for h in pennant_swing_highs]
                low_prices = [l['price'] for l in pennant_swing_lows]
                
                is_converging = (
                    all(high_prices[i] >= high_prices[i+1] for i in range(len(high_prices)-1)) and
                    all(low_prices[i] <= low_prices[i+1] for i in range(len(low_prices)-1))
                )
                
                if not is_converging:
                    continue
                
                apex_price = (high_prices[-1] + low_prices[-1]) / 2
                
                current_price = closes[-1]
                breakout_confirmed = current_price < low_prices[-1] * 0.995
                
                pole_height = closes[pole_start] - closes[pole_end]
                target_price = apex_price - pole_height
                
                touches = len(pennant_swing_highs) + len(pennant_swing_lows)
                grade, confidence = self._grade_pennant(
                    pole_move, touches, breakout_confirmed,
                    pole_end + len(pennant_section) - 1, len(klines)
                )
                
                description = (
                    f"看跌三角旗: 旗杆跌{pole_move*100:.1f}%, "
                    f"三角旗收敛 → 目标${target_price:.2f}"
                )
                if breakout_confirmed:
                    description += " ✅已突破"
                
                return PatternMatch(
                    pattern_type='bearish_pennant',
                    direction='bearish',
                    grade=grade,
                    confidence=confidence,
                    entry_zone=(low_prices[-1] * 0.995, low_prices[-1] * 1.005),
                    target_zone=(target_price * 0.95, target_price * 1.05),
                    stop_loss=high_prices[-1] * 1.02,
                    breakout_price=low_prices[-1],
                    measured_move=pole_height,
                    description=description,
                    key_levels={
                        'pole_height': pole_height,
                        'apex': apex_price,
                        'target': target_price
                    }
                )
            
            return None
            
        except Exception as e:
            logger.error(f"❌ 看跌三角旗识别失败: {e}")
            return None
    
    def _grade_pennant(
        self,
        pole_move: float,
        touches: int,
        breakout_confirmed: bool,
        pattern_index: int,
        total_klines: int
    ) -> Tuple[str, float]:
        """评级三角旗质量"""
        score = 0
        
        # 旗杆强度（最高40分）
        score += min(40, pole_move * 1000)
        
        # 三角旗质量（触碰次数，最高30分）
        score += min(30, (touches - 2) * 15)
        
        # 突破确认（20分）
        if breakout_confirmed:
            score += 20
        
        # 新鲜度（10分）
        recency = 1 - ((total_klines - pattern_index) / total_klines)
        score += recency * 10
        
        if score >= 80:
            return 'A+', 0.90
        elif score >= 70:
            return 'A', 0.80
        elif score >= 55:
            return 'B', 0.65
        else:
            return 'C', 0.50
    
    # ═══════════════════════════════════════════════════════════
    # 8. 三重顶/底 (Triple Top/Bottom) - 强反转信号
    # ═══════════════════════════════════════════════════════════
    
    def detect_triple_top(self, klines: List) -> Optional[PatternMatch]:
        """
        识别三重顶形态（看跌反转）
        
        特征：
        1. 三个高点价格相近（容差2%）
        2. 高点之间有明显回调
        3. 突破支撑线=看跌
        """
        try:
            if not klines or len(klines) < 30:
                return None
            
            highs = [float(k[2]) for k in klines]
            lows = [float(k[3]) for k in klines]
            closes = [float(k[4]) for k in klines]
            
            swing_highs = self._find_swing_highs(klines, lookback=5)
            
            if len(swing_highs) < 3:
                return None
            
            # 检查最近三个摆动高点
            for i in range(len(swing_highs) - 2):
                first = swing_highs[i]
                second = swing_highs[i + 1]
                third = swing_highs[i + 2]
                
                # 检查三个高点是否相近
                avg_high = (first['price'] + second['price'] + third['price']) / 3
                
                diff1 = abs(first['price'] - avg_high) / avg_high
                diff2 = abs(second['price'] - avg_high) / avg_high
                diff3 = abs(third['price'] - avg_high) / avg_high
                
                if max(diff1, diff2, diff3) > self.TRIPLE_TOP_BOTTOM_TOLERANCE:
                    continue
                
                # 找支撑线（两个回调低点的平均）
                low1_idx = self._find_local_min_between(lows, first['index'], second['index'])
                low2_idx = self._find_local_min_between(lows, second['index'], third['index'])
                
                if low1_idx is None or low2_idx is None:
                    continue
                
                support = (lows[low1_idx] + lows[low2_idx]) / 2
                
                # 检查回调幅度
                pullback = (avg_high - support) / avg_high
                if pullback < 0.03:
                    continue
                
                # 检查突破
                current_price = closes[-1]
                breakout_confirmed = current_price < support * 0.995
                
                # 目标价位
                pattern_height = avg_high - support
                target_price = support - pattern_height
                
                # 评级
                grade, confidence = self._grade_triple_pattern(
                    max(diff1, diff2, diff3), pullback, breakout_confirmed,
                    third['index'], len(klines)
                )
                
                description = (
                    f"三重顶: ${first['price']:.2f}/${second['price']:.2f}/${third['price']:.2f}, "
                    f"支撑${support:.2f} → 目标${target_price:.2f}"
                )
                if breakout_confirmed:
                    description += " ✅已突破"
                
                return PatternMatch(
                    pattern_type='triple_top',
                    direction='bearish',
                    grade=grade,
                    confidence=confidence,
                    entry_zone=(support * 0.995, support * 1.005),
                    target_zone=(target_price * 0.95, target_price * 1.05),
                    stop_loss=avg_high * 1.02,
                    neckline=support,
                    breakout_price=support,
                    measured_move=pattern_height,
                    description=description,
                    key_levels={
                        'first_top': first['price'],
                        'second_top': second['price'],
                        'third_top': third['price'],
                        'support': support,
                        'target': target_price
                    }
                )
            
            return None
            
        except Exception as e:
            logger.error(f"❌ 三重顶识别失败: {e}")
            return None
    
    def detect_triple_bottom(self, klines: List) -> Optional[PatternMatch]:
        """
        识别三重底形态（看涨反转）
        """
        try:
            if not klines or len(klines) < 30:
                return None
            
            highs = [float(k[2]) for k in klines]
            lows = [float(k[3]) for k in klines]
            closes = [float(k[4]) for k in klines]
            
            swing_lows = self._find_swing_lows(klines, lookback=5)
            
            if len(swing_lows) < 3:
                return None
            
            for i in range(len(swing_lows) - 2):
                first = swing_lows[i]
                second = swing_lows[i + 1]
                third = swing_lows[i + 2]
                
                avg_low = (first['price'] + second['price'] + third['price']) / 3
                
                diff1 = abs(first['price'] - avg_low) / avg_low
                diff2 = abs(second['price'] - avg_low) / avg_low
                diff3 = abs(third['price'] - avg_low) / avg_low
                
                if max(diff1, diff2, diff3) > self.TRIPLE_TOP_BOTTOM_TOLERANCE:
                    continue
                
                # 找阻力线
                high1_idx = self._find_local_max_between(highs, first['index'], second['index'])
                high2_idx = self._find_local_max_between(highs, second['index'], third['index'])
                
                if high1_idx is None or high2_idx is None:
                    continue
                
                resistance = (highs[high1_idx] + highs[high2_idx]) / 2
                
                pullback = (resistance - avg_low) / avg_low
                if pullback < 0.03:
                    continue
                
                current_price = closes[-1]
                breakout_confirmed = current_price > resistance * 1.005
                
                pattern_height = resistance - avg_low
                target_price = resistance + pattern_height
                
                grade, confidence = self._grade_triple_pattern(
                    max(diff1, diff2, diff3), pullback, breakout_confirmed,
                    third['index'], len(klines)
                )
                
                description = (
                    f"三重底: ${first['price']:.2f}/${second['price']:.2f}/${third['price']:.2f}, "
                    f"阻力${resistance:.2f} → 目标${target_price:.2f}"
                )
                if breakout_confirmed:
                    description += " ✅已突破"
                
                return PatternMatch(
                    pattern_type='triple_bottom',
                    direction='bullish',
                    grade=grade,
                    confidence=confidence,
                    entry_zone=(resistance * 0.995, resistance * 1.005),
                    target_zone=(target_price * 0.95, target_price * 1.05),
                    stop_loss=avg_low * 0.98,
                    neckline=resistance,
                    breakout_price=resistance,
                    measured_move=pattern_height,
                    description=description,
                    key_levels={
                        'first_bottom': first['price'],
                        'second_bottom': second['price'],
                        'third_bottom': third['price'],
                        'resistance': resistance,
                        'target': target_price
                    }
                )
            
            return None
            
        except Exception as e:
            logger.error(f"❌ 三重底识别失败: {e}")
            return None
    
    def _grade_triple_pattern(
        self,
        max_diff: float,
        pullback: float,
        breakout_confirmed: bool,
        pattern_index: int,
        total_klines: int
    ) -> Tuple[str, float]:
        """评级三重顶/底质量"""
        score = 0
        
        # 三个顶/底相似度（最高40分）
        similarity = 1 - (max_diff / self.TRIPLE_TOP_BOTTOM_TOLERANCE)
        score += max(0, similarity * 40)
        
        # 回调幅度（最高30分）
        score += min(30, pullback * 1000)
        
        # 突破确认（20分）
        if breakout_confirmed:
            score += 20
        
        # 新鲜度（10分）
        recency = 1 - ((total_klines - pattern_index) / total_klines)
        score += recency * 10
        
        if score >= 85:
            return 'A+', 0.95
        elif score >= 75:
            return 'A', 0.85
        elif score >= 60:
            return 'B', 0.70
        else:
            return 'C', 0.55
    
    # ═══════════════════════════════════════════════════════════
    # 9. 通道 (Channel) - 趋势延续信号
    # ═══════════════════════════════════════════════════════════
    
    def detect_ascending_channel(self, klines: List) -> Optional[PatternMatch]:
        """
        识别上升通道
        
        特征：
        1. 平行的上升趋势线（支撑和阻力）
        2. 价格在通道内振荡
        3. 突破上沿=加速上涨，跌破下沿=趋势反转
        """
        try:
            if not klines or len(klines) < 20:
                return None
            
            highs = [float(k[2]) for k in klines]
            lows = [float(k[3]) for k in klines]
            closes = [float(k[4]) for k in klines]
            
            swing_highs = self._find_swing_highs(klines, lookback=4)
            swing_lows = self._find_swing_lows(klines, lookback=4)
            
            if len(swing_highs) < 3 or len(swing_lows) < 3:
                return None
            
            # 获取足够的点来拟合通道
            recent_highs = swing_highs[-5:] if len(swing_highs) >= 5 else swing_highs
            recent_lows = swing_lows[-5:] if len(swing_lows) >= 5 else swing_lows
            
            # 拟合上下轨
            high_prices = [h['price'] for h in recent_highs]
            high_indices = [h['index'] for h in recent_highs]
            low_prices = [l['price'] for l in recent_lows]
            low_indices = [l['index'] for l in recent_lows]
            
            upper_slope, upper_intercept = np.polyfit(high_indices, high_prices, 1)
            lower_slope, lower_intercept = np.polyfit(low_indices, low_prices, 1)
            
            # 检查是否上升且平行（斜率差异<20%）
            if upper_slope <= 0 or lower_slope <= 0:
                return None
            
            slope_diff = abs(upper_slope - lower_slope) / max(upper_slope, lower_slope)
            if slope_diff > 0.2:
                return None
            
            # 计算当前通道边界
            current_idx = len(klines) - 1
            current_upper = upper_slope * current_idx + upper_intercept
            current_lower = lower_slope * current_idx + lower_intercept
            channel_width = current_upper - current_lower
            
            # 检查价格位置
            current_price = closes[-1]
            
            if current_price > current_upper * 1.01:
                breakout_type = 'upper'
                target_price = current_price + channel_width
                stop_loss = current_lower
            elif current_price < current_lower * 0.99:
                breakout_type = 'lower'
                target_price = current_price - channel_width * 0.5
                stop_loss = current_upper
            else:
                breakout_type = 'none'
                # 在通道内，目标是通道上沿
                target_price = current_upper
                stop_loss = current_lower * 0.98
            
            # 评级
            touches = len(recent_highs) + len(recent_lows)
            grade, confidence = self._grade_channel(
                slope_diff, touches, breakout_type != 'none',
                max(recent_highs[-1]['index'], recent_lows[-1]['index']), len(klines)
            )
            
            description = (
                f"上升通道: 上轨${current_upper:.2f}, 下轨${current_lower:.2f}, "
                f"宽度${channel_width:.2f}"
            )
            if breakout_type == 'upper':
                description += " ⚡向上突破"
            elif breakout_type == 'lower':
                description += " ⚠️跌破下轨"
            
            return PatternMatch(
                pattern_type='ascending_channel',
                direction='bullish' if breakout_type != 'lower' else 'bearish',
                grade=grade,
                confidence=confidence,
                entry_zone=(current_lower, current_lower * 1.02),
                target_zone=(target_price * 0.95, target_price * 1.05),
                stop_loss=stop_loss,
                breakout_price=current_upper if breakout_type == 'upper' else current_lower,
                measured_move=channel_width,
                description=description,
                key_levels={
                    'upper_channel': current_upper,
                    'lower_channel': current_lower,
                    'channel_width': channel_width,
                    'upper_slope': upper_slope,
                    'lower_slope': lower_slope
                }
            )
            
        except Exception as e:
            logger.error(f"❌ 上升通道识别失败: {e}")
            return None
    
    def detect_descending_channel(self, klines: List) -> Optional[PatternMatch]:
        """
        识别下降通道
        """
        try:
            if not klines or len(klines) < 20:
                return None
            
            highs = [float(k[2]) for k in klines]
            lows = [float(k[3]) for k in klines]
            closes = [float(k[4]) for k in klines]
            
            swing_highs = self._find_swing_highs(klines, lookback=4)
            swing_lows = self._find_swing_lows(klines, lookback=4)
            
            if len(swing_highs) < 3 or len(swing_lows) < 3:
                return None
            
            recent_highs = swing_highs[-5:] if len(swing_highs) >= 5 else swing_highs
            recent_lows = swing_lows[-5:] if len(swing_lows) >= 5 else swing_lows
            
            high_prices = [h['price'] for h in recent_highs]
            high_indices = [h['index'] for h in recent_highs]
            low_prices = [l['price'] for l in recent_lows]
            low_indices = [l['index'] for l in recent_lows]
            
            upper_slope, upper_intercept = np.polyfit(high_indices, high_prices, 1)
            lower_slope, lower_intercept = np.polyfit(low_indices, low_prices, 1)
            
            # 检查是否下降且平行
            if upper_slope >= 0 or lower_slope >= 0:
                return None
            
            slope_diff = abs(upper_slope - lower_slope) / max(abs(upper_slope), abs(lower_slope))
            if slope_diff > 0.2:
                return None
            
            current_idx = len(klines) - 1
            current_upper = upper_slope * current_idx + upper_intercept
            current_lower = lower_slope * current_idx + lower_intercept
            channel_width = current_upper - current_lower
            
            current_price = closes[-1]
            
            if current_price > current_upper * 1.01:
                breakout_type = 'upper'
                target_price = current_price + channel_width * 0.5
                stop_loss = current_lower
            elif current_price < current_lower * 0.99:
                breakout_type = 'lower'
                target_price = current_price - channel_width
                stop_loss = current_upper
            else:
                breakout_type = 'none'
                target_price = current_lower
                stop_loss = current_upper * 1.02
            
            touches = len(recent_highs) + len(recent_lows)
            grade, confidence = self._grade_channel(
                slope_diff, touches, breakout_type != 'none',
                max(recent_highs[-1]['index'], recent_lows[-1]['index']), len(klines)
            )
            
            description = (
                f"下降通道: 上轨${current_upper:.2f}, 下轨${current_lower:.2f}, "
                f"宽度${channel_width:.2f}"
            )
            if breakout_type == 'upper':
                description += " ⚡向上突破"
            elif breakout_type == 'lower':
                description += " ⚠️向下突破"
            
            return PatternMatch(
                pattern_type='descending_channel',
                direction='bearish' if breakout_type != 'upper' else 'bullish',
                grade=grade,
                confidence=confidence,
                entry_zone=(current_upper * 0.98, current_upper),
                target_zone=(target_price * 0.95, target_price * 1.05),
                stop_loss=stop_loss,
                breakout_price=current_upper if breakout_type == 'upper' else current_lower,
                measured_move=channel_width,
                description=description,
                key_levels={
                    'upper_channel': current_upper,
                    'lower_channel': current_lower,
                    'channel_width': channel_width,
                    'upper_slope': upper_slope,
                    'lower_slope': lower_slope
                }
            )
            
        except Exception as e:
            logger.error(f"❌ 下降通道识别失败: {e}")
            return None
    
    def _grade_channel(
        self,
        slope_diff: float,
        touches: int,
        breakout: bool,
        pattern_index: int,
        total_klines: int
    ) -> Tuple[str, float]:
        """评级通道质量"""
        score = 0
        
        # 平行度（最高35分）
        parallelism = 1 - slope_diff / 0.2
        score += max(0, parallelism * 35)
        
        # 触碰次数（最高35分）
        score += min(35, (touches - 4) * 7)
        
        # 突破确认（20分）
        if breakout:
            score += 20
        
        # 新鲜度（10分）
        recency = 1 - ((total_klines - pattern_index) / total_klines)
        score += recency * 10
        
        if score >= 80:
            return 'A+', 0.85
        elif score >= 70:
            return 'A', 0.75
        elif score >= 55:
            return 'B', 0.60
        else:
            return 'C', 0.45
    
    # ═══════════════════════════════════════════════════════════
    # 10. 多周期形态分析 - 嵌套检测和交易类型判断
    # ═══════════════════════════════════════════════════════════
    
    def analyze_multi_timeframe_patterns(
        self, 
        klines_dict: Dict[str, List],
        holding_hours: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        多周期形态分析，包括嵌套检测和交易类型判断
        
        Args:
            klines_dict: 多时间周期K线数据
            holding_hours: 预期持仓时长（小时）
        
        Returns:
            {
                'trading_type': str,  # scalping/intraday/swing/position
                'trend_patterns': [],  # 趋势判断形态（4h/1h）
                'entry_patterns': [],  # 入场形态（1h/15m/5m）
                'nested_patterns': [],  # 嵌套形态
                'recommendations': {}  # 交易建议
            }
        """
        # 1. 根据持仓时长判断交易类型
        trading_type = self._determine_trading_type(holding_hours)
        
        # 2. 获取所有形态
        all_patterns = self.analyze_all_patterns(klines_dict)
        bullish_patterns = all_patterns['bullish_patterns']
        bearish_patterns = all_patterns['bearish_patterns']
        
        # 3. 根据交易类型分类形态
        trend_timeframes = ['4h', '1h']  # 用于判断趋势
        entry_timeframes = {
            'scalping': ['5m', '15m'],
            'intraday': ['15m', '1h'],
            'swing': ['1h', '4h'],
            'position': ['4h', '1d']
        }
        
        # 4. 分离趋势形态和入场形态
        trend_patterns = []
        entry_patterns = []
        
        for pattern in bullish_patterns + bearish_patterns:
            if pattern.timeframe in trend_timeframes:
                trend_patterns.append(pattern)
            if pattern.timeframe in entry_timeframes.get(trading_type, ['15m', '1h']):
                entry_patterns.append(pattern)
        
        # 5. 检测嵌套形态
        nested_patterns = self._detect_nested_patterns(
            bullish_patterns + bearish_patterns
        )
        
        # 6. 生成交易建议
        recommendations = self._generate_pattern_recommendations(
            trend_patterns,
            entry_patterns,
            nested_patterns,
            trading_type
        )
        
        logger.info(
            f"📊 多周期形态分析完成: "
            f"交易类型={trading_type}, "
            f"趋势形态={len(trend_patterns)}, "
            f"入场形态={len(entry_patterns)}, "
            f"嵌套形态={len(nested_patterns)}"
        )
        
        return {
            'trading_type': trading_type,
            'trend_patterns': trend_patterns,
            'entry_patterns': entry_patterns,
            'nested_patterns': nested_patterns,
            'recommendations': recommendations
        }
    
    def _determine_trading_type(self, holding_hours: Optional[float]) -> str:
        """
        根据持仓时长判断交易类型
        
        Args:
            holding_hours: 预期持仓时长（小时）
        
        Returns:
            交易类型: scalping/intraday/swing/position
        """
        if holding_hours is None:
            return 'intraday'  # 默认日内交易
        
        if holding_hours <= 2:
            return 'scalping'  # 超短线（2小时内）
        elif holding_hours <= 24:
            return 'intraday'  # 日内交易（24小时内）
        elif holding_hours <= 72:
            return 'swing'  # 波段交易（3天内）
        else:
            return 'position'  # 持仓交易（3天以上）
    
    def _detect_nested_patterns(self, all_patterns: List[PatternMatch]) -> List[Dict]:
        """
        检测大小周期嵌套形态
        
        嵌套规则：
        1. 大周期形态包含小周期形态
        2. 方向一致时强化信号
        3. 方向相反时以大周期为准
        
        Returns:
            嵌套形态列表
        """
        nested = []
        timeframe_order = {'5m': 1, '15m': 2, '1h': 3, '4h': 4, '1d': 5}
        
        # 按时间周期排序
        sorted_patterns = sorted(
            all_patterns,
            key=lambda x: timeframe_order.get(x.timeframe, 0),
            reverse=True  # 大周期在前
        )
        
        # 检测嵌套关系
        for i, large_pattern in enumerate(sorted_patterns):
            large_tf_value = timeframe_order.get(large_pattern.timeframe, 0)
            
            nested_children = []
            for j, small_pattern in enumerate(sorted_patterns):
                if i == j:
                    continue
                    
                small_tf_value = timeframe_order.get(small_pattern.timeframe, 0)
                
                # 确保是大周期包含小周期
                if small_tf_value >= large_tf_value:
                    continue
                
                # 检查价格范围是否重叠
                large_range = large_pattern.entry_zone
                small_range = small_pattern.entry_zone
                
                # 如果小周期形态在大周期范围内
                if (small_range[0] >= large_range[0] * 0.98 and 
                    small_range[1] <= large_range[1] * 1.02):
                    
                    # 标记嵌套关系
                    small_pattern.parent_pattern = large_pattern.pattern_type
                    nested_children.append(small_pattern)
            
            if nested_children:
                # 分析嵌套形态的一致性
                same_direction = sum(
                    1 for child in nested_children 
                    if child.direction == large_pattern.direction
                )
                opposite_direction = len(nested_children) - same_direction
                
                # 计算强化因子
                if same_direction > opposite_direction:
                    enhancement_factor = 1 + (same_direction * 0.1)
                    signal_strength = "强化"
                else:
                    enhancement_factor = 1 - (opposite_direction * 0.05)
                    signal_strength = "减弱"
                
                nested.append({
                    'parent': large_pattern,
                    'children': nested_children,
                    'consistency': same_direction / len(nested_children),
                    'enhancement_factor': enhancement_factor,
                    'signal_strength': signal_strength,
                    'description': (
                        f"{large_pattern.timeframe} {large_pattern.pattern_type} "
                        f"包含 {len(nested_children)} 个小周期形态，"
                        f"信号{signal_strength} (一致性:{same_direction}/{len(nested_children)})"
                    )
                })
                
                # 更新大周期形态的嵌套信息
                large_pattern.nested_patterns = nested_children
                
                logger.info(
                    f"🔗 嵌套形态检测: {large_pattern.timeframe} {large_pattern.pattern_type} "
                    f"包含 {len(nested_children)} 个小周期形态"
                )
        
        return nested
    
    def _generate_pattern_recommendations(
        self,
        trend_patterns: List[PatternMatch],
        entry_patterns: List[PatternMatch],
        nested_patterns: List[Dict],
        trading_type: str
    ) -> Dict[str, Any]:
        """
        生成基于形态的交易建议
        
        Returns:
            交易建议字典
        """
        recommendations = {
            'action': 'hold',
            'confidence': 0,
            'reasons': [],
            'entry_points': [],
            'stop_loss': None,
            'targets': []
        }
        
        # 1. 分析趋势形态
        bullish_trend = sum(1 for p in trend_patterns if p.direction == 'bullish')
        bearish_trend = sum(1 for p in trend_patterns if p.direction == 'bearish')
        
        trend_bias = 'neutral'
        if bullish_trend > bearish_trend:
            trend_bias = 'bullish'
        elif bearish_trend > bullish_trend:
            trend_bias = 'bearish'
        
        # 2. 分析入场形态
        bullish_entry = [p for p in entry_patterns if p.direction == 'bullish']
        bearish_entry = [p for p in entry_patterns if p.direction == 'bearish']
        
        # 3. 考虑嵌套形态的增强效应
        total_enhancement = 1.0
        for nested in nested_patterns:
            total_enhancement *= nested['enhancement_factor']
        
        # 4. 综合判断
        if trend_bias == 'bullish' and bullish_entry:
            # 上升趋势 + 看涨入场形态
            best_entry = max(bullish_entry, key=lambda x: x.confidence)
            base_confidence = best_entry.confidence
            final_confidence = min(0.95, base_confidence * total_enhancement)
            
            recommendations['action'] = 'long'
            recommendations['confidence'] = final_confidence
            recommendations['reasons'] = [
                f"趋势形态看涨 ({bullish_trend}个)",
                f"入场形态: {best_entry.pattern_type} ({best_entry.timeframe})",
                f"形态质量: {best_entry.grade}级"
            ]
            recommendations['entry_points'] = list(best_entry.entry_zone)
            recommendations['stop_loss'] = best_entry.stop_loss
            recommendations['targets'] = list(best_entry.target_zone)
            
            if nested_patterns:
                recommendations['reasons'].append(
                    f"嵌套形态增强: {total_enhancement:.2f}x"
                )
        
        elif trend_bias == 'bearish' and bearish_entry:
            # 下降趋势 + 看跌入场形态
            best_entry = max(bearish_entry, key=lambda x: x.confidence)
            base_confidence = best_entry.confidence
            final_confidence = min(0.95, base_confidence * total_enhancement)
            
            recommendations['action'] = 'short'
            recommendations['confidence'] = final_confidence
            recommendations['reasons'] = [
                f"趋势形态看跌 ({bearish_trend}个)",
                f"入场形态: {best_entry.pattern_type} ({best_entry.timeframe})",
                f"形态质量: {best_entry.grade}级"
            ]
            recommendations['entry_points'] = list(best_entry.entry_zone)
            recommendations['stop_loss'] = best_entry.stop_loss
            recommendations['targets'] = list(best_entry.target_zone)
            
            if nested_patterns:
                recommendations['reasons'].append(
                    f"嵌套形态增强: {total_enhancement:.2f}x"
                )
        
        elif trend_bias == 'neutral' and (bullish_entry or bearish_entry):
            # 无明确趋势，但有入场形态（可能是震荡市）
            if trading_type in ['scalping', 'intraday']:
                # 短线交易可以考虑
                if bullish_entry and bearish_entry:
                    # 有多空信号，选择置信度高的
                    best_bull = max(bullish_entry, key=lambda x: x.confidence) if bullish_entry else None
                    best_bear = max(bearish_entry, key=lambda x: x.confidence) if bearish_entry else None
                    
                    if best_bull and best_bear:
                        if best_bull.confidence > best_bear.confidence:
                            best_entry = best_bull
                            recommendations['action'] = 'long'
                        else:
                            best_entry = best_bear
                            recommendations['action'] = 'short'
                    elif best_bull:
                        best_entry = best_bull
                        recommendations['action'] = 'long'
                    else:
                        best_entry = best_bear
                        recommendations['action'] = 'short'
                    
                    recommendations['confidence'] = best_entry.confidence * 0.8  # 震荡市打折
                    recommendations['reasons'] = [
                        "震荡市短线交易",
                        f"形态: {best_entry.pattern_type} ({best_entry.timeframe})"
                    ]
                    recommendations['entry_points'] = list(best_entry.entry_zone)
                    recommendations['stop_loss'] = best_entry.stop_loss
                    recommendations['targets'] = list(best_entry.target_zone)
        
        # 5. 添加交易类型说明
        trading_type_desc = {
            'scalping': '超短线（2小时内平仓）',
            'intraday': '日内交易（当日平仓）',
            'swing': '波段交易（1-3天）',
            'position': '持仓交易（3天以上）'
        }
        recommendations['trading_type'] = trading_type
        recommendations['trading_type_desc'] = trading_type_desc.get(trading_type, '')
        
        return recommendations
    
    # ═══════════════════════════════════════════════════════════
    # 辅助函数
    # ═══════════════════════════════════════════════════════════
    
    def _find_swing_highs(self, klines: List, lookback: int = 5) -> List[Dict]:
        """找摆动高点"""
        swing_highs = []
        
        for i in range(lookback, len(klines) - lookback):
            current_high = float(klines[i][2])
            
            is_swing_high = True
            for j in range(i - lookback, i + lookback + 1):
                if j != i and float(klines[j][2]) >= current_high:
                    is_swing_high = False
                    break
            
            if is_swing_high:
                swing_highs.append({
                    'index': i,
                    'price': current_high
                })
        
        return swing_highs
    
    def _find_swing_lows(self, klines: List, lookback: int = 5) -> List[Dict]:
        """找摆动低点"""
        swing_lows = []
        
        for i in range(lookback, len(klines) - lookback):
            current_low = float(klines[i][3])
            
            is_swing_low = True
            for j in range(i - lookback, i + lookback + 1):
                if j != i and float(klines[j][3]) <= current_low:
                    is_swing_low = False
                    break
            
            if is_swing_low:
                swing_lows.append({
                    'index': i,
                    'price': current_low
                })
        
        return swing_lows
    
    def _find_local_min_between(self, values: List[float], start: int, end: int) -> Optional[int]:
        """找区间内的最小值索引"""
        if start >= end or end > len(values):
            return None
        
        section = values[start:end]
        if not section:
            return None
        
        min_val = min(section)
        return start + section.index(min_val)
    
    def _find_local_max_between(self, values: List[float], start: int, end: int) -> Optional[int]:
        """找区间内的最大值索引"""
        if start >= end or end > len(values):
            return None
        
        section = values[start:end]
        if not section:
            return None
        
        max_val = max(section)
        return start + section.index(max_val)


# 测试代码
if __name__ == "__main__":
    analyzer = ChartPatternAnalyzer()
    logger.info("Chart Pattern Analyzer测试模块已加载")

