# -*- coding: utf-8 -*-
"""
Price Action分析器（基于Rayner Teo策略）

核心功能：
1. Pin Bar检测（针形K线）- 市场拒绝信号
2. Engulfing检测（吞没形态）- 情绪逆转信号
3. 趋势线分析（简化版）- 趋势完整性检查

设计理念：
- 简单实用，不过度复杂
- 量化评分，便于AI决策
- 与SMC策略协同，不冲突
"""

from typing import Dict, List, Any, Optional, Tuple
from loguru import logger
import numpy as np


class PriceActionAnalyzer:
    """
    Rayner Teo风格的Price Action分析器
    """
    
    # Pin Bar标准
    PIN_BAR_WICK_MIN = 0.66  # 影线最小占比66%（Rayner标准）
    PIN_BAR_BODY_MAX = 0.33  # 实体最大占比33%
    PIN_BAR_SCORE = 20       # Pin Bar基础加分
    
    # 🔥 增强：Pin Bar分类标准
    PIN_BAR_STANDARD_RATIO = 2.0    # 标准Pin Bar（影线/实体 >= 2倍）
    PIN_BAR_LONG_RATIO = 4.0        # 长Pin Bar（影线/实体 >= 4倍）
    PIN_BAR_EXTREME_RATIO = 6.0     # 极限Pin Bar（影线/实体 >= 6倍）
    
    # 🔥 增强：心理关口识别
    PSYCHOLOGICAL_LEVELS = [100, 500, 1000, 5000, 10000]  # 心理价位倍数
    
    # Engulfing标准
    ENGULFING_RATIO_MIN = 1.5  # 实体至少是前一根的1.5倍
    ENGULFING_SCORE = 20        # Engulfing基础加分
    
    # 趋势线标准
    TRENDLINE_BREAK_PENALTY = 25  # 趋势线突破扣分
    TRENDLINE_MIN_TOUCHES = 3     # 最少触碰点
    
    def __init__(self):
        """初始化"""
        logger.info("✅ PriceActionAnalyzer initialized (Rayner Teo策略)")
    
    # ═══════════════════════════════════════════════════════════
    # Pin Bar检测（针形K线）
    # ═══════════════════════════════════════════════════════════
    
    @staticmethod
    def detect_pin_bar(kline: Dict) -> Dict[str, Any]:
        """
        检测Pin Bar（Rayner Teo标准）
        
        看涨Pin Bar：
        - 下影线 > 66% 总范围
        - 实体 < 33% 总范围
        - 上影线尽量小
        - 收盘在K线上半部分
        
        Args:
            kline: K线数据 {open, high, low, close}
        
        Returns:
            {
                'is_pin_bar': bool,
                'type': 'bullish'/'bearish'/None,
                'subtype': str,  # 🔥 新增：'hammer'/'inverted_hammer'/'shooting_star'/'hanging_man'
                'strength': 0-1,  # 影线占比
                'quality': 'excellent'/'good'/'weak',
                'length_grade': str,  # 🔥 新增：'standard'/'long'/'extreme'
                'rejection_price': float,  # 拒绝的价格（止损参考）
                'score_boost': 0-25,  # 评分加成
                'notes': str
            }
        """
        try:
            # 提取OHLC
            if isinstance(kline, dict):
                o = float(kline.get('open', 0))
                h = float(kline.get('high', 0))
                l = float(kline.get('low', 0))
                c = float(kline.get('close', 0))
            elif isinstance(kline, (list, tuple)) and len(kline) > 4:
                o = float(kline[1])
                h = float(kline[2])
                l = float(kline[3])
                c = float(kline[4])
            else:
                return PriceActionAnalyzer._empty_pin_bar_result()
            
            if h == l or h == 0 or l == 0:
                return PriceActionAnalyzer._empty_pin_bar_result()
            
            # 计算各部分比例
            total_range = h - l
            body = abs(c - o)
            upper_wick = h - max(o, c)
            lower_wick = min(o, c) - l
            
            body_pct = body / total_range
            upper_wick_pct = upper_wick / total_range
            lower_wick_pct = lower_wick / total_range
            
            # 收盘位置（0-1，0=最低，1=最高）
            close_position = (c - l) / total_range
            
            # 🔥 新增：计算影线与实体比例（用于分级）
            if body > 0:
                lower_wick_ratio = lower_wick / body
                upper_wick_ratio = upper_wick / body
            else:
                lower_wick_ratio = float('inf') if lower_wick > 0 else 0
                upper_wick_ratio = float('inf') if upper_wick > 0 else 0
            
            # 检测看涨Pin Bar（锤子线系列）
            if lower_wick_pct >= PriceActionAnalyzer.PIN_BAR_WICK_MIN and \
               body_pct <= PriceActionAnalyzer.PIN_BAR_BODY_MAX:
                
                # 质量评级
                quality = 'weak'
                score_boost = PriceActionAnalyzer.PIN_BAR_SCORE
                
                # 🔥 新增：长度分级
                length_grade = 'standard'
                if lower_wick_ratio >= PriceActionAnalyzer.PIN_BAR_EXTREME_RATIO:
                    length_grade = 'extreme'
                    score_boost += 3  # 极限Pin Bar额外加分
                elif lower_wick_ratio >= PriceActionAnalyzer.PIN_BAR_LONG_RATIO:
                    length_grade = 'long'
                    score_boost += 1  # 长Pin Bar额外加分
                
                # Excellent: 影线>75% + 实体<20% + 收在顶部
                if lower_wick_pct > 0.75 and body_pct < 0.2 and close_position > 0.75:
                    quality = 'excellent'
                    score_boost += 5  # 额外+5分
                # Good: 标准Pin Bar
                elif lower_wick_pct > 0.7 and body_pct < 0.25:
                    quality = 'good'
                    score_boost += 2  # 额外+2分
                
                # 🔥 新增：细分子类型
                subtype = 'hammer'  # 默认锤子线
                if upper_wick_pct > 0.1:  # 有一定上影线
                    subtype = 'dragonfly_doji' if body_pct < 0.05 else 'hammer_variant'
                
                return {
                    'is_pin_bar': True,
                    'type': 'bullish',
                    'subtype': subtype,  # 🔥 新增
                    'strength': lower_wick_pct,
                    'quality': quality,
                    'length_grade': length_grade,  # 🔥 新增
                    'rejection_price': l,  # 最低点
                    'body_pct': body_pct,
                    'wick_pct': lower_wick_pct,
                    'wick_ratio': lower_wick_ratio,  # 🔥 新增
                    'close_position': close_position,
                    'score_boost': score_boost,
                    'notes': f"看涨Pin Bar({quality}/{length_grade}) - {subtype} - 影线{lower_wick_pct*100:.0f}%, 实体{body_pct*100:.0f}%, 拒绝@${l:.2f}"
                }
            
            # 检测看跌Pin Bar（射击之星系列）
            elif upper_wick_pct >= PriceActionAnalyzer.PIN_BAR_WICK_MIN and \
                 body_pct <= PriceActionAnalyzer.PIN_BAR_BODY_MAX:
                
                quality = 'weak'
                score_boost = PriceActionAnalyzer.PIN_BAR_SCORE
                
                # 🔥 新增：长度分级
                length_grade = 'standard'
                if upper_wick_ratio >= PriceActionAnalyzer.PIN_BAR_EXTREME_RATIO:
                    length_grade = 'extreme'
                    score_boost += 3
                elif upper_wick_ratio >= PriceActionAnalyzer.PIN_BAR_LONG_RATIO:
                    length_grade = 'long'
                    score_boost += 1
                
                if upper_wick_pct > 0.75 and body_pct < 0.2 and close_position < 0.25:
                    quality = 'excellent'
                    score_boost += 5
                elif upper_wick_pct > 0.7 and body_pct < 0.25:
                    quality = 'good'
                    score_boost += 2
                
                # 🔥 新增：细分子类型
                subtype = 'shooting_star'  # 默认射击之星
                if lower_wick_pct > 0.1:  # 有一定下影线
                    subtype = 'gravestone_doji' if body_pct < 0.05 else 'shooting_star_variant'
                
                return {
                    'is_pin_bar': True,
                    'type': 'bearish',
                    'subtype': subtype,  # 🔥 新增
                    'strength': upper_wick_pct,
                    'quality': quality,
                    'length_grade': length_grade,  # 🔥 新增
                    'rejection_price': h,  # 最高点
                    'body_pct': body_pct,
                    'wick_pct': upper_wick_pct,
                    'wick_ratio': upper_wick_ratio,  # 🔥 新增
                    'close_position': close_position,
                    'score_boost': score_boost,
                    'notes': f"看跌Pin Bar({quality}/{length_grade}) - {subtype} - 影线{upper_wick_pct*100:.0f}%, 实体{body_pct*100:.0f}%, 拒绝@${h:.2f}"
                }
            
            # 🔥 新增：检测倒锤子线（Inverted Hammer）- 底部看涨信号
            elif upper_wick_pct >= PriceActionAnalyzer.PIN_BAR_WICK_MIN and \
                 body_pct <= PriceActionAnalyzer.PIN_BAR_BODY_MAX and \
                 lower_wick_pct < 0.1:  # 下影线很短
                
                # 倒锤子线需要下一根K线确认
                quality = 'weak'  # 默认弱信号，需要确认
                score_boost = PriceActionAnalyzer.PIN_BAR_SCORE - 5  # 扣5分，因为需要确认
                
                length_grade = 'standard'
                if upper_wick_ratio >= PriceActionAnalyzer.PIN_BAR_LONG_RATIO:
                    length_grade = 'long'
                    score_boost += 1
                
                if upper_wick_pct > 0.7 and body_pct < 0.25:
                    quality = 'good'
                    score_boost += 2
                
                return {
                    'is_pin_bar': True,
                    'type': 'bullish',  # 潜在看涨
                    'subtype': 'inverted_hammer',  # 倒锤子
                    'strength': upper_wick_pct,
                    'quality': quality,
                    'length_grade': length_grade,
                    'rejection_price': h,  # 测试高点
                    'body_pct': body_pct,
                    'wick_pct': upper_wick_pct,
                    'wick_ratio': upper_wick_ratio,
                    'close_position': close_position,
                    'score_boost': score_boost,
                    'needs_confirmation': True,  # 🔥 需要确认
                    'notes': f"倒锤子线({quality}/{length_grade}) - 潜在反转信号，需下一根K线确认 - 影线{upper_wick_pct*100:.0f}%, 实体{body_pct*100:.0f}%"
                }
            
            # 🔥 新增：检测上吊线（Hanging Man）- 顶部看跌信号  
            elif lower_wick_pct >= PriceActionAnalyzer.PIN_BAR_WICK_MIN and \
                 body_pct <= PriceActionAnalyzer.PIN_BAR_BODY_MAX and \
                 upper_wick_pct < 0.1 and \
                 close_position < 0.35:  # 收盘在下1/3，更像上吊线
                
                quality = 'weak'  # 默认弱信号，需要确认
                score_boost = PriceActionAnalyzer.PIN_BAR_SCORE - 5
                
                length_grade = 'standard'
                if lower_wick_ratio >= PriceActionAnalyzer.PIN_BAR_LONG_RATIO:
                    length_grade = 'long'
                    score_boost += 1
                
                if lower_wick_pct > 0.7 and body_pct < 0.25:
                    quality = 'good'
                    score_boost += 2
                
                return {
                    'is_pin_bar': True,
                    'type': 'bearish',  # 潜在看跌
                    'subtype': 'hanging_man',  # 上吊线
                    'strength': lower_wick_pct,
                    'quality': quality,
                    'length_grade': length_grade,
                    'rejection_price': l,  # 测试低点
                    'body_pct': body_pct,
                    'wick_pct': lower_wick_pct,
                    'wick_ratio': lower_wick_ratio,
                    'close_position': close_position,
                    'score_boost': score_boost,
                    'needs_confirmation': True,  # 🔥 需要确认
                    'notes': f"上吊线({quality}/{length_grade}) - 潜在顶部信号，需下一根K线确认 - 影线{lower_wick_pct*100:.0f}%, 实体{body_pct*100:.0f}%"
                }
            
            return PriceActionAnalyzer._empty_pin_bar_result()
        
        except Exception as e:
            logger.error(f"❌ Pin Bar检测失败: {e}")
            return PriceActionAnalyzer._empty_pin_bar_result()
    
    @staticmethod
    def _empty_pin_bar_result():
        """空结果"""
        return {
            'is_pin_bar': False,
            'type': None,
            'subtype': None,  # 🔥 新增
            'strength': 0,
            'quality': None,
            'length_grade': None,  # 🔥 新增
            'rejection_price': 0,
            'body_pct': 0,  # 🔥 新增
            'wick_pct': 0,  # 🔥 新增
            'wick_ratio': 0,  # 🔥 新增
            'close_position': 0,  # 🔥 新增
            'score_boost': 0,
            'needs_confirmation': False,  # 🔥 新增
            'notes': '无Pin Bar'
        }
    
    @staticmethod
    def detect_momentum_candle(kline: Dict, avg_volume: float = 1.0, avg_body: float = 1.0) -> Dict[str, Any]:
        """
        🔥🔥🔥 新增：检测动量K线（Momentum Candle）
        
        动量K线特征：
        - 实体大：实体占比>75%
        - 成交量大：成交量>1.5x平均
        - 单向运动：影线极小
        - 收盘强势：收在顶部/底部附近
        
        Returns:
            动量K线信息 or None
        """
        try:
            o, h, l, c = kline['open'], kline['high'], kline['low'], kline['close']
            v = kline.get('volume', 0)
            
            # 计算基本指标
            body_size = abs(c - o)
            candle_range = h - l
            
            if candle_range == 0:
                return None
            
            body_pct = body_size / candle_range
            
            # 判断方向
            is_bullish = c > o
            
            # 影线长度
            if is_bullish:
                upper_wick = h - c
                lower_wick = o - l
            else:
                upper_wick = h - o
                lower_wick = c - l
            
            upper_wick_pct = upper_wick / candle_range
            lower_wick_pct = lower_wick / candle_range
            
            # 🔥 动量K线判定标准
            min_body_pct = 0.75  # 实体至少75%
            max_wick_pct = 0.15  # 单侧影线最多15%
            min_volume_ratio = 1.5  # 成交量至少1.5倍
            
            # 检测是否为动量K线
            if body_pct < min_body_pct:
                return None  # 实体太小
            
            # 检查成交量（如果有数据）
            volume_ratio = v / avg_volume if avg_volume > 0 else 1.0
            if volume_ratio < min_volume_ratio and avg_volume > 0:
                return None  # 成交量不够
            
            # 检查实体大小相对平均
            body_ratio = body_size / avg_body if avg_body > 0 else 1.0
            if body_ratio < 1.5 and avg_body > 0:  # 实体要明显大于平均
                return None
            
            # 看涨动量K线
            if is_bullish:
                if upper_wick_pct > max_wick_pct:
                    return None  # 上影线太长
                
                # 质量分级
                if body_pct > 0.90 and lower_wick_pct < 0.05:
                    quality = 'excellent'
                    score_boost = 30  # 高分
                elif body_pct > 0.80 and lower_wick_pct < 0.10:
                    quality = 'good'
                    score_boost = 25
                else:
                    quality = 'fair'
                    score_boost = 20
                
                # 收盘位置（越高越好）
                close_position = (c - l) / candle_range
                
                return {
                    'is_momentum': True,
                    'type': 'bullish',
                    'strength': body_pct,
                    'quality': quality,
                    'body_pct': body_pct,
                    'volume_ratio': volume_ratio,
                    'body_ratio': body_ratio,
                    'close_position': close_position,
                    'score_boost': score_boost,
                    'notes': f"看涨动量K线({quality}) - 实体{body_pct*100:.0f}%, 成交量{volume_ratio:.1f}x, 收盘位置{close_position*100:.0f}%"
                }
            
            # 看跌动量K线
            else:
                if lower_wick_pct > max_wick_pct:
                    return None  # 下影线太长
                
                # 质量分级
                if body_pct > 0.90 and upper_wick_pct < 0.05:
                    quality = 'excellent'
                    score_boost = 30
                elif body_pct > 0.80 and upper_wick_pct < 0.10:
                    quality = 'good'
                    score_boost = 25
                else:
                    quality = 'fair'
                    score_boost = 20
                
                # 收盘位置（越低越好）
                close_position = (h - c) / candle_range
                
                return {
                    'is_momentum': True,
                    'type': 'bearish',
                    'strength': body_pct,
                    'quality': quality,
                    'body_pct': body_pct,
                    'volume_ratio': volume_ratio,
                    'body_ratio': body_ratio,
                    'close_position': close_position,
                    'score_boost': score_boost,
                    'notes': f"看跌动量K线({quality}) - 实体{body_pct*100:.0f}%, 成交量{volume_ratio:.1f}x, 收盘位置{close_position*100:.0f}%"
                }
                
        except Exception as e:
            logger.error(f"❌ 动量K线检测失败: {e}")
            return None
    
    @staticmethod
    def detect_pin_bar_contextual(
        kline: Dict,
        market_position: float = 0.5,
        recent_5m_change: float = 0.0
    ) -> Dict[str, Any]:
        """
        🔥 Fix 2: 考虑市场位置的Pin Bar识别（情境化判断）
        
        在极端位置，Pin Bar的方向可能需要反转解读：
        - 折扣区(<25%) + 5m反弹>50% + bearish Pin Bar → 可能是锤子线（bullish反转）
        - 溢价区(>75%) + 5m回调<-50% + bullish Pin Bar → 可能是射击之星（bearish反转）
        
        Args:
            kline: K线数据
            market_position: 市场位置 (0.0-1.0, 0=底部，1=顶部)
            recent_5m_change: 最近5分钟价格变化率
        
        Returns:
            Pin Bar结果（可能调整了方向）
        """
        # 先进行基础Pin Bar检测
        basic_result = PriceActionAnalyzer.detect_pin_bar(kline)
        
        if not basic_result['is_pin_bar']:
            return basic_result
        
        # 情境化调整
        original_type = basic_result['type']
        adjusted = False
        
        # 极端折扣区 + 短期反弹 + bearish Pin Bar = 可能是反转信号
        if market_position < 0.25 and recent_5m_change > 0.50:
            if basic_result['type'] == 'bearish':
                logger.warning(f"⚠️ Pin Bar方向调整：折扣区{market_position*100:.0f}% + 5m反弹{recent_5m_change*100:.0f}%，bearish Pin Bar可能是锤子线（反转为bullish）")
                basic_result['type'] = 'bullish'
                basic_result['notes'] = f"折扣区反转信号（原{original_type}）"
                adjusted = True
        
        # 极端溢价区 + 短期回调 + bullish Pin Bar = 可能是反转信号
        elif market_position > 0.75 and recent_5m_change < -0.50:
            if basic_result['type'] == 'bullish':
                logger.warning(f"⚠️ Pin Bar方向调整：溢价区{market_position*100:.0f}% + 5m回调{recent_5m_change*100:.0f}%，bullish Pin Bar可能是射击之星（反转为bearish）")
                basic_result['type'] = 'bearish'
                basic_result['notes'] = f"溢价区反转信号（原{original_type}）"
                adjusted = True
        
        # 记录调整
        if adjusted:
            basic_result['adjusted'] = True
            basic_result['original_type'] = original_type
            basic_result['adjustment_reason'] = f"市场位置{market_position*100:.0f}% + 5m变化{recent_5m_change*100:.0f}%"
        
        return basic_result
    
    # ═══════════════════════════════════════════════════════════
    # Engulfing检测（吞没形态）
    # ═══════════════════════════════════════════════════════════
    
    @staticmethod
    def detect_engulfing(current: Dict, previous: Dict) -> Dict[str, Any]:
        """
        检测Engulfing形态（Rayner Teo标准）
        
        看涨吞没：
        - 前一根：阴线
        - 当前根：阳线
        - 当前收盘 > 前一开盘（吞没顶部）
        - 当前开盘 < 前一收盘（吞没底部）
        - 当前实体 > 前一实体 × 1.5
        
        Args:
            current: 当前K线
            previous: 前一根K线
        
        Returns:
            {
                'is_engulfing': bool,
                'type': 'bullish'/'bearish'/None,
                'ratio': float,  # 实体比例（当前/前一）
                'strength': 0-1,
                'quality': 'excellent'/'good'/'weak',
                'score_boost': 0-25,
                'notes': str
            }
        """
        try:
            # 提取OHLC
            def extract_ohlc(k):
                if isinstance(k, dict):
                    return {
                        'open': float(k.get('open', 0)),
                        'high': float(k.get('high', 0)),
                        'low': float(k.get('low', 0)),
                        'close': float(k.get('close', 0))
                    }
                elif isinstance(k, (list, tuple)) and len(k) > 4:
                    return {
                        'open': float(k[1]),
                        'high': float(k[2]),
                        'low': float(k[3]),
                        'close': float(k[4])
                    }
                return {'open': 0, 'high': 0, 'low': 0, 'close': 0}
            
            curr = extract_ohlc(current)
            prev = extract_ohlc(previous)
            
            if curr['open'] == 0 or prev['open'] == 0:
                return PriceActionAnalyzer._empty_engulfing_result()
            
            # 计算实体
            curr_body = abs(curr['close'] - curr['open'])
            prev_body = abs(prev['close'] - prev['open'])
            
            if prev_body == 0:
                return PriceActionAnalyzer._empty_engulfing_result()
            
            ratio = curr_body / prev_body
            
            # 检测看涨吞没
            if (curr['close'] > curr['open'] and      # 当前是阳线
                prev['close'] < prev['open'] and      # 前一根是阴线
                curr['close'] > prev['open'] and      # 吞没顶部
                curr['open'] < prev['close'] and      # 吞没底部
                ratio >= PriceActionAnalyzer.ENGULFING_RATIO_MIN):  # 实体够大
                
                # 质量评级
                quality = 'weak'
                score_boost = PriceActionAnalyzer.ENGULFING_SCORE
                
                # Excellent: 实体>2倍 + 完全吞没
                if ratio >= 2.0:
                    quality = 'excellent'
                    score_boost += 5
                # Good: 实体>1.8倍
                elif ratio >= 1.8:
                    quality = 'good'
                    score_boost += 2
                
                return {
                    'is_engulfing': True,
                    'type': 'bullish',
                    'ratio': ratio,
                    'strength': min(1.0, ratio / 2.0),  # 归一化到0-1
                    'quality': quality,
                    'curr_body': curr_body,
                    'prev_body': prev_body,
                    'score_boost': score_boost,
                    'notes': f"看涨吞没({quality}) - 实体比例{ratio:.1f}x, 从${prev['close']:.2f}到${curr['close']:.2f}"
                }
            
            # 检测看跌吞没
            elif (curr['close'] < curr['open'] and    # 当前是阴线
                  prev['close'] > prev['open'] and    # 前一根是阳线
                  curr['close'] < prev['open'] and    # 吞没底部
                  curr['open'] > prev['close'] and    # 吞没顶部
                  ratio >= PriceActionAnalyzer.ENGULFING_RATIO_MIN):
                
                quality = 'weak'
                score_boost = PriceActionAnalyzer.ENGULFING_SCORE
                
                if ratio >= 2.0:
                    quality = 'excellent'
                    score_boost += 5
                elif ratio >= 1.8:
                    quality = 'good'
                    score_boost += 2
                
                return {
                    'is_engulfing': True,
                    'type': 'bearish',
                    'ratio': ratio,
                    'strength': min(1.0, ratio / 2.0),
                    'quality': quality,
                    'curr_body': curr_body,
                    'prev_body': prev_body,
                    'score_boost': score_boost,
                    'notes': f"看跌吞没({quality}) - 实体比例{ratio:.1f}x, 从${prev['close']:.2f}到${curr['close']:.2f}"
                }
            
            return PriceActionAnalyzer._empty_engulfing_result()
        
        except Exception as e:
            logger.error(f"❌ Engulfing检测失败: {e}")
            return PriceActionAnalyzer._empty_engulfing_result()
    
    @staticmethod
    def _empty_engulfing_result():
        """空结果"""
        return {
            'is_engulfing': False,
            'type': None,
            'ratio': 0,
            'strength': 0,
            'quality': None,
            'score_boost': 0,
            'notes': '无吞没形态'
        }
    
    # ═══════════════════════════════════════════════════════════
    # 趋势线分析（简化版）
    # ═══════════════════════════════════════════════════════════
    
    @staticmethod
    def analyze_trendline(klines: List, current_price: float, timeframe: str = '1h') -> Dict[str, Any]:
        """
        趋势线分析（Rayner Teo简化版）
        
        功能：
        - 识别上升/下降趋势线
        - 检测趋势线突破
        - 评估趋势完整性
        
        注意：
        - 只作为"否决工具"，不是入场信号
        - 趋势线被突破 → 扣分/HOLD
        - 趋势线完好 → 不加分（保持中性）
        
        Args:
            klines: K线数据
            current_price: 当前价格
            timeframe: 时间周期（用于日志）
        
        Returns:
            {
                'trendline_exists': bool,
                'trend_direction': 'up'/'down'/None,
                'trendline_price': float,  # 当前趋势线价格
                'is_broken': bool,         # 是否被突破
                'break_distance': float,   # 突破距离（%）
                'score_penalty': 0-25,     # 评分扣分
                'slope': float,            # 斜率（度）
                'touches': int,            # 触碰点数量
                'notes': str
            }
        """
        try:
            if len(klines) < 20:
                return {
                    'trendline_exists': False,
                    'trend_direction': None,
                    'is_broken': False,
                    'score_penalty': 0,
                    'notes': f'{timeframe}数据不足（需20根）'
                }
            
            # 提取收盘价和低点/高点
            def extract_prices(k):
                if isinstance(k, dict):
                    return {
                        'close': float(k.get('close', 0)),
                        'high': float(k.get('high', 0)),
                        'low': float(k.get('low', 0))
                    }
                elif isinstance(k, (list, tuple)) and len(k) > 4:
                    return {
                        'close': float(k[4]),
                        'high': float(k[2]),
                        'low': float(k[3])
                    }
                return {'close': 0, 'high': 0, 'low': 0}
            
            prices = [extract_prices(k) for k in klines]
            closes = [p['close'] for p in prices if p['close'] > 0]
            
            if len(closes) < 20:
                return {
                    'trendline_exists': False,
                    'trend_direction': None,
                    'is_broken': False,
                    'score_penalty': 0,
                    'notes': '价格数据无效'
                }
            
            # 找摆动低点（上升趋势线）和摆动高点（下降趋势线）
            swing_lows = PriceActionAnalyzer._find_swing_lows(klines[-20:])
            swing_highs = PriceActionAnalyzer._find_swing_highs(klines[-20:])
            
            # 尝试拟合上升趋势线
            up_trendline_result = None
            if len(swing_lows) >= PriceActionAnalyzer.TRENDLINE_MIN_TOUCHES:
                up_trendline_result = PriceActionAnalyzer._fit_trendline(
                    swing_lows, current_price, 'up', timeframe)
            
            # 尝试拟合下降趋势线
            down_trendline_result = None
            if len(swing_highs) >= PriceActionAnalyzer.TRENDLINE_MIN_TOUCHES:
                down_trendline_result = PriceActionAnalyzer._fit_trendline(
                    swing_highs, current_price, 'down', timeframe)
            
            # 选择最相关的趋势线
            if up_trendline_result and down_trendline_result:
                # 两条线都存在，选斜率更陡的（更明显的趋势）
                if abs(up_trendline_result['slope']) > abs(down_trendline_result['slope']):
                    return up_trendline_result
                else:
                    return down_trendline_result
            elif up_trendline_result:
                return up_trendline_result
            elif down_trendline_result:
                return down_trendline_result
            else:
                return {
                    'trendline_exists': False,
                    'trend_direction': None,
                    'is_broken': False,
                    'score_penalty': 0,
                    'notes': f'{timeframe}无明确趋势线'
                }
        
        except Exception as e:
            logger.error(f"❌ 趋势线分析失败: {e}")
            return {
                'trendline_exists': False,
                'trend_direction': None,
                'is_broken': False,
                'score_penalty': 0,
                'notes': f'分析失败: {e}'
            }
    
    @staticmethod
    def _find_swing_lows(klines: List, lookback: int = 3) -> List[Dict]:
        """
        找摆动低点
        
        定义：某根K线的低点低于前后各lookback根K线的低点
        
        Returns:
            [{'index': int, 'price': float}, ...]
        """
        swing_lows = []
        
        def get_low(k):
            if isinstance(k, dict):
                return float(k.get('low', 0))
            elif isinstance(k, (list, tuple)) and len(k) > 3:
                return float(k[3])
            return 0
        
        lows = [get_low(k) for k in klines]
        
        for i in range(lookback, len(lows) - lookback):
            current_low = lows[i]
            
            # 检查是否是局部最低点
            is_swing_low = True
            for j in range(i - lookback, i + lookback + 1):
                if j != i and lows[j] <= current_low:
                    is_swing_low = False
                    break
            
            if is_swing_low and current_low > 0:
                swing_lows.append({
                    'index': i,
                    'price': current_low
                })
        
        return swing_lows
    
    @staticmethod
    def _find_swing_highs(klines: List, lookback: int = 3) -> List[Dict]:
        """找摆动高点"""
        swing_highs = []
        
        def get_high(k):
            if isinstance(k, dict):
                return float(k.get('high', 0))
            elif isinstance(k, (list, tuple)) and len(k) > 2:
                return float(k[2])
            return 0
        
        highs = [get_high(k) for k in klines]
        
        for i in range(3, len(highs) - 3):
            current_high = highs[i]
            
            is_swing_high = True
            for j in range(i - lookback, i + lookback + 1):
                if j != i and highs[j] >= current_high:
                    is_swing_high = False
                    break
            
            if is_swing_high and current_high > 0:
                swing_highs.append({
                    'index': i,
                    'price': current_high
                })
        
        return swing_highs
    
    @staticmethod
    def _fit_trendline(
        swing_points: List[Dict],
        current_price: float,
        direction: str,
        timeframe: str
    ) -> Dict[str, Any]:
        """
        拟合趋势线并检测突破
        
        Args:
            swing_points: 摆动点列表 [{'index': int, 'price': float}, ...]
            current_price: 当前价格
            direction: 'up' or 'down'
            timeframe: 时间周期
        
        Returns:
            趋势线分析结果
        """
        if len(swing_points) < 3:
            return {
                'trendline_exists': False,
                'trend_direction': None,
                'is_broken': False,
                'score_penalty': 0,
                'notes': '摆动点不足'
            }
        
        # 使用最近3-5个摆动点（不要用太多，避免过拟合）
        recent_points = swing_points[-min(5, len(swing_points)):]
        
        # 线性回归拟合
        indices = np.array([p['index'] for p in recent_points])
        prices = np.array([p['price'] for p in recent_points])
        
        # 计算斜率和截距
        slope, intercept = np.polyfit(indices, prices, 1)
        
        # 预测当前趋势线价格（最后一个点的index + 剩余K线数）
        last_index = recent_points[-1]['index']
        current_index = len(swing_points) + (len(swing_points) - 1 - last_index)
        trendline_price = slope * current_index + intercept
        
        # 检测突破
        is_broken = False
        break_distance = 0
        score_penalty = 0
        
        if direction == 'up':
            # 上升趋势线：价格跌破线 = 突破
            if current_price < trendline_price:
                break_distance = (trendline_price - current_price) / trendline_price
                
                # Rayner标准：突破>0.5%才算真突破
                if break_distance > 0.005:
                    is_broken = True
                    # 刚突破（距离<2%）扣分更多
                    if break_distance < 0.02:
                        score_penalty = PriceActionAnalyzer.TRENDLINE_BREAK_PENALTY
                    else:
                        score_penalty = 15  # 已突破较久，扣分减少
        
        else:  # direction == 'down'
            # 下降趋势线：价格突破线 = 突破
            if current_price > trendline_price:
                break_distance = (current_price - trendline_price) / trendline_price
                
                if break_distance > 0.005:
                    is_broken = True
                    if break_distance < 0.02:
                        score_penalty = PriceActionAnalyzer.TRENDLINE_BREAK_PENALTY
                    else:
                        score_penalty = 15
        
        # 计算斜率角度（度）
        slope_angle = np.arctan(slope) * 180 / np.pi if slope != 0 else 0
        
        # 生成说明
        if is_broken:
            notes = f"⚠️ {timeframe}{direction}趋势线被突破@${trendline_price:.2f}（当前${current_price:.2f}，突破{break_distance*100:.1f}%）"
        else:
            notes = f"✅ {timeframe}{direction}趋势线完好@${trendline_price:.2f}（{len(recent_points)}个触碰点）"
        
        return {
            'trendline_exists': True,
            'trend_direction': direction,
            'trendline_price': trendline_price,
            'is_broken': is_broken,
            'break_distance': break_distance,
            'score_penalty': score_penalty,
            'slope': slope_angle,
            'touches': len(recent_points),
            'notes': notes
        }
    
    # ═══════════════════════════════════════════════════════════
    # 综合分析（整合所有PA信号）
    # ═══════════════════════════════════════════════════════════
    
    @staticmethod
    def comprehensive_analysis(
        klines_5m: List,
        klines_1h: List,
        current_price: float,
        trend_direction: str = None,
        market_position: float = 0.5,  # 🔥 新增：市场位置参数
        recent_5m_change: float = 0.0,  # 🔥 新增：5m变化率参数
        multi_tf_trends: Dict[str, str] = None  # 🔥 新增：多周期趋势
    ) -> Dict[str, Any]:
        """
        综合Price Action分析（改进版：趋势过滤）
        
        整合：
        - 5m Pin Bar（必须符合趋势）
        - 5m Engulfing（反转确认）
        - 1h 趋势线（趋势完整性）
        
        Returns:
            {
                'pin_bar': {...},
                'engulfing': {...},
                'trendline': {...},
                'pa_score': 0-50,  # PA总评分
                'pa_confidence_modifier': -0.25 to +0.25,  # 置信度调整
                'summary': str
            }
        """
        try:
            # 🔥 获取多周期趋势（如果没有提供，则简单判断）
            if multi_tf_trends is None:
                multi_tf_trends = {
                    'h1': 'ranging',
                    'm15': 'ranging',
                    'm5': 'ranging'
                }
                # 简单趋势判断
                if len(klines_5m) >= 20:
                    closes_5m = [float(k[4] if isinstance(k, (list, tuple)) else k.get('close', 0)) for k in klines_5m[-20:]]
                    if closes_5m[-1] > closes_5m[0] * 1.01:
                        multi_tf_trends['m5'] = 'bullish'
                    elif closes_5m[-1] < closes_5m[0] * 0.99:
                        multi_tf_trends['m5'] = 'bearish'
            # 🔥🔥🔥 重要修改：优先分析已收盘的Pin Bar
            pin_bar = {'is_pin_bar': False, 'score_boost': 0}
            forming_pin_bar = {'is_pin_bar': False}  # 正在形成的Pin Bar
            
            # 1. 先检测已收盘的Pin Bar（倒数第二根）
            if len(klines_5m) >= 2:
                # 检查最后一根K线是否已收盘
                last_kline = klines_5m[-1]
                is_last_confirmed = True  # 默认认为已收盘
                
                # 如果K线有confirm字段，使用它判断
                if isinstance(last_kline, dict) and 'confirm' in last_kline:
                    is_last_confirmed = (last_kline.get('confirm') == '1')
                
                if not is_last_confirmed and len(klines_5m) >= 2:
                    # 最后一根未收盘，分析倒数第二根（已确认）
                    pin_bar = PriceActionAnalyzer.detect_pin_bar_contextual(
                        klines_5m[-2],  # 倒数第二根
                        market_position=market_position,
                        recent_5m_change=recent_5m_change
                    )
                    # 也检测当前正在形成的Pin Bar（仅供参考）
                    forming_pin_bar = PriceActionAnalyzer.detect_pin_bar_contextual(
                        klines_5m[-1],
                        market_position=market_position,
                        recent_5m_change=recent_5m_change
                    )
                else:
                    # 最后一根已收盘，直接分析它
                    pin_bar = PriceActionAnalyzer.detect_pin_bar_contextual(
                        klines_5m[-1],
                        market_position=market_position,
                        recent_5m_change=recent_5m_change
                    )
            elif len(klines_5m) >= 1:
                # 只有一根K线，直接分析（风险较高）
                pin_bar = PriceActionAnalyzer.detect_pin_bar_contextual(
                    klines_5m[-1],
                    market_position=market_position,
                    recent_5m_change=recent_5m_change
                )
            
            # 🔥🔥🔥 关键改进：Pin Bar必须符合趋势才有效
            if pin_bar['is_pin_bar']:
                pin_type = pin_bar.get('type')
                m15_trend = multi_tf_trends.get('m15', 'ranging')
                m5_trend = multi_tf_trends.get('m5', 'ranging')
                
                # 趋势过滤
                if pin_type == 'bullish':
                    # 看涨Pin Bar在下跌趋势中无效（除非在强支撑位）
                    if m15_trend == 'bearish' and m5_trend == 'bearish':
                        if market_position > 30:  # 不在底部
                            logger.warning(f"⚠️ 看涨Pin Bar被趋势过滤（15M和5M都在下跌）")
                            pin_bar['is_pin_bar'] = False
                            pin_bar['score_boost'] = 0
                            pin_bar['filtered'] = True
                            pin_bar['filter_reason'] = '逆势Pin Bar（下跌趋势）'
                elif pin_type == 'bearish':
                    # 看跌Pin Bar在上涨趋势中无效（除非在强阻力位）
                    if m15_trend == 'bullish' and m5_trend == 'bullish':
                        if market_position < 70:  # 不在顶部
                            logger.warning(f"⚠️ 看跌Pin Bar被趋势过滤（15M和5M都在上涨）")
                            pin_bar['is_pin_bar'] = False
                            pin_bar['score_boost'] = 0
                            pin_bar['filtered'] = True
                            pin_bar['filter_reason'] = '逆势Pin Bar（上涨趋势）'
            
            # 如果有正在形成的同方向Pin Bar，可以加分
            if (pin_bar.get('is_pin_bar') and forming_pin_bar.get('is_pin_bar') and 
                pin_bar.get('type') == forming_pin_bar.get('type')):
                pin_bar['score_boost'] += 5  # 双Pin Bar形成中，额外加5分
                pin_bar['notes'] = pin_bar.get('notes', '') + ' + 正在形成第二根'
            
            # 2. Engulfing检测（5m最后两根）
            engulfing = {'is_engulfing': False, 'score_boost': 0}
            if len(klines_5m) >= 2:
                engulfing = PriceActionAnalyzer.detect_engulfing(
                    klines_5m[-1], klines_5m[-2])
            
            # 3. 趋势线分析（1h）
            trendline = {'trendline_exists': False, 'is_broken': False, 'score_penalty': 0}
            if len(klines_1h) >= 20:
                trendline = PriceActionAnalyzer.analyze_trendline(
                    klines_1h, current_price, '1h')
            
            # 计算PA总评分
            pa_score = 0
            
            # Pin Bar加分
            if pin_bar['is_pin_bar']:
                pa_score += pin_bar['score_boost']
            
            # Engulfing加分
            if engulfing['is_engulfing']:
                pa_score += engulfing['score_boost']
            
            # 趋势线扣分
            if trendline['is_broken']:
                pa_score -= trendline['score_penalty']
            
            # 🔥 方向一致性检查（重要！）
            direction_aligned = True
            alignment_note = ""
            
            if trend_direction:
                # 检查PA形态是否与趋势方向一致
                if trend_direction == 'long':
                    if pin_bar.get('type') == 'bearish':
                        direction_aligned = False
                        alignment_note = "⚠️ Pin Bar方向冲突（趋势看涨但Pin Bar看跌）"
                    if engulfing.get('type') == 'bearish':
                        direction_aligned = False
                        alignment_note = "⚠️ 吞没方向冲突（趋势看涨但吞没看跌）"
                
                elif trend_direction == 'short':
                    if pin_bar.get('type') == 'bullish':
                        direction_aligned = False
                        alignment_note = "⚠️ Pin Bar方向冲突（趋势看跌但Pin Bar看涨）"
                    if engulfing.get('type') == 'bullish':
                        direction_aligned = False
                        alignment_note = "⚠️ 吞没方向冲突（趋势看跌但吞没看涨）"
            
            # 如果方向冲突，大幅降低评分
            if not direction_aligned:
                pa_score -= 30
                logger.warning(f"⚠️ PA方向冲突: {alignment_note}")
            
            # 转换为置信度调整（-0.25 to +0.25）
            pa_confidence_modifier = pa_score / 200.0  # 50分 = +0.25
            pa_confidence_modifier = max(-0.25, min(0.25, pa_confidence_modifier))
            
            # 生成摘要
            summary_parts = []
            
            if pin_bar['is_pin_bar']:
                summary_parts.append(f"Pin Bar{pin_bar['type']}({pin_bar['quality']}, +{pin_bar['score_boost']}分)")
            
            if engulfing['is_engulfing']:
                summary_parts.append(f"吞没{engulfing['type']}({engulfing['quality']}, +{engulfing['score_boost']}分)")
            
            if trendline['is_broken']:
                summary_parts.append(f"趋势线突破(-{trendline['score_penalty']}分)")
            elif trendline['trendline_exists']:
                summary_parts.append(f"趋势线完好(0分)")
            
            if not direction_aligned:
                summary_parts.append(alignment_note)
            
            summary = " | ".join(summary_parts) if summary_parts else "无Price Action信号"
            
            logger.info(f"📊 PA综合分析: {summary} | 总分={pa_score}, 置信度调整={pa_confidence_modifier:+.2f}")
            
            return {
                'pin_bar': pin_bar,
                'engulfing': engulfing,
                'trendline': trendline,
                'pa_score': pa_score,
                'pa_confidence_modifier': pa_confidence_modifier,
                'direction_aligned': direction_aligned,
                'summary': summary
            }
        
        except Exception as e:
            logger.error(f"❌ PA综合分析失败: {e}")
            return {
                'pin_bar': PriceActionAnalyzer._empty_pin_bar_result(),
                'engulfing': PriceActionAnalyzer._empty_engulfing_result(),
                'trendline': {'trendline_exists': False, 'is_broken': False, 'score_penalty': 0},
                'pa_score': 0,
                'pa_confidence_modifier': 0,
                'direction_aligned': True,
                'summary': 'PA分析失败'
            }
    
    # ═══════════════════════════════════════════════════════════
    # Wedge形态检测（图表策略核心）
    # ═══════════════════════════════════════════════════════════
    
    @staticmethod
    def detect_wedge(klines_15m: List) -> Dict[str, Any]:
        """
        Wedge形态检测（图表策略高频使用）
        
        检测两种：
        1. 上升楔形（Rising Wedge）- 看跌反转
        2. 下降楔形（Falling Wedge）- 看涨反转
        
        Returns:
            {
                'has_wedge': bool,
                'type': 'rising'/'falling'/None,
                'breakout': bool,
                'direction': 'up'/'down'/None,
                'score_boost': 0-30,
                'notes': str
            }
        """
        try:
            if len(klines_15m) < 15:
                return {'has_wedge': False, 'score_boost': 0, 'notes': '数据不足'}
            
            recent = klines_15m[-15:]
            
            # 提取高低点
            highs = []
            lows = []
            for k in recent:
                if isinstance(k, dict):
                    highs.append(float(k.get('high', 0)))
                    lows.append(float(k.get('low', 0)))
                elif isinstance(k, (list, tuple)) and len(k) > 4:
                    highs.append(float(k[2]))
                    lows.append(float(k[3]))
            
            if not highs or not lows:
                return {'has_wedge': False, 'score_boost': 0, 'notes': '数据无效'}
            
            # 分段：前10根和后5根
            early_highs = highs[:10]
            late_highs = highs[10:]
            early_lows = lows[:10]
            late_lows = lows[10:]
            
            # 计算波动幅度
            early_range = max(early_highs) - min(early_lows)
            late_range = max(late_highs) - min(late_lows)
            
            # Wedge特征：波动收窄（收敛）
            if late_range < early_range * 0.65:  # 后段明显收窄
                # 判断倾斜方向
                early_avg_high = sum(early_highs) / len(early_highs)
                late_avg_high = sum(late_highs) / len(late_highs)
                early_avg_low = sum(early_lows) / len(early_lows)
                late_avg_low = sum(late_lows) / len(late_lows)
                
                # 上升楔形：整体向上，但收窄
                if late_avg_high > early_avg_high and late_avg_low > early_avg_low:
                    # 检测向下突破
                    current_low = recent[-1].get('low', 0) if isinstance(recent[-1], dict) else recent[-1][3]
                    wedge_support = min(late_lows)
                    
                    if current_low < wedge_support * 0.995:  # 突破下沿
                        return {
                            'has_wedge': True,
                            'type': 'rising',
                            'breakout': True,
                            'direction': 'down',
                            'score_boost': 30,
                            'notes': '上升楔形突破（看跌）'
                        }
                    else:
                        return {
                            'has_wedge': True,
                            'type': 'rising',
                            'breakout': False,
                            'score_boost': 0,
                            'notes': '上升楔形形成中'
                        }
                
                # 下降楔形：整体向下，但收窄
                elif late_avg_high < early_avg_high and late_avg_low < early_avg_low:
                    # 检测向上突破
                    current_high = recent[-1].get('high', 0) if isinstance(recent[-1], dict) else recent[-1][2]
                    wedge_resistance = max(late_highs)
                    
                    if current_high > wedge_resistance * 1.005:  # 突破上沿
                        return {
                            'has_wedge': True,
                            'type': 'falling',
                            'breakout': True,
                            'direction': 'up',
                            'score_boost': 30,
                            'notes': '下降楔形突破（看涨）'
                        }
                    else:
                        return {
                            'has_wedge': True,
                            'type': 'falling',
                            'breakout': False,
                            'score_boost': 0,
                            'notes': '下降楔形形成中'
                        }
            
            return {'has_wedge': False, 'score_boost': 0, 'notes': '无楔形形态'}
        
        except Exception as e:
            logger.error(f"❌ Wedge检测失败: {e}")
            return {'has_wedge': False, 'score_boost': 0, 'notes': '检测失败'}
    
    # ═══════════════════════════════════════════════════════════
    # 辅助函数
    # ═══════════════════════════════════════════════════════════
    
    @staticmethod
    def calculate_20ma(klines: List) -> float:
        """
        计算20周期移动平均线（Rayner Teo常用）
        
        Args:
            klines: K线数据（至少20根）
        
        Returns:
            20MA价格
        """
        if len(klines) < 20:
            return 0
        
        def get_close(k):
            if isinstance(k, dict):
                return float(k.get('close', 0))
            elif isinstance(k, (list, tuple)) and len(k) > 4:
                return float(k[4])
            return 0
        
        closes = [get_close(k) for k in klines[-20:]]
        closes = [c for c in closes if c > 0]
        
        if len(closes) < 20:
            return 0
        
        return sum(closes) / len(closes)
    
    @staticmethod
    def analyze_20ma_pullback(
        klines: List,
        current_price: float,
        timeframe: str = '15m'
    ) -> Dict[str, Any]:
        """
        20MA回调分析（Rayner Teo核心策略）
        
        逻辑：
        - 价格在20MA上方 = 上升趋势
        - 价格回调到20MA附近（0.5%内）= 入场机会
        
        Returns:
            {
                'ma20': float,
                'distance_pct': float,
                'trend': 'bullish'/'bearish',
                'is_pullback': bool,  # 是否在回调位置
                'score_boost': 0-15,
                'notes': str
            }
        """
        try:
            ma20 = PriceActionAnalyzer.calculate_20ma(klines)
            
            if ma20 == 0:
                return {
                    'ma20': 0,
                    'distance_pct': 0,
                    'trend': None,
                    'is_pullback': False,
                    'score_boost': 0,
                    'notes': f'{timeframe}数据不足（需20根）'
                }
            
            # 判断趋势
            trend = 'bullish' if current_price > ma20 else 'bearish'
            
            # 计算距离
            distance_pct = abs(current_price - ma20) / ma20
            
            # 判断是否是回调位置（Rayner标准：0.5%以内）
            is_pullback = distance_pct < 0.005
            
            score_boost = 0
            if is_pullback:
                # 越接近MA，加分越多
                score_boost = int(15 * (1 - distance_pct / 0.005))
            
            notes = f"{timeframe}-20MA@${ma20:.2f}, 距离{distance_pct*100:.2f}%, {trend}趋势"
            if is_pullback:
                notes += f", ✅回调位置(+{score_boost}分)"
            
            return {
                'ma20': ma20,
                'distance_pct': distance_pct,
                'trend': trend,
                'is_pullback': is_pullback,
                'score_boost': score_boost,
                'notes': notes
            }
        
        except Exception as e:
            logger.error(f"❌ 20MA分析失败: {e}")
            return {
                'ma20': 0,
                'distance_pct': 0,
                'trend': None,
                'is_pullback': False,
                'score_boost': 0,
                'notes': f'分析失败: {e}'
            }
    
    # ═══════════════════════════════════════════════════════════
    # Inside Bar / Outside Bar / Fakey Pattern 检测
    # ═══════════════════════════════════════════════════════════
    
    @staticmethod
    def detect_inside_bar(klines: List, lookback: int = 10) -> Optional[Dict[str, Any]]:
        """
        检测Inside Bar（内包K线）- 支持Coiling（多个Inside Bar）
        
        定义（Nial Fuller标准）：
        - 子K线的高点 < 母K线（Mother Bar）的高点
        - 子K线的低点 > 母K线（Mother Bar）的低点
        - 子K线完全包含在母K线内
        - 可以有多个Inside Bar在同一个Mother Bar内（Coiling）
        
        Returns:
            {
                'is_inside_bar': bool,
                'mother_index': int,
                'inside_bars': List[Dict],  # 所有Inside Bar的索引
                'coiling_count': int,  # Coiling数量（2-4个）
                'breakout_direction': 'up'/'down'/None,
                'breakout_confirmed': bool,
                'quality': 'excellent'/'good'/'weak',
                'coiling_strength': 'strong'/'medium'/'weak',
                'grade': 'A+'/'A'/'B'/'C',  # 评级（但AI要知道这不是唯一标准）
                'score_boost': 0-25,
                'notes': str
            }
        """
        try:
            if len(klines) < 3:
                return None
            
            # 提取OHLC
            def extract_ohlc(k):
                if isinstance(k, dict):
                    return {
                        'open': float(k.get('open', 0)),
                        'high': float(k.get('high', 0)),
                        'low': float(k.get('low', 0)),
                        'close': float(k.get('close', 0))
                    }
                elif isinstance(k, (list, tuple)) and len(k) > 4:
                    return {
                        'open': float(k[1]),
                        'high': float(k[2]),
                        'low': float(k[3]),
                        'close': float(k[4])
                    }
                return {'open': 0, 'high': 0, 'low': 0, 'close': 0}
            
            # 从后往前查找（找最近的Inside Bar）
            for i in range(len(klines) - 1, 1, -1):
                mother = extract_ohlc(klines[i-1])
                child = extract_ohlc(klines[i])
                
                if mother['high'] == 0 or mother['low'] == 0:
                    continue
                
                # 检查是否是Inside Bar
                if (child['high'] < mother['high'] and 
                    child['low'] > mother['low']):
                    
                    # 找到第一个Inside Bar，继续查找Coiling
                    inside_bars = [i]
                    mother_idx = i - 1
                    
                    # 记录相对于传入数组的索引（用于图表标注）
                    relative_mother_idx = mother_idx
                    relative_inside_bars = inside_bars
                    
                    # 查找后续Inside Bar（Coiling）
                    j = i + 1
                    while j < len(klines):
                        next_bar = extract_ohlc(klines[j])
                        if (next_bar['high'] < mother['high'] and 
                            next_bar['low'] > mother['low']):
                            inside_bars.append(j)
                            j += 1
                        else:
                            break
                    
                    coiling_count = len(inside_bars)
                    
                    # 检查突破方向
                    breakout_direction = None
                    breakout_confirmed = False
                    if j < len(klines):
                        breakout_bar = extract_ohlc(klines[j])
                        if breakout_bar['high'] > mother['high']:
                            breakout_direction = 'up'
                            breakout_confirmed = True
                        elif breakout_bar['low'] < mother['low']:
                            breakout_direction = 'down'
                            breakout_confirmed = True
                    
                    # 质量评级
                    mother_range = mother['high'] - mother['low']
                    child_range = child['high'] - child['low']
                    child_position = (child['close'] - mother['low']) / mother_range if mother_range > 0 else 0.5
                    
                    quality = 'weak'
                    coiling_strength = 'weak'
                    grade = 'C'
                    score_boost = 5
                    
                    # Coiling越多，质量越高
                    if coiling_count >= 3:
                        coiling_strength = 'strong'
                        quality = 'excellent'
                        grade = 'A+'
                        score_boost = 25
                    elif coiling_count == 2:
                        coiling_strength = 'medium'
                        quality = 'good'
                        grade = 'A'
                        score_boost = 15
                    else:
                        # 单个Inside Bar，根据位置和质量评级
                        if child_position < 0.3 or child_position > 0.7:
                            quality = 'good'
                            grade = 'B'
                            score_boost = 10
                    
                    notes = f"Inside Bar (Coiling={coiling_count}, Grade={grade})"
                    if breakout_confirmed:
                        notes += f", {breakout_direction.upper()} breakout"
                    
                    return {
                        'is_inside_bar': True,
                        'mother_index': relative_mother_idx,  # 相对于传入数组的索引
                        'inside_bars': relative_inside_bars,  # 相对于传入数组的索引
                        'coiling_count': coiling_count,
                        'breakout_direction': breakout_direction,
                        'breakout_confirmed': breakout_confirmed,
                        'quality': quality,
                        'coiling_strength': coiling_strength,
                        'grade': grade,
                        'score_boost': score_boost,
                        'mother_high': mother['high'],
                        'mother_low': mother['low'],
                        'notes': notes
                    }
            
            return None
            
        except Exception as e:
            logger.error(f"❌ Inside Bar检测失败: {e}")
            return None
    
    @staticmethod
    def detect_outside_bar(klines: List) -> Optional[Dict[str, Any]]:
        """
        检测Outside Bar（外包K线）
        
        定义：
        - 子K线的高点 > 母K线的高点
        - 子K线的低点 < 母K线的低点
        - 子K线完全包含母K线
        
        Returns:
            {
                'is_outside_bar': bool,
                'mother_index': int,
                'child_index': int,
                'direction': 'bullish'/'bearish'/None,
                'needs_confirmation': bool,
                'quality': 'excellent'/'good'/'weak',
                'grade': 'A+'/'A'/'B'/'C',
                'score_boost': 0-15,
                'notes': str
            }
        """
        try:
            if len(klines) < 2:
                return None
            
            def extract_ohlc(k):
                if isinstance(k, dict):
                    return {
                        'open': float(k.get('open', 0)),
                        'high': float(k.get('high', 0)),
                        'low': float(k.get('low', 0)),
                        'close': float(k.get('close', 0))
                    }
                elif isinstance(k, (list, tuple)) and len(k) > 4:
                    return {
                        'open': float(k[1]),
                        'high': float(k[2]),
                        'low': float(k[3]),
                        'close': float(k[4])
                    }
                return {'open': 0, 'high': 0, 'low': 0, 'close': 0}
            
            # 检查最后两根K线
            mother = extract_ohlc(klines[-2])
            child = extract_ohlc(klines[-1])
            
            if mother['high'] == 0 or mother['low'] == 0:
                return None
            
            # 检查是否是Outside Bar
            if (child['high'] > mother['high'] and 
                child['low'] < mother['low']):
                
                # 判断方向
                direction = 'bullish' if child['close'] > child['open'] else 'bearish'
                
                # 质量评级
                mother_range = mother['high'] - mother['low']
                child_range = child['high'] - child['low']
                expansion_ratio = child_range / mother_range if mother_range > 0 else 1.0
                
                quality = 'weak'
                grade = 'C'
                score_boost = 5
                
                if expansion_ratio > 1.5:
                    quality = 'excellent'
                    grade = 'A+'
                    score_boost = 15
                elif expansion_ratio > 1.2:
                    quality = 'good'
                    grade = 'A'
                    score_boost = 10
                
                return {
                    'is_outside_bar': True,
                    'mother_index': len(klines) - 2,
                    'child_index': len(klines) - 1,
                    'direction': direction,
                    'needs_confirmation': True,
                    'quality': quality,
                    'grade': grade,
                    'score_boost': score_boost,
                    'notes': f"Outside Bar ({direction}, Grade={grade})"
                }
            
            return None
            
        except Exception as e:
            logger.error(f"❌ Outside Bar检测失败: {e}")
            return None
    
    @staticmethod
    def detect_fakey_pattern(klines: List, lookback: int = 8) -> Optional[Dict[str, Any]]:
        """
        检测Fakey Pattern（假突破模式）
        
        定义：
        1. 先有Inside Bar（或Coiling）
        2. 价格突破Inside Bar（假突破）
        3. 立即反转，回到Inside Bar内
        4. 然后反向突破（真突破）
        
        Returns:
            {
                'has_fakey': bool,
                'type': 'bullish'/'bearish',
                'inside_bar': {...},
                'fake_breakout': {...},
                'real_breakout': {...},
                'quality': 'excellent'/'good'/'weak',
                'grade': 'A+'/'A'/'B'/'C',
                'score_boost': 0-30,
                'notes': str
            }
        """
        try:
            if len(klines) < 6:
                return None
            
            # 先检测Inside Bar
            inside_bar = PriceActionAnalyzer.detect_inside_bar(klines[-lookback:])
            
            if not inside_bar or not inside_bar['is_inside_bar']:
                return None
            
            # 检查是否有假突破和真突破
            mother_high = inside_bar['mother_high']
            mother_low = inside_bar['mother_low']
            
            def extract_ohlc(k):
                if isinstance(k, dict):
                    return {
                        'high': float(k.get('high', 0)),
                        'low': float(k.get('low', 0)),
                        'close': float(k.get('close', 0))
                    }
                elif isinstance(k, (list, tuple)) and len(k) > 4:
                    return {
                        'high': float(k[2]),
                        'low': float(k[3]),
                        'close': float(k[4])
                    }
                return {'high': 0, 'low': 0, 'close': 0}
            
            # 查找假突破和真突破
            fake_breakout_idx = None
            real_breakout_idx = None
            fake_direction = None
            real_direction = None
            
            last_inside_idx = inside_bar['inside_bars'][-1]
            
            # 查找假突破（突破后立即回到Inside Bar内）
            for i in range(last_inside_idx + 1, min(len(klines), last_inside_idx + 4)):
                bar = extract_ohlc(klines[i])
                
                # 假向上突破
                if bar['high'] > mother_high and bar['close'] < mother_high:
                    fake_breakout_idx = i
                    fake_direction = 'up'
                    break
                # 假向下突破
                elif bar['low'] < mother_low and bar['close'] > mother_low:
                    fake_breakout_idx = i
                    fake_direction = 'down'
                    break
            
            if fake_breakout_idx is None:
                return None
            
            # 查找真突破（反向突破）
            for i in range(fake_breakout_idx + 1, min(len(klines), fake_breakout_idx + 4)):
                bar = extract_ohlc(klines[i])
                
                # 真向下突破（假向上突破后）
                if fake_direction == 'up' and bar['close'] < mother_low:
                    real_breakout_idx = i
                    real_direction = 'down'
                    break
                # 真向上突破（假向下突破后）
                elif fake_direction == 'down' and bar['close'] > mother_high:
                    real_breakout_idx = i
                    real_direction = 'up'
                    break
            
            if real_breakout_idx is None:
                return None
            
            # 质量评级
            quality = 'excellent'
            grade = 'A+'
            score_boost = 30
            
            if inside_bar['coiling_count'] >= 3:
                quality = 'excellent'
                grade = 'A+'
            elif inside_bar['coiling_count'] == 2:
                quality = 'good'
                grade = 'A'
                score_boost = 25
            else:
                quality = 'good'
                grade = 'B'
                score_boost = 20
            
            return {
                'has_fakey': True,
                'type': 'bullish' if real_direction == 'up' else 'bearish',
                'inside_bar': inside_bar,
                'fake_breakout': {
                    'index': fake_breakout_idx,
                    'direction': fake_direction
                },
                'real_breakout': {
                    'index': real_breakout_idx,
                    'direction': real_direction
                },
                'quality': quality,
                'grade': grade,
                'score_boost': score_boost,
                'notes': f"Fakey Pattern ({real_direction} breakout, Grade={grade})"
            }
            
        except Exception as e:
            logger.error(f"❌ Fakey Pattern检测失败: {e}")
            return None

