"""
Smart Money Concepts (SMC) 分析器
完整实现ICT（Inner Circle Trader）策略

核心概念：
1. Market Structure（市场结构）- BOS/CHoCH/Higher Highs/Lower Lows
2. Order Blocks（订单块）- 机构大单区域
3. Fair Value Gaps（FVG）- 公允价值缺口
4. Liquidity（流动性）- 流动性扫荡
5. Premium/Discount（溢价/折价）- 斐波那契区域

针对0-4小时短线交易优化
"""

import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime
from loguru import logger
import pandas as pd


def parse_timestamp(timestamp) -> str:
    """
    统一处理时间戳格式（可能是pandas Timestamp对象、毫秒时间戳或秒时间戳）
    
    Args:
        timestamp: 时间戳（pandas.Timestamp对象、int或float）
    
    Returns:
        ISO格式时间字符串
    """
    try:
        # 如果是pandas Timestamp或datetime对象，直接转换
        if hasattr(timestamp, 'isoformat'):
            return timestamp.isoformat()
        # 如果是数字，判断是毫秒还是秒
        elif isinstance(timestamp, (int, float)):
            # 大于1e10认为是毫秒时间戳
            if timestamp > 1e10:
                return datetime.fromtimestamp(timestamp / 1000).isoformat()
            else:
                return datetime.fromtimestamp(timestamp).isoformat()
        else:
            return str(timestamp)
    except Exception as e:
        logger.warning(f"时间戳解析失败: {timestamp}, 错误: {e}")
        return str(timestamp)


class MarketStructureAnalyzer:
    """
    市场结构分析器
    
    识别：
    - Swing Highs/Lows（摆动高低点）
    - Market Structure（看涨/看跌/盘整）
    - BOS（Break of Structure）- 趋势延续
    - CHoCH（Change of Character）- 趋势反转
    """
    
    def __init__(self, min_swing_bars: int = 5):
        """
        Args:
            min_swing_bars: 识别Swing Point所需的最小K线数
        """
        self.min_swing_bars = min_swing_bars
    
    def identify_swing_points(self, klines: List) -> Dict[str, List[Dict]]:
        """
        识别Swing High/Low（摆动高低点）
        
        Swing High: 左右至少min_bars根K线的高点都更低
        Swing Low: 左右至少min_bars根K线的低点都更高
        
        Args:
            klines: K线数据 [[timestamp, open, high, low, close, volume], ...]
        
        Returns:
            {
                'swing_highs': [{'index': 45, 'price': 189.50, 'time': ...}, ...],
                'swing_lows': [{'index': 32, 'price': 185.20, 'time': ...}, ...]
            }
        """
        if not klines or len(klines) < self.min_swing_bars * 2 + 1:
            return {'swing_highs': [], 'swing_lows': []}
        
        swing_highs = []
        swing_lows = []
        min_bars = self.min_swing_bars
        
        # 遍历K线，寻找局部高低点
        for i in range(min_bars, len(klines) - min_bars):
            current_high = klines[i][2]  # high
            current_low = klines[i][3]   # low
            
            # 检查是否为Swing High
            is_swing_high = True
            for j in range(i - min_bars, i + min_bars + 1):
                if j != i and klines[j][2] >= current_high:
                    is_swing_high = False
                    break
            
            if is_swing_high:
                swing_highs.append({
                    'index': i,
                    'price': float(current_high),
                    'time': parse_timestamp(klines[i][0])
                })
            
            # 检查是否为Swing Low
            is_swing_low = True
            for j in range(i - min_bars, i + min_bars + 1):
                if j != i and klines[j][3] <= current_low:
                    is_swing_low = False
                    break
            
            if is_swing_low:
                swing_lows.append({
                    'index': i,
                    'price': float(current_low),
                    'time': parse_timestamp(klines[i][0])
                })
        
        logger.debug(f"识别到 {len(swing_highs)} 个Swing Highs, {len(swing_lows)} 个Swing Lows")
        return {
            'swing_highs': swing_highs,
            'swing_lows': swing_lows
        }
    
    def analyze_market_structure(self, swing_highs: List[Dict], swing_lows: List[Dict]) -> Dict[str, Any]:
        """
        分析市场结构（看涨/看跌/盘整）
        
        看涨结构（Higher Highs + Higher Lows）：
        - 每次回调低点 > 上次回调低点
        - 每次反弹高点 > 上次反弹高点
        
        看跌结构（Lower Highs + Lower Lows）：
        - 每次反弹高点 < 上次反弹高点
        - 每次回调低点 < 上次回调低点
        
        Returns:
            {
                'structure': 'bullish'/'bearish'/'ranging',
                'strength': 0.0-1.0,
                'recent_highs': [...],  # 最近3个高点
                'recent_lows': [...],   # 最近3个低点
                'description': '...'
            }
        """
        if len(swing_highs) < 2 or len(swing_lows) < 2:
            return {
                'structure': 'ranging',
                'strength': 0.0,
                'recent_highs': swing_highs[-2:] if swing_highs else [],
                'recent_lows': swing_lows[-2:] if swing_lows else [],
                'description': '数据不足以判断结构',
                'bullish_score': 0.0,  # 修复：添加缺失的字段
                'bearish_score': 0.0   # 修复：添加缺失的字段
            }
        
        # 获取最近的3个高点和低点
        recent_highs = swing_highs[-3:] if len(swing_highs) >= 3 else swing_highs
        recent_lows = swing_lows[-3:] if len(swing_lows) >= 3 else swing_lows
        
        # 判断Higher Highs（看涨）
        higher_highs = 0
        for i in range(1, len(recent_highs)):
            if recent_highs[i]['price'] > recent_highs[i-1]['price']:
                higher_highs += 1
        
        # 判断Higher Lows（看涨）
        higher_lows = 0
        for i in range(1, len(recent_lows)):
            if recent_lows[i]['price'] > recent_lows[i-1]['price']:
                higher_lows += 1
        
        # 判断Lower Highs（看跌）
        lower_highs = 0
        for i in range(1, len(recent_highs)):
            if recent_highs[i]['price'] < recent_highs[i-1]['price']:
                lower_highs += 1
        
        # 判断Lower Lows（看跌）
        lower_lows = 0
        for i in range(1, len(recent_lows)):
            if recent_lows[i]['price'] < recent_lows[i-1]['price']:
                lower_lows += 1
        
        # 计算看涨/看跌评分
        total_checks = len(recent_highs) - 1 + len(recent_lows) - 1
        bullish_score = (higher_highs + higher_lows) / total_checks if total_checks > 0 else 0
        bearish_score = (lower_highs + lower_lows) / total_checks if total_checks > 0 else 0
        
        # 确定结构
        if bullish_score > 0.6:
            structure = 'bullish'
            strength = bullish_score
            description = f'上涨结构（HH+HL）- 强度{bullish_score:.1%}'
        elif bearish_score > 0.6:
            structure = 'bearish'
            strength = bearish_score
            description = f'下跌结构（LH+LL）- 强度{bearish_score:.1%}'
        else:
            structure = 'ranging'
            strength = 1.0 - max(bullish_score, bearish_score)
            description = f'盘整结构 - 无明确趋势'
        
        return {
            'structure': structure,
            'strength': float(strength),
            'recent_highs': recent_highs,
            'recent_lows': recent_lows,
            'description': description,
            'bullish_score': float(bullish_score),
            'bearish_score': float(bearish_score)
        }
    
    def identify_bos(self, current_price: float, swing_highs: List[Dict], swing_lows: List[Dict], 
                     structure: str) -> Dict[str, Any]:
        """
        识别BOS（Break of Structure）- 趋势延续信号
        
        看涨BOS：价格实体突破前高（确认上涨趋势延续）
        看跌BOS：价格实体跌破前低（确认下跌趋势延续）
        
        Returns:
            {
                'bos_detected': True/False,
                'bos_type': 'bullish'/'bearish'/None,
                'broken_level': 189.50,
                'significance': 'high'/'medium'/'low'
            }
        """
        if not swing_highs or not swing_lows:
            return {
                'bos_detected': False,
                'bos_type': None,
                'broken_level': None,
                'significance': None
            }
        
        # 看涨BOS：突破前高
        if structure == 'bullish' and len(swing_highs) >= 2:
            prev_high = swing_highs[-2]['price']
            if current_price > prev_high:
                return {
                    'bos_detected': True,
                    'bos_type': 'bullish',
                    'broken_level': float(prev_high),
                    'significance': 'high' if current_price > prev_high * 1.01 else 'medium'
                }
        
        # 看跌BOS：跌破前低
        if structure == 'bearish' and len(swing_lows) >= 2:
            prev_low = swing_lows[-2]['price']
            if current_price < prev_low:
                return {
                    'bos_detected': True,
                    'bos_type': 'bearish',
                    'broken_level': float(prev_low),
                    'significance': 'high' if current_price < prev_low * 0.99 else 'medium'
                }
        
        return {
            'bos_detected': False,
            'bos_type': None,
            'broken_level': None,
            'significance': None
        }
    
    def identify_choch(self, current_price: float, swing_highs: List[Dict], swing_lows: List[Dict],
                       structure: str) -> Dict[str, Any]:
        """
        识别CHoCH（Change of Character）- 最重要的反转信号
        
        看涨转看跌（卖方失去控制）：下跌趋势中，价格突破最近的前高，形成Higher Low
        看跌转看涨（买方失去控制）：上涨趋势中，价格跌破最近的前低，形成Lower High
        
        Returns:
            {
                'choch_detected': True/False,
                'choch_type': 'bullish_to_bearish'/'bearish_to_bullish'/None,
                'broken_level': 186.00,
                'confidence': 0.8
            }
        """
        if not swing_highs or not swing_lows:
            return {
                'choch_detected': False,
                'choch_type': None,
                'broken_level': None,
                'confidence': 0
            }
        
        # 看跌转看涨：下跌趋势中突破前高
        if structure == 'bearish' and len(swing_highs) >= 1:
            recent_high = swing_highs[-1]['price']
            if current_price > recent_high:
                breakthrough_pct = (current_price - recent_high) / recent_high
                confidence = min(0.9, 0.5 + breakthrough_pct * 10)  # 突破幅度越大，置信度越高
                return {
                    'choch_detected': True,
                    'choch_type': 'bearish_to_bullish',
                    'broken_level': float(recent_high),
                    'confidence': float(confidence)
                }
        
        # 看涨转看跌：上涨趋势中跌破前低
        if structure == 'bullish' and len(swing_lows) >= 1:
            recent_low = swing_lows[-1]['price']
            if current_price < recent_low:
                breakthrough_pct = (recent_low - current_price) / recent_low
                confidence = min(0.9, 0.5 + breakthrough_pct * 10)
                return {
                    'choch_detected': True,
                    'choch_type': 'bullish_to_bearish',
                    'broken_level': float(recent_low),
                    'confidence': float(confidence)
                }
        
        return {
            'choch_detected': False,
            'choch_type': None,
            'broken_level': None,
            'confidence': 0
        }
    
    def analyze(self, klines: List, current_price: float = None) -> Dict[str, Any]:
        """
        完整市场结构分析
        
        Args:
            klines: K线数据
            current_price: 当前价格（可选，用于BOS/CHoCH检测）
        
        Returns:
            完整的市场结构分析结果
        """
        try:
            # 1. 识别Swing Points
            swing_points = self.identify_swing_points(klines)
            swing_highs = swing_points['swing_highs']
            swing_lows = swing_points['swing_lows']
            
            # 2. 分析市场结构
            structure_analysis = self.analyze_market_structure(swing_highs, swing_lows)
            
            # 3. 检测BOS和CHoCH
            if current_price is None and klines:
                current_price = float(klines[-1][4])  # 使用最后一根K线的收盘价
            
            bos = {'bos_detected': False, 'bos_type': None, 'broken_level': None, 'significance': None}
            choch = {'choch_detected': False, 'choch_type': None, 'broken_level': None, 'confidence': 0}
            
            if current_price:
                bos = self.identify_bos(current_price, swing_highs, swing_lows, structure_analysis['structure'])
                choch = self.identify_choch(current_price, swing_highs, swing_lows, structure_analysis['structure'])
            
            return {
                'swing_highs': swing_highs,
                'swing_lows': swing_lows,
                'structure': structure_analysis['structure'],
                'strength': structure_analysis['strength'],
                'description': structure_analysis['description'],
                'bos': bos,
                'choch': choch,
                'bullish_score': structure_analysis['bullish_score'],
                'bearish_score': structure_analysis['bearish_score']
            }
        
        except Exception as e:
            logger.error(f"Market structure analysis failed: {e}")
            return {
                'swing_highs': [],
                'swing_lows': [],
                'structure': 'unknown',
                'strength': 0,
                'description': f'分析失败: {str(e)}',
                'bos': {'bos_detected': False},
                'choch': {'choch_detected': False},
                'bullish_score': 0.0,  # 修复：添加缺失的字段
                'bearish_score': 0.0   # 修复：添加缺失的字段
            }


class OrderBlockAnalyzer:
    """
    订单块分析器（严格标准）
    
    识别机构大单成交区域：
    - 看涨OB：上涨前最后一根阴线（至少3根强力阳线跟随）
    - 看跌OB：下跌前最后一根阳线（至少3根强力阴线跟随）
    """
    
    def __init__(self, min_subsequent_candles: int = 3, min_move_pct: float = 0.3, strength_thresholds: tuple = None):
        """
        Args:
            min_subsequent_candles: 后续强力K线的最小数量
            min_move_pct: 强力K线的最小涨跌幅（%）
            strength_thresholds: 强度判断阈值 (medium_threshold, strong_threshold)
                                 如果为None，自动根据min_move_pct设置
            
        🔥 调整：将阈值从0.5%降低到0.3%，提高识别率（震荡市涨幅小）
        """
        self.min_subsequent_candles = min_subsequent_candles
        self.min_move_pct = min_move_pct
        
        # 🔥 新增：动态强度判断阈值
        if strength_thresholds is None:
            # 根据min_move_pct自动计算（中等=2x，强=4x）
            self.medium_threshold = min_move_pct * 2.0
            self.strong_threshold = min_move_pct * 4.0
        else:
            self.medium_threshold, self.strong_threshold = strength_thresholds
        
        logger.info(f"📊 OrderBlockAnalyzer初始化：需连续{min_subsequent_candles}根强力K线，涨跌幅阈值={min_move_pct}%，强度阈值=medium>{self.medium_threshold:.2f}%, strong>{self.strong_threshold:.2f}%")
    
    def identify_order_blocks(self, klines: List) -> Dict[str, List[Dict]]:
        """
        识别Order Blocks（严格标准）
        
        看涨OB识别：
        1. 找到强力上涨的起始点
        2. 上涨前最后一根阴线 = OB
        3. 该阴线后至少3根强力阳线（涨幅>0.5%）
        4. OB未被价格回踩过（越干净越好）
        
        Returns:
            {
                'bullish_obs': [{
                    'price_low': 185.50,
                    'price_high': 186.00,
                    'price_50': 185.75,  # 50%位置（最佳入场）
                    'time': '...',
                    'strength': 'strong'/'medium'/'weak',
                    'quality': 'pristine'/'tested',
                    'subsequent_candles': 5,
                    'avg_move': 0.8%
                }, ...],
                'bearish_obs': [...]
            }
        """
        if not klines or len(klines) < self.min_subsequent_candles + 1:
            logger.debug(f"🔍 OB识别：K线数据不足（需要至少{self.min_subsequent_candles + 1}根，实际{len(klines) if klines else 0}根）")
            return {'bullish_obs': [], 'bearish_obs': []}
        
        # 🔥 新增：K线数据质量检查
        try:
            # 检查前3根K线的数据完整性
            for i in range(min(3, len(klines))):
                k = klines[i]
                if not k or len(k) < 6:
                    logger.warning(f"⚠️ K线数据不完整：第{i}根K线长度={len(k) if k else 0}（应为6）")
                    return {'bullish_obs': [], 'bearish_obs': []}
                # 检查价格数据是否有效
                try:
                    o, h, l, c = float(k[1]), float(k[2]), float(k[3]), float(k[4])
                    if o <= 0 or h <= 0 or l <= 0 or c <= 0:
                        logger.warning(f"⚠️ K线数据异常：第{i}根K线价格≤0")
                        return {'bullish_obs': [], 'bearish_obs': []}
                except (ValueError, TypeError) as e:
                    logger.warning(f"⚠️ K线数据格式错误：第{i}根K线无法转换为float - {e}")
                    return {'bullish_obs': [], 'bearish_obs': []}
        except Exception as quality_check_error:
            logger.error(f"⚠️ K线数据质量检查失败: {quality_check_error}")
            return {'bullish_obs': [], 'bearish_obs': []}
        
        bullish_obs = []
        bearish_obs = []
        
        # 🔥 调试统计
        debug_stats = {
            'total_candles': len(klines),
            'checked_candles': 0,
            'potential_bullish_ob': 0,  # 找到阴线
            'bullish_insufficient_subsequent': 0,  # 后续阳线不够
            'bullish_interrupted_by_bearish': 0,  # 被阴线打断
            'potential_bearish_ob': 0,
            'bearish_insufficient_subsequent': 0,
            'bearish_interrupted_by_bullish': 0
        }
        
        # 遍历K线，寻找OB
        for i in range(len(klines) - self.min_subsequent_candles - 1):
            debug_stats['checked_candles'] += 1
            open_price = float(klines[i][1])
            close_price = float(klines[i][4])
            high_price = float(klines[i][2])
            low_price = float(klines[i][3])
            
            # 检查是否为阴线（潜在看涨OB）
            if close_price < open_price:
                debug_stats['potential_bullish_ob'] += 1
                
                # 检查后续K线是否为强力阳线
                subsequent_bullish = 0
                total_move = 0
                interrupted = False
                
                for j in range(i + 1, min(i + 1 + self.min_subsequent_candles + 5, len(klines))):
                    next_open = float(klines[j][1])
                    next_close = float(klines[j][4])
                    move_pct = (next_close - next_open) / next_open * 100
                    
                    if move_pct > self.min_move_pct:
                        subsequent_bullish += 1
                        total_move += move_pct
                    
                    # 🔥 修复：只在出现阴线时停止计数（移除subsequent_bullish >= min的条件）
                    if move_pct < 0:
                        interrupted = True
                        break
                
                # 🔥 调试统计
                if subsequent_bullish < self.min_subsequent_candles:
                    if interrupted:
                        debug_stats['bullish_interrupted_by_bearish'] += 1
                    else:
                        debug_stats['bullish_insufficient_subsequent'] += 1
                
                # 如果满足条件，记录为看涨OB
                if subsequent_bullish >= self.min_subsequent_candles:
                    avg_move = total_move / subsequent_bullish if subsequent_bullish > 0 else 0
                    
                    # 检查是否被回测过
                    been_retested = False
                    for j in range(i + 1, len(klines)):
                        if float(klines[j][3]) <= high_price:  # 低点触及OB上沿
                            been_retested = True
                            break
                    
                    # 🔥 判断强度（使用动态阈值）
                    if subsequent_bullish >= 5 and avg_move > self.strong_threshold:
                        strength = 'strong'
                    elif subsequent_bullish >= 3 and avg_move > self.medium_threshold:
                        strength = 'medium'
                    else:
                        strength = 'weak'
                    
                    bullish_obs.append({
                        'price_low': float(low_price),
                        'price_high': float(high_price),
                        'price_50': float((low_price + high_price) / 2),
                        'time': parse_timestamp(klines[i][0]),
                        'strength': strength,
                        'quality': 'pristine' if not been_retested else 'tested',
                        'subsequent_candles': subsequent_bullish,
                        'avg_move': round(avg_move, 2)
                    })
            
            # 检查是否为阳线（潜在看跌OB）
            if close_price > open_price:
                debug_stats['potential_bearish_ob'] += 1
                
                subsequent_bearish = 0
                total_move = 0
                interrupted = False
                
                for j in range(i + 1, min(i + 1 + self.min_subsequent_candles + 5, len(klines))):
                    next_open = float(klines[j][1])
                    next_close = float(klines[j][4])
                    move_pct = abs((next_close - next_open) / next_open * 100)
                    
                    if next_close < next_open and move_pct > self.min_move_pct:
                        subsequent_bearish += 1
                        total_move += move_pct
                    
                    # 🔥 修复：只在出现阳线时停止计数（移除subsequent_bearish >= min的条件）
                    if next_close >= next_open:
                        interrupted = True
                        break
                
                # 🔥 调试统计
                if subsequent_bearish < self.min_subsequent_candles:
                    if interrupted:
                        debug_stats['bearish_interrupted_by_bullish'] += 1
                    else:
                        debug_stats['bearish_insufficient_subsequent'] += 1
                
                if subsequent_bearish >= self.min_subsequent_candles:
                    avg_move = total_move / subsequent_bearish if subsequent_bearish > 0 else 0
                    
                    been_retested = False
                    for j in range(i + 1, len(klines)):
                        if float(klines[j][2]) >= low_price:
                            been_retested = True
                            break
                    
                    # 🔥 判断强度（使用动态阈值）
                    if subsequent_bearish >= 5 and avg_move > self.strong_threshold:
                        strength = 'strong'
                    elif subsequent_bearish >= 3 and avg_move > self.medium_threshold:
                        strength = 'medium'
                    else:
                        strength = 'weak'
                    
                    bearish_obs.append({
                        'price_low': float(low_price),
                        'price_high': float(high_price),
                        'price_50': float((low_price + high_price) / 2),
                        'time': parse_timestamp(klines[i][0]),
                        'strength': strength,
                        'quality': 'pristine' if not been_retested else 'tested',
                        'subsequent_candles': subsequent_bearish,
                        'avg_move': round(avg_move, 2)
                    })
        
        # 只保留最近的5个OB（过多会混淆）
        bullish_obs = bullish_obs[-5:] if len(bullish_obs) > 5 else bullish_obs
        bearish_obs = bearish_obs[-5:] if len(bearish_obs) > 5 else bearish_obs
        
        # 🔥 增强日志：显示OB识别详情和失败原因
        if len(bullish_obs) > 0 or len(bearish_obs) > 0:
            logger.info(f"✅ OB识别成功：{len(bullish_obs)}个看涨OB, {len(bearish_obs)}个看跌OB （K线数={len(klines)}, 阈值={self.min_move_pct}%）")
        else:
            # 🔥 详细诊断：为什么识别失败？
            logger.warning(f"⚠️ OB识别结果为0 （K线数={len(klines)}, 阈值={self.min_move_pct}%, 需连续{self.min_subsequent_candles}根强力K线）")
            logger.debug(f"📊 OB识别诊断：")
            logger.debug(f"  - 检查了{debug_stats['checked_candles']}根K线")
            logger.debug(f"  - 【看涨OB】找到{debug_stats['potential_bullish_ob']}个潜在阴线，但：")
            logger.debug(f"    • {debug_stats['bullish_interrupted_by_bearish']}个被后续阴线打断（震荡市常见）")
            logger.debug(f"    • {debug_stats['bullish_insufficient_subsequent']}个后续阳线不足{self.min_subsequent_candles}根或涨幅<{self.min_move_pct}%")
            logger.debug(f"  - 【看跌OB】找到{debug_stats['potential_bearish_ob']}个潜在阳线，但：")
            logger.debug(f"    • {debug_stats['bearish_interrupted_by_bullish']}个被后续阳线打断（震荡市常见）")
            logger.debug(f"    • {debug_stats['bearish_insufficient_subsequent']}个后续阴线不足{self.min_subsequent_candles}根或跌幅<{self.min_move_pct}%")
            
            # 🔥 给出优化建议
            if debug_stats['bullish_interrupted_by_bearish'] + debug_stats['bearish_interrupted_by_bullish'] > debug_stats['checked_candles'] * 0.5:
                logger.debug(f"  💡 诊断：震荡市特征明显（>50%被打断），K线方向频繁变化，不适合传统OB识别")
            elif debug_stats['bullish_insufficient_subsequent'] + debug_stats['bearish_insufficient_subsequent'] > debug_stats['potential_bullish_ob'] + debug_stats['potential_bearish_ob']:
                logger.debug(f"  💡 诊断：波动幅度不足（后续K线涨跌幅<{self.min_move_pct}%），可能需要降低阈值")
        
        return {
            'bullish_obs': bullish_obs,
            'bearish_obs': bearish_obs
        }


class FVGAnalyzer:
    """
    Fair Value Gap（公允价值缺口）分析器
    
    三根K线模型：
    - 看涨FVG：第1根K线的高点 < 第3根K线的低点
    - 看跌FVG：第1根K线的低点 > 第3根K线的高点
    
    分级系统：
    - S级（必回测）：15m+级别，缺口>3%，位于关键结构
    - A级（高概率）：5m-15m，缺口1-3%，趋势一致
    - B级（观察）：1m-5m，缺口<1%
    """
    
    def identify_fvg(self, klines: List, timeframe: str) -> Dict[str, List[Dict]]:
        """
        识别FVG（三根K线模型）
        
        Returns:
            {
                'bullish_fvgs': [{
                    'price_low': 185.20,
                    'price_high': 185.80,
                    'gap_size': 0.6,
                    'gap_pct': 0.32%,
                    'time': '...',
                    'filled': False,
                    'grade': 'S'/'A'/'B'
                }, ...],
                'bearish_fvgs': [...]
            }
        """
        if not klines or len(klines) < 3:
            return {'bullish_fvgs': [], 'bearish_fvgs': []}
        
        bullish_fvgs = []
        bearish_fvgs = []
        
        # 遍历K线，寻找FVG
        for i in range(len(klines) - 2):
            k1_high = float(klines[i][2])
            k1_low = float(klines[i][3])
            k2_open = float(klines[i+1][1])
            k2_close = float(klines[i+1][4])
            k3_high = float(klines[i+2][2])
            k3_low = float(klines[i+2][3])
            
            # 看涨FVG：第1根高点 < 第3根低点
            if k1_high < k3_low:
                gap_size = k3_low - k1_high
                gap_pct = gap_size / k1_high * 100
                
                # 检查是否已回补
                filled = False
                for j in range(i + 3, len(klines)):
                    if float(klines[j][3]) <= k3_low:
                        filled = True
                        break
                
                # 分级
                grade = self._grade_fvg(gap_pct, timeframe, k3_low)
                
                bullish_fvgs.append({
                    'price_low': float(k1_high),
                    'price_high': float(k3_low),
                    'gap_size': float(gap_size),
                    'gap_pct': float(gap_pct),
                    'time': parse_timestamp(klines[i+1][0]),
                    'filled': filled,
                    'grade': grade
                })
            
            # 看跌FVG：第1根低点 > 第3根高点
            if k1_low > k3_high:
                gap_size = k1_low - k3_high
                gap_pct = gap_size / k1_low * 100
                
                filled = False
                for j in range(i + 3, len(klines)):
                    if float(klines[j][2]) >= k1_low:
                        filled = True
                        break
                
                grade = self._grade_fvg(gap_pct, timeframe, k1_low)
                
                bearish_fvgs.append({
                    'price_low': float(k3_high),
                    'price_high': float(k1_low),
                    'gap_size': float(gap_size),
                    'gap_pct': float(gap_pct),
                    'time': parse_timestamp(klines[i+1][0]),
                    'filled': filled,
                    'grade': grade
                })
        
        # 过滤：只保留未回补的FVG
        bullish_fvgs = [fvg for fvg in bullish_fvgs if not fvg['filled']]
        bearish_fvgs = [fvg for fvg in bearish_fvgs if not fvg['filled']]
        
        # 只保留最近的10个
        bullish_fvgs = bullish_fvgs[-10:]
        bearish_fvgs = bearish_fvgs[-10:]
        
        logger.debug(f"识别到 {len(bullish_fvgs)} 个看涨FVG (未回补), {len(bearish_fvgs)} 个看跌FVG (未回补)")
        return {
            'bullish_fvgs': bullish_fvgs,
            'bearish_fvgs': bearish_fvgs
        }
    
    def _grade_fvg(self, gap_pct: float, timeframe: str, price: float) -> str:
        """
        FVG分级系统
        
        S级（必回测）：15m+级别，缺口>3%
        A级（高概率）：5m-15m，缺口1-3%
        B级（观察）：1m-5m，缺口<1%
        """
        # 根据时间周期
        tf_score = 0
        if timeframe in ['1d', '4h', '1h']:
            tf_score = 3
        elif timeframe in ['15m', '30m']:
            tf_score = 2
        elif timeframe == '5m':
            tf_score = 1
        
        # 根据缺口大小
        gap_score = 0
        if gap_pct > 3:
            gap_score = 3
        elif gap_pct > 1:
            gap_score = 2
        elif gap_pct > 0.5:
            gap_score = 1
        
        # 综合评分
        total_score = tf_score + gap_score
        
        if total_score >= 5:
            return 'S'
        elif total_score >= 3:
            return 'A'
        else:
            return 'B'


class LiquidityAnalyzer:
    """
    流动性分析器
    
    识别：
    - 流动性集中区域（前高前低、等高等低、整数关口）
    - 流动性扫荡（Liquidity Sweep）
    """
    
    def identify_liquidity_zones(self, swing_highs: List[Dict], swing_lows: List[Dict],
                                  orderbook_data: Dict = None) -> Dict[str, List[Dict]]:
        """
        识别流动性集中区域
        
        流动性在哪里：
        1. 前高/前低（散户止损挂单密集区）
        2. 等高点/等低点（多个相同价位）
        3. 整数关口（心理关口）
        4. Order Book大单墙
        
        Returns:
            {
                'buy_side_liquidity': [{
                    'price': 189.50,
                    'type': 'swing_high'/'equal_highs'/'round_number',
                    'strength': 'high'/'medium'/'low',
                    'touches': 3
                }, ...],
                'sell_side_liquidity': [...]
            }
        """
        buy_side_liq = []
        sell_side_liq = []
        
        # 1. 从Swing Points识别流动性
        if swing_highs:
            for high in swing_highs[-5:]:  # 最近5个
                buy_side_liq.append({
                    'price': high['price'],
                    'type': 'swing_high',
                    'strength': 'medium',
                    'touches': 1
                })
        
        if swing_lows:
            for low in swing_lows[-5:]:
                sell_side_liq.append({
                    'price': low['price'],
                    'type': 'swing_low',
                    'strength': 'medium',
                    'touches': 1
                })
        
        # 2. 识别等高点/等低点（价格容差0.1%）
        buy_side_liq = self._merge_equal_levels(buy_side_liq)
        sell_side_liq = self._merge_equal_levels(sell_side_liq)
        
        # 3. 从Order Book识别大单墙（如果可用）
        if orderbook_data:
            whale_orders = orderbook_data.get('whale_orders', [])
            for order in whale_orders:
                if order.get('side') == 'bid':
                    buy_side_liq.append({
                        'price': order['price'],
                        'type': 'whale_wall',
                        'strength': 'high',
                        'touches': 1
                    })
                elif order.get('side') == 'ask':
                    sell_side_liq.append({
                        'price': order['price'],
                        'type': 'whale_wall',
                        'strength': 'high',
                        'touches': 1
                    })
        
        return {
            'buy_side_liquidity': buy_side_liq,
            'sell_side_liquidity': sell_side_liq
        }
    
    def _merge_equal_levels(self, liquidity_zones: List[Dict], tolerance: float = 0.001) -> List[Dict]:
        """
        合并相近的流动性水平（容差0.1%）
        """
        if not liquidity_zones:
            return []
        
        merged = []
        sorted_zones = sorted(liquidity_zones, key=lambda x: x['price'])
        
        current_group = [sorted_zones[0]]
        
        for zone in sorted_zones[1:]:
            last_price = current_group[-1]['price']
            if abs(zone['price'] - last_price) / last_price < tolerance:
                current_group.append(zone)
            else:
                # 合并当前组
                avg_price = sum(z['price'] for z in current_group) / len(current_group)
                touches = len(current_group)
                strength = 'high' if touches >= 3 else 'medium' if touches >= 2 else 'low'
                zone_type = 'equal_highs' if touches >= 2 else current_group[0]['type']
                
                merged.append({
                    'price': float(avg_price),
                    'type': zone_type,
                    'strength': strength,
                    'touches': touches
                })
                current_group = [zone]
        
        # 处理最后一组
        if current_group:
            avg_price = sum(z['price'] for z in current_group) / len(current_group)
            touches = len(current_group)
            strength = 'high' if touches >= 3 else 'medium' if touches >= 2 else 'low'
            zone_type = 'equal_highs' if touches >= 2 else current_group[0]['type']
            
            merged.append({
                'price': float(avg_price),
                'type': zone_type,
                'strength': strength,
                'touches': touches
            })
        
        return merged
    
    def detect_liquidity_sweep(self, recent_klines: List, liquidity_zone_price: float) -> Dict[str, Any]:
        """
        检测流动性猎杀（Liquidity Sweep）
        
        核心信号：
        1. 价格"假突破"流动性区域
        2. 长上影/下影（触碰后快速拉回）
        3. 突破后15分钟内收回
        4. 成交量激增后衰减
        
        Returns:
            {
                'sweep_detected': True/False,
                'sweep_type': 'buy_side'/'sell_side',
                'swept_level': 189.50,
                'reversal_strength': 0.85
            }
        """
        if not recent_klines or len(recent_klines) < 3:
            return {
                'sweep_detected': False,
                'sweep_type': None,
                'swept_level': None,
                'reversal_strength': 0
            }
        
        # 检查最近3根K线
        for i in range(len(recent_klines) - 2, len(recent_klines)):
            k = recent_klines[i]
            high = float(k[2])
            low = float(k[3])
            open_price = float(k[1])
            close = float(k[4])
            volume = float(k[5])
            
            # 买方流动性扫荡：长上影线触及流动性区域后收回
            if high > liquidity_zone_price and close < liquidity_zone_price:
                wick_size = high - max(open_price, close)
                body_size = abs(close - open_price)
                
                # 🔥 防止除零错误：如果body_size为0（十字星K线），使用wick_size作为比较基准
                if body_size == 0:
                    body_size = wick_size * 0.1  # 避免除零，同时保持wick_size > body_size * 2的条件有效
                
                if wick_size > body_size * 2:  # 影线是实体的2倍以上
                    reversal_strength = min(0.95, wick_size / body_size / 3)
                    return {
                        'sweep_detected': True,
                        'sweep_type': 'buy_side',
                        'swept_level': float(liquidity_zone_price),
                        'reversal_strength': float(reversal_strength),
                        'time': parse_timestamp(k[0])
                    }
            
            # 卖方流动性扫荡：长下影线触及流动性区域后收回
            if low < liquidity_zone_price and close > liquidity_zone_price:
                wick_size = min(open_price, close) - low
                body_size = abs(close - open_price)
                
                # 🔥 防止除零错误：如果body_size为0（十字星K线），使用wick_size作为比较基准
                if body_size == 0:
                    body_size = wick_size * 0.1  # 避免除零，同时保持wick_size > body_size * 2的条件有效
                
                if wick_size > body_size * 2:
                    reversal_strength = min(0.95, wick_size / body_size / 3)
                    return {
                        'sweep_detected': True,
                        'sweep_type': 'sell_side',
                        'swept_level': float(liquidity_zone_price),
                        'reversal_strength': float(reversal_strength),
                        'time': parse_timestamp(k[0])
                    }
        
        return {
            'sweep_detected': False,
            'sweep_type': None,
            'swept_level': None,
            'reversal_strength': 0
        }


class PremiumDiscountAnalyzer:
    """
    溢价/折价区域分析器
    
    使用斐波那契回撤划分：
    - 100%-61.8%：溢价区（卖出区）
    - 50%：均衡价
    - 38.2%-0%：折价区（买入区）
    
    交易规则：
    - 在折价区做多
    - 在溢价区做空
    """
    
    def calculate_premium_discount(self, swing_high: float, swing_low: float, current_price: float) -> Dict[str, Any]:
        """
        计算溢价/折价区域
        
        Args:
            swing_high: 最近的Swing High
            swing_low: 最近的Swing Low
            current_price: 当前价格
        
        Returns:
            {
                'premium_zone': [189.50, 192.00],  # 100%-61.8%
                'equilibrium': 186.75,  # 50%
                'discount_zone': [184.50, 186.75],  # 0%-50%
                'current_position': 'discount'/'equilibrium'/'premium',
                'current_level': 38.2  # 当前所在斐波位置
            }
        """
        if swing_high <= swing_low:
            return {
                'premium_zone': [current_price, current_price],
                'equilibrium': current_price,
                'discount_zone': [current_price, current_price],
                'current_position': 'unknown',
                'current_level': 50.0
            }
        
        range_size = swing_high - swing_low
        
        # 斐波那契关键位
        fib_618 = swing_high - range_size * 0.382  # 61.8%位
        fib_50 = swing_high - range_size * 0.5     # 50%位（均衡价）
        fib_382 = swing_high - range_size * 0.618  # 38.2%位
        
        # 确定当前价格所在区域
        if current_price >= fib_618:
            current_position = 'premium'
        elif current_price <= fib_382:
            current_position = 'discount'
        else:
            current_position = 'equilibrium'
        
        # 计算当前所在的斐波百分比
        current_level = ((current_price - swing_low) / range_size) * 100 if range_size > 0 else 50.0
        
        return {
            'premium_zone': [float(fib_618), float(swing_high)],
            'equilibrium': float(fib_50),
            'discount_zone': [float(swing_low), float(fib_382)],
            'current_position': current_position,
            'current_level': float(current_level),
            'fib_levels': {
                '100': float(swing_high),
                '61.8': float(fib_618),
                '50': float(fib_50),
                '38.2': float(fib_382),
                '0': float(swing_low)
            }
        }


class SmartMoneyAnalyzer:
    """
    Smart Money Concepts 完整分析引擎
    
    集成所有SMC分析器，为交易系统提供完整的SMC分析
    """
    
    def __init__(self):
        self.market_structure = MarketStructureAnalyzer(min_swing_bars=3)  # 0-4小时短线用3根K线
        self.order_blocks = OrderBlockAnalyzer(min_subsequent_candles=3, min_move_pct=0.5)
        self.fvg = FVGAnalyzer()
        self.liquidity = LiquidityAnalyzer()
        self.premium_discount = PremiumDiscountAnalyzer()
        logger.info("✅ SmartMoneyAnalyzer initialized - 完整SMC引擎就绪")
    
    async def analyze_all(self, symbol: str, multi_tf_data: Dict, orderbook_data: Dict = None, market_state: Dict = None) -> Dict[str, Any]:
        """
        执行完整SMC分析（针对0-4小时短线交易优化）
        
        Args:
            symbol: 交易对
            multi_tf_data: 多时间周期K线数据 {'1m': [...], '5m': [...], '15m': [...], '1h': [...], '4h': [...], '1d': [...]}
            orderbook_data: 订单簿数据（可选）
            market_state: 市场状态信息（可选）{'state': 'ranging'/'bullish'/'bearish'/'strong_trend', ...}
        
        Returns:
            完整的SMC分析结果
        """
        try:
            logger.info(f"🔍 开始SMC完整分析: {symbol}")
            
            # 提取当前价格（从最小时间周期）
            current_price = None
            for tf in ['1m', '5m', '15m', '1h']:
                if tf in multi_tf_data and multi_tf_data[tf]:
                    klines = multi_tf_data[tf]
                    if klines and len(klines) > 0:
                        current_price = float(klines[-1][4])  # 最后一根K线的收盘价
                        break
            
            if current_price is None:
                logger.warning(f"无法获取{symbol}的当前价格，使用默认值")
                current_price = 0
            
            # 1. 分析所有时间周期的市场结构（0-4小时交易重点关注：1h, 15m, 5m）
            structures = {}
            for tf in ['1d', '4h', '1h', '15m', '5m']:
                if tf in multi_tf_data and multi_tf_data[tf]:
                    structures[tf] = self.market_structure.analyze(multi_tf_data[tf], current_price)
                else:
                    structures[tf] = {'structure': 'unknown', 'strength': 0}
            
            # 2. 🔥 根据市场状态动态选择OB识别周期和参数
            market_state_type = market_state.get('state', 'bullish') if market_state else 'bullish'
            
            if market_state_type == 'ranging':
                # 震荡市：用小周期找精细OB（5m + 1m）
                ob_timeframes = ['5m', '1m']
                # 🔥 关键：震荡市波动小，降低阈值！
                ob_min_move_pct = 0.15  # 从0.5%降低到0.15%
                ob_min_candles = 2       # 从3根降低到2根
                logger.info(f"📊 {symbol} - 震荡市模式：使用 {ob_timeframes} 识别精细OB（阈值={ob_min_move_pct}%, 需{ob_min_candles}根）")
            elif market_state_type == 'strong_trend':
                # 强趋势：用大周期找主要OB（1h + 15m）
                ob_timeframes = ['1h', '15m']
                ob_min_move_pct = 0.5   # 强趋势可以保持0.5%
                ob_min_candles = 3
                logger.info(f"📊 {symbol} - 强趋势模式：使用 {ob_timeframes} 识别主要OB（阈值={ob_min_move_pct}%, 需{ob_min_candles}根）")
            else:
                # 普通趋势：用中周期（15m + 5m）【默认】
                ob_timeframes = ['15m', '5m']
                ob_min_move_pct = 0.25  # 中等阈值
                ob_min_candles = 2
                logger.info(f"📊 {symbol} - 趋势模式：使用 {ob_timeframes} 识别OB（阈值={ob_min_move_pct}%, 需{ob_min_candles}根，默认）")
            
            # 🔥 为当前市场状态创建专用的OrderBlockAnalyzer
            ob_analyzer_custom = OrderBlockAnalyzer(
                min_subsequent_candles=ob_min_candles,
                min_move_pct=ob_min_move_pct
            )
            
            # 动态识别OB
            all_bullish_obs = []
            all_bearish_obs = []
            for tf in ob_timeframes:
                if tf in multi_tf_data and multi_tf_data[tf]:
                    obs = ob_analyzer_custom.identify_order_blocks(multi_tf_data[tf])
                    all_bullish_obs.extend(obs['bullish_obs'])
                    all_bearish_obs.extend(obs['bearish_obs'])
                    logger.debug(f"  ✅ {tf}周期：{len(obs['bullish_obs'])}个看涨OB, {len(obs['bearish_obs'])}个看跌OB")
                else:
                    logger.warning(f"  ⚠️ {tf}周期数据缺失，跳过")
            
            # 3. 🔥 FVG识别也使用相同的动态周期（与OB保持一致）
            all_bullish_fvgs = []
            all_bearish_fvgs = []
            for tf in ob_timeframes:
                if tf in multi_tf_data and multi_tf_data[tf]:
                    fvgs = self.fvg.identify_fvg(multi_tf_data[tf], tf)
                    all_bullish_fvgs.extend(fvgs['bullish_fvgs'])
                    all_bearish_fvgs.extend(fvgs['bearish_fvgs'])
                    logger.debug(f"  ✅ {tf}周期FVG：{len(fvgs['bullish_fvgs'])}个看涨, {len(fvgs['bearish_fvgs'])}个看跌")
            
            # 按grade分类
            fvgs_by_grade = self._classify_fvgs_by_grade(all_bullish_fvgs, all_bearish_fvgs)
            
            # 4. 识别流动性区域（使用1h的Swing Points）
            h1_structure = structures.get('1h', {})
            swing_highs = h1_structure.get('swing_highs', [])
            swing_lows = h1_structure.get('swing_lows', [])
            
            liquidity_zones = self.liquidity.identify_liquidity_zones(
                swing_highs, swing_lows, orderbook_data
            )
            
            # 5. 检测流动性扫荡（使用5m最近的K线）
            liquidity_sweeps = []
            recent_klines_5m = multi_tf_data.get('5m', [])[-50:] if multi_tf_data.get('5m') else []  # 🔥 改为50根（4小时）
            
            # 🔥 调试日志：流动性区域和K线数据（改为INFO级别）
            logger.info(f"🔍 {symbol} 流动性扫荡检测：")
            logger.info(f"  - 买方流动性区域: {len(liquidity_zones['buy_side_liquidity'])}个")
            logger.info(f"  - 卖方流动性区域: {len(liquidity_zones['sell_side_liquidity'])}个")
            logger.info(f"  - 5m K线数据: {len(recent_klines_5m)}根（最近50根，约4小时）")
            
            if not recent_klines_5m:
                logger.warning(f"⚠️ {symbol} 流动性扫荡检测失败：5m K线数据为空")
            elif len(liquidity_zones['buy_side_liquidity']) == 0 and len(liquidity_zones['sell_side_liquidity']) == 0:
                logger.info(f"ℹ️ {symbol} 未识别到流动性区域（Swing Points不足）")
            
            for liq in liquidity_zones['buy_side_liquidity']:
                sweep = self.liquidity.detect_liquidity_sweep(recent_klines_5m, liq['price'])
                if sweep['sweep_detected']:
                    liquidity_sweeps.append(sweep)
                    logger.info(f"✅ {symbol} 检测到买方流动性扫荡: ${liq['price']:.2f}, 反转强度={sweep['reversal_strength']*100:.0f}%")
            
            for liq in liquidity_zones['sell_side_liquidity']:
                sweep = self.liquidity.detect_liquidity_sweep(recent_klines_5m, liq['price'])
                if sweep['sweep_detected']:
                    liquidity_sweeps.append(sweep)
                    logger.info(f"✅ {symbol} 检测到卖方流动性扫荡: ${liq['price']:.2f}, 反转强度={sweep['reversal_strength']*100:.0f}%")
            
            if liquidity_sweeps:
                logger.info(f"🎯 {symbol} 流动性扫荡汇总: {len(liquidity_sweeps)}次扫荡")
            else:
                logger.info(f"ℹ️ {symbol} 未检测到流动性扫荡")
            
            # 6. 计算Premium/Discount（使用1h的最近Swing Points）
            premium_discount = {'current_position': 'unknown', 'current_level': 50.0}
            if swing_highs and swing_lows and current_price:
                recent_high = swing_highs[-1]['price']
                recent_low = swing_lows[-1]['price']
                premium_discount = self.premium_discount.calculate_premium_discount(
                    recent_high, recent_low, current_price
                )
            
            # 7. 汇总结果
            result = {
                'symbol': symbol,
                'current_price': float(current_price),
                'timestamp': datetime.now().isoformat(),
                
                # 市场结构（所有时间周期）
                'structures': {
                    '1d': structures.get('1d', {}),
                    '4h': structures.get('4h', {}),
                    '1h': structures.get('1h', {}),
                    '15m': structures.get('15m', {}),
                    '5m': structures.get('5m', {})
                },
                
                # Order Blocks
                'order_blocks': {
                    'bullish': all_bullish_obs[-5:],  # 只保留最近5个
                    'bearish': all_bearish_obs[-5:]
                },
                
                # FVGs（按grade分类）
                'fvgs': fvgs_by_grade,
                
                # 流动性
                'liquidity': {
                    'buy_side': liquidity_zones['buy_side_liquidity'],
                    'sell_side': liquidity_zones['sell_side_liquidity'],
                    'sweeps_detected': liquidity_sweeps
                },
                
                # Premium/Discount
                'premium_discount': premium_discount
            }
            
            # 🔥 优化日志：显示多周期结构概览
            structure_summary = " | ".join([
                f"{tf}={structures.get(tf, {}).get('structure', 'unknown')}"
                for tf in ['1d', '4h', '1h', '15m', '5m']
                if structures.get(tf, {}).get('structure', 'unknown') != 'unknown'
            ])
            logger.info(f"✅ {symbol} SMC分析完成: 结构=[{structure_summary}] | OB={len(all_bullish_obs)}多/{len(all_bearish_obs)}空 | FVG-S={len(fvgs_by_grade['s_grade']['bullish'])}")
            
            return result
        
        except Exception as e:
            logger.error(f"❌ SMC分析失败 {symbol}: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return {
                'symbol': symbol,
                'error': str(e),
                'structures': {},
                'order_blocks': {'bullish': [], 'bearish': []},
                'fvgs': {'s_grade': {'bullish': [], 'bearish': []}, 'a_grade': {'bullish': [], 'bearish': []}, 'b_grade': {'bullish': [], 'bearish': []}},
                'liquidity': {'buy_side': [], 'sell_side': [], 'sweeps_detected': []},
                'premium_discount': {'current_position': 'unknown', 'current_level': 50.0}
            }
    
    def _classify_fvgs_by_grade(self, bullish_fvgs: List[Dict], bearish_fvgs: List[Dict]) -> Dict[str, Dict]:
        """
        按grade分类FVG
        """
        result = {
            's_grade': {'bullish': [], 'bearish': []},
            'a_grade': {'bullish': [], 'bearish': []},
            'b_grade': {'bullish': [], 'bearish': []}
        }
        
        for fvg in bullish_fvgs:
            grade_key = f"{fvg['grade'].lower()}_grade"
            if grade_key in result:
                result[grade_key]['bullish'].append(fvg)
        
        for fvg in bearish_fvgs:
            grade_key = f"{fvg['grade'].lower()}_grade"
            if grade_key in result:
                result[grade_key]['bearish'].append(fvg)
        
        return result

