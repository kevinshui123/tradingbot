# -*- coding: utf-8 -*-
"""
市场状态转换检测器 - 识别震荡到趋势、趋势到震荡的转换
"""

from typing import Dict, List, Any, Optional
import numpy as np
from loguru import logger
from datetime import datetime, timedelta
import json
import os


class MarketStateTransitionDetector:
    """
    市场状态转换检测器
    
    核心功能：
    1. 记录市场状态历史（震荡/趋势）
    2. 检测震荡到趋势的突破（高价值信号）
    3. 检测趋势到震荡的转换（风控信号）
    4. 为反转形态提供突破确认
    """
    
    # 状态历史文件
    STATE_HISTORY_FILE = "data/market_state_history.json"
    
    # 状态保留时间（小时）
    STATE_RETENTION_HOURS = 24
    
    def __init__(self):
        """初始化状态转换检测器"""
        self.state_history = self._load_state_history()
    
    def _load_state_history(self) -> Dict[str, Any]:
        """加载市场状态历史"""
        try:
            if os.path.exists(self.STATE_HISTORY_FILE):
                with open(self.STATE_HISTORY_FILE, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    # 清理过期数据
                    return self._cleanup_old_states(data)
            return {}
        except Exception as e:
            logger.error(f"❌ 加载状态历史失败: {e}")
            return {}
    
    def _save_state_history(self):
        """保存市场状态历史"""
        try:
            os.makedirs(os.path.dirname(self.STATE_HISTORY_FILE), exist_ok=True)
            with open(self.STATE_HISTORY_FILE, 'w', encoding='utf-8') as f:
                json.dump(self.state_history, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error(f"❌ 保存状态历史失败: {e}")
    
    def _cleanup_old_states(self, data: Dict) -> Dict:
        """清理过期的状态记录"""
        cutoff_time = datetime.now() - timedelta(hours=self.STATE_RETENTION_HOURS)
        cleaned = {}
        
        for symbol, state_data in data.items():
            timestamp_str = state_data.get('timestamp', '')
            if timestamp_str:
                try:
                    state_time = datetime.fromisoformat(timestamp_str.replace('Z', '+00:00'))
                    if state_time > cutoff_time:
                        cleaned[symbol] = state_data
                except:
                    pass
        
        return cleaned
    
    def update_market_state(
        self,
        symbol: str,
        current_state: str,
        trend_clarity: float,
        layer2: Dict[str, Any],
        chart_patterns: Dict[str, Any] = None
    ):
        """
        更新市场状态记录
        
        Args:
            symbol: 交易对
            current_state: 当前状态 ('TREND_FOLLOWING'/'RANGE_TRADING'/...)
            trend_clarity: 趋势清晰度
            layer2: SMC层数据
            chart_patterns: 图表形态
        """
        # 获取历史状态
        previous_record = self.state_history.get(symbol, {})
        previous_state = previous_record.get('state', None)
        
        # 检测是否发生转换
        transition_detected = False
        transition_type = None
        
        if previous_state and previous_state != current_state:
            # 从震荡到趋势
            if previous_state == 'RANGE_TRADING' and current_state == 'TREND_FOLLOWING':
                transition_detected = True
                transition_type = 'RANGE_TO_TREND'
                logger.info(f"🔄 {symbol} - 检测到状态转换: 震荡 → 趋势")
            
            # 从趋势到震荡
            elif previous_state == 'TREND_FOLLOWING' and current_state == 'RANGE_TRADING':
                transition_detected = True
                transition_type = 'TREND_TO_RANGE'
                logger.info(f"🔄 {symbol} - 检测到状态转换: 趋势 → 震荡")
        
        # 更新记录
        self.state_history[symbol] = {
            'state': current_state,
            'timestamp': datetime.now().isoformat(),
            'trend_clarity': trend_clarity,
            'previous_state': previous_state,
            'transition_detected': transition_detected,
            'transition_type': transition_type,
            'price_range': {
                'high': layer2.get('premium_discount', {}).get('range_high', 0),
                'low': layer2.get('premium_discount', {}).get('range_low', 0)
            }
        }
        
        # 保存到文件
        self._save_state_history()
    
    def detect_range_breakout(
        self,
        symbol: str,
        current_price: float,
        market_data: Dict[str, Any],
        layer2: Dict[str, Any],
        chart_patterns: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        检测震荡区间突破（震荡→趋势转换的关键时刻）
        
        返回高价值交易信号
        
        Returns:
            {
                'breakout_detected': bool,
                'breakout_direction': 'long'/'short'/None,
                'confidence': float,
                'entry_signal': bool,  # 是否应该立即入场
                'reason': str,
                'range_info': {
                    'upper_bound': float,
                    'lower_bound': float,
                    'duration': int,  # 震荡持续的K线数
                }
            }
        """
        result = {
            'breakout_detected': False,
            'breakout_direction': None,
            'confidence': 0.0,
            'entry_signal': False,
            'reason': '无突破信号',
            'range_info': {}
        }
        
        # 检查历史状态
        previous_record = self.state_history.get(symbol, {})
        previous_state = previous_record.get('state')
        
        # 只有在之前是震荡时才检测突破
        if previous_state != 'RANGE_TRADING':
            return result
        
        try:
            # ═══════════════════════════════════════
            # Step 1: 获取区间边界
            # ═══════════════════════════════════════
            
            # 优先从震荡形态获取边界
            upper_bound = None
            lower_bound = None
            range_duration = 0
            
            # 🔥 方法0：从增强的range_info获取（最新、最准确）
            # 配合ai_analyzer._get_range_position的V2.0版本
            from src.ai_analyzer import AIAnalyzer
            ai_analyzer = AIAnalyzer()
            range_info = ai_analyzer._get_range_position(symbol, market_data)
            
            if range_info and isinstance(range_info, dict):
                # 使用动态识别的区间
                upper_bound = range_info.get('range_high')
                lower_bound = range_info.get('range_low')
                range_duration = range_info.get('duration', 0)
                
                # 如果已经检测到突破，直接使用
                if range_info.get('breakout_detected'):
                    result['breakout_detected'] = True
                    result['breakout_direction'] = range_info.get('breakout_direction')
                    result['range_info'] = {
                        'upper_bound': upper_bound,
                        'lower_bound': lower_bound,
                        'duration': range_duration,
                        'touches': range_info.get('touches', {}),
                        'is_valid': range_info.get('is_valid', False)
                    }
                    logger.info(f"🚀 {symbol} - 使用增强区间检测：已突破{result['breakout_direction']}")
                    # 继续执行后续确认逻辑
                else:
                    logger.debug(f"📊 {symbol} - 使用增强区间：${lower_bound:.2f}-${upper_bound:.2f}")
            
            # 方法1：从图表形态获取（备用）
            if not upper_bound and chart_patterns:
                for pattern in chart_patterns.get('bullish_patterns', []) + chart_patterns.get('bearish_patterns', []):
                    pattern_type = getattr(pattern, 'pattern_type', '').lower()
                    if 'rectangle' in pattern_type or '矩形' in pattern_type:
                        if hasattr(pattern, 'resistance_zone') and hasattr(pattern, 'support_zone'):
                            upper_bound = pattern.resistance_zone[0]
                            lower_bound = pattern.support_zone[0]
                            range_duration = getattr(pattern, 'pattern_age', 0)
                            break
            
            # 方法2：从历史记录获取
            if not upper_bound:
                price_range = previous_record.get('price_range', {})
                upper_bound = price_range.get('high')
                lower_bound = price_range.get('low')
            
            # 方法3：从Premium/Discount获取
            if not upper_bound:
                premium_discount = layer2.get('premium_discount', {})
                upper_bound = premium_discount.get('range_high', 0)
                lower_bound = premium_discount.get('range_low', 0)
            
            if not upper_bound or not lower_bound or upper_bound <= lower_bound:
                logger.debug(f"⚪ {symbol} - 无有效区间边界，跳过突破检测")
                return result
            
            # ═══════════════════════════════════════
            # Step 2: 检测突破
            # ═══════════════════════════════════════
            
            range_size = upper_bound - lower_bound
            upper_threshold = upper_bound + range_size * 0.01  # 上边界+1%
            lower_threshold = lower_bound - range_size * 0.01  # 下边界-1%
            
            breakout_direction = None
            breakout_distance = 0
            
            if current_price > upper_threshold:
                breakout_direction = 'long'
                breakout_distance = (current_price - upper_bound) / range_size
                logger.info(f"🔥 {symbol} - 向上突破: 价格${current_price:.2f} > 上边界${upper_bound:.2f}")
            elif current_price < lower_threshold:
                breakout_direction = 'short'
                breakout_distance = (lower_bound - current_price) / range_size
                logger.info(f"🔥 {symbol} - 向下突破: 价格${current_price:.2f} < 下边界${lower_bound:.2f}")
            
            if not breakout_direction:
                return result
            
            # ═══════════════════════════════════════
            # Step 3: 确认突破有效性
            # ═══════════════════════════════════════
            
            confirmation_score = 0
            confirmation_reasons = []
            
            # 3.1 突破距离（权重30%）
            if breakout_distance > 0.05:  # 突破超过5%区间大小
                confirmation_score += 30
                confirmation_reasons.append(f"突破距离{breakout_distance:.1%}")
            elif breakout_distance > 0.02:
                confirmation_score += 20
                confirmation_reasons.append(f"突破距离{breakout_distance:.1%}")
            else:
                confirmation_score += 10
            
            # 3.2 成交量确认（权重30%）
            multi_tf = market_data.get('multi_timeframe', {})
            klines_5m = multi_tf.get('5m', [])
            
            if len(klines_5m) >= 20:
                volumes = [float(k[5]) for k in klines_5m[-20:]]
                avg_volume = np.mean(volumes[:-3])  # 前面的平均
                recent_volume = np.mean(volumes[-3:])  # 最近3根
                volume_ratio = recent_volume / avg_volume if avg_volume > 0 else 1.0
                
                if volume_ratio > 2.0:
                    confirmation_score += 30
                    confirmation_reasons.append(f"突破放量{volume_ratio:.1f}x")
                elif volume_ratio > 1.5:
                    confirmation_score += 20
                    confirmation_reasons.append(f"放量{volume_ratio:.1f}x")
                elif volume_ratio > 1.2:
                    confirmation_score += 10
                    confirmation_reasons.append(f"温和放量{volume_ratio:.1f}x")
                else:
                    confirmation_reasons.append(f"⚠️缩量突破{volume_ratio:.1f}x")
            
            # 3.3 连续性确认（权重20%）
            if len(klines_5m) >= 5:
                closes = [float(k[4]) for k in klines_5m[-5:]]
                
                if breakout_direction == 'long':
                    # 向上突破，检查是否连续收高
                    consecutive_higher = all(closes[i] >= closes[i-1] * 0.999 for i in range(1, len(closes)))
                    if consecutive_higher:
                        confirmation_score += 20
                        confirmation_reasons.append("连续收高")
                    elif closes[-1] > closes[0]:
                        confirmation_score += 10
                        confirmation_reasons.append("整体向上")
                else:
                    # 向下突破，检查是否连续收低
                    consecutive_lower = all(closes[i] <= closes[i-1] * 1.001 for i in range(1, len(closes)))
                    if consecutive_lower:
                        confirmation_score += 20
                        confirmation_reasons.append("连续收低")
                    elif closes[-1] < closes[0]:
                        confirmation_score += 10
                        confirmation_reasons.append("整体向下")
            
            # 3.4 区间持续时间（权重20%）
            if range_duration > 40:  # 震荡超过40根K线
                confirmation_score += 20
                confirmation_reasons.append(f"长时间震荡({range_duration}根)")
            elif range_duration > 20:
                confirmation_score += 15
                confirmation_reasons.append(f"震荡时间充足({range_duration}根)")
            elif range_duration > 10:
                confirmation_score += 10
            
            # ═══════════════════════════════════════
            # Step 4: 计算置信度和决策
            # ═══════════════════════════════════════
            
            # 基础置信度根据确认分数
            base_confidence = min(0.85, confirmation_score / 100)
            
            # 突破信号的置信度通常较高
            if confirmation_score >= 80:
                is_entry_signal = True
                confidence = base_confidence
                reason = f"高质量突破: {', '.join(confirmation_reasons)}"
            elif confirmation_score >= 60:
                is_entry_signal = True
                confidence = base_confidence
                reason = f"有效突破: {', '.join(confirmation_reasons)}"
            elif confirmation_score >= 40:
                is_entry_signal = False
                confidence = base_confidence
                reason = f"弱突破: {', '.join(confirmation_reasons)}，建议等待回踩确认"
            else:
                # 确认不足，可能是假突破
                return result
            
            result = {
                'breakout_detected': True,
                'breakout_direction': breakout_direction,
                'confidence': confidence,
                'entry_signal': is_entry_signal,
                'reason': reason,
                'range_info': {
                    'upper_bound': upper_bound,
                    'lower_bound': lower_bound,
                    'duration': range_duration,
                    'range_size_pct': (upper_bound - lower_bound) / lower_bound * 100
                },
                'confirmation_score': confirmation_score,
                'confirmation_reasons': confirmation_reasons
            }
            
            logger.info(f"🚀 {symbol} - 震荡突破检测: {breakout_direction} @ 置信度{confidence:.0%} (确认分{confirmation_score}/100)")
            
            return result
            
        except Exception as e:
            logger.error(f"❌ {symbol} - 震荡突破检测失败: {e}")
            return result
    
    def detect_reversal_pattern_breakout(
        self,
        symbol: str,
        pattern: Any,
        current_price: float,
        market_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        检测反转形态的突破确认
        
        专门处理Double Top/Bottom、Head & Shoulders等反转形态
        
        Returns:
            {
                'breakout_confirmed': bool,
                'breakout_direction': 'long'/'short'/None,
                'confidence': float,
                'entry_signal': bool,
                'reason': str
            }
        """
        result = {
            'breakout_confirmed': False,
            'breakout_direction': None,
            'confidence': 0.0,
            'entry_signal': False,
            'reason': '未突破'
        }
        
        try:
            pattern_type = getattr(pattern, 'pattern_type', '').lower()
            
            # 获取关键价位
            neckline = None
            target = None
            
            # Double Top
            if 'double_top' in pattern_type or '双顶' in pattern_type:
                # 获取颈线（支撑位）
                if hasattr(pattern, 'support_zone'):
                    neckline = pattern.support_zone[0]
                elif hasattr(pattern, 'neckline'):
                    neckline = pattern.neckline
                
                # 检查是否向下突破颈线
                if neckline and current_price < neckline * 0.998:  # 突破颈线-0.2%
                    breakout_direction = 'short'
                    breakout_distance = (neckline - current_price) / neckline
                    
                    # 确认突破强度
                    if breakout_distance > 0.02:  # 突破超过2%
                        confidence = 0.80
                        entry_signal = True
                        reason = f"Double Top向下突破颈线${neckline:.2f}，突破{breakout_distance:.1%}"
                    elif breakout_distance > 0.01:
                        confidence = 0.70
                        entry_signal = True
                        reason = f"Double Top突破颈线${neckline:.2f}"
                    else:
                        confidence = 0.60
                        entry_signal = False
                        reason = f"Double Top试探性突破，建议等待确认"
                    
                    result = {
                        'breakout_confirmed': True,
                        'breakout_direction': breakout_direction,
                        'confidence': confidence,
                        'entry_signal': entry_signal,
                        'reason': reason
                    }
            
            # Double Bottom
            elif 'double_bottom' in pattern_type or '双底' in pattern_type:
                # 获取颈线（阻力位）
                if hasattr(pattern, 'resistance_zone'):
                    neckline = pattern.resistance_zone[0]
                elif hasattr(pattern, 'neckline'):
                    neckline = pattern.neckline
                
                # 检查是否向上突破颈线
                if neckline and current_price > neckline * 1.002:  # 突破颈线+0.2%
                    breakout_direction = 'long'
                    breakout_distance = (current_price - neckline) / neckline
                    
                    if breakout_distance > 0.02:
                        confidence = 0.80
                        entry_signal = True
                        reason = f"Double Bottom向上突破颈线${neckline:.2f}，突破{breakout_distance:.1%}"
                    elif breakout_distance > 0.01:
                        confidence = 0.70
                        entry_signal = True
                        reason = f"Double Bottom突破颈线${neckline:.2f}"
                    else:
                        confidence = 0.60
                        entry_signal = False
                        reason = f"Double Bottom试探性突破，建议等待确认"
                    
                    result = {
                        'breakout_confirmed': True,
                        'breakout_direction': breakout_direction,
                        'confidence': confidence,
                        'entry_signal': entry_signal,
                        'reason': reason
                    }
            
            # 成交量确认
            if result['breakout_confirmed']:
                multi_tf = market_data.get('multi_timeframe', {})
                klines_5m = multi_tf.get('5m', [])
                
                if len(klines_5m) >= 20:
                    volumes = [float(k[5]) for k in klines_5m[-20:]]
                    avg_volume = np.mean(volumes[:-3])
                    recent_volume = np.mean(volumes[-3:])
                    volume_ratio = recent_volume / avg_volume if avg_volume > 0 else 1.0
                    
                    if volume_ratio > 1.5:
                        result['confidence'] = min(0.90, result['confidence'] * 1.1)
                        result['reason'] += f" + 放量{volume_ratio:.1f}x"
                        logger.info(f"✅ {symbol} - 反转形态突破 + 放量确认")
                    elif volume_ratio < 0.8:
                        result['confidence'] *= 0.9
                        result['entry_signal'] = False
                        result['reason'] += f" ⚠️缩量{volume_ratio:.1f}x"
                        logger.warning(f"⚠️ {symbol} - 反转形态突破但缩量，建议谨慎")
            
            return result
            
        except Exception as e:
            logger.error(f"❌ {symbol} - 反转形态突破检测失败: {e}")
            return result
    
    def detect_trend_consolidation(
        self,
        symbol: str,
        market_data: Dict[str, Any],
        layer1: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        检测趋势中的整理（不是结束，只是休息）
        
        与"趋势到震荡转换"不同：
        - 整理：短暂休息后继续原趋势
        - 转换：趋势真正结束
        
        Returns:
            {
                'is_consolidation': bool,
                'consolidation_type': 'flag'/'pennant'/'pullback',
                'expected_continuation': 'long'/'short',
                'confidence': float
            }
        """
        # 获取历史状态
        previous_record = self.state_history.get(symbol, {})
        previous_state = previous_record.get('state')
        
        # 只在之前是趋势时检测整理
        if previous_state != 'TREND_FOLLOWING':
            return {'is_consolidation': False}
        
        try:
            multi_tf = market_data.get('multi_timeframe', {})
            klines_1h = multi_tf.get('1h', [])
            klines_15m = multi_tf.get('15m', [])
            
            if len(klines_15m) < 20:
                return {'is_consolidation': False}
            
            # 检查15m是否横盘但1h趋势仍在
            closes_15m = [float(k[4]) for k in klines_15m[-20:]]
            range_15m = (max(closes_15m) - min(closes_15m)) / min(closes_15m)
            
            # 1h趋势方向
            trend_direction = layer1.get('ai_suggestion', {}).get('preferred_direction', 'hold')
            trend_clarity = layer1.get('trend_clarity', 0)
            
            # 整理特征：15m横盘 + 1h趋势仍清晰
            if range_15m < 0.02 and trend_clarity > 0.4 and trend_direction != 'hold':
                logger.info(f"🔄 {symbol} - 检测到趋势整理：15m横盘({range_15m:.1%})，1h{trend_direction}趋势({trend_clarity:.0%})仍在")
                
                return {
                    'is_consolidation': True,
                    'consolidation_type': 'pullback',
                    'expected_continuation': trend_direction,
                    'confidence': trend_clarity * 0.8,  # 整理后继续的置信度
                    'reason': f'趋势整理中，预期继续{trend_direction}'
                }
            
            return {'is_consolidation': False}
            
        except Exception as e:
            logger.error(f"❌ {symbol} - 整理检测失败: {e}")
            return {'is_consolidation': False}
    
    def get_transition_signal(
        self,
        symbol: str,
        current_state: str,
        current_price: float,
        market_data: Dict[str, Any],
        layer1: Dict[str, Any],
        layer2: Dict[str, Any],
        chart_patterns: Dict[str, Any] = None
    ) -> Optional[Dict[str, Any]]:
        """
        获取状态转换信号（整合所有转换检测）
        
        这是主入口，返回高价值的转换信号
        
        Returns:
            {
                'transition_type': 'RANGE_TO_TREND'/'TREND_TO_RANGE'/'CONSOLIDATION',
                'action': 'long'/'short'/'hold',
                'confidence': float,
                'reason': str,
                'entry_signal': bool
            }
        """
        # 更新状态历史
        trend_clarity = layer1.get('trend_clarity', 0)
        self.update_market_state(symbol, current_state, trend_clarity, layer2, chart_patterns)
        
        # 获取历史状态
        previous_record = self.state_history.get(symbol, {})
        previous_state = previous_record.get('state')
        
        # 检测震荡到趋势突破
        if previous_state == 'RANGE_TRADING':
            breakout_result = self.detect_range_breakout(
                symbol, current_price, market_data, layer2, chart_patterns
            )
            
            if breakout_result['breakout_detected'] and breakout_result['entry_signal']:
                return {
                    'transition_type': 'RANGE_TO_TREND',
                    'action': breakout_result['breakout_direction'],
                    'confidence': breakout_result['confidence'],
                    'reason': f"震荡突破: {breakout_result['reason']}",
                    'entry_signal': True,
                    'details': breakout_result
                }
        
        # 检测趋势整理（不是结束）
        if previous_state == 'TREND_FOLLOWING' and current_state == 'RANGE_TRADING':
            consolidation_result = self.detect_trend_consolidation(
                symbol, market_data, layer1
            )
            
            if consolidation_result.get('is_consolidation'):
                return {
                    'transition_type': 'CONSOLIDATION',
                    'action': consolidation_result['expected_continuation'],
                    'confidence': consolidation_result['confidence'],
                    'reason': consolidation_result['reason'],
                    'entry_signal': False  # 整理期不入场，等待继续
                }
        
        return None
