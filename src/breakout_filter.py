# -*- coding: utf-8 -*-
"""
假突破过滤器模块（Breakout Filter）

核心功能：
1. 假突破特征识别 - 识别常见的假突破模式
2. 多周期确认机制 - 确保突破在多个时间周期得到确认
3. 陷阱模式识别 - Bull Trap / Bear Trap
4. 突破质量评分 - A+/A/B/C/D评级
5. 反向信号生成 - 假突破后的反向交易机会

设计理念：
- 防止被"收割" - 避免在假突破时入场
- 多维度验证 - 价格+成交量+结构+时间
- 人性化判断 - 模拟人类交易员的"等一等"心理
- 反向操作 - 假突破=反向机会

作者：AI Trading System
日期：2024
"""

from typing import Dict, List, Any, Optional, Tuple
from loguru import logger
import numpy as np
from dataclasses import dataclass


@dataclass
class BreakoutAnalysis:
    """突破分析结果"""
    is_valid: bool  # 是否是真突破
    grade: str  # 'A+', 'A', 'B', 'C', 'D', 'F'
    confidence: float  # 0.0-1.0
    trap_detected: bool  # 是否检测到陷阱
    trap_type: Optional[str]  # 'bull_trap', 'bear_trap', None
    reverse_opportunity: bool  # 是否有反向交易机会
    reverse_direction: Optional[str]  # 'long', 'short', None
    description: str
    reasons: List[str]  # 判断理由
    data: Dict[str, Any] = None


class BreakoutFilter:
    """
    假突破过滤器
    
    帮助系统识别假突破，避免被市场"收割"
    """
    
    # 过滤参数
    # 🔥 调整：根据币种波动率动态调整，这里是基础值
    MIN_BREAKOUT_SIZE = 0.0015  # 最小突破幅度0.15%（从0.5%降低）
    MAX_WICK_RATIO = 0.4  # 最大影线占比40%（从50%降低，但原本是0.3，所以其实是提高）
    MIN_CONSOLIDATION_BARS = 3  # 突破前最少整理K线数（从5降低到3）
    PULLBACK_CONFIRMATION_BARS = 3  # 回调确认K线数
    
    # 🔥 新增：急速突破和小箱体参数
    CLIMAX_BARS = 3  # 急速突破的连续K线数
    CLIMAX_MOVE_THRESHOLD = 0.025  # 急速突破的累计涨跌幅阈值（2.5%）
    MIN_BOX_BARS = 3  # 小箱体最少K线数
    MAX_BOX_RANGE = 0.01  # 小箱体最大振幅（1%）
    
    def __init__(self):
        """初始化"""
        logger.info("✅ BreakoutFilter initialized - 假突破过滤器")
    
    # ═══════════════════════════════════════════════════════════
    # 1. 假突破特征识别
    # ═══════════════════════════════════════════════════════════
    
    def analyze_breakout(
        self,
        klines: List,
        breakout_level: float,
        direction: str,
        volume_analysis: Optional[Dict] = None
    ) -> BreakoutAnalysis:
        """
        综合分析突破真实性
        
        检测项目：
        1. 突破幅度（太小=假突破）
        2. K线形态（长影线=假突破）
        3. 整理时间（整理不充分=假突破）
        4. 回调确认（立即回落=假突破）
        5. 成交量配合（无量突破=假突破）
        6. 多周期确认（只有一个周期=假突破）
        
        Args:
            klines: K线数据
            breakout_level: 突破价位
            direction: 'bullish' or 'bearish'
            volume_analysis: 成交量分析结果（可选）
        
        Returns:
            BreakoutAnalysis对象
        """
        try:
            if not klines or len(klines) < 20:
                return self._create_invalid_breakout("数据不足")
            
            reasons = []
            score = 100  # 满分100，每个问题扣分
            
            opens = [float(k[1]) for k in klines]
            highs = [float(k[2]) for k in klines]
            lows = [float(k[3]) for k in klines]
            closes = [float(k[4]) for k in klines]
            volumes = [float(k[5]) for k in klines]
            
            # ===== 检测1：找突破K线 =====
            breakout_idx = self._find_breakout_candle(klines, breakout_level, direction)
            if breakout_idx is None:
                return self._create_invalid_breakout("未找到突破K线")
            
            breakout_candle = klines[breakout_idx]
            bo_open = opens[breakout_idx]
            bo_high = highs[breakout_idx]
            bo_low = lows[breakout_idx]
            bo_close = closes[breakout_idx]
            
            # ===== 检测2：突破幅度 =====
            if direction == 'bullish':
                breakout_size = (bo_close - breakout_level) / breakout_level
            else:
                breakout_size = (breakout_level - bo_close) / breakout_level
            
            # 🔥 调整评分：分级扣分，不是一刀切
            if breakout_size < self.MIN_BREAKOUT_SIZE:
                if breakout_size < self.MIN_BREAKOUT_SIZE * 0.5:  # 特别小的突破
                    score -= 25  # 从30降到25
                    reasons.append(f"❌ 突破幅度严重不足: {breakout_size*100:.2f}% (需>{self.MIN_BREAKOUT_SIZE*100}%)")
                else:  # 稍微不足
                    score -= 10  # 只成10分
                    reasons.append(f"⚠️ 突破幅度略不足: {breakout_size*100:.2f}% (需>{self.MIN_BREAKOUT_SIZE*100}%)")
            else:
                # 🔥 加分项：突破幅度大
                if breakout_size > self.MIN_BREAKOUT_SIZE * 2:
                    score += 10
                    reasons.append(f"✅ 突破幅度充足: {breakout_size*100:.2f}% (+10分)")
                else:
                    reasons.append(f"✅ 突破幅度充足: {breakout_size*100:.2f}%")
            
            # ===== 检测3：K线形态（影线过长=假突破） =====
            k_range = bo_high - bo_low
            if direction == 'bullish':
                # 上影线过长
                upper_wick = bo_high - max(bo_open, bo_close)
                wick_ratio = upper_wick / k_range if k_range > 0 else 0
                
                # 🔥 调整：影线评分分级
                if wick_ratio > self.MAX_WICK_RATIO:
                    if wick_ratio > 0.6:  # 特别长的影线
                        score -= 20  # 从25降到20
                        reasons.append(f"❌ 上影线过长: {wick_ratio*100:.0f}% (拒绝信号)")
                    else:  # 稍长的影线（40%-60%）
                        score -= 8  # 只扣8分
                        reasons.append(f"⚠️ 上影线偏长: {wick_ratio*100:.0f}%")
                else:
                    reasons.append(f"✅ K线形态良好: 上影{wick_ratio*100:.0f}%")
            else:
                # 下影线过长
                lower_wick = min(bo_open, bo_close) - bo_low
                wick_ratio = lower_wick / k_range if k_range > 0 else 0
                
                # 🔥 调整：影线评分分级
                if wick_ratio > self.MAX_WICK_RATIO:
                    if wick_ratio > 0.6:  # 特别长的影线
                        score -= 20  # 从25降到20
                        reasons.append(f"❌ 下影线过长: {wick_ratio*100:.0f}% (拒绝信号)")
                    else:  # 稍长的影线（40%-60%）
                        score -= 8  # 只扣8分
                        reasons.append(f"⚠️ 下影线偏长: {wick_ratio*100:.0f}%")
                else:
                    reasons.append(f"✅ K线形态良好: 下影{wick_ratio*100:.0f}%")
            
            # ===== 检测4：整理时间（突破前是否充分整理） =====
            consolidation_bars = self._measure_consolidation(klines[:breakout_idx], breakout_level)
            # 🔥 调整：整理时间评分分级
            if consolidation_bars < self.MIN_CONSOLIDATION_BARS:
                if consolidation_bars < 2:  # 几乎没整理
                    score -= 15  # 从20降到15
                    reasons.append(f"❌ 整理严重不足: {consolidation_bars}根K线 (需>{self.MIN_CONSOLIDATION_BARS}根)")
                else:  # 稍微不足（2-3根）
                    score -= 8  # 只扣8分
                    reasons.append(f"⚠️ 整理略不足: {consolidation_bars}根K线 (需>{self.MIN_CONSOLIDATION_BARS}根)")
            else:
                # 🔥 加分项：充分整理
                if consolidation_bars >= 10:
                    score += 5
                    reasons.append(f"✅ 充分整理: {consolidation_bars}根K线 (+5分)")
                else:
                    reasons.append(f"✅ 充分整理: {consolidation_bars}根K线")
            
            # 🔥🔥🔥 新增检测4.5：急速突破检测 =====
            is_climax = self._is_climax_breakout(klines[:breakout_idx+1], breakout_idx, direction)
            if is_climax:
                score -= 30  # 急速突破大幅扣分
                reasons.append("❌ 急速突破：连续大K线无停顿，容易假突破 (-30分)")
            
            # ===== 检测5：回调确认（突破后是否立即回落） =====
            post_breakout = klines[breakout_idx+1:breakout_idx+1+self.PULLBACK_CONFIRMATION_BARS]
            if len(post_breakout) >= self.PULLBACK_CONFIRMATION_BARS:
                pullback_detected, pullback_severity = self._check_pullback(
                    post_breakout, breakout_level, direction
                )
                
                if pullback_detected:
                    if pullback_severity > 0.5:  # 回调超过50%
                        score -= 20  # 🔥 从30降到20
                        reasons.append(f"❌ 严重回调: 突破后回调{pullback_severity*100:.0f}%")
                    elif pullback_severity > 0.3:  # 回调30-50%
                        score -= 10  # 🔥 中等回调成10分
                        reasons.append(f"⚠️ 中等回调: {pullback_severity*100:.0f}%")
                    else:  # 回调小于30%
                        score -= 5  # 🔥 轻微回调只扣5分
                        reasons.append(f"ℹ️ 轻微回调: {pullback_severity*100:.0f}%")
                else:
                    score += 5  # 🔥 无回调加分
                    reasons.append(f"✅ 突破后持续: 无回调 (+5分)")
            
            # ===== 检测6：成交量配合 =====
            # 🔥 调整：成交量评分改为加分项，而不是扣分项
            if volume_analysis:
                breakout_confirmed = volume_analysis.get('breakout_confirmed')
                desc = str(volume_analysis.get('description', ''))
                
                # 🔥 检查描述中的关键词来加分
                if '爆量' in desc:
                    score += 10  # 爆量加10分
                    reasons.append("✅ 成交量爆量支持 (+10分)")
                elif '放量' in desc or '成交量增加' in desc:
                    score += 5  # 放量加5分
                    reasons.append("✅ 成交量放大 (+5分)")
                elif breakout_confirmed:
                    if breakout_confirmed.confidence >= 0.75:
                        score += 8  # 高置信度加8分
                        reasons.append(f"✅ 成交量确认: {breakout_confirmed.description} (+8分)")
                    elif breakout_confirmed.confidence >= 0.5:
                        score += 3  # 中置信度加3分
                        reasons.append(f"✅ 成交量支持: {breakout_confirmed.description} (+3分)")
                    else:
                        # 低置信度不扣分，只提示
                        reasons.append(f"⚠️ 成交量偏弱: {breakout_confirmed.description}")
                else:
                    # 无数据不扣分，只提示
                    reasons.append("⚠️ 无成交量数据")
            else:
                # 未提供分析不扣分，只提示
                reasons.append("⚠️ 未提供成交量分析")
            
            # ===== 转换为等级 =====
            grade, confidence, is_valid = self._score_to_grade(score)
            
            # ===== 检测陷阱 =====
            # 🔥 修复：只有在找到突破K线且质量差时才标记为trap
            # F级（未找到突破K线）不应该标记为trap，那只是还没突破
            trap_detected = False
            trap_type = None
            reverse_opportunity = False
            reverse_direction = None
            
            # 🔥 只有D级（明确的弱突破）才标记为trap，F级不标记
            if score < 50 and grade == 'D':  # D级=有突破但质量差
                trap_detected = True
                trap_type = 'bull_trap' if direction == 'bullish' else 'bear_trap'
                reverse_opportunity = True
                reverse_direction = 'short' if direction == 'bullish' else 'long'
                reasons.append(f"🚨 检测到{trap_type}: 建议反向{reverse_direction}")
            
            description = self._generate_description(
                is_valid, grade, direction, trap_detected, trap_type
            )
            
            return BreakoutAnalysis(
                is_valid=is_valid,
                grade=grade,
                confidence=confidence,
                trap_detected=trap_detected,
                trap_type=trap_type,
                reverse_opportunity=reverse_opportunity,
                reverse_direction=reverse_direction,
                description=description,
                reasons=reasons,
                data={
                    'score': score,
                    'breakout_size': breakout_size,
                    'consolidation_bars': consolidation_bars,
                    'breakout_level': breakout_level
                }
            )
        
            # 🔥🔥🔥 新增：突破-回调-再突破模式检测
            pullback_pattern = self._identify_pullback_breakout_pattern(
                klines, breakout_idx, breakout_level, direction
            )
            if pullback_pattern['found']:
                score += 20  # 最佳入场模式大幅加分
                reasons.append(f"✅ 突破-回调-再突破模式 (+20分)")
                reasons.append(f"   止损位: {pullback_pattern['stop_level']:.2f}")
                reasons.append(f"   盈亏比: {pullback_pattern['risk_reward']:.1f}")
            
            # 🔥🔥🔥 新增：小箱体识别（突破前压力蓄积）
            pre_box = self._find_pre_breakout_box(klines[:breakout_idx], breakout_level)
            if pre_box['found']:
                score += 10  # 有小箱体加分
                reasons.append(f"✅ 突破前小箱体压力蓄积 (+10分)")
                reasons.append(f"   箱体范围: {pre_box['range']:.2%}")
                reasons.append(f"   建议止损: {pre_box['stop_level']:.2f}")
            
        except Exception as e:
            logger.error(f"❌ 突破分析失败: {e}")
            return self._create_invalid_breakout(f"分析失败: {e}")
    
    # ═══════════════════════════════════════════════════════════
    # 2. 多周期确认机制
    # ═══════════════════════════════════════════════════════════
    
    def multi_timeframe_confirmation(
        self,
        klines_dict: Dict[str, List],
        breakout_level: float,
        direction: str
    ) -> Dict[str, Any]:
        """
        多时间周期突破确认
        
        真突破应该在多个时间周期都得到确认：
        - 5m突破但15m未突破 = 假突破
        - 15m突破但1h未突破 = 弱突破
        - 5m+15m+1h都突破 = 强突破
        
        Args:
            klines_dict: {'5m': [...], '15m': [...], '1h': [...]}
            breakout_level: 突破价位
            direction: 'bullish' or 'bearish'
        
        Returns:
            {
                'confirmed_timeframes': ['5m', '15m'],
                'total_timeframes': 3,
                'confirmation_rate': 0.66,
                'strongest_timeframe': '15m',
                'is_confirmed': True/False,
                'description': str
            }
        """
        try:
            confirmed_tfs = []
            breakout_sizes = {}
            
            for tf, klines in klines_dict.items():
                if not klines or len(klines) < 5:
                    continue
                
                # 检查该周期是否突破
                current_price = float(klines[-1][4])
                
                if direction == 'bullish' and current_price > breakout_level * 1.002:
                    confirmed_tfs.append(tf)
                    breakout_sizes[tf] = (current_price - breakout_level) / breakout_level
                elif direction == 'bearish' and current_price < breakout_level * 0.998:
                    confirmed_tfs.append(tf)
                    breakout_sizes[tf] = (breakout_level - current_price) / breakout_level
            
            total_tfs = len(klines_dict)
            confirmation_rate = len(confirmed_tfs) / total_tfs if total_tfs > 0 else 0
            
            # 找突破最明显的周期
            strongest_tf = max(breakout_sizes.items(), key=lambda x: x[1])[0] if breakout_sizes else None
            
            # 判断是否确认
            is_confirmed = confirmation_rate >= 0.5  # 至少50%的周期确认
            
            # 生成描述
            if confirmation_rate >= 0.75:
                description = f"✅ 强突破: {len(confirmed_tfs)}/{total_tfs}周期确认 ({confirmed_tfs})"
            elif confirmation_rate >= 0.5:
                description = f"🟡 中等突破: {len(confirmed_tfs)}/{total_tfs}周期确认 ({confirmed_tfs})"
            else:
                description = f"❌ 弱突破: 仅{len(confirmed_tfs)}/{total_tfs}周期确认 ({confirmed_tfs})"
            
            return {
                'confirmed_timeframes': confirmed_tfs,
                'total_timeframes': total_tfs,
                'confirmation_rate': confirmation_rate,
                'strongest_timeframe': strongest_tf,
                'is_confirmed': is_confirmed,
                'description': description,
                'breakout_sizes': breakout_sizes
            }
        
        except Exception as e:
            logger.error(f"❌ 多周期确认失败: {e}")
            return {
                'confirmed_timeframes': [],
                'total_timeframes': 0,
                'confirmation_rate': 0,
                'strongest_timeframe': None,
                'is_confirmed': False,
                'description': f'分析失败: {e}'
            }
    
    # ═══════════════════════════════════════════════════════════
    # 3. 陷阱模式识别（Bull Trap / Bear Trap）
    # ═══════════════════════════════════════════════════════════
    
    def detect_trap_pattern(self, klines: List, support_resistance: float) -> Optional[Dict[str, Any]]:
        """
        识别陷阱模式
        
        Bull Trap（多头陷阱）：
        1. 价格突破阻力位
        2. 成交量不配合（缩量突破）
        3. 迅速回落到阻力位下方
        4. 诱多后砸盘
        
        Bear Trap（空头陷阱）：
        1. 价格跌破支撑位
        2. 成交量不配合
        3. 迅速反弹到支撑位上方
        4. 诱空后拉升
        
        Returns:
            {
                'trap_type': 'bull_trap' or 'bear_trap',
                'confidence': 0.0-1.0,
                'trap_level': float,
                'reverse_direction': 'long' or 'short',
                'description': str
            }
        """
        try:
            if not klines or len(klines) < 10:
                return None
            
            closes = [float(k[4]) for k in klines]
            highs = [float(k[2]) for k in klines]
            lows = [float(k[3]) for k in klines]
            volumes = [float(k[5]) for k in klines]
            
            current_price = closes[-1]
            avg_volume = np.mean(volumes[-20:-5])
            
            # 检测Bull Trap
            for i in range(len(klines) - 5, len(klines) - 1):
                # 1. 突破阻力位
                if highs[i] > support_resistance * 1.005 and closes[i] > support_resistance:
                    # 2. 成交量检查
                    volume_ratio = volumes[i] / avg_volume if avg_volume > 0 else 0
                    
                    # 3. 后续回落
                    post_candles = closes[i+1:min(i+4, len(closes))]
                    fell_back = any(c < support_resistance * 0.995 for c in post_candles) if post_candles else False
                    
                    if fell_back and volume_ratio < 1.2:  # 缩量突破且回落
                        confidence = 0.75 if volume_ratio < 0.8 else 0.65
                        
                        return {
                            'trap_type': 'bull_trap',
                            'confidence': confidence,
                            'trap_level': support_resistance,
                            'reverse_direction': 'short',
                            'description': (
                                f"🚨 多头陷阱: 突破${support_resistance:.2f}后回落, "
                                f"成交量{volume_ratio:.1f}x → 建议做空"
                            )
                        }
            
            # 检测Bear Trap
            for i in range(len(klines) - 5, len(klines) - 1):
                # 1. 跌破支撑位
                if lows[i] < support_resistance * 0.995 and closes[i] < support_resistance:
                    # 2. 成交量检查
                    volume_ratio = volumes[i] / avg_volume if avg_volume > 0 else 0
                    
                    # 3. 后续反弹
                    post_candles = closes[i+1:min(i+4, len(closes))]
                    bounced_back = any(c > support_resistance * 1.005 for c in post_candles) if post_candles else False
                    
                    if bounced_back and volume_ratio < 1.2:
                        confidence = 0.75 if volume_ratio < 0.8 else 0.65
                        
                        return {
                            'trap_type': 'bear_trap',
                            'confidence': confidence,
                            'trap_level': support_resistance,
                            'reverse_direction': 'long',
                            'description': (
                                f"🚨 空头陷阱: 跌破${support_resistance:.2f}后反弹, "
                                f"成交量{volume_ratio:.1f}x → 建议做多"
                            )
                        }
            
            return None
        
        except Exception as e:
            logger.error(f"❌ 陷阱模式识别失败: {e}")
            return None
    
    # ═══════════════════════════════════════════════════════════
    # 公共接口方法（更新版）
    # ═══════════════════════════════════════════════════════════
    
    def validate_breakout(
        self,
        symbol: str,
        klines_15m: List,
        breakout_level: float,
        breakout_direction: str,
        current_price: float,
        volume_data: Dict = None,
        multi_tf_klines: Dict = None
    ) -> Dict:
        """
        验证突破的有效性（优化版）
        
        新增功能：
        1. 急速突破过滤
        2. 突破-回调-再突破识别
        3. 小箱体止损优化
        
        Args:
            symbol: 交易对
            klines_15m: 15分钟K线数据
            breakout_level: 突破位
            breakout_direction: 'bullish' 或 'bearish'
            current_price: 当前价格
            volume_data: 成交量数据
            multi_tf_klines: 多周期K线数据
        
        Returns:
            {
                'is_valid': bool,
                'breakout_grade': str,
                'confidence': float,
                'reasons': [],
                'mtf_confirmation': {},
                'suggested_stop': float,  # 建议止损位
                'risk_reward': float,  # 盈亏比
                'pattern_type': str  # 'climax', 'pullback_breakout', 'box_breakout', 'normal'
            }
        """
        try:
            # 基础突破分析
            analysis = self.analyze_breakout(
                klines_15m,
                breakout_level,
                breakout_direction,
                volume_data
            )
            
            # 多周期确认
            mtf_confirmation = None
            if multi_tf_klines:
                mtf_confirmation = self.multi_timeframe_confirmation(
                    multi_tf_klines,
                    breakout_level,
                    breakout_direction
                )
            
            # 整合结果
            result = {
                'is_valid': analysis.is_valid,
                'breakout_grade': analysis.grade,
                'confidence': analysis.confidence,
                'reasons': analysis.reasons,
                'trap_detected': analysis.trap_detected,
                'trap_type': analysis.trap_type,
                'reverse_opportunity': analysis.reverse_opportunity,
                'reverse_direction': analysis.reverse_direction,
                'description': analysis.description
            }
            
            # 添加多周期确认
            if mtf_confirmation:
                result['mtf_confirmation'] = mtf_confirmation
                result['confirmed_timeframes'] = mtf_confirmation.get('confirmed_timeframes', [])
                result['confirmation_count'] = len(mtf_confirmation.get('confirmed_timeframes', []))
            
            # 从分析数据中提取额外信息
            if analysis.data:
                # 检查是否有特殊模式
                pattern_type = 'normal'
                suggested_stop = None
                risk_reward = 0
                
                # 检查急速突破（在reasons中）
                if any('急速突破' in r for r in analysis.reasons):
                    pattern_type = 'climax'
                    logger.warning(f"⚠️ {symbol} - 急速突破，不建议追高/追低")
                
                # 检查突破-回调-再突破（在reasons中）
                if any('突破-回调-再突破' in r for r in analysis.reasons):
                    pattern_type = 'pullback_breakout'
                    # 从reasons中提取止损和盈亏比信息
                    for r in analysis.reasons:
                        if '止损位:' in r:
                            try:
                                stop_str = r.split('止损位:')[1].split()[0]
                                suggested_stop = float(stop_str)
                            except:
                                pass
                        if '盈亏比:' in r:
                            try:
                                rr_str = r.split('盈亏比:')[1].split()[0]
                                risk_reward = float(rr_str)
                            except:
                                pass
                    logger.info(f"✅ {symbol} - 最佳入场模式，止损: {suggested_stop}")
                
                # 检查小箱体突破（在reasons中）
                if any('小箱体' in r for r in analysis.reasons):
                    pattern_type = 'box_breakout'
                    # 从reasons中提取止损信息
                    for r in analysis.reasons:
                        if '建议止损:' in r:
                            try:
                                stop_str = r.split('建议止损:')[1].split()[0]
                                suggested_stop = float(stop_str)
                            except:
                                pass
                    logger.info(f"✅ {symbol} - 小箱体突破，紧止损: {suggested_stop}")
                
                result['pattern_type'] = pattern_type
                result['suggested_stop'] = suggested_stop
                result['risk_reward'] = risk_reward
            
            return result
            
        except Exception as e:
            logger.error(f"突破验证失败: {e}")
            return {
                'is_valid': False,
                'breakout_grade': 'F',
                'confidence': 0,
                'reasons': [f'验证失败: {e}'],
                'pattern_type': 'error'
            }
    
    # ═══════════════════════════════════════════════════════════
    # 辅助函数
    # ═══════════════════════════════════════════════════════════
    
    def _find_breakout_candle(self, klines: List, level: float, direction: str) -> Optional[int]:
        """
        找突破K线
        🔥 调整：从最近20根K线中查找（原10根），增加找到突破的概率
        """
        search_range = min(20, len(klines))  # 最近20根，或全部K线
        for i in range(len(klines) - search_range, len(klines)):
            if i < 0:
                continue
            high = float(klines[i][2])
            low = float(klines[i][3])
            
            if direction == 'bullish' and high >= level:
                return i
            elif direction == 'bearish' and low <= level:
                return i
        
        return None
    
    def _measure_consolidation(self, klines: List, level: float, tolerance: float = 0.02) -> int:
        """测量整理K线数"""
        if not klines:
            return 0
        
        consolidation_bars = 0
        
        # 从后往前找，价格在level附近波动的K线数
        for k in reversed(klines):
            high = float(k[2])
            low = float(k[3])
            
            # 检查价格是否在level附近（容差2%）
            if abs(high - level) / level < tolerance or abs(low - level) / level < tolerance:
                consolidation_bars += 1
            else:
                break  # 遇到远离level的K线，停止计数
        
        return consolidation_bars
    
    def _check_pullback(self, post_klines: List, level: float, direction: str) -> Tuple[bool, float]:
        """检查回调"""
        if not post_klines:
            return False, 0
        
        pullback_detected = False
        max_pullback = 0
        
        for k in post_klines:
            low = float(k[3])
            high = float(k[2])
            
            if direction == 'bullish' and low < level:
                pullback_detected = True
                pullback_severity = (level - low) / level
                max_pullback = max(max_pullback, pullback_severity)
            elif direction == 'bearish' and high > level:
                pullback_detected = True
                pullback_severity = (high - level) / level
                max_pullback = max(max_pullback, pullback_severity)
        
        return pullback_detected, max_pullback
    
    def _score_to_grade(self, score: int) -> Tuple[str, float, bool]:
        """评分转等级"""
        if score >= 90:
            return 'A+', 0.95, True
        elif score >= 80:
            return 'A', 0.85, True
        elif score >= 70:
            return 'B', 0.75, True
        elif score >= 60:
            return 'C', 0.60, True
        elif score >= 50:
            return 'D', 0.45, False
        else:
            return 'F', 0.25, False
    
    def _generate_description(
        self,
        is_valid: bool,
        grade: str,
        direction: str,
        trap_detected: bool,
        trap_type: Optional[str]
    ) -> str:
        """生成描述"""
        if trap_detected:
            return f"🚨 假突破-{trap_type}: {direction}突破失败 (评级{grade})"
        elif is_valid:
            return f"✅ 真突破确认: {direction}突破有效 (评级{grade})"
        else:
            return f"⚠️ 突破可疑: {direction}突破质量不足 (评级{grade})"
    
    def _create_invalid_breakout(self, reason: str) -> BreakoutAnalysis:
        """创建无效突破"""
        return BreakoutAnalysis(
            is_valid=False,
            grade='F',
            confidence=0,
            trap_detected=False,
            trap_type=None,
            reverse_opportunity=False,
            reverse_direction=None,
            description=f"❌ 无效突破: {reason}",
            reasons=[reason]
        )
    
    # 🔥🔥🔥 新增辅助函数：急速突破检测
    def _is_climax_breakout(self, klines: List, breakout_idx: int, direction: str) -> bool:
        """
        检测急速突破（连续大K线无停顿）
        
        急速突破特征：
        1. 连续3根或以上同向大K线
        2. 累计涨跌幅超过2.5%
        3. 没有停顿或回调
        4. 容易出现假突破
        
        Args:
            klines: K线数据
            breakout_idx: 突破K线索引
            direction: 突破方向
        
        Returns:
            是否是急速突破
        """
        try:
            # 检查突破前的3根K线
            if breakout_idx < self.CLIMAX_BARS:
                return False
            
            start_idx = breakout_idx - self.CLIMAX_BARS + 1
            climax_klines = klines[start_idx:breakout_idx+1]
            
            # 计算累计涨跌幅
            first_open = float(climax_klines[0][1])
            last_close = float(climax_klines[-1][4])
            
            if direction == 'bullish':
                total_move = (last_close - first_open) / first_open
                # 检查是否都是阳线
                all_bullish = all(float(k[4]) > float(k[1]) for k in climax_klines)
                # 检查是否有明显回调
                no_pullback = all(float(k[3]) >= float(climax_klines[i][4]) 
                                 for i, k in enumerate(climax_klines[1:]))
                
                is_climax = (total_move > self.CLIMAX_MOVE_THRESHOLD and 
                           all_bullish and no_pullback)
            else:
                total_move = (first_open - last_close) / first_open
                # 检查是否都是阴线
                all_bearish = all(float(k[4]) < float(k[1]) for k in climax_klines)
                # 检查是否有明显回调
                no_pullback = all(float(k[2]) <= float(climax_klines[i][4]) 
                                 for i, k in enumerate(climax_klines[1:]))
                
                is_climax = (total_move > self.CLIMAX_MOVE_THRESHOLD and 
                           all_bearish and no_pullback)
            
            if is_climax:
                logger.warning(f"⚠️ 检测到急速突破: {self.CLIMAX_BARS}根K线累计{total_move*100:.1f}%")
            
            return is_climax
            
        except Exception as e:
            logger.error(f"急速突破检测失败: {e}")
            return False
    
    # 🔥🔥🔥 新增辅助函数：突破-回调-再突破模式识别
    def _identify_pullback_breakout_pattern(
        self, 
        klines: List, 
        breakout_idx: int, 
        breakout_level: float, 
        direction: str
    ) -> Dict:
        """
        识别突破-回调-再突破模式（最佳入场点）
        
        模式特征：
        1. 初始突破
        2. 回调到突破点附近（创建支撑）
        3. 再次突破（确认）
        
        Args:
            klines: K线数据
            breakout_idx: 当前突破K线索引
            breakout_level: 突破位
            direction: 突破方向
        
        Returns:
            {
                'found': bool,
                'pullback_low/high': float,  # 回调最低/最高点
                'stop_level': float,  # 建议止损位
                'risk_reward': float  # 盈亏比
            }
        """
        try:
            # 需要至少10根K线来识别模式
            if breakout_idx < 10:
                return {'found': False}
            
            # 查找之前是否有初始突破
            initial_breakout_idx = None
            for i in range(max(0, breakout_idx-20), breakout_idx-3):
                high = float(klines[i][2])
                low = float(klines[i][3])
                
                if direction == 'bullish' and high > breakout_level:
                    initial_breakout_idx = i
                    break
                elif direction == 'bearish' and low < breakout_level:
                    initial_breakout_idx = i
                    break
            
            if initial_breakout_idx is None:
                return {'found': False}
            
            # 检查回调
            pullback_klines = klines[initial_breakout_idx+1:breakout_idx]
            if len(pullback_klines) < 2:
                return {'found': False}
            
            if direction == 'bullish':
                # 找回调最低点
                pullback_low = min(float(k[3]) for k in pullback_klines)
                # 检查是否回调到突破点附近（±1%）
                if abs(pullback_low - breakout_level) / breakout_level > 0.01:
                    return {'found': False}
                
                # 计算盈亏比
                stop_level = pullback_low - (breakout_level - pullback_low) * 0.2
                target = breakout_level + (breakout_level - pullback_low) * 2
                risk = breakout_level - stop_level
                reward = target - breakout_level
                risk_reward = reward / risk if risk > 0 else 0
                
                logger.info(f"✅ 发现突破-回调-再突破模式（做多）")
                logger.info(f"   回调低点: {pullback_low:.2f}, 止损: {stop_level:.2f}")
                
                return {
                    'found': True,
                    'pullback_low': pullback_low,
                    'stop_level': stop_level,
                    'risk_reward': risk_reward
                }
            else:
                # 找回调最高点
                pullback_high = max(float(k[2]) for k in pullback_klines)
                # 检查是否回调到突破点附近（±1%）
                if abs(pullback_high - breakout_level) / breakout_level > 0.01:
                    return {'found': False}
                
                # 计算盈亏比
                stop_level = pullback_high + (pullback_high - breakout_level) * 0.2
                target = breakout_level - (pullback_high - breakout_level) * 2
                risk = stop_level - breakout_level
                reward = breakout_level - target
                risk_reward = reward / risk if risk > 0 else 0
                
                logger.info(f"✅ 发现突破-回调-再突破模式（做空）")
                logger.info(f"   回调高点: {pullback_high:.2f}, 止损: {stop_level:.2f}")
                
                return {
                    'found': True,
                    'pullback_high': pullback_high,
                    'stop_level': stop_level,
                    'risk_reward': risk_reward
                }
                
        except Exception as e:
            logger.error(f"模式识别失败: {e}")
            return {'found': False}
    
    # 🔥🔥🔥 新增辅助函数：小箱体识别
    def _find_pre_breakout_box(self, klines: List, breakout_level: float) -> Dict:
        """
        识别突破前的小箱体（压力蓄积）
        
        小箱体特征：
        1. 3根或以上K线
        2. 振幅小于1%
        3. 紧贴突破位
        
        Args:
            klines: 突破前的K线数据
            breakout_level: 突破位
        
        Returns:
            {
                'found': bool,
                'box_high': float,
                'box_low': float,
                'range': float,  # 箱体振幅
                'bars': int,  # 箱体K线数
                'stop_level': float  # 建议止损位
            }
        """
        try:
            if len(klines) < self.MIN_BOX_BARS:
                return {'found': False}
            
            # 从后往前找小箱体
            box_bars = 0
            box_high = 0
            box_low = float('inf')
            
            for k in reversed(klines[-20:]):  # 检查最近20根
                high = float(k[2])
                low = float(k[3])
                
                # 更新箱体边界
                temp_high = max(box_high, high) if box_bars > 0 else high
                temp_low = min(box_low, low) if box_bars > 0 else low
                
                # 计算振幅
                box_range = (temp_high - temp_low) / breakout_level if breakout_level > 0 else 0
                
                # 检查是否超出最大振幅
                if box_range > self.MAX_BOX_RANGE:
                    break
                
                box_high = temp_high
                box_low = temp_low
                box_bars += 1
                
                # 检查是否达到最小K线数
                if box_bars >= self.MIN_BOX_BARS:
                    # 检查箱体是否紧贴突破位（±2%）
                    distance_to_level = min(
                        abs(box_high - breakout_level) / breakout_level,
                        abs(box_low - breakout_level) / breakout_level
                    )
                    
                    if distance_to_level < 0.02:
                        # 止损设在箱体另一边
                        if box_high >= breakout_level:  # 上方突破
                            stop_level = box_low
                        else:  # 下方突破
                            stop_level = box_high
                        
                        logger.info(f"✅ 发现突破前小箱体: {box_bars}根K线, 振幅{box_range*100:.1f}%")
                        
                        return {
                            'found': True,
                            'box_high': box_high,
                            'box_low': box_low,
                            'range': box_range,
                            'bars': box_bars,
                            'stop_level': stop_level
                        }
            
            return {'found': False}
            
        except Exception as e:
            logger.error(f"小箱体识别失败: {e}")
            return {'found': False}


# 测试代码
if __name__ == "__main__":
    breakout_filter = BreakoutFilter()
    logger.info("Breakout Filter测试模块已加载")

