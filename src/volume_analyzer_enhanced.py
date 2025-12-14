# -*- coding: utf-8 -*-
"""
成交量分析增强模块（Volume Analyzer Enhanced）

核心功能：
1. 突破成交量确认 - 真突破 vs 假突破
2. 量价背离识别 - 顶背离/底背离预警
3. 成交量异常检测 - 爆量/缩量信号
4. 买卖压力分析 - Delta/CVD分析
5. 成交量形态 - Climax Volume, Exhaustion

设计理念：
- "量在价先" - 成交量是价格的先行指标
- 量价配合 - 价涨量增=健康，价涨量减=危险
- 防止假突破 - 无量突破=假突破
- 识别机构行为 - 大量异常=机构动作

作者：AI Trading System
日期：2024
"""

from typing import Dict, List, Any, Optional, Tuple
from loguru import logger
import numpy as np
from dataclasses import dataclass


@dataclass
class VolumeSignal:
    """成交量信号"""
    signal_type: str  # 'breakout_confirmed', 'divergence', 'climax', 'exhaustion'
    direction: str  # 'bullish', 'bearish', 'neutral'
    strength: float  # 0.0-1.0
    confidence: float  # 0.0-1.0
    description: str
    data: Dict[str, Any] = None


class VolumeAnalyzerEnhanced:
    """
    成交量分析增强器
    
    弥补系统"只看价格不看量"的缺陷
    """
    
    # 分析参数
    VOLUME_SPIKE_THRESHOLD = 2.0  # 爆量阈值（2倍平均量）
    VOLUME_DRY_THRESHOLD = 0.5  # 缩量阈值（0.5倍平均量）
    DIVERGENCE_LOOKBACK = 10  # 背离检测回溯期
    CLIMAX_THRESHOLD = 3.0  # Climax阈值（3倍平均量）
    
    def __init__(self):
        """初始化"""
        logger.info("✅ VolumeAnalyzerEnhanced initialized - 成交量分析增强器")
    
    # ═══════════════════════════════════════════════════════════
    # 1. 突破成交量确认 - 防止假突破
    # ═══════════════════════════════════════════════════════════
    
    def confirm_breakout_with_volume(
        self, 
        klines: List, 
        breakout_price: float,
        direction: str
    ) -> VolumeSignal:
        """
        用成交量确认突破真实性
        
        真突破特征：
        1. 突破K线成交量 > 平均量的1.5倍
        2. 突破后3根K线的平均量 > 平均量
        3. 价格持续在突破方向移动
        
        假突破特征：
        1. 突破K线成交量正常或缩量
        2. 突破后迅速回落
        3. 成交量衰减
        
        Args:
            klines: K线数据
            breakout_price: 突破价位
            direction: 'bullish' or 'bearish'
        
        Returns:
            VolumeSignal对象
        """
        try:
            if not klines or len(klines) < 30:
                return self._empty_signal("数据不足")
            
            volumes = [float(k[5]) for k in klines]
            closes = [float(k[4]) for k in klines]
            highs = [float(k[2]) for k in klines]
            lows = [float(k[3]) for k in klines]
            
            # 计算平均成交量（前20根）
            avg_volume = np.mean(volumes[-30:-10])
            
            # 找突破K线（最近10根内）
            breakout_idx = None
            for i in range(len(klines) - 10, len(klines)):
                if direction == 'bullish' and highs[i] >= breakout_price:
                    breakout_idx = i
                    break
                elif direction == 'bearish' and lows[i] <= breakout_price:
                    breakout_idx = i
                    break
            
            if breakout_idx is None:
                return self._empty_signal("未找到突破K线")
            
            # 突破K线的成交量
            breakout_volume = volumes[breakout_idx]
            volume_ratio = breakout_volume / avg_volume if avg_volume > 0 else 0
            
            # 突破后的成交量（最多3根）
            post_breakout_volumes = volumes[breakout_idx+1:min(breakout_idx+4, len(volumes))]
            post_avg_volume = np.mean(post_breakout_volumes) if post_breakout_volumes else 0
            post_volume_ratio = post_avg_volume / avg_volume if avg_volume > 0 else 0
            
            # 价格持续性检查
            post_closes = closes[breakout_idx+1:min(breakout_idx+4, len(closes))]
            if direction == 'bullish':
                price_sustained = all(c > breakout_price * 0.995 for c in post_closes) if post_closes else False
            else:
                price_sustained = all(c < breakout_price * 1.005 for c in post_closes) if post_closes else False
            
            # 综合判断
            if volume_ratio >= 1.5 and post_volume_ratio >= 1.0 and price_sustained:
                # 真突破
                strength = min(1.0, (volume_ratio - 1.0) / 2.0)  # 1.5倍=0.25, 3倍=1.0
                confidence = 0.85 if volume_ratio >= 2.0 else 0.75
                description = (
                    f"✅ 真突破确认: 突破量{volume_ratio:.1f}x, "
                    f"后续量{post_volume_ratio:.1f}x, 价格持续"
                )
            elif volume_ratio >= 1.5 and not price_sustained:
                # 成交量够但价格未持续
                strength = 0.5
                confidence = 0.50
                description = (
                    f"⚠️ 突破待观察: 突破量{volume_ratio:.1f}x充足, "
                    f"但价格未能持续突破方向"
                )
            elif volume_ratio < 1.0:
                # 缩量突破=假突破
                strength = 0.1
                confidence = 0.20
                description = (
                    f"❌ 假突破警告: 突破量仅{volume_ratio:.1f}x (缩量), "
                    f"极可能回落"
                )
            else:
                # 量能中等
                strength = 0.6
                confidence = 0.60
                description = (
                    f"🟡 突破中性: 突破量{volume_ratio:.1f}x, "
                    f"需观察后续量能"
                )
            
            return VolumeSignal(
                signal_type='breakout_confirmed',
                direction=direction,
                strength=strength,
                confidence=confidence,
                description=description,
                data={
                    'breakout_volume': breakout_volume,
                    'avg_volume': avg_volume,
                    'volume_ratio': volume_ratio,
                    'post_volume_ratio': post_volume_ratio,
                    'price_sustained': price_sustained
                }
            )
        
        except Exception as e:
            logger.error(f"❌ 突破成交量确认失败: {e}")
            return self._empty_signal(f"分析失败: {e}")
    
    # ═══════════════════════════════════════════════════════════
    # 2. 量价背离识别 - 预警趋势反转
    # ═══════════════════════════════════════════════════════════
    
    def detect_volume_price_divergence(self, klines: List) -> Optional[VolumeSignal]:
        """
        识别量价背离
        
        顶背离（看跌信号）：
        - 价格创新高（Higher High）
        - 成交量创新低（Lower Volume）
        - 说明上涨动能衰竭
        
        底背离（看涨信号）：
        - 价格创新低（Lower Low）
        - 成交量创新低（Lower Volume）
        - 说明下跌动能衰竭
        
        Returns:
            VolumeSignal对象
        """
        try:
            if not klines or len(klines) < 30:
                return None
            
            closes = [float(k[4]) for k in klines]
            volumes = [float(k[5]) for k in klines]
            highs = [float(k[2]) for k in klines]
            lows = [float(k[3]) for k in klines]
            
            # 只看最近的数据
            recent_closes = closes[-self.DIVERGENCE_LOOKBACK:]
            recent_volumes = volumes[-self.DIVERGENCE_LOOKBACK:]
            recent_highs = highs[-self.DIVERGENCE_LOOKBACK:]
            recent_lows = lows[-self.DIVERGENCE_LOOKBACK:]
            
            # 找价格的摆动高低点
            price_highs = self._find_peaks(recent_highs)
            price_lows = self._find_troughs(recent_lows)
            
            # ===== 检测顶背离 =====
            if len(price_highs) >= 2:
                # 最近两个高点
                last_high_idx = price_highs[-1]
                prev_high_idx = price_highs[-2]
                
                last_high_price = recent_highs[last_high_idx]
                prev_high_price = recent_highs[prev_high_idx]
                
                # 价格创新高
                if last_high_price > prev_high_price:
                    # 对应的成交量
                    last_high_volume = recent_volumes[last_high_idx]
                    prev_high_volume = recent_volumes[prev_high_idx]
                    
                    # 成交量降低
                    if last_high_volume < prev_high_volume * 0.9:
                        divergence_strength = (prev_high_volume - last_high_volume) / prev_high_volume
                        
                        # 量能衰减越多，背离越强
                        strength = min(1.0, divergence_strength * 2)  # 50%衰减=1.0
                        confidence = 0.80 if divergence_strength > 0.3 else 0.65
                        
                        description = (
                            f"⚠️ 顶背离: 价格新高${last_high_price:.2f} > ${prev_high_price:.2f}, "
                            f"但成交量下降{divergence_strength*100:.0f}% "
                            f"({last_high_volume:.0f} < {prev_high_volume:.0f})"
                        )
                        
                        return VolumeSignal(
                            signal_type='divergence',
                            direction='bearish',
                            strength=strength,
                            confidence=confidence,
                            description=description,
                            data={
                                'divergence_type': 'bearish',
                                'last_high_price': last_high_price,
                                'prev_high_price': prev_high_price,
                                'last_high_volume': last_high_volume,
                                'prev_high_volume': prev_high_volume,
                                'volume_drop_pct': divergence_strength
                            }
                        )
            
            # ===== 检测底背离 =====
            if len(price_lows) >= 2:
                last_low_idx = price_lows[-1]
                prev_low_idx = price_lows[-2]
                
                last_low_price = recent_lows[last_low_idx]
                prev_low_price = recent_lows[prev_low_idx]
                
                # 价格创新低
                if last_low_price < prev_low_price:
                    last_low_volume = recent_volumes[last_low_idx]
                    prev_low_volume = recent_volumes[prev_low_idx]
                    
                    # 成交量降低
                    if last_low_volume < prev_low_volume * 0.9:
                        divergence_strength = (prev_low_volume - last_low_volume) / prev_low_volume
                        
                        strength = min(1.0, divergence_strength * 2)
                        confidence = 0.80 if divergence_strength > 0.3 else 0.65
                        
                        description = (
                            f"✅ 底背离: 价格新低${last_low_price:.2f} < ${prev_low_price:.2f}, "
                            f"但成交量下降{divergence_strength*100:.0f}% "
                            f"({last_low_volume:.0f} < {prev_low_volume:.0f})"
                        )
                        
                        return VolumeSignal(
                            signal_type='divergence',
                            direction='bullish',
                            strength=strength,
                            confidence=confidence,
                            description=description,
                            data={
                                'divergence_type': 'bullish',
                                'last_low_price': last_low_price,
                                'prev_low_price': prev_low_price,
                                'last_low_volume': last_low_volume,
                                'prev_low_volume': prev_low_volume,
                                'volume_drop_pct': divergence_strength
                            }
                        )
            
            return None
        
        except Exception as e:
            logger.error(f"❌ 量价背离检测失败: {e}")
            return None
    
    # ═══════════════════════════════════════════════════════════
    # 3. 成交量异常检测 - 识别机构动作
    # ═══════════════════════════════════════════════════════════
    
    def detect_volume_anomaly(self, klines: List) -> List[VolumeSignal]:
        """
        检测成交量异常
        
        爆量（Volume Spike）：
        - 成交量 > 平均量的2倍
        - 可能是机构建仓/出货
        
        缩量（Volume Dry）：
        - 成交量 < 平均量的0.5倍
        - 市场观望，流动性差
        
        Climax Volume（高潮量）：
        - 成交量 > 平均量的3倍
        - 往往是趋势反转信号
        
        Returns:
            VolumeSignal列表
        """
        signals = []
        
        try:
            if not klines or len(klines) < 30:
                return signals
            
            volumes = [float(k[5]) for k in klines]
            closes = [float(k[4]) for k in klines]
            opens = [float(k[1]) for k in klines]
            
            # 计算平均成交量
            avg_volume = np.mean(volumes[-30:-5])
            
            # 检查最近5根K线
            for i in range(len(volumes) - 5, len(volumes)):
                volume = volumes[i]
                volume_ratio = volume / avg_volume if avg_volume > 0 else 0
                
                # K线方向
                k_direction = 'bullish' if closes[i] > opens[i] else 'bearish'
                
                # ===== 高潮量 (Climax Volume) =====
                if volume_ratio >= self.CLIMAX_THRESHOLD:
                    # 高潮量往往是反转信号（买盘/卖盘耗尽）
                    strength = min(1.0, (volume_ratio - 3.0) / 3.0)
                    confidence = 0.75
                    
                    # 方向：与K线方向相反（反转信号）
                    signal_direction = 'bearish' if k_direction == 'bullish' else 'bullish'
                    
                    description = (
                        f"🔥 高潮量: {volume_ratio:.1f}x平均量, "
                        f"K线{k_direction} → 预期反转{signal_direction}"
                    )
                    
                    signals.append(VolumeSignal(
                        signal_type='climax',
                        direction=signal_direction,
                        strength=strength,
                        confidence=confidence,
                        description=description,
                        data={
                            'volume': volume,
                            'avg_volume': avg_volume,
                            'volume_ratio': volume_ratio,
                            'k_direction': k_direction
                        }
                    ))
                
                # ===== 爆量 (Volume Spike) =====
                elif volume_ratio >= self.VOLUME_SPIKE_THRESHOLD:
                    strength = min(1.0, (volume_ratio - 2.0) / 2.0)
                    confidence = 0.70
                    
                    # 方向：与K线方向一致（趋势加速）
                    description = (
                        f"📈 爆量: {volume_ratio:.1f}x平均量, "
                        f"K线{k_direction} → 趋势可能加速"
                    )
                    
                    signals.append(VolumeSignal(
                        signal_type='volume_spike',
                        direction=k_direction,
                        strength=strength,
                        confidence=confidence,
                        description=description,
                        data={
                            'volume': volume,
                            'avg_volume': avg_volume,
                            'volume_ratio': volume_ratio
                        }
                    ))
                
                # ===== 缩量 (Volume Dry) =====
                elif volume_ratio <= self.VOLUME_DRY_THRESHOLD:
                    strength = 1.0 - volume_ratio / self.VOLUME_DRY_THRESHOLD
                    confidence = 0.60
                    
                    description = (
                        f"📉 缩量: {volume_ratio:.1f}x平均量, "
                        f"市场观望，流动性差"
                    )
                    
                    signals.append(VolumeSignal(
                        signal_type='volume_dry',
                        direction='neutral',
                        strength=strength,
                        confidence=confidence,
                        description=description,
                        data={
                            'volume': volume,
                            'avg_volume': avg_volume,
                            'volume_ratio': volume_ratio
                        }
                    ))
            
            return signals
        
        except Exception as e:
            logger.error(f"❌ 成交量异常检测失败: {e}")
            return signals
    
    # ═══════════════════════════════════════════════════════════
    # 4. 买卖压力分析 (Delta Analysis)
    # ═══════════════════════════════════════════════════════════
    
    def analyze_buy_sell_pressure(self, klines: List) -> Dict[str, Any]:
        """
        分析买卖压力
        
        使用K线实体和影线推断买卖压力：
        - 大阳线 + 上影线短 = 买盘强
        - 大阴线 + 下影线短 = 卖盘强
        - 长上影线 = 上方卖压大
        - 长下影线 = 下方买盘强
        
        Returns:
            {
                'net_pressure': float,  # -1 (卖压) to +1 (买压)
                'buy_strength': float,  # 0-1
                'sell_strength': float,  # 0-1
                'pressure_trend': 'increasing_buy' / 'increasing_sell' / 'neutral',
                'description': str
            }
        """
        try:
            if not klines or len(klines) < 10:
                return self._empty_pressure()
            
            # 分析最近10根K线
            recent_klines = klines[-10:]
            
            buy_pressures = []
            sell_pressures = []
            
            for k in recent_klines:
                open_price = float(k[1])
                high = float(k[2])
                low = float(k[3])
                close = float(k[4])
                volume = float(k[5])
                
                total_range = high - low
                if total_range == 0:
                    continue
                
                body = abs(close - open_price)
                upper_wick = high - max(open_price, close)
                lower_wick = min(open_price, close) - low
                
                # 买盘压力：阳线实体 + 下影线（买盘支撑）
                if close > open_price:
                    buy_pressure = (body + lower_wick) / total_range
                    buy_pressures.append(buy_pressure * (volume / np.mean([float(k[5]) for k in recent_klines])))
                    sell_pressures.append(0)
                else:
                    # 卖盘压力：阴线实体 + 上影线（卖压阻力）
                    sell_pressure = (body + upper_wick) / total_range
                    sell_pressures.append(sell_pressure * (volume / np.mean([float(k[5]) for k in recent_klines])))
                    buy_pressures.append(0)
            
            # 综合买卖压力
            total_buy = sum(buy_pressures)
            total_sell = sum(sell_pressures)
            
            net_pressure = (total_buy - total_sell) / (total_buy + total_sell) if (total_buy + total_sell) > 0 else 0
            
            buy_strength = total_buy / (total_buy + total_sell) if (total_buy + total_sell) > 0 else 0.5
            sell_strength = total_sell / (total_buy + total_sell) if (total_buy + total_sell) > 0 else 0.5
            
            # 判断趋势
            if net_pressure > 0.3:
                pressure_trend = 'increasing_buy'
                description = f"买盘强势: 买压{buy_strength*100:.0f}% vs 卖压{sell_strength*100:.0f}%"
            elif net_pressure < -0.3:
                pressure_trend = 'increasing_sell'
                description = f"卖盘强势: 卖压{sell_strength*100:.0f}% vs 买压{buy_strength*100:.0f}%"
            else:
                pressure_trend = 'neutral'
                description = f"买卖均衡: 买{buy_strength*100:.0f}% / 卖{sell_strength*100:.0f}%"
            
            return {
                'net_pressure': net_pressure,
                'buy_strength': buy_strength,
                'sell_strength': sell_strength,
                'pressure_trend': pressure_trend,
                'description': description
            }
        
        except Exception as e:
            logger.error(f"❌ 买卖压力分析失败: {e}")
            return self._empty_pressure()
    
    # ═══════════════════════════════════════════════════════════
    # 5. 综合成交量分析
    # ═══════════════════════════════════════════════════════════
    
    def comprehensive_volume_analysis(
        self, 
        klines_dict: Dict[str, List],
        breakout_info: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        综合成交量分析（多时间周期）
        
        Args:
            klines_dict: 多时间周期K线 {'5m': [...], '15m': [...], '1h': [...]}
            breakout_info: 突破信息 {'price': float, 'direction': 'bullish'/'bearish'}
        
        Returns:
            {
                'breakout_confirmed': VolumeSignal or None,
                'divergences': [VolumeSignal, ...],
                'anomalies': [VolumeSignal, ...],
                'pressure': {...},
                'summary': str
            }
        """
        result = {
            'breakout_confirmed': None,
            'divergences': [],
            'anomalies': [],
            'pressure': {},
            'summary': ''
        }
        
        try:
            # 1. 突破确认（如果提供了突破信息）
            if breakout_info and '15m' in klines_dict:
                result['breakout_confirmed'] = self.confirm_breakout_with_volume(
                    klines_dict['15m'],
                    breakout_info['price'],
                    breakout_info['direction']
                )
            
            # 2. 量价背离（使用1h数据）
            if '1h' in klines_dict:
                divergence = self.detect_volume_price_divergence(klines_dict['1h'])
                if divergence:
                    result['divergences'].append(divergence)
            
            # 3. 成交量异常（使用5m和15m）
            for tf in ['5m', '15m']:
                if tf in klines_dict:
                    anomalies = self.detect_volume_anomaly(klines_dict[tf])
                    result['anomalies'].extend(anomalies)
            
            # 4. 买卖压力（使用5m）
            if '5m' in klines_dict:
                result['pressure'] = self.analyze_buy_sell_pressure(klines_dict['5m'])
            
            # 5. 生成摘要
            summary_parts = []
            
            if result['breakout_confirmed']:
                summary_parts.append(result['breakout_confirmed'].description)
            
            if result['divergences']:
                for div in result['divergences']:
                    summary_parts.append(div.description)
            
            if result['anomalies']:
                # 只显示最重要的异常
                top_anomalies = sorted(result['anomalies'], key=lambda x: x.confidence, reverse=True)[:2]
                for anom in top_anomalies:
                    summary_parts.append(anom.description)
            
            if result['pressure']:
                summary_parts.append(result['pressure']['description'])
            
            result['summary'] = ' | '.join(summary_parts) if summary_parts else "成交量正常"
            
            logger.info(f"📊 成交量综合分析: {result['summary']}")
            
            return result
        
        except Exception as e:
            logger.error(f"❌ 成交量综合分析失败: {e}")
            return result
    
    # ═══════════════════════════════════════════════════════════
    # 辅助函数
    # ═══════════════════════════════════════════════════════════
    
    def _find_peaks(self, data: List[float]) -> List[int]:
        """找波峰（局部最大值）"""
        peaks = []
        for i in range(1, len(data) - 1):
            if data[i] > data[i-1] and data[i] > data[i+1]:
                peaks.append(i)
        return peaks
    
    def _find_troughs(self, data: List[float]) -> List[int]:
        """找波谷（局部最小值）"""
        troughs = []
        for i in range(1, len(data) - 1):
            if data[i] < data[i-1] and data[i] < data[i+1]:
                troughs.append(i)
        return troughs
    
    def _empty_signal(self, reason: str) -> VolumeSignal:
        """空信号"""
        return VolumeSignal(
            signal_type='none',
            direction='neutral',
            strength=0,
            confidence=0,
            description=reason
        )
    
    def _empty_pressure(self) -> Dict[str, Any]:
        """空压力"""
        return {
            'net_pressure': 0,
            'buy_strength': 0.5,
            'sell_strength': 0.5,
            'pressure_trend': 'neutral',
            'description': '数据不足'
        }


# 测试代码
if __name__ == "__main__":
    analyzer = VolumeAnalyzerEnhanced()
    logger.info("Volume Analyzer Enhanced测试模块已加载")

