# TA-Lib完整实施方案 - 多时间周期技术指标计算

## 方案概述

**目标**：
1. ✅ 使用TA-Lib计算所有TradingView显示的技术指标
2. ✅ 支持多时间周期：5分、15分、30分、1小时、2小时、4小时、1天
3. ✅ 生成与TradingView格式相同的数据结构
4. ✅ 集成到AI分析流程，用于双重验证

## 第一部分：技术指标计算模块设计

### 1.1 创建统一的技术指标计算模块

**文件**：`src/tradingview_compatible_indicators.py`

**功能**：
- 计算所有TradingView显示的指标
- 支持多时间周期
- 返回标准化格式（数值 + 操作建议）

### 1.2 需要计算的指标列表

#### 震荡指标（Oscillator Indicators）- 11个：

1. **RSI(14)** - 相对强弱指数
2. **Stochastic %K (14, 3, 3)** - 随机指标
3. **CCI指标(20)** - 商品通道指数
4. **平均趋向指数ADX(14)** - 趋势强度指标
5. **动量震荡指标(AO)** - Awesome Oscillator
6. **动量指标(10)** - Momentum
7. **MACD Level (12, 26)** - MACD指标
8. **Stochastic RSI Fast (3, 3, 14, 14)** - 随机RSI
9. **威廉百分比变动(14)** - Williams %R
10. **牛熊力量(BBP)** - Bulls Bears Power
11. **终极震荡指标UO (7, 14, 28)** - Ultimate Oscillator

#### 移动平均线（Moving Averages）- 15个：

1. **指数移动平均线(10)** - EMA(10)
2. **简单移动平均线(10)** - SMA(10)
3. **指数移动平均线(20)** - EMA(20)
4. **简单移动平均线(20)** - SMA(20)
5. **指数移动平均线(30)** - EMA(30)
6. **简单移动平均线(30)** - SMA(30)
7. **指数移动平均线(50)** - EMA(50)
8. **简单移动平均线(50)** - SMA(50)
9. **指数移动平均线(100)** - EMA(100)
10. **简单移动平均线(100)** - SMA(100)
11. **指数移动平均线(200)** - EMA(200)
12. **简单移动平均线(200)** - SMA(200)
13. **一目均衡表基准线(9, 26, 52, 26)** - Ichimoku Base Line
14. **成交量加权移动平均线 VWMA (20)** - Volume Weighted MA
15. **船体移动平均线 Hull MA (9)** - Hull Moving Average

#### 枢轴点（Pivot Points）- 4种：

1. **经典枢轴点** - Classic Pivot Points
2. **斐波那契枢轴点** - Fibonacci Pivot Points
3. **卡玛利亚枢轴点** - Camarilla Pivot Points
4. **伍迪枢轴点** - Woodie Pivot Points

### 1.3 支持的时间周期

**需要计算的时间周期**：
- ✅ `5m` - 5分钟
- ✅ `15m` - 15分钟
- ✅ `30m` - 30分钟
- ✅ `1h` - 1小时
- ✅ `2h` - 2小时
- ✅ `4h` - 4小时
- ✅ `1d` - 1天
- ❌ `1w` - 1周（不计算）
- ❌ `1M` - 1月（不计算）

### 1.4 模块结构设计

```python
# src/tradingview_compatible_indicators.py

import pandas as pd
import numpy as np
import talib
from typing import Dict, List, Any, Optional
from loguru import logger


class TradingViewCompatibleIndicators:
    """
    与TradingView兼容的技术指标计算模块
    
    确保计算方式与TradingView仪表板一致
    """
    
    @staticmethod
    def calculate_all_indicators(
        klines: pd.DataFrame,
        timeframe: str = '1h',
        current_price: float = None
    ) -> Dict[str, Any]:
        """
        计算所有技术指标，返回与TradingView格式相同的数据
        
        Args:
            klines: K线数据DataFrame（必须包含：open, high, low, close, volume）
            timeframe: 时间周期（'5m', '15m', '30m', '1h', '2h', '4h', '1d'）
            current_price: 当前价格（如果None，使用最后一根K线的close）
        
        Returns:
            {
                'oscillators': {
                    'RSI(14)': {'value': 40.0, 'signal': 'neutral'},
                    'Stochastic %K (14, 3, 3)': {'value': 2.0, 'signal': 'neutral'},
                    'CCI指标(20)': {'value': -126.0, 'signal': 'buy'},
                    '平均趋向指数ADX(14)': {'value': 33.0, 'signal': 'neutral'},
                    ...
                },
                'moving_averages': {
                    '指数移动平均线(10)': {'value': 89605.0, 'signal': 'sell'},
                    '简单移动平均线(10)': {'value': 89613.0, 'signal': 'sell'},
                    ...
                },
                'pivot_points': {
                    'classic': {'R3': 99133, 'R2': 94599, 'R1': 91973, 'P': 90065, 'S1': 87439, 'S2': 85531, 'S3': 80997},
                    'fibonacci': {...},
                    'camarilla': {...},
                    'woodie': {...}
                },
                'summary': {
                    'oscillators': {'buy': 4, 'neutral': 6, 'sell': 1},
                    'moving_averages': {'buy': 7, 'neutral': 1, 'sell': 7},
                    'overall': {'buy': 11, 'neutral': 7, 'sell': 8},
                    'overall_signal': 'buy',  # 'buy', 'sell', 'neutral', 'strong_buy', 'strong_sell'
                    'trend_strength': 0.65  # 基于综合信号的趋势强度（0-1）
                }
            }
        """
        if klines is None or len(klines) < 50:
            logger.warning(f"K线数据不足（需要至少50根，实际{len(klines) if klines is not None else 0}根）")
            return {}
        
        if current_price is None:
            current_price = klines['close'].iloc[-1]
        
        # 转换为numpy数组
        close = klines['close'].values
        high = klines['high'].values
        low = klines['low'].values
        open_price = klines['open'].values
        volume = klines['volume'].values if 'volume' in klines.columns else None
        
        result = {
            'oscillators': {},
            'moving_averages': {},
            'pivot_points': {},
            'summary': {}
        }
        
        # 计算震荡指标
        result['oscillators'] = TradingViewCompatibleIndicators.calculate_oscillators(
            close, high, low, open_price, volume
        )
        
        # 计算移动平均线
        result['moving_averages'] = TradingViewCompatibleIndicators.calculate_moving_averages(
            close, high, low, volume, current_price
        )
        
        # 计算枢轴点
        result['pivot_points'] = TradingViewCompatibleIndicators.calculate_pivot_points(
            klines
        )
        
        # 生成摘要
        result['summary'] = TradingViewCompatibleIndicators.generate_summary(
            result['oscillators'],
            result['moving_averages']
        )
        
        return result
    
    @staticmethod
    def calculate_oscillators(
        close: np.ndarray,
        high: np.ndarray,
        low: np.ndarray,
        open_price: np.ndarray,
        volume: Optional[np.ndarray]
    ) -> Dict[str, Dict]:
        """计算所有震荡指标"""
        oscillators = {}
        
        # 1. RSI(14)
        rsi = talib.RSI(close, timeperiod=14)
        if not np.isnan(rsi[-1]):
            oscillators['RSI(14)'] = {
                'value': float(rsi[-1]),
                'signal': TradingViewCompatibleIndicators._get_rsi_signal(rsi[-1])
            }
        
        # 2. Stochastic %K (14, 3, 3)
        slowk, slowd = talib.STOCH(high, low, close, fastk_period=14, slowk_period=3, slowd_period=3)
        if not np.isnan(slowk[-1]):
            oscillators['Stochastic %K (14, 3, 3)'] = {
                'value': float(slowk[-1]),
                'signal': TradingViewCompatibleIndicators._get_stochastic_signal(slowk[-1])
            }
        
        # 3. CCI指标(20)
        cci = talib.CCI(high, low, close, timeperiod=20)
        if not np.isnan(cci[-1]):
            oscillators['CCI指标(20)'] = {
                'value': float(cci[-1]),
                'signal': TradingViewCompatibleIndicators._get_cci_signal(cci[-1])
            }
        
        # 4. 平均趋向指数ADX(14)
        adx = talib.ADX(high, low, close, timeperiod=14)
        if not np.isnan(adx[-1]):
            oscillators['平均趋向指数ADX(14)'] = {
                'value': float(adx[-1]),
                'signal': 'neutral'  # ADX只表示趋势强度，不表示方向
            }
        
        # 5. 动量震荡指标(AO) - Awesome Oscillator
        ao = TradingViewCompatibleIndicators._calculate_awesome_oscillator(high, low)
        if ao is not None:
            oscillators['动量震荡指标(AO)'] = {
                'value': float(ao),
                'signal': TradingViewCompatibleIndicators._get_ao_signal(ao)
            }
        
        # 6. 动量指标(10) - Momentum
        momentum = talib.MOM(close, timeperiod=10)
        if not np.isnan(momentum[-1]):
            oscillators['动量指标(10)'] = {
                'value': float(momentum[-1]),
                'signal': TradingViewCompatibleIndicators._get_momentum_signal(momentum[-1])
            }
        
        # 7. MACD Level (12, 26)
        macd, macd_signal, macd_hist = talib.MACD(close, fastperiod=12, slowperiod=26, signalperiod=9)
        if not np.isnan(macd[-1]):
            oscillators['MACD Level (12, 26)'] = {
                'value': float(macd[-1]),
                'signal': TradingViewCompatibleIndicators._get_macd_signal(macd[-1], macd_signal[-1], macd_hist[-1])
            }
        
        # 8. Stochastic RSI Fast (3, 3, 14, 14)
        stoch_rsi = TradingViewCompatibleIndicators._calculate_stochastic_rsi(close, period=14, smoothK=3, smoothD=3)
        if stoch_rsi is not None:
            oscillators['Stochastic RSI Fast (3, 3, 14, 14)'] = {
                'value': float(stoch_rsi),
                'signal': TradingViewCompatibleIndicators._get_stochastic_signal(stoch_rsi)
            }
        
        # 9. 威廉百分比变动(14) - Williams %R
        willr = talib.WILLR(high, low, close, timeperiod=14)
        if not np.isnan(willr[-1]):
            oscillators['威廉百分比变动(14)'] = {
                'value': float(willr[-1]),
                'signal': TradingViewCompatibleIndicators._get_willr_signal(willr[-1])
            }
        
        # 10. 牛熊力量(BBP) - Bulls Bears Power
        bbp = TradingViewCompatibleIndicators._calculate_bulls_bears_power(close, high, low)
        if bbp is not None:
            oscillators['牛熊力量(BBP)'] = {
                'value': float(bbp),
                'signal': TradingViewCompatibleIndicators._get_bbp_signal(bbp)
            }
        
        # 11. 终极震荡指标UO (7, 14, 28) - Ultimate Oscillator
        uo = TradingViewCompatibleIndicators._calculate_ultimate_oscillator(high, low, close, period1=7, period2=14, period3=28)
        if uo is not None:
            oscillators['终极震荡指标UO (7, 14, 28)'] = {
                'value': float(uo),
                'signal': TradingViewCompatibleIndicators._get_uo_signal(uo)
            }
        
        return oscillators
    
    @staticmethod
    def calculate_moving_averages(
        close: np.ndarray,
        high: np.ndarray,
        low: np.ndarray,
        volume: Optional[np.ndarray],
        current_price: float
    ) -> Dict[str, Dict]:
        """计算所有移动平均线"""
        mas = {}
        
        # EMA和SMA (10, 20, 30, 50, 100, 200)
        for period in [10, 20, 30, 50, 100, 200]:
            # EMA
            ema = talib.EMA(close, timeperiod=period)
            if not np.isnan(ema[-1]):
                mas[f'指数移动平均线({period})'] = {
                    'value': float(ema[-1]),
                    'signal': TradingViewCompatibleIndicators._get_ma_signal(current_price, ema[-1])
                }
            
            # SMA
            sma = talib.SMA(close, timeperiod=period)
            if not np.isnan(sma[-1]):
                mas[f'简单移动平均线({period})'] = {
                    'value': float(sma[-1]),
                    'signal': TradingViewCompatibleIndicators._get_ma_signal(current_price, sma[-1])
                }
        
        # 一目均衡表基准线(9, 26, 52, 26)
        ichimoku_base = TradingViewCompatibleIndicators._calculate_ichimoku_base(high, low, period1=9, period2=26)
        if ichimoku_base is not None:
            mas['一目均衡表基准线(9, 26, 52, 26)'] = {
                'value': float(ichimoku_base),
                'signal': TradingViewCompatibleIndicators._get_ma_signal(current_price, ichimoku_base)
            }
        
        # 成交量加权移动平均线 VWMA (20)
        if volume is not None:
            vwma = TradingViewCompatibleIndicators._calculate_vwma(close, volume, period=20)
            if vwma is not None:
                mas['成交量加权移动平均线 VWMA (20)'] = {
                    'value': float(vwma),
                    'signal': TradingViewCompatibleIndicators._get_ma_signal(current_price, vwma)
                }
        
        # 船体移动平均线 Hull MA (9)
        hull_ma = TradingViewCompatibleIndicators._calculate_hull_ma(close, period=9)
        if hull_ma is not None:
            mas['船体移动平均线 Hull MA (9)'] = {
                'value': float(hull_ma),
                'signal': TradingViewCompatibleIndicators._get_ma_signal(current_price, hull_ma)
            }
        
        return mas
    
    @staticmethod
    def calculate_pivot_points(klines: pd.DataFrame) -> Dict[str, Dict]:
        """计算枢轴点"""
        if len(klines) < 1:
            return {}
        
        # 使用最近一根K线（通常是前一根，因为当前K线可能未完成）
        last_kline = klines.iloc[-1]
        
        high = last_kline['high']
        low = last_kline['low']
        close = last_kline['close']
        
        pivot_points = {}
        
        # 经典枢轴点
        pp = (high + low + close) / 3
        r1 = 2 * pp - low
        r2 = pp + (high - low)
        r3 = high + 2 * (pp - low)
        s1 = 2 * pp - high
        s2 = pp - (high - low)
        s3 = low - 2 * (high - pp)
        
        pivot_points['classic'] = {
            'R3': float(r3),
            'R2': float(r2),
            'R1': float(r1),
            'P': float(pp),
            'S1': float(s1),
            'S2': float(s2),
            'S3': float(s3)
        }
        
        # 斐波那契枢轴点
        diff = high - low
        pivot_points['fibonacci'] = {
            'R3': float(pp + 1.000 * diff),
            'R2': float(pp + 0.618 * diff),
            'R1': float(pp + 0.382 * diff),
            'P': float(pp),
            'S1': float(pp - 0.382 * diff),
            'S2': float(pp - 0.618 * diff),
            'S3': float(pp - 1.000 * diff)
        }
        
        # 卡玛利亚枢轴点
        pivot_points['camarilla'] = {
            'R3': float(close + (high - low) * 1.1 / 12),
            'R2': float(close + (high - low) * 1.1 / 6),
            'R1': float(close + (high - low) * 1.1 / 12),
            'P': float(pp),
            'S1': float(close - (high - low) * 1.1 / 12),
            'S2': float(close - (high - low) * 1.1 / 6),
            'S3': float(close - (high - low) * 1.1 / 12)
        }
        
        # 伍迪枢轴点
        wp = (high + low + 2 * close) / 4
        pivot_points['woodie'] = {
            'R3': float(high + 2 * (wp - low)),
            'R2': float(wp + (high - low)),
            'R1': float(2 * wp - low),
            'P': float(wp),
            'S1': float(2 * wp - high),
            'S2': float(wp - (high - low)),
            'S3': float(low - 2 * (high - wp))
        }
        
        return pivot_points
    
    @staticmethod
    def generate_summary(
        oscillators: Dict[str, Dict],
        moving_averages: Dict[str, Dict]
    ) -> Dict[str, Any]:
        """
        生成摘要（综合信号和趋势强度）
        
        趋势强度基于综合信号计算，不是ADX
        """
        # 统计震荡指标信号
        osc_signals = [v['signal'] for v in oscillators.values()]
        osc_buy = osc_signals.count('buy')
        osc_neutral = osc_signals.count('neutral')
        osc_sell = osc_signals.count('sell')
        
        # 统计移动平均线信号
        ma_signals = [v['signal'] for v in moving_averages.values()]
        ma_buy = ma_signals.count('buy')
        ma_neutral = ma_signals.count('neutral')
        ma_sell = ma_signals.count('sell')
        
        # 总计
        total_buy = osc_buy + ma_buy
        total_neutral = osc_neutral + ma_neutral
        total_sell = osc_sell + ma_sell
        total = total_buy + total_neutral + total_sell
        
        # 确定综合信号
        if total == 0:
            overall_signal = 'neutral'
        elif total_buy > total_sell * 1.5:
            overall_signal = 'strong_buy' if total_buy > total * 0.7 else 'buy'
        elif total_sell > total_buy * 1.5:
            overall_signal = 'strong_sell' if total_sell > total * 0.7 else 'sell'
        else:
            overall_signal = 'neutral'
        
        # 计算趋势强度（基于综合信号，不是ADX）
        if total > 0:
            signal_ratio = abs(total_buy - total_sell) / total
            if signal_ratio > 0.6:  # 60%以上的信号一致
                trend_strength = 0.8 + (signal_ratio - 0.6) * 0.5  # 0.8-1.0
            elif signal_ratio > 0.3:  # 30-60%的信号一致
                trend_strength = 0.5 + (signal_ratio - 0.3) * 1.0  # 0.5-0.8
            else:  # 信号不一致
                trend_strength = signal_ratio * 1.67  # 0.0-0.5
        else:
            trend_strength = 0.5
        
        return {
            'oscillators': {
                'buy': osc_buy,
                'neutral': osc_neutral,
                'sell': osc_sell
            },
            'moving_averages': {
                'buy': ma_buy,
                'neutral': ma_neutral,
                'sell': ma_sell
            },
            'overall': {
                'buy': total_buy,
                'neutral': total_neutral,
                'sell': total_sell
            },
            'overall_signal': overall_signal,
            'trend_strength': min(1.0, max(0.0, trend_strength))
        }
    
    # ========== 信号生成函数 ==========
    
    @staticmethod
    def _get_rsi_signal(rsi: float) -> str:
        """RSI信号：>70卖出，<30买入"""
        if rsi > 70:
            return 'sell'
        elif rsi < 30:
            return 'buy'
        else:
            return 'neutral'
    
    @staticmethod
    def _get_stochastic_signal(stoch: float) -> str:
        """Stochastic信号：>80卖出，<20买入"""
        if stoch > 80:
            return 'sell'
        elif stoch < 20:
            return 'buy'
        else:
            return 'neutral'
    
    @staticmethod
    def _get_cci_signal(cci: float) -> str:
        """CCI信号：>100卖出，<-100买入"""
        if cci > 100:
            return 'sell'
        elif cci < -100:
            return 'buy'
        else:
            return 'neutral'
    
    @staticmethod
    def _get_ma_signal(current_price: float, ma_value: float) -> str:
        """移动平均线信号：价格>MA买入，价格<MA卖出"""
        diff_pct = (current_price - ma_value) / ma_value
        if diff_pct > 0.001:  # 价格高于MA 0.1%以上
            return 'buy'
        elif diff_pct < -0.001:  # 价格低于MA 0.1%以上
            return 'sell'
        else:
            return 'neutral'
    
    # ========== 辅助计算函数 ==========
    
    @staticmethod
    def _calculate_awesome_oscillator(high: np.ndarray, low: np.ndarray) -> Optional[float]:
        """计算Awesome Oscillator"""
        try:
            median = (high + low) / 2
            ao = talib.SMA(median, timeperiod=5) - talib.SMA(median, timeperiod=34)
            return ao[-1] if not np.isnan(ao[-1]) else None
        except:
            return None
    
    @staticmethod
    def _calculate_stochastic_rsi(close: np.ndarray, period: int = 14, smoothK: int = 3, smoothD: int = 3) -> Optional[float]:
        """计算Stochastic RSI"""
        try:
            rsi = talib.RSI(close, timeperiod=period)
            rsi_min = talib.MIN(rsi, timeperiod=period)
            rsi_max = talib.MAX(rsi, timeperiod=period)
            stoch_rsi = 100 * (rsi - rsi_min) / (rsi_max - rsi_min)
            stoch_rsi_k = talib.SMA(stoch_rsi, timeperiod=smoothK)
            return stoch_rsi_k[-1] if not np.isnan(stoch_rsi_k[-1]) else None
        except:
            return None
    
    @staticmethod
    def _calculate_bulls_bears_power(close: np.ndarray, high: np.ndarray, low: np.ndarray) -> Optional[float]:
        """计算Bulls Bears Power"""
        try:
            ema = talib.EMA(close, timeperiod=13)
            bulls_power = high - ema
            bears_power = low - ema
            bbp = (bulls_power[-1] + bears_power[-1]) / 2
            return bbp if not np.isnan(bbp) else None
        except:
            return None
    
    @staticmethod
    def _calculate_ultimate_oscillator(high: np.ndarray, low: np.ndarray, close: np.ndarray, period1: int = 7, period2: int = 14, period3: int = 28) -> Optional[float]:
        """计算Ultimate Oscillator"""
        try:
            bp = close - np.minimum(low, np.roll(close, 1))
            tr = np.maximum(high, np.roll(close, 1)) - np.minimum(low, np.roll(close, 1))
            
            avg7 = np.sum(bp[-period1:]) / np.sum(tr[-period1:]) if np.sum(tr[-period1:]) > 0 else 0
            avg14 = np.sum(bp[-period2:]) / np.sum(tr[-period2:]) if np.sum(tr[-period2:]) > 0 else 0
            avg28 = np.sum(bp[-period3:]) / np.sum(tr[-period3:]) if np.sum(tr[-period3:]) > 0 else 0
            
            uo = 100 * (4 * avg7 + 2 * avg14 + avg28) / 7
            return uo if not np.isnan(uo) else None
        except:
            return None
    
    @staticmethod
    def _calculate_ichimoku_base(high: np.ndarray, low: np.ndarray, period1: int = 9, period2: int = 26) -> Optional[float]:
        """计算Ichimoku Base Line"""
        try:
            high_9 = talib.MAX(high, timeperiod=period1)
            low_9 = talib.MIN(low, timeperiod=period1)
            high_26 = talib.MAX(high, timeperiod=period2)
            low_26 = talib.MIN(low, timeperiod=period2)
            base = (high_9[-1] + low_9[-1] + high_26[-1] + low_26[-1]) / 4
            return base if not np.isnan(base) else None
        except:
            return None
    
    @staticmethod
    def _calculate_vwma(close: np.ndarray, volume: np.ndarray, period: int = 20) -> Optional[float]:
        """计算Volume Weighted Moving Average"""
        try:
            if len(close) < period or len(volume) < period:
                return None
            vwma = np.sum(close[-period:] * volume[-period:]) / np.sum(volume[-period:])
            return vwma if not np.isnan(vwma) else None
        except:
            return None
    
    @staticmethod
    def _calculate_hull_ma(close: np.ndarray, period: int = 9) -> Optional[float]:
        """计算Hull Moving Average"""
        try:
            wma_half = talib.WMA(close, timeperiod=period // 2)
            wma_full = talib.WMA(close, timeperiod=period)
            hull_ma = talib.WMA(2 * wma_half - wma_full, timeperiod=int(np.sqrt(period)))
            return hull_ma[-1] if not np.isnan(hull_ma[-1]) else None
        except:
            return None
    
    # 其他信号生成函数...
    @staticmethod
    def _get_ao_signal(ao: float) -> str:
        """Awesome Oscillator信号"""
        if ao > 0:
            return 'buy'
        elif ao < 0:
            return 'sell'
        else:
            return 'neutral'
    
    @staticmethod
    def _get_momentum_signal(momentum: float) -> str:
        """Momentum信号"""
        if momentum > 0:
            return 'buy'
        elif momentum < 0:
            return 'sell'
        else:
            return 'neutral'
    
    @staticmethod
    def _get_macd_signal(macd: float, signal: float, histogram: float) -> str:
        """MACD信号"""
        if histogram > 0:
            return 'buy'
        elif histogram < 0:
            return 'sell'
        else:
            return 'neutral'
    
    @staticmethod
    def _get_willr_signal(willr: float) -> str:
        """Williams %R信号：>-20卖出，<-80买入"""
        if willr > -20:
            return 'sell'
        elif willr < -80:
            return 'buy'
        else:
            return 'neutral'
    
    @staticmethod
    def _get_bbp_signal(bbp: float) -> str:
        """Bulls Bears Power信号"""
        if bbp > 0:
            return 'buy'
        elif bbp < 0:
            return 'sell'
        else:
            return 'neutral'
    
    @staticmethod
    def _get_uo_signal(uo: float) -> str:
        """Ultimate Oscillator信号：>70卖出，<30买入"""
        if uo > 70:
            return 'sell'
        elif uo < 30:
            return 'buy'
        else:
            return 'neutral'
```

## 第二部分：集成到DataCollector

### 2.1 修改DataCollector

**文件**：`src/data_collector.py`

**修改点**：
1. 导入新模块
2. 在`collect_market_data()`中添加多时间周期指标计算
3. 在返回的数据结构中添加`technical_indicators`字段

**修改示例**：
```python
from src.tradingview_compatible_indicators import TradingViewCompatibleIndicators

async def collect_market_data(self, symbol: str) -> Dict[str, Any]:
    """采集指定交易对的所有市场数据"""
    # ... 现有代码 ...
    
    # 🔥 新增：计算多时间周期技术指标
    technical_indicators = {}
    timeframes = ['5m', '15m', '30m', '1h', '2h', '4h', '1d']  # 不包括1w和1M
    
    for tf in timeframes:
        try:
            # 获取K线数据（需要足够的数据，至少200根）
            klines_tf = await self.adapter.get_klines(symbol, tf, 200)
            if klines_tf is not None and len(klines_tf) >= 50:
                # 转换为DataFrame
                klines_df = pd.DataFrame(klines_tf)
                
                # 计算技术指标
                indicators = TradingViewCompatibleIndicators.calculate_all_indicators(
                    klines_df,
                    timeframe=tf,
                    current_price=current_price
                )
                
                if indicators:
                    technical_indicators[tf] = indicators
                    logger.info(f"✅ {symbol} {tf} 技术指标计算完成")
            else:
                logger.warning(f"⚠️ {symbol} {tf} K线数据不足（{len(klines_tf) if klines_tf is not None else 0}根）")
        except Exception as e:
            logger.warning(f"⚠️ {symbol} {tf} 技术指标计算失败: {e}")
            import traceback
            logger.debug(traceback.format_exc())
    
    # 添加到返回数据
    market_data = {
        # ... 现有字段 ...
        'technical_indicators': technical_indicators,  # 🔥 新增：多时间周期技术指标
    }
    
    return market_data
```

## 第三部分：AI Prompt增强

### 3.1 修改AI Prompt

**文件**：`docs/ai_trend_analyzer_prompt.md` 和 `src/ai_analyzer.py`

**新增内容**：在prompt中添加技术指标章节（参考之前的V2方案）

**关键点**：
1. 强调技术指标是辅助工具，价格行为分析是核心
2. 趋势强度基于综合信号，不是ADX
3. 多时间周期技术指标用于验证和增强判断

## 第四部分：数据格式示例

### 4.1 完整数据结构

```python
{
    'technical_indicators': {
        '5m': {
            'oscillators': {
                'RSI(14)': {'value': 40.0, 'signal': 'neutral'},
                'Stochastic %K (14, 3, 3)': {'value': 2.0, 'signal': 'neutral'},
                'CCI指标(20)': {'value': -126.0, 'signal': 'buy'},
                ...
            },
            'moving_averages': {
                '指数移动平均线(10)': {'value': 89605.0, 'signal': 'sell'},
                ...
            },
            'pivot_points': {
                'classic': {'R3': 99133, 'R2': 94599, ...},
                ...
            },
            'summary': {
                'oscillators': {'buy': 4, 'neutral': 6, 'sell': 1},
                'moving_averages': {'buy': 7, 'neutral': 1, 'sell': 7},
                'overall': {'buy': 11, 'neutral': 7, 'sell': 8},
                'overall_signal': 'buy',
                'trend_strength': 0.65
            }
        },
        '15m': {...},
        '30m': {...},
        '1h': {...},
        '2h': {...},
        '4h': {...},
        '1d': {...}
    }
}
```

## 第五部分：实施步骤

### 步骤1：创建技术指标计算模块
1. 创建 `src/tradingview_compatible_indicators.py`
2. 实现所有指标的计算函数
3. 实现信号生成逻辑
4. 实现趋势强度计算（基于综合信号）

### 步骤2：集成到DataCollector
1. 修改 `src/data_collector.py`
2. 添加多时间周期指标计算
3. 确保数据格式正确

### 步骤3：修改AI Prompt
1. 在 `docs/ai_trend_analyzer_prompt.md` 中添加技术指标章节
2. 在 `src/ai_analyzer.py` 中修改prompt构建逻辑
3. 确保技术指标数据传递到AI

### 步骤4：测试和验证
1. 对比TradingView仪表板数据
2. 验证计算准确性
3. 测试AI对技术指标的响应

## 注意事项

1. **数据完整性**：某些指标需要较多历史数据（如200周期MA需要200根K线）
2. **计算性能**：多时间周期计算可能增加计算负担，需要优化
3. **准确性验证**：需要与TradingView对比验证，确保计算方式一致
4. **错误处理**：某些指标可能计算失败，需要优雅处理

