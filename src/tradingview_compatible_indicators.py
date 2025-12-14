"""
与TradingView兼容的技术指标计算模块
支持多时间周期：1m, 5m, 15m, 30m, 1h, 2h, 4h, 1d
"""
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
            timeframe: 时间周期（'1m', '5m', '15m', '30m', '1h', '2h', '4h', '1d'）
            current_price: 当前价格（如果None，使用最后一根K线的close）
        
        Returns:
            {
                'oscillators': {...},
                'moving_averages': {...},
                'pivot_points': {...},
                'summary': {...}
            }
        """
        if klines is None or len(klines) < 50:
            logger.warning(f"K线数据不足（需要至少50根，实际{len(klines) if klines is not None else 0}根）")
            return {}
        
        # 确保列名正确
        if not all(col in klines.columns for col in ['open', 'high', 'low', 'close']):
            logger.warning(f"K线数据缺少必要列：需要open, high, low, close")
            return {}
        
        if current_price is None:
            current_price = float(klines['close'].iloc[-1])
        
        # 转换为numpy数组
        close = klines['close'].values.astype(float)
        high = klines['high'].values.astype(float)
        low = klines['low'].values.astype(float)
        open_price = klines['open'].values.astype(float)
        volume = klines['volume'].values.astype(float) if 'volume' in klines.columns else None
        
        result = {
            'oscillators': {},
            'moving_averages': {},
            'pivot_points': {},
            'summary': {}
        }
        
        try:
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
        except Exception as e:
            logger.warning(f"计算技术指标时出错: {e}")
            import traceback
            logger.debug(traceback.format_exc())
            return {}
        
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
        
        try:
            # 1. RSI(14)
            if len(close) >= 14:
                rsi = talib.RSI(close, timeperiod=14)
                if len(rsi) > 0 and not np.isnan(rsi[-1]):
                    oscillators['RSI(14)'] = {
                        'value': float(rsi[-1]),
                        'signal': TradingViewCompatibleIndicators._get_rsi_signal(rsi[-1])
                    }
        except Exception as e:
            logger.debug(f"RSI计算失败: {e}")
        
        try:
            # 2. Stochastic %K (14, 3, 3)
            if len(close) >= 14:
                slowk, slowd = talib.STOCH(high, low, close, fastk_period=14, slowk_period=3, slowd_period=3)
                if len(slowk) > 0 and not np.isnan(slowk[-1]):
                    oscillators['Stochastic %K (14, 3, 3)'] = {
                        'value': float(slowk[-1]),
                        'signal': TradingViewCompatibleIndicators._get_stochastic_signal(slowk[-1])
                    }
        except Exception as e:
            logger.debug(f"Stochastic计算失败: {e}")
        
        try:
            # 3. CCI指标(20)
            if len(close) >= 20:
                cci = talib.CCI(high, low, close, timeperiod=20)
                if len(cci) > 0 and not np.isnan(cci[-1]):
                    oscillators['CCI指标(20)'] = {
                        'value': float(cci[-1]),
                        'signal': TradingViewCompatibleIndicators._get_cci_signal(cci[-1])
                    }
        except Exception as e:
            logger.debug(f"CCI计算失败: {e}")
        
        try:
            # 4. 平均趋向指数ADX(14)
            if len(close) >= 14:
                adx = talib.ADX(high, low, close, timeperiod=14)
                if len(adx) > 0 and not np.isnan(adx[-1]):
                    oscillators['平均趋向指数ADX(14)'] = {
                        'value': float(adx[-1]),
                        'signal': 'neutral'  # ADX只表示趋势强度，不表示方向
                    }
        except Exception as e:
            logger.debug(f"ADX计算失败: {e}")
        
        try:
            # 5. 动量震荡指标(AO) - Awesome Oscillator
            if len(close) >= 34:
                ao = TradingViewCompatibleIndicators._calculate_awesome_oscillator(high, low)
                if ao is not None:
                    oscillators['动量震荡指标(AO)'] = {
                        'value': float(ao),
                        'signal': TradingViewCompatibleIndicators._get_ao_signal(ao)
                    }
        except Exception as e:
            logger.debug(f"AO计算失败: {e}")
        
        try:
            # 6. 动量指标(10) - Momentum
            if len(close) >= 10:
                momentum = talib.MOM(close, timeperiod=10)
                if len(momentum) > 0 and not np.isnan(momentum[-1]):
                    oscillators['动量指标(10)'] = {
                        'value': float(momentum[-1]),
                        'signal': TradingViewCompatibleIndicators._get_momentum_signal(momentum[-1])
                    }
        except Exception as e:
            logger.debug(f"Momentum计算失败: {e}")
        
        try:
            # 7. MACD Level (12, 26)
            if len(close) >= 26:
                macd, macd_signal, macd_hist = talib.MACD(close, fastperiod=12, slowperiod=26, signalperiod=9)
                if len(macd) > 0 and not np.isnan(macd[-1]):
                    oscillators['MACD Level (12, 26)'] = {
                        'value': float(macd[-1]),
                        'signal': TradingViewCompatibleIndicators._get_macd_signal(
                            macd[-1], 
                            macd_signal[-1] if len(macd_signal) > 0 and not np.isnan(macd_signal[-1]) else 0,
                            macd_hist[-1] if len(macd_hist) > 0 and not np.isnan(macd_hist[-1]) else 0
                        )
                    }
        except Exception as e:
            logger.debug(f"MACD计算失败: {e}")
        
        try:
            # 8. Stochastic RSI Fast (3, 3, 14, 14)
            if len(close) >= 14:
                stoch_rsi = TradingViewCompatibleIndicators._calculate_stochastic_rsi(close, period=14, smoothK=3, smoothD=3)
                if stoch_rsi is not None:
                    oscillators['Stochastic RSI Fast (3, 3, 14, 14)'] = {
                        'value': float(stoch_rsi),
                        'signal': TradingViewCompatibleIndicators._get_stochastic_signal(stoch_rsi)
                    }
        except Exception as e:
            logger.debug(f"Stochastic RSI计算失败: {e}")
        
        try:
            # 9. 威廉百分比变动(14) - Williams %R
            if len(close) >= 14:
                willr = talib.WILLR(high, low, close, timeperiod=14)
                if len(willr) > 0 and not np.isnan(willr[-1]):
                    oscillators['威廉百分比变动(14)'] = {
                        'value': float(willr[-1]),
                        'signal': TradingViewCompatibleIndicators._get_willr_signal(willr[-1])
                    }
        except Exception as e:
            logger.debug(f"Williams %R计算失败: {e}")
        
        try:
            # 10. 牛熊力量(BBP) - Bulls Bears Power
            if len(close) >= 13:
                bbp = TradingViewCompatibleIndicators._calculate_bulls_bears_power(close, high, low)
                if bbp is not None:
                    oscillators['牛熊力量(BBP)'] = {
                        'value': float(bbp),
                        'signal': TradingViewCompatibleIndicators._get_bbp_signal(bbp)
                    }
        except Exception as e:
            logger.debug(f"BBP计算失败: {e}")
        
        try:
            # 11. 终极震荡指标UO (7, 14, 28) - Ultimate Oscillator
            if len(close) >= 28:
                uo = TradingViewCompatibleIndicators._calculate_ultimate_oscillator(high, low, close, period1=7, period2=14, period3=28)
                if uo is not None:
                    oscillators['终极震荡指标UO (7, 14, 28)'] = {
                        'value': float(uo),
                        'signal': TradingViewCompatibleIndicators._get_uo_signal(uo)
                    }
        except Exception as e:
            logger.debug(f"UO计算失败: {e}")
        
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
            try:
                if len(close) >= period:
                    # EMA
                    ema = talib.EMA(close, timeperiod=period)
                    if len(ema) > 0 and not np.isnan(ema[-1]):
                        mas[f'指数移动平均线({period})'] = {
                            'value': float(ema[-1]),
                            'signal': TradingViewCompatibleIndicators._get_ma_signal(current_price, ema[-1])
                        }
            except Exception as e:
                logger.debug(f"EMA({period})计算失败: {e}")
            
            try:
                if len(close) >= period:
                    # SMA
                    sma = talib.SMA(close, timeperiod=period)
                    if len(sma) > 0 and not np.isnan(sma[-1]):
                        mas[f'简单移动平均线({period})'] = {
                            'value': float(sma[-1]),
                            'signal': TradingViewCompatibleIndicators._get_ma_signal(current_price, sma[-1])
                        }
            except Exception as e:
                logger.debug(f"SMA({period})计算失败: {e}")
        
        try:
            # 一目均衡表基准线(9, 26, 52, 26)
            if len(close) >= 26:
                ichimoku_base = TradingViewCompatibleIndicators._calculate_ichimoku_base(high, low, period1=9, period2=26)
                if ichimoku_base is not None:
                    mas['一目均衡表基准线(9, 26, 52, 26)'] = {
                        'value': float(ichimoku_base),
                        'signal': TradingViewCompatibleIndicators._get_ma_signal(current_price, ichimoku_base)
                    }
        except Exception as e:
            logger.debug(f"Ichimoku计算失败: {e}")
        
        try:
            # 成交量加权移动平均线 VWMA (20)
            if volume is not None and len(close) >= 20:
                vwma = TradingViewCompatibleIndicators._calculate_vwma(close, volume, period=20)
                if vwma is not None:
                    mas['成交量加权移动平均线 VWMA (20)'] = {
                        'value': float(vwma),
                        'signal': TradingViewCompatibleIndicators._get_ma_signal(current_price, vwma)
                    }
        except Exception as e:
            logger.debug(f"VWMA计算失败: {e}")
        
        try:
            # 船体移动平均线 Hull MA (9)
            if len(close) >= 9:
                hull_ma = TradingViewCompatibleIndicators._calculate_hull_ma(close, period=9)
                if hull_ma is not None:
                    mas['船体移动平均线 Hull MA (9)'] = {
                        'value': float(hull_ma),
                        'signal': TradingViewCompatibleIndicators._get_ma_signal(current_price, hull_ma)
                    }
        except Exception as e:
            logger.debug(f"Hull MA计算失败: {e}")
        
        return mas
    
    @staticmethod
    def calculate_pivot_points(klines: pd.DataFrame) -> Dict[str, Dict]:
        """计算枢轴点"""
        if len(klines) < 1:
            return {}
        
        try:
            # 使用最近一根K线（通常是前一根，因为当前K线可能未完成）
            last_kline = klines.iloc[-1]
            
            high = float(last_kline['high'])
            low = float(last_kline['low'])
            close = float(last_kline['close'])
            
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
        except Exception as e:
            logger.debug(f"枢轴点计算失败: {e}")
            return {}
    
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
            return ao[-1] if len(ao) > 0 and not np.isnan(ao[-1]) else None
        except:
            return None
    
    @staticmethod
    def _calculate_stochastic_rsi(close: np.ndarray, period: int = 14, smoothK: int = 3, smoothD: int = 3) -> Optional[float]:
        """计算Stochastic RSI"""
        try:
            rsi = talib.RSI(close, timeperiod=period)
            rsi_min = talib.MIN(rsi, timeperiod=period)
            rsi_max = talib.MAX(rsi, timeperiod=period)
            stoch_rsi = 100 * (rsi - rsi_min) / (rsi_max - rsi_min + 1e-10)
            stoch_rsi_k = talib.SMA(stoch_rsi, timeperiod=smoothK)
            return stoch_rsi_k[-1] if len(stoch_rsi_k) > 0 and not np.isnan(stoch_rsi_k[-1]) else None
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
            
            # 处理第一个元素
            bp[0] = close[0] - low[0]
            tr[0] = high[0] - low[0]
            
            avg7 = np.sum(bp[-period1:]) / (np.sum(tr[-period1:]) + 1e-10)
            avg14 = np.sum(bp[-period2:]) / (np.sum(tr[-period2:]) + 1e-10)
            avg28 = np.sum(bp[-period3:]) / (np.sum(tr[-period3:]) + 1e-10)
            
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
            vwma = np.sum(close[-period:] * volume[-period:]) / (np.sum(volume[-period:]) + 1e-10)
            return vwma if not np.isnan(vwma) else None
        except:
            return None
    
    @staticmethod
    def _calculate_hull_ma(close: np.ndarray, period: int = 9) -> Optional[float]:
        """计算Hull Moving Average"""
        try:
            wma_half = talib.WMA(close, timeperiod=max(1, period // 2))
            wma_full = talib.WMA(close, timeperiod=period)
            hull_ma = talib.WMA(2 * wma_half - wma_full, timeperiod=max(1, int(np.sqrt(period))))
            return hull_ma[-1] if len(hull_ma) > 0 and not np.isnan(hull_ma[-1]) else None
        except:
            return None
    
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

