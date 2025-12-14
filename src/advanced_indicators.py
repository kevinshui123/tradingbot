"""
高级技术指标模块
扩展更多专业的技术分析指标
"""
import pandas as pd
import numpy as np
import talib
from typing import Dict, Any, List, Tuple
from loguru import logger


class AdvancedIndicators:
    """高级技术指标计算器"""
    
    @staticmethod
    def calculate_all(klines: pd.DataFrame) -> Dict[str, Any]:
        """
        计算所有高级技术指标
        
        Args:
            klines: K线数据 DataFrame
            
        Returns:
            所有指标的字典
        """
        if len(klines) < 50:
            logger.warning("K线数据不足50条，部分指标可能不准确")
            return {}
        
        close = klines['close'].values
        high = klines['high'].values
        low = klines['low'].values
        volume = klines['volume'].values
        
        indicators = {}
        
        # 趋势指标
        indicators.update(AdvancedIndicators.trend_indicators(close, high, low))
        
        # 动量指标
        indicators.update(AdvancedIndicators.momentum_indicators(close, high, low))
        
        # 波动率指标
        indicators.update(AdvancedIndicators.volatility_indicators(close, high, low))
        
        # 成交量指标
        indicators.update(AdvancedIndicators.volume_indicators(close, high, low, volume))
        
        # 市场结构指标
        indicators.update(AdvancedIndicators.market_structure(klines))
        
        # 综合信号
        indicators['composite_signal'] = AdvancedIndicators.generate_composite_signal(indicators)
        
        return indicators
    
    @staticmethod
    def trend_indicators(close: np.ndarray, high: np.ndarray, low: np.ndarray) -> Dict[str, Any]:
        """趋势类指标"""
        indicators = {}
        
        # EMA指标
        indicators['ema12'] = talib.EMA(close, timeperiod=12)[-1]
        indicators['ema26'] = talib.EMA(close, timeperiod=26)[-1]
        indicators['ema50'] = talib.EMA(close, timeperiod=50)[-1]
        indicators['ema_trend'] = 'bullish' if indicators['ema12'] > indicators['ema26'] else 'bearish'
        
        # ADX - 趋势强度
        indicators['adx'] = talib.ADX(high, low, close, timeperiod=14)[-1]
        indicators['adx_signal'] = AdvancedIndicators._get_adx_signal(indicators['adx'])
        
        # +DI 和 -DI
        indicators['plus_di'] = talib.PLUS_DI(high, low, close, timeperiod=14)[-1]
        indicators['minus_di'] = talib.MINUS_DI(high, low, close, timeperiod=14)[-1]
        
        # Parabolic SAR
        indicators['sar'] = talib.SAR(high, low, acceleration=0.02, maximum=0.2)[-1]
        indicators['sar_signal'] = 'bullish' if close[-1] > indicators['sar'] else 'bearish'
        
        # Aroon指标
        aroon_down, aroon_up = talib.AROON(high, low, timeperiod=25)
        indicators['aroon_up'] = aroon_up[-1]
        indicators['aroon_down'] = aroon_down[-1]
        indicators['aroon_signal'] = AdvancedIndicators._get_aroon_signal(aroon_up[-1], aroon_down[-1])
        
        return indicators
    
    @staticmethod
    def momentum_indicators(close: np.ndarray, high: np.ndarray, low: np.ndarray) -> Dict[str, Any]:
        """动量类指标"""
        indicators = {}
        
        # Stochastic指标（KDJ）
        slowk, slowd = talib.STOCH(high, low, close, 
                                   fastk_period=14, 
                                   slowk_period=3, 
                                   slowd_period=3)
        indicators['stoch_k'] = slowk[-1]
        indicators['stoch_d'] = slowd[-1]
        indicators['stoch_signal'] = AdvancedIndicators._get_stoch_signal(slowk[-1], slowd[-1])
        
        # CCI - 商品通道指数
        indicators['cci'] = talib.CCI(high, low, close, timeperiod=14)[-1]
        indicators['cci_signal'] = AdvancedIndicators._get_cci_signal(indicators['cci'])
        
        # Williams %R
        indicators['willr'] = talib.WILLR(high, low, close, timeperiod=14)[-1]
        indicators['willr_signal'] = AdvancedIndicators._get_willr_signal(indicators['willr'])
        
        # ROC - 变化率
        indicators['roc'] = talib.ROC(close, timeperiod=10)[-1]
        indicators['roc_signal'] = 'bullish' if indicators['roc'] > 0 else 'bearish'
        
        # Momentum
        indicators['momentum'] = talib.MOM(close, timeperiod=10)[-1]
        
        # Ultimate Oscillator
        indicators['ultosc'] = talib.ULTOSC(high, low, close)[-1]
        
        return indicators
    
    @staticmethod
    def volatility_indicators(close: np.ndarray, high: np.ndarray, low: np.ndarray) -> Dict[str, Any]:
        """波动率指标"""
        indicators = {}
        
        # Keltner Channels
        ema = talib.EMA(close, timeperiod=20)
        atr = talib.ATR(high, low, close, timeperiod=20)
        indicators['keltner_upper'] = ema[-1] + 2 * atr[-1]
        indicators['keltner_middle'] = ema[-1]
        indicators['keltner_lower'] = ema[-1] - 2 * atr[-1]
        indicators['keltner_position'] = AdvancedIndicators._get_channel_position(
            close[-1], indicators['keltner_upper'], indicators['keltner_lower']
        )
        
        # Donchian Channels
        indicators['donchian_upper'] = talib.MAX(high, timeperiod=20)[-1]
        indicators['donchian_lower'] = talib.MIN(low, timeperiod=20)[-1]
        indicators['donchian_middle'] = (indicators['donchian_upper'] + indicators['donchian_lower']) / 2
        
        # Historical Volatility
        returns = np.diff(np.log(close))
        indicators['historical_volatility'] = np.std(returns[-30:]) * np.sqrt(365) * 100
        
        # Normalized ATR (NATR)
        indicators['natr'] = talib.NATR(high, low, close, timeperiod=14)[-1]
        
        return indicators
    
    @staticmethod
    def volume_indicators(close: np.ndarray, high: np.ndarray, 
                         low: np.ndarray, volume: np.ndarray) -> Dict[str, Any]:
        """成交量指标"""
        indicators = {}
        
        # OBV - 能量潮
        indicators['obv'] = talib.OBV(close, volume)[-1]
        obv_ma = talib.SMA(talib.OBV(close, volume), timeperiod=10)
        indicators['obv_signal'] = 'bullish' if indicators['obv'] > obv_ma[-1] else 'bearish'
        
        # AD - 累积/派发线
        indicators['ad'] = talib.AD(high, low, close, volume)[-1]
        
        # ADOSC - Chaikin A/D Oscillator
        indicators['adosc'] = talib.ADOSC(high, low, close, volume, fastperiod=3, slowperiod=10)[-1]
        indicators['adosc_signal'] = 'bullish' if indicators['adosc'] > 0 else 'bearish'
        
        # MFI - 资金流量指数
        indicators['mfi'] = talib.MFI(high, low, close, volume, timeperiod=14)[-1]
        indicators['mfi_signal'] = AdvancedIndicators._get_mfi_signal(indicators['mfi'])
        
        # Volume Rate
        vol_sma = talib.SMA(volume, timeperiod=20)
        indicators['volume_ratio'] = volume[-1] / vol_sma[-1]
        
        # VWAP (近似计算)
        typical_price = (high + low + close) / 3
        indicators['vwap'] = np.sum(typical_price[-20:] * volume[-20:]) / np.sum(volume[-20:])
        indicators['vwap_signal'] = 'above' if close[-1] > indicators['vwap'] else 'below'
        
        return indicators
    
    @staticmethod
    def market_structure(klines: pd.DataFrame) -> Dict[str, Any]:
        """市场结构指标 - 🚫 支撑阻力计算已禁用"""
        indicators = {}
        
        # 返回默认值，不计算任何支撑阻力位
        indicators['resistance_1'] = 0
        indicators['resistance_2'] = 0
        indicators['support_1'] = 0
        indicators['support_2'] = 0
        indicators['strong_resistance'] = 0
        indicators['resistance_touches'] = 0
        indicators['strong_support'] = 0
        indicators['support_touches'] = 0
        
        # Pivot Points 也设为0
        indicators['pivot_point'] = 0
        indicators['pivot_r1'] = 0
        indicators['pivot_r2'] = 0
        indicators['pivot_s1'] = 0
        indicators['pivot_s2'] = 0
        
        # Fibonacci Levels 也设为0
        indicators['fib_0'] = 0
        indicators['fib_236'] = 0
        indicators['fib_382'] = 0
        indicators['fib_500'] = 0
        indicators['fib_618'] = 0
        indicators['fib_100'] = 0
        
        # 价格位置标记
        indicators['near_resistance'] = False
        indicators['near_support'] = False
        
        return indicators
    
    @staticmethod
    def generate_composite_signal(indicators: Dict[str, Any]) -> Dict[str, Any]:
        """
        收集所有指标供AI分析
        不做任何评分，让AI完全主导判断
        """
        # 仅返回所有原始数据
        return {
            'raw_indicators': indicators,
            'signal': 'pending_ai_analysis',
            'summary': {
                'trend': {
                    'ema_alignment': indicators.get('ema_trend', 'unknown'),
                    'adx': indicators.get('adx', 0),
                    'trend_strength': indicators.get('adx_signal', 'unknown')
                },
                'momentum': {
                    'stochastic': indicators.get('stoch_signal', 'unknown'),
                    'roc': indicators.get('roc_signal', 'unknown'),
                    'cci': indicators.get('cci_signal', 'unknown'),
                    'williams_r': indicators.get('willr_signal', 'unknown')
                },
                'volume': {
                    'obv': indicators.get('obv_signal', 'unknown'),
                    'mfi': indicators.get('mfi_signal', 'unknown'),
                    'ad': indicators.get('ad_signal', 'unknown'),
                    'vwap': indicators.get('vwap_signal', 'unknown')
                },
                'volatility': {
                    'atr': indicators.get('atr', 0),
                    'bb_position': indicators.get('bb_signal', 'unknown')
                },
                'structure': {
                    'support_1': indicators.get('support_1', 0),
                    'resistance_1': indicators.get('resistance_1', 0),
                    'pivot': indicators.get('pivot_point', 0),
                    'fib_618': indicators.get('fib_618', 0)
                }
            }
        }
    
    # 辅助方法
    @staticmethod
    def _get_adx_signal(adx: float) -> str:
        """ADX信号"""
        if adx > 50:
            return 'very_strong_trend'
        elif adx > 25:
            return 'strong_trend'
        elif adx > 20:
            return 'moderate_trend'
        else:
            return 'weak_trend'
    
    @staticmethod
    def _get_aroon_signal(aroon_up: float, aroon_down: float) -> str:
        """Aroon信号"""
        if aroon_up > 70 and aroon_down < 30:
            return 'strong_bullish'
        elif aroon_up < 30 and aroon_down > 70:
            return 'strong_bearish'
        else:
            return 'neutral'
    
    @staticmethod
    def _get_stoch_signal(k: float, d: float) -> str:
        """Stochastic信号"""
        if k < 20 and d < 20:
            return 'oversold'
        elif k > 80 and d > 80:
            return 'overbought'
        elif k > d:
            return 'bullish_crossover'
        elif k < d:
            return 'bearish_crossover'
        else:
            return 'neutral'
    
    @staticmethod
    def _get_cci_signal(cci: float) -> str:
        """CCI信号"""
        if cci > 100:
            return 'overbought'
        elif cci < -100:
            return 'oversold'
        else:
            return 'neutral'
    
    @staticmethod
    def _get_willr_signal(willr: float) -> str:
        """Williams %R信号"""
        if willr < -80:
            return 'oversold'
        elif willr > -20:
            return 'overbought'
        else:
            return 'neutral'
    
    @staticmethod
    def _get_mfi_signal(mfi: float) -> str:
        """MFI信号"""
        if mfi > 80:
            return 'overbought'
        elif mfi < 20:
            return 'oversold'
        else:
            return 'neutral'
    
    @staticmethod
    def _get_channel_position(price: float, upper: float, lower: float) -> str:
        """通道位置"""
        if price >= upper:
            return 'above_upper'
        elif price <= lower:
            return 'below_lower'
        else:
            position = (price - lower) / (upper - lower)
            if position > 0.7:
                return 'upper_zone'
            elif position < 0.3:
                return 'lower_zone'
            else:
                return 'middle_zone'
    
    @staticmethod
    def _is_near_level(price: float, level: float, threshold: float = 0.01) -> bool:
        """判断价格是否接近某个水平"""
        return abs(price - level) / level < threshold
    
    @staticmethod
    def _identify_key_levels(prices: np.ndarray, min_touches: int = 3, tolerance: float = 0.01, is_resistance: bool = False) -> List[Dict]:
        """
        🔥 新增：识别多次测试的关键价位
        
        Args:
            prices: 价格数组（highs或lows）
            min_touches: 最少触碰次数
            tolerance: 价格容差（1%）
            is_resistance: 是否为阻力位
            
        Returns:
            关键价位列表，按触碰次数排序
        """
        if len(prices) < min_touches:
            return []
        
        key_levels = []
        
        # 将价格按区间分组
        price_bins = {}
        for price in prices:
            # 找到价格所属的区间
            bin_key = round(price * 100) / 100  # 四舍五入到0.01
            
            # 检查是否有相近的bin
            found_bin = None
            for existing_bin in price_bins:
                if abs(existing_bin - bin_key) / existing_bin <= tolerance:
                    found_bin = existing_bin
                    break
            
            if found_bin:
                price_bins[found_bin].append(price)
            else:
                price_bins[bin_key] = [price]
        
        # 筛选出触碰次数达标的价位
        for bin_key, bin_prices in price_bins.items():
            if len(bin_prices) >= min_touches:
                # 计算该区间的平均价格
                avg_price = np.mean(bin_prices)
                
                # 计算价格的分散度（越小说明支撑/阻力越强）
                std_dev = np.std(bin_prices)
                strength = 1.0 - min(std_dev / avg_price, 0.5) * 2  # 转换为0-1的强度值
                
                key_levels.append({
                    'price': avg_price,
                    'touches': len(bin_prices),
                    'strength': strength,
                    'std_dev': std_dev,
                    'type': 'resistance' if is_resistance else 'support'
                })
        
        # 按触碰次数和强度排序
        key_levels.sort(key=lambda x: (x['touches'], x['strength']), reverse=True)
        
        return key_levels


# 使用示例
async def test_advanced_indicators():
    """测试高级指标"""
    from src.okx_adapter import OKXAdapter
    import asyncio
    
    adapter = OKXAdapter()
    
    try:
        # 获取K线数据
        klines = await adapter.get_klines('BTC/USDT', '1h', 100)
        
        # 计算高级指标
        advanced = AdvancedIndicators.calculate_all(klines)
        
        print("\n=== 高级技术指标 ===")
        print(f"\n趋势指标:")
        print(f"  ADX: {advanced.get('adx', 0):.2f} ({advanced.get('adx_signal')})")
        print(f"  EMA趋势: {advanced.get('ema_trend')}")
        print(f"  Aroon: {advanced.get('aroon_signal')}")
        
        print(f"\n动量指标:")
        print(f"  Stochastic: K={advanced.get('stoch_k', 0):.2f} D={advanced.get('stoch_d', 0):.2f} ({advanced.get('stoch_signal')})")
        print(f"  CCI: {advanced.get('cci', 0):.2f} ({advanced.get('cci_signal')})")
        print(f"  Williams %R: {advanced.get('willr', 0):.2f} ({advanced.get('willr_signal')})")
        
        print(f"\n成交量指标:")
        print(f"  OBV信号: {advanced.get('obv_signal')}")
        print(f"  MFI: {advanced.get('mfi', 0):.2f} ({advanced.get('mfi_signal')})")
        print(f"  VWAP: ${advanced.get('vwap', 0):,.2f} ({advanced.get('vwap_signal')})")
        
        print(f"\n综合信号:")
        composite = advanced.get('composite_signal', {})
        print(f"  信号: {composite.get('signal')}")
        print(f"  得分: {composite.get('score', 0):.2f}")
        print(f"  强度: {composite.get('strength', 0):.2%}")
        
    finally:
        await adapter.close()


if __name__ == "__main__":
    import asyncio
    import sys
    if sys.platform == 'win32':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(test_advanced_indicators())
