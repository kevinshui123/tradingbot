"""
Market State Analyzer - 市场状态判断器

判断当前市场环境（ranging/bullish/bearish/strong_trend），
为智能策略路由提供依据。
"""

import logging
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime
import numpy as np

logger = logging.getLogger(__name__)


class MarketStateAnalyzer:
    """
    市场状态分析器
    
    职责：
    1. 分析BTC/ETH的趋势状态
    2. 计算波动率和ADX
    3. 识别市场结构（震荡/趋势）
    4. 输出：ranging/bullish/bearish/strong_trend
    """
    
    def __init__(self):
        self.logger = logger
        self.logger.info("🔍 MarketStateAnalyzer initialized")
    
    def analyze(
        self,
        btc_data: Dict[str, Any],
        eth_data: Dict[str, Any],
        symbol_data: Dict[str, Any],
        smc_analysis: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        综合分析市场状态
        
        Returns:
            {
                'state': 'ranging'|'bullish'|'bearish'|'strong_trend',
                'confidence': 0.0-1.0,
                'btc_state': {...},
                'eth_state': {...},
                'symbol_state': {...},
                'reasoning': str,
                'micro_state': str  # 🔥 Phase 2新增
            }
        """
        try:
            # 🔥🔥🔥 日内交易模式（0-4小时）：权重调整
            # 1. 分析目标币种状态（权重70%） ⭐ 核心！
            symbol_state = self._analyze_single_asset(symbol_data, symbol_data.get('symbol', 'UNKNOWN'))
            
            # 2. 分析BTC状态（权重20%） - 过滤器（避免大盘崩盘时交易）
            btc_state = self._analyze_single_asset(btc_data, 'BTC')
            
            # 3. 分析ETH状态（权重10%） - 辅助参考
            eth_state = self._analyze_single_asset(eth_data, 'ETH')
            
            # 4. 结合SMC分析（目标币种的多周期结构）
            smc_state = self._analyze_smc_structure(smc_analysis) if smc_analysis else None
            
            # 5. 综合判断（日内交易模式）
            final_state, confidence, reasoning = self._synthesize_state(
                symbol_state, btc_state, eth_state, smc_state  # 🔥 顺序改为：币种, BTC, ETH
            )
            
            # 🔥 Phase 2：识别微观市场状态
            micro_state = self._identify_micro_state(symbol_data, symbol_state, smc_analysis)
            
            # 🆕 阶段2：如果是ranging，识别区间边界
            range_info = None
            if final_state == 'ranging':
                range_info = self._identify_range_boundaries(symbol_data)
                if range_info:
                    self.logger.info(f"📏 识别到区间: Range High=${range_info['range_high']:.2f}, Range Low=${range_info['range_low']:.2f}, 当前位置={range_info['price_position_pct']:.1f}%")
            
            result = {
                'state': final_state,
                'confidence': confidence,
                'btc_state': btc_state,
                'eth_state': eth_state,
                'symbol_state': symbol_state,
                'smc_state': smc_state,
                'reasoning': reasoning,
                'micro_state': micro_state,  # 🔥 Phase 2新增
                'range_info': range_info,  # 🆕 区间信息
                'timestamp': datetime.now().isoformat()
            }
            
            self.logger.info(f"📊 市场状态判断: {final_state} (置信度: {confidence:.2%})")
            self.logger.info(f"🔬 微观状态: {micro_state}")  # 🔥 Phase 2新增
            self.logger.info(f"📝 判断理由: {reasoning}")
            
            return result
            
        except Exception as e:
            self.logger.error(f"市场状态分析失败: {e}")
            import traceback
            self.logger.error(traceback.format_exc())
            return {
                'state': 'ranging',  # 默认保守（震荡市）
                'confidence': 0.3,
                'reasoning': f'分析失败，默认震荡市: {str(e)}',
                'micro_state': 'unknown'  # 🔥 Phase 2新增
            }
    
    def _analyze_single_asset(self, data: Dict[str, Any], asset_name: str) -> Dict[str, Any]:
        """
        分析单个资产的状态
        
        Returns:
            {
                'trend': 'ranging'|'bullish'|'bearish'|'strong_bullish'|'strong_bearish',
                'adx': float,
                'volatility': float,
                'change_24h': float,
                'structure': 'HH'|'LL'|'sideways'
            }
        """
        try:
            if not data:
                return {'trend': 'ranging', 'adx': 0, 'volatility': 0, 'change_24h': 0, 'structure': 'sideways'}
            
            # 提取数据
            price_data = data.get('price', {})
            indicators = data.get('indicators', {})
            multi_tf_data = data.get('multi_timeframe_data', {})
            
            change_24h = price_data.get('change_24h', 0)
            adx = indicators.get('ADX', 0)
            
            # 计算波动率（基于24h高低价）
            high_24h = price_data.get('high_24h', 0)
            low_24h = price_data.get('low_24h', 0)
            last_price = price_data.get('last', 1)
            volatility = (high_24h - low_24h) / last_price if last_price > 0 else 0
            
            # 识别价格结构（基于多时间框架）
            structure = self._identify_structure(multi_tf_data)
            
            # 综合判断趋势
            trend = self._determine_trend(change_24h, adx, volatility, structure)
            
            return {
                'trend': trend,
                'adx': adx,
                'volatility': volatility,
                'change_24h': change_24h,
                'structure': structure,
                'asset': asset_name
            }
            
        except Exception as e:
            self.logger.warning(f"{asset_name} 状态分析失败: {e}")
            return {'trend': 'ranging', 'adx': 0, 'volatility': 0, 'change_24h': 0, 'structure': 'sideways'}
    
    def _identify_structure(self, multi_tf_data: Dict[str, Any]) -> str:
        """
        识别价格结构（Higher Highs / Lower Lows / Sideways）
        
        🔥 日内交易模式（0-4小时内）：
        - 优先使用1H/15M数据（核心周期）
        - 4H/1D作为背景参考
        """
        try:
            if not multi_tf_data:
                return 'sideways'
            
            # 🔥 日内交易优先级：1h > 15m > 4h
            klines_to_analyze = None
            timeframe_used = 'unknown'
            
            # 优先使用1h（适合0-4小时日内交易）
            if len(multi_tf_data.get('1h', [])) >= 20:
                klines_to_analyze = multi_tf_data['1h']
                timeframe_used = '1h'
            # 其次15m（适合更短期交易）
            elif len(multi_tf_data.get('15m', [])) >= 40:
                klines_to_analyze = multi_tf_data['15m']
                timeframe_used = '15m'
            # 最后才用4h（作为背景）
            elif len(multi_tf_data.get('4h', [])) >= 20:
                klines_to_analyze = multi_tf_data['4h']
                timeframe_used = '4h'
            
            if klines_to_analyze is None or len(klines_to_analyze) < 20:
                return 'sideways'
            
            # 🔥 取适量K线（1h用20根，15m用40根）
            if timeframe_used == '15m':
                recent_klines = klines_to_analyze[-40:]
                split_point = 20
            else:
                recent_klines = klines_to_analyze[-20:]
                split_point = 10
            
            highs = [k[2] for k in recent_klines]  # high price
            lows = [k[3] for k in recent_klines]   # low price
            
            # 计算前后两半的高低点
            first_half_high = max(highs[:split_point])
            first_half_low = min(lows[:split_point])
            second_half_high = max(highs[split_point:])
            second_half_low = min(lows[split_point:])
            
            # 判断结构
            if second_half_high > first_half_high and second_half_low > first_half_low:
                structure = 'HH_HL'  # Higher Highs, Higher Lows (上涨结构)
            elif second_half_high < first_half_high and second_half_low < first_half_low:
                structure = 'LL_LH'  # Lower Lows, Lower Highs (下跌结构)
            elif second_half_high > first_half_high and second_half_low < first_half_low:
                structure = 'expanding'  # 扩张（高波动）
            else:
                structure = 'sideways'  # 震荡
            
            self.logger.debug(f"结构识别: 使用{timeframe_used}周期 → {structure}")
            return structure
                
        except Exception as e:
            self.logger.debug(f"结构识别失败: {e}")
            return 'sideways'
    
    def _determine_trend(self, change_24h: float, adx: float, volatility: float, structure: str) -> str:
        """
        综合判断趋势状态
        
        Returns:
            'ranging' | 'bullish' | 'bearish' | 'strong_bullish' | 'strong_bearish'
        """
        # 强趋势判断（ADX>30 + 结构清晰 + 24h变化显著）
        if adx > 30 and abs(change_24h) > 0.03:
            if change_24h > 0 and structure == 'HH_HL':
                return 'strong_bullish'
            elif change_24h < 0 and structure == 'LL_LH':
                return 'strong_bearish'
        
        # 中等趋势判断（ADX>20 + 24h变化）
        if adx > 20 and abs(change_24h) > 0.02:
            if change_24h > 0:
                return 'bullish'
            elif change_24h < 0:
                return 'bearish'
        
        # 弱趋势判断（只看24h变化）
        if abs(change_24h) > 0.03:
            if change_24h > 0:
                return 'bullish'
            elif change_24h < 0:
                return 'bearish'
        
        # 默认震荡
        return 'ranging'
    
    def _analyze_smc_structure(self, smc_analysis: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        分析SMC结构状态
        
        🔥 日内交易模式（0-4小时）：
        - 核心周期：15m, 5m, 1h
        - 背景周期：4h, 1d（用于验证大方向）
        
        Returns:
            {
                'structure_15m': 'bullish'|'bearish'|'ranging',
                'structure_5m': 'bullish'|'bearish'|'ranging',
                'structure_1h': 'bullish'|'bearish'|'ranging',
                'structure_4h': 'bullish'|'bearish'|'ranging' (背景),
                'bos_detected': bool,
                'choch_detected': bool,
                'structure_clarity': 'clear'|'mixed'|'unclear'
            }
        """
        try:
            if not smc_analysis or 'structures' not in smc_analysis:
                return None
            
            structures = smc_analysis.get('structures', {})
            
            # 🔥 日内交易核心周期：15m, 5m, 1h
            structure_15m = structures.get('15m', {}).get('structure', 'ranging')
            structure_5m = structures.get('5m', {}).get('structure', 'ranging')
            structure_1h = structures.get('1h', {}).get('structure', 'ranging')
            
            # 🔥 背景周期：4h, 1d（用于大方向确认）
            structure_4h = structures.get('4h', {}).get('structure', 'ranging')
            structure_1d = structures.get('1d', {}).get('structure', 'ranging')
            
            # 🔥 检测BOS和CHoCH（优先看15m和1h）
            bos_detected = (
                structures.get('15m', {}).get('bos', False) or
                structures.get('1h', {}).get('bos', False) or
                structures.get('5m', {}).get('bos', False)
            )
            choch_detected = (
                structures.get('15m', {}).get('choch', False) or
                structures.get('1h', {}).get('choch', False) or
                structures.get('5m', {}).get('choch', False)
            )
            
            # 🔥 判断结构清晰度（日内交易标准）
            # 最佳情况：15m和1h同向 + 4h不冲突
            if structure_15m == structure_1h and structure_15m != 'ranging':
                if structure_4h == 'ranging' or structure_4h == structure_15m:
                    structure_clarity = 'clear'  # 核心周期一致 + 背景不冲突
                else:
                    structure_clarity = 'mixed'  # 核心周期一致，但背景相反
            # 可接受：5m/15m/1h中至少2个同向
            elif structure_15m != 'ranging' and structure_5m != 'ranging':
                if structure_15m == structure_5m:
                    structure_clarity = 'clear'
                else:
                    structure_clarity = 'mixed'  # 短周期冲突
            else:
                structure_clarity = 'unclear'  # 震荡或不明确
            
            return {
                'structure_15m': structure_15m,
                'structure_5m': structure_5m,
                'structure_1h': structure_1h,
                'structure_4h': structure_4h,  # 背景
                'structure_1d': structure_1d,  # 背景
                'bos_detected': bos_detected,
                'choch_detected': choch_detected,
                'structure_clarity': structure_clarity
            }
            
        except Exception as e:
            self.logger.debug(f"SMC结构分析失败: {e}")
            return None
    
    def _synthesize_state(
        self,
        symbol_state: Dict[str, Any],  # 🔥 参数顺序改为：币种, BTC, ETH
        btc_state: Dict[str, Any],
        eth_state: Dict[str, Any],
        smc_state: Optional[Dict[str, Any]]
    ) -> Tuple[str, float, str]:
        """
        综合判断最终市场状态
        
        🔥🔥🔥 日内交易模式（0-4小时）：
        - 目标币种（symbol）：70%权重 - 核心！它的1H/15M状态决定交易方向
        - BTC：20%权重 - 过滤器，避免大盘崩盘时交易
        - ETH：10%权重 - 辅助参考
        
        Returns:
            (state, confidence, reasoning)
        """
        reasoning_parts = []
        
        # 1. 提取目标币种、BTC和ETH的趋势（顺序调整）
        symbol_trend = symbol_state.get('trend', 'ranging')
        symbol_adx = symbol_state.get('adx', 0)
        symbol_structure = symbol_state.get('structure', 'sideways')
        symbol_asset = symbol_state.get('asset', 'UNKNOWN')
        
        btc_trend = btc_state.get('trend', 'ranging')
        btc_adx = btc_state.get('adx', 0)
        
        eth_trend = eth_state.get('trend', 'ranging')
        eth_adx = eth_state.get('adx', 0)
        
        # 🔥 日内交易：把目标币种放在最前面！
        reasoning_parts.append(f"{symbol_asset}: {symbol_trend} (ADX:{symbol_adx:.1f}, 结构:{symbol_structure})")
        reasoning_parts.append(f"BTC: {btc_trend} (ADX:{btc_adx:.1f})")
        reasoning_parts.append(f"ETH: {eth_trend} (ADX:{eth_adx:.1f})")
        
        # 2. 🔥 日内交易：主要根据目标币种判断，BTC/ETH作为过滤器
        if smc_state and smc_state.get('structure_clarity') == 'clear':
            smc_structure = smc_state.get('structure_4h', 'ranging')
            if btc_trend.startswith('strong_') and btc_adx > 30:
                reasoning_parts.append(f"SMC结构清晰: {smc_structure}")
                if btc_trend == 'strong_bullish' and smc_structure == 'bullish':
                    return 'strong_trend', 0.9, ' | '.join(reasoning_parts) + " → 强上涨趋势"
                elif btc_trend == 'strong_bearish' and smc_structure == 'bearish':
                    return 'strong_trend', 0.9, ' | '.join(reasoning_parts) + " → 强下跌趋势"
        
        # 3. 判断普通趋势（bullish/bearish）
        # BTC和ETH必须同向，且至少一个ADX>20
        if (btc_trend in ['bullish', 'strong_bullish'] and 
            eth_trend in ['bullish', 'strong_bullish'] and
            max(btc_adx, eth_adx) > 20):
            confidence = 0.7 if btc_adx > 25 else 0.6
            return 'bullish', confidence, ' | '.join(reasoning_parts) + " → 上涨趋势"
        
        if (btc_trend in ['bearish', 'strong_bearish'] and 
            eth_trend in ['bearish', 'strong_bearish'] and
            max(btc_adx, eth_adx) > 20):
            confidence = 0.7 if btc_adx > 25 else 0.6
            return 'bearish', confidence, ' | '.join(reasoning_parts) + " → 下跌趋势"
        
        # 4. 默认震荡市（ranging）
        if btc_adx < 20 and eth_adx < 20:
            reasoning_parts.append("ADX均<20")
            return 'ranging', 0.75, ' | '.join(reasoning_parts) + " → 震荡市"
        
        # 5. 混合状态（BTC/ETH方向不一致）→ 保守处理为震荡
        reasoning_parts.append("大盘方向不一致")
        return 'ranging', 0.5, ' | '.join(reasoning_parts) + " → 震荡市（保守）"
    
    def _identify_range_boundaries(self, symbol_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        🆕 阶段2：识别震荡市的区间边界
        
        识别标准（根据用户教程）：
        1. 找到明显的高点和低点（至少触碰3次以上）
        2. 区间宽度>3%（太窄没利润）
        3. 确认是真Ranging（没有突破并站稳）
        
        Returns:
            {
                'range_high': float,  # 区间上沿价格
                'range_low': float,   # 区间下沿价格
                'range_width_pct': float,  # 区间宽度（百分比）
                'price_position': float,   # 当前价格在区间中的位置（0-1）
                'price_position_pct': float,  # 当前价格在区间中的位置（百分比）
                'high_touches': int,  # 触碰上沿次数
                'low_touches': int,   # 触碰下沿次数
                'duration_days': float,  # 区间持续天数
                'is_valid_range': bool  # 是否是有效区间
            }
        """
        try:
            # 获取1h K线数据（用于识别区间）
            multi_tf_data = symbol_data.get('multi_timeframe_data', {})
            klines_1h = multi_tf_data.get('1h', [])
            
            if not klines_1h or len(klines_1h) < 48:  # 修正：匹配实际获取的48根
                self.logger.warning("K线数据不足，无法识别区间")
                return None
            
            # 取最近48根1h K线（2天）
            recent_klines = klines_1h[-48:]  # 修正：从50改为48
            
            # 提取高点和低点
            highs = [float(k[2]) for k in recent_klines]  # k[2] = high
            lows = [float(k[3]) for k in recent_klines]   # k[3] = low
            closes = [float(k[4]) for k in recent_klines]  # k[4] = close
            
            current_price = closes[-1]
            
            # 计算近期的最高点和最低点（作为潜在的区间边界）
            potential_high = max(highs)
            potential_low = min(lows)
            
            # 🔥 方案A+：区间宽度检查（3% → 2%，平衡噪音和捕捉）
            range_width_pct = (potential_high - potential_low) / potential_low * 100
            if range_width_pct < 2.0:
                self.logger.debug(f"区间宽度{range_width_pct:.2f}%太窄，不是有效区间（日内交易标准：>=2%）")
                return None
            
            # 统计触碰次数（价格接近边界的次数）
            touch_threshold = 0.015  # 1.5%以内算触碰
            
            high_touches = 0
            low_touches = 0
            
            for i, (high, low, close) in enumerate(zip(highs, lows, closes)):
                # 触碰上沿：最高价接近potential_high
                if abs(high - potential_high) / potential_high < touch_threshold:
                    high_touches += 1
                
                # 触碰下沿：最低价接近potential_low
                if abs(low - potential_low) / potential_low < touch_threshold:
                    low_touches += 1
            
            # 🔥 方案A+：区间有效性检查（2-3次触碰，灵活但不失严谨）
            is_valid_range = (high_touches >= 2 or low_touches >= 2)
            
            # 计算当前价格在区间中的位置
            if potential_high > potential_low:
                price_position = (current_price - potential_low) / (potential_high - potential_low)
                price_position = max(0.0, min(1.0, price_position))  # 限制在0-1范围
            else:
                price_position = 0.5
            
            # 计算区间持续时间（假设1h K线，50根=约2天）
            duration_hours = len(recent_klines)
            duration_days = duration_hours / 24.0
            
            range_info = {
                'range_high': potential_high,
                'range_low': potential_low,
                'range_width_pct': range_width_pct,
                'price_position': price_position,
                'price_position_pct': price_position * 100,
                'high_touches': high_touches,
                'low_touches': low_touches,
                'duration_days': duration_days,
                'is_valid_range': is_valid_range,
                'current_price': current_price
            }
            
            if not is_valid_range:
                self.logger.debug(f"区间触碰次数不足（上:{high_touches}, 下:{low_touches}），可能不是真Ranging")
            
            return range_info
            
        except Exception as e:
            self.logger.error(f"识别区间边界失败: {e}")
            import traceback
            self.logger.error(traceback.format_exc())
            return None
    
    def _identify_micro_state(
        self,
        symbol_data: Dict[str, Any],
        symbol_state: Dict[str, Any],
        smc_analysis: Dict[str, Any] = None
    ) -> str:
        """
        🔥 Phase 2：识别微观市场状态
        
        返回状态：
        - trend_continuation: 趋势延续期（刚开始下跌/上涨）
        - pullback_in_downtrend: 下跌趋势中的反弹
        - pullback_in_uptrend: 上涨趋势中的回调
        - exhaustion: 趋势衰竭期
        - reversal_pending: 反转待确认
        - reversal_confirmed: 反转确认
        - consolidation: 整理期/震荡
        - unknown: 无法确定
        """
        try:
            # 提取关键数据
            adx = symbol_state.get('adx', 0)
            trend = symbol_state.get('trend', 'ranging')
            structure = symbol_state.get('structure', 'sideways')
            
            # 获取多周期K线数据
            multi_tf = symbol_data.get('multi_timeframe', {})
            klines_5m = multi_tf.get('5m', [])
            klines_15m = multi_tf.get('15m', [])
            klines_1h = multi_tf.get('1h', [])
            klines_4h = multi_tf.get('4h', [])
            
            if not klines_5m or len(klines_5m) < 10:
                return 'unknown'
            
            # 计算5m短期变化（最近10根 vs 最近1根）
            if len(klines_5m) >= 10:
                price_10ago = klines_5m[-10][4]  # 10根前的收盘价
                price_now = klines_5m[-1][4]
                recent_change_5m = (price_now - price_10ago) / price_10ago if price_10ago > 0 else 0
            else:
                recent_change_5m = 0
            
            # 计算1h和4h趋势方向
            trend_1h = self._calculate_kline_trend(klines_1h, lookback=24)
            trend_4h = self._calculate_kline_trend(klines_4h, lookback=30)
            
            # 获取Delta数据
            delta_data = symbol_data.get('delta_analysis', {})
            delta_5m = delta_data.get('5m', {}).get('delta', 0)
            delta_15m = delta_data.get('15m', {}).get('delta', 0)
            delta_1h = delta_data.get('1h', {}).get('delta', 0)
            
            # ========== 判断逻辑 ==========
            
            # 1. 强趋势 + 周期对齐 → 趋势延续期
            if adx > 35 and trend_1h == trend_4h and abs(recent_change_5m) < 0.02:
                return 'trend_continuation'
            
            # 2. 强下跌趋势 + 5m反弹 → 下跌中的反弹
            if adx > 30 and trend == 'strong_bearish' and trend_1h == 'down' and trend_4h == 'down':
                if recent_change_5m > 0.03:  # 5m上涨>3%
                    return 'pullback_in_downtrend'
            
            # 3. 强上涨趋势 + 5m回调 → 上涨中的回调
            if adx > 30 and trend == 'strong_bullish' and trend_1h == 'up' and trend_4h == 'up':
                if recent_change_5m < -0.03:  # 5m下跌>3%
                    return 'pullback_in_uptrend'
            
            # 4. ADX下降 + Delta方向冲突 → 趋势衰竭
            if 20 < adx < 30:
                # 5m Delta vs 15m Delta方向相反
                if (delta_5m > 0 and delta_15m < 0) or (delta_5m < 0 and delta_15m > 0):
                    return 'exhaustion'
            
            # 5. ADX低 + 多周期冲突 → 反转待确认
            if adx < 25 and trend_1h != trend_4h:
                return 'reversal_pending'
            
            # 6. ADX重新上升 + 周期对齐但方向改变 → 反转确认
            if adx > 25 and trend_1h == trend_4h:
                # 检查是否从相反趋势转过来的
                if (trend == 'bullish' and structure == 'LL_LH') or \
                   (trend == 'bearish' and structure == 'HH_HL'):
                    return 'reversal_confirmed'
            
            # 7. ADX低 + 价格窄幅波动 → 整理期
            if adx < 20 and abs(recent_change_5m) < 0.02:
                return 'consolidation'
            
            # 默认：趋势延续
            return 'trend_continuation'
            
        except Exception as e:
            self.logger.error(f"微观状态识别失败: {e}")
            return 'unknown'
    
    def _calculate_kline_trend(self, klines: List, lookback: int = 20) -> str:
        """
        计算K线趋势方向（简化版）
        
        Returns:
            'up' | 'down' | 'sideways'
        """
        if not klines or len(klines) < 2:
            return 'sideways'
        
        recent = klines[-lookback:] if len(klines) >= lookback else klines
        if len(recent) < 2:
            return 'sideways'
        
        first_close = recent[0][4]
        last_close = recent[-1][4]
        
        if first_close == 0:
            return 'sideways'
        
        change = (last_close - first_close) / first_close
        
        if change > 0.03:
            return 'up'
        elif change < -0.03:
            return 'down'
        else:
            return 'sideways'


# 全局实例
_market_state_analyzer = None

def get_market_state_analyzer() -> MarketStateAnalyzer:
    """获取市场状态分析器单例"""
    global _market_state_analyzer
    if _market_state_analyzer is None:
        _market_state_analyzer = MarketStateAnalyzer()
    return _market_state_analyzer

