# -*- coding: utf-8 -*-
"""
移动止损管理器（Trailing Stop Manager）

基于Rayner Teo的Price Action理念：
1. Chandelier Exit（吊灯止损）- 基于最高/最低点
2. Structure Trailing（结构移动）- 跟随Swing点
3. Scaled Trailing（阶梯移动）- 配合分批止盈

核心原则：
- 止损只能向盈利方向移动（永不后退）
- 给价格足够的回旋空间（避免被小回调扫出）
- 保护利润（让利润奔跑，但不让其回吐）
"""

from typing import Dict, List, Any, Optional
from datetime import datetime, timedelta
from loguru import logger
import numpy as np


class TrailingStopManager:
    """
    移动止损管理器
    
    三种Trailing Stop方法：
    1. Chandelier Exit（主要，适合趋势）
    2. Structure Trailing（辅助，适合波段）
    3. Scaled Trailing（配合分批止盈）
    """
    
    def __init__(self):
        """初始化"""
        self.activation_threshold = 0.008  # 激活阈值：盈利0.8%
        logger.info("✅ TrailingStopManager initialized (Rayner Teo风格)")
    
    def update_all_trailing_stops(
        self,
        positions: Dict[str, Any],
        market_data_dict: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        更新所有持仓的移动止损
        
        Args:
            positions: 持仓字典 {symbol_side: position_data}
            market_data_dict: 市场数据字典 {symbol: market_data}
            
        Returns:
            更新后的持仓字典
        """
        updated_count = 0
        
        for key, position in positions.items():
            symbol = position.get('symbol')
            
            # 获取对应的市场数据
            market_data = market_data_dict.get(symbol)
            if not market_data:
                continue
            
            # 检查是否需要更新
            if self._should_update_trailing(position, market_data):
                updated = self._update_single_position_trailing(position, market_data)
                if updated:
                    updated_count += 1
        
        if updated_count > 0:
            logger.info(f"🕯️ 更新了 {updated_count} 个持仓的移动止损")
        
        return positions
    
    def _should_update_trailing(self, position: Dict, market_data: Dict) -> bool:
        """
        检查是否应该更新移动止损
        
        条件：
        1. 盈利达到激活阈值（0.8%）
        2. 有足够的K线数据
        3. 未禁用移动止损
        """
        # 检查是否禁用
        if position.get('disable_trailing', False):
            return False
        
        # 计算当前盈利
        entry_price = position.get('entry_price', 0)
        current_price = market_data.get('price', {}).get('current', 0)
        action = position.get('side', '').lower()
        
        if entry_price <= 0 or current_price <= 0:
            return False
        
        # 计算盈利百分比
        if action == 'long':
            profit_pct = (current_price - entry_price) / entry_price
        else:
            profit_pct = (entry_price - current_price) / entry_price
        
        # 检查是否达到激活阈值
        if profit_pct < self.activation_threshold:
            return False
        
        # 检查是否已激活过（记录状态）
        if not position.get('trailing_activated', False):
            logger.info(f"🔥 {position['symbol']} 移动止损已激活（盈利{profit_pct:.2%} ≥ {self.activation_threshold:.2%}）")
            position['trailing_activated'] = True
        
        return True
    
    def _update_single_position_trailing(
        self,
        position: Dict,
        market_data: Dict
    ) -> bool:
        """
        更新单个持仓的移动止损
        
        优先级：
        1. Structure Trailing（如果有明确Swing点）
        2. Chandelier Exit（默认）
        
        Returns:
            是否更新了止损
        """
        symbol = position['symbol']
        action = position.get('side', '').lower()
        current_stop = position.get('stop_loss', 0)
        
        # 优先尝试Structure Trailing
        new_stop_structure = self._calculate_structure_trailing(position, market_data)
        
        # 如果Structure Trailing有效，使用它
        if new_stop_structure:
            if self._is_valid_trailing_move(action, current_stop, new_stop_structure):
                position['stop_loss'] = new_stop_structure['price']
                position['trailing_method'] = 'structure'
                logger.info(f"📐 {symbol} Structure Trailing: ${current_stop:.6f} → ${new_stop_structure['price']:.6f} ({new_stop_structure['reason']})")
                return True
        
        # 否则使用Chandelier Exit
        new_stop_chandelier = self._calculate_chandelier_exit(position, market_data)
        
        if new_stop_chandelier:
            if self._is_valid_trailing_move(action, current_stop, new_stop_chandelier):
                position['stop_loss'] = new_stop_chandelier['price']
                position['trailing_method'] = 'chandelier'
                logger.info(f"🕯️ {symbol} Chandelier Exit: ${current_stop:.6f} → ${new_stop_chandelier['price']:.6f} ({new_stop_chandelier['reason']})")
                return True
        
        return False
    
    def _calculate_chandelier_exit(
        self,
        position: Dict,
        market_data: Dict
    ) -> Optional[Dict]:
        """
        计算Chandelier Exit止损
        
        原理：基于持仓期间的最高/最低点 - N×ATR
        
        Rayner推荐：
        - 短线：2.5 ATR
        - 波段：3.0 ATR
        
        Returns:
            {'price': float, 'reason': str} or None
        """
        try:
            action = position.get('side', '').lower()
            entry_time = position.get('open_time')
            
            if not entry_time:
                return None
            
            # 获取15m K线（持仓管理用15m）
            multi_tf = market_data.get('multi_timeframe', {})
            klines_15m = multi_tf.get('15m', [])
            
            if len(klines_15m) < 10:
                return None
            
            # 计算ATR（15m）
            atr = self._calculate_atr_from_klines(klines_15m[-20:])  # 用20根计算ATR
            if atr <= 0:
                return None
            
            # 🔥 找持仓期间的极值（用最近的K线，因为是短线）
            recent_klines = klines_15m[-10:]  # 最近10根15m（2.5小时）
            
            if action == 'long':
                # 做多：找最高点，止损在下方
                highest_high = max([self._get_high(k) for k in recent_klines])
                
                # Chandelier Exit = Highest High - 2.5 ATR
                new_stop = highest_high - 2.5 * atr
                
                return {
                    'price': new_stop,
                    'reason': f"最高${highest_high:.2f} - 2.5ATR(${atr:.2f})"
                }
            
            else:  # short
                # 做空：找最低点，止损在上方
                lowest_low = min([self._get_low(k) for k in recent_klines])
                
                # Chandelier Exit = Lowest Low + 2.5 ATR
                new_stop = lowest_low + 2.5 * atr
                
                return {
                    'price': new_stop,
                    'reason': f"最低${lowest_low:.2f} + 2.5ATR(${atr:.2f})"
                }
        
        except Exception as e:
            logger.error(f"❌ Chandelier Exit计算失败: {e}")
            return None
    
    def _calculate_structure_trailing(
        self,
        position: Dict,
        market_data: Dict
    ) -> Optional[Dict]:
        """
        计算Structure Trailing止损（基于Swing点）
        
        原理：跟随最近的Swing High/Low
        
        Returns:
            {'price': float, 'reason': str} or None
        """
        try:
            from src.short_term_strategy import ShortTermStrategy
            
            action = position.get('side', '').lower()
            entry_time = position.get('open_time')
            
            if not entry_time:
                return None
            
            # 获取15m K线
            multi_tf = market_data.get('multi_timeframe', {})
            klines_15m = multi_tf.get('15m', [])
            
            if len(klines_15m) < 15:
                return None
            
            # 识别Swing点
            k_annotations = ShortTermStrategy.annotate_key_candles(klines_15m, '15m')
            
            if action == 'long':
                # 做多：找最近的Swing Low
                swing_lows = k_annotations.get('swing_lows', [])
                if not swing_lows:
                    return None
                
                # 取最新的Swing Low
                recent_low = swing_lows[-1]
                swing_price = recent_low['price']
                swing_label = recent_low['label']
                
                # 止损在Swing Low下方0.3%
                new_stop = swing_price * 0.997
                
                return {
                    'price': new_stop,
                    'reason': f"Swing {swing_label}@${swing_price:.2f} - 0.3%"
                }
            
            else:  # short
                # 做空：找最近的Swing High
                swing_highs = k_annotations.get('swing_highs', [])
                if not swing_highs:
                    return None
                
                recent_high = swing_highs[-1]
                swing_price = recent_high['price']
                swing_label = recent_high['label']
                
                # 止损在Swing High上方0.3%
                new_stop = swing_price * 1.003
                
                return {
                    'price': new_stop,
                    'reason': f"Swing {swing_label}@${swing_price:.2f} + 0.3%"
                }
        
        except Exception as e:
            logger.error(f"❌ Structure Trailing计算失败: {e}")
            return None
    
    def _is_valid_trailing_move(
        self,
        action: str,
        current_stop: float,
        new_stop: Dict
    ) -> bool:
        """
        验证移动止损是否有效
        
        规则：止损只能向盈利方向移动（永不后退）
        """
        new_price = new_stop['price']
        
        if action == 'long':
            # 做多：新止损必须>当前止损（向上移动）
            if new_price > current_stop:
                improvement = (new_price - current_stop) / current_stop
                if improvement < 0.002:  # 至少移动0.2%才更新（避免频繁）
                    return False
                return True
            return False
        else:
            # 做空：新止损必须<当前止损（向下移动）
            if new_price < current_stop:
                improvement = (current_stop - new_price) / current_stop
                if improvement < 0.002:
                    return False
                return True
            return False
    
    def update_scaled_trailing(
        self,
        position: Dict,
        closed_batches: int,
        current_price: float
    ) -> bool:
        """
        阶梯移动止损（配合分批止盈）
        
        规则：
        - TP1平仓（50%）→ 剩余仓位止损移到盈亏平衡
        - TP2平仓（80%）→ 剩余仓位止损移到1R
        - TP3（100%）→ 全部平仓
        
        Args:
            position: 持仓数据
            closed_batches: 已平仓批次（1, 2, 3）
            current_price: 当前价格
            
        Returns:
            是否更新了止损
        """
        symbol = position['symbol']
        action = position.get('side', '').lower()
        entry_price = position['entry_price']
        initial_stop = position.get('initial_stop_loss', position['stop_loss'])
        current_stop = position['stop_loss']
        
        # 计算R（初始风险）
        R = abs(entry_price - initial_stop)
        
        new_stop = None
        reason = ""
        
        # 根据已平仓批次调整
        if closed_batches >= 1:  # TP1已平（50%仓）
            # 移到盈亏平衡
            new_stop = entry_price
            reason = "TP1已平50%，移到盈亏平衡"
        
        if closed_batches >= 2:  # TP2已平（80%仓）
            # 移到1R
            if action == 'long':
                new_stop = entry_price + R
            else:
                new_stop = entry_price - R
            reason = "TP2已平80%，移到1R"
        
        # 验证并应用
        if new_stop:
            if action == 'long':
                if new_stop > current_stop:
                    position['stop_loss'] = new_stop
                    logger.info(f"📊 {symbol} 阶梯移动：${current_stop:.6f} → ${new_stop:.6f} ({reason})")
                    return True
            else:
                if new_stop < current_stop:
                    position['stop_loss'] = new_stop
                    logger.info(f"📊 {symbol} 阶梯移动：${current_stop:.6f} → ${new_stop:.6f} ({reason})")
                    return True
        
        return False
    
    # ═══════════════════════════════════════════════════════════
    # 辅助方法
    # ═══════════════════════════════════════════════════════════
    
    def _calculate_atr_from_klines(self, klines: List) -> float:
        """计算ATR"""
        try:
            if len(klines) < 2:
                return 0
            
            true_ranges = []
            for i in range(1, len(klines)):
                high = self._get_high(klines[i])
                low = self._get_low(klines[i])
                prev_close = self._get_close(klines[i-1])
                
                tr = max(
                    high - low,
                    abs(high - prev_close),
                    abs(low - prev_close)
                )
                true_ranges.append(tr)
            
            return np.mean(true_ranges) if true_ranges else 0
        
        except Exception as e:
            logger.error(f"❌ ATR计算失败: {e}")
            return 0
    
    def _get_high(self, kline) -> float:
        """提取最高价"""
        if isinstance(kline, dict):
            return float(kline.get('high', 0))
        elif isinstance(kline, (list, tuple)) and len(kline) > 2:
            return float(kline[2])
        return 0
    
    def _get_low(self, kline) -> float:
        """提取最低价"""
        if isinstance(kline, dict):
            return float(kline.get('low', 0))
        elif isinstance(kline, (list, tuple)) and len(kline) > 3:
            return float(kline[3])
        return 0
    
    def _get_close(self, kline) -> float:
        """提取收盘价"""
        if isinstance(kline, dict):
            return float(kline.get('close', 0))
        elif isinstance(kline, (list, tuple)) and len(kline) > 4:
            return float(kline[4])
        return 0

