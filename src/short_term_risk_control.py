# -*- coding: utf-8 -*-
"""
短线风险控制（Short-Term Risk Control）

4层频率控制 + 5重假突破检测 + 动态止损
"""

from typing import Dict, List, Any, Optional
from datetime import datetime, timedelta
from loguru import logger


class ShortTermRiskControl:
    """短线风险控制"""
    
    def __init__(self):
        """初始化"""
        self.trade_history = []  # 交易历史
        self.symbol_cooldowns = {}  # 币种冷却期
        
    def can_open_position(self, symbol: str) -> tuple[bool, str]:
        """
        检查是否可以开仓
        
        🔥 频率限制已全部禁用，始终返回True
        
        Returns:
            (是否可以, 原因)
        """
        # from src.short_term_strategy import ShortTermStrategy
        
        # now = datetime.now()
        
        # # 清理过期记录
        # self.trade_history = [t for t in self.trade_history if now - t['time'] < timedelta(hours=24)]
        
        # # 1. 全局频率（每小时）- 已禁用
        # hour_trades = [t for t in self.trade_history if now - t['time'] < timedelta(hours=1)]
        # if len(hour_trades) >= ShortTermStrategy.MAX_TRADES_PER_HOUR:
        #     return False, f"全局频率限制（1小时内已{len(hour_trades)}次）"
        
        # # 2. 单币种频率（30分钟）- 已禁用
        # symbol_trades_30m = [t for t in self.trade_history 
        #                       if t['symbol'] == symbol and now - t['time'] < timedelta(minutes=30)]
        # if len(symbol_trades_30m) >= ShortTermStrategy.MAX_TRADES_PER_SYMBOL_30MIN:
        #     return False, f"{symbol}频率限制（30分钟内已{len(symbol_trades_30m)}次）"
        
        # # 3. 每日限制 - 已禁用
        # day_trades = [t for t in self.trade_history if now - t['time'] < timedelta(hours=24)]
        # if len(day_trades) >= ShortTermStrategy.MAX_TRADES_PER_DAY:
        #     return False, f"每日限制（24小时内已{len(day_trades)}次）"
        
        # # 4. 冷却期检查 - 已禁用
        # if symbol in self.symbol_cooldowns:
        #     cooldown_until = self.symbol_cooldowns[symbol]
        #     if now < cooldown_until:
        #         remaining = (cooldown_until - now).total_seconds() / 60
        #         return False, f"{symbol}冷却期（剩余{remaining:.0f}分钟）"
        
        # 🔥 频率限制已禁用，始终允许开仓
        return True, "频率限制已禁用"
    
    def check_frequency_limit(self, symbol: str) -> Dict[str, Any]:
        """
        检查频率限制（兼容方法）
        
        Returns:
            {'allowed': bool, 'reason': str}
        """
        allowed, reason = self.can_open_position(symbol)
        return {
            'allowed': allowed,
            'reason': reason
        }
    
    def record_trade(self, symbol: str, action: str):
        """记录交易"""
        self.trade_history.append({
            'symbol': symbol,
            'action': action,
            'time': datetime.now()
        })
        logger.info(f"📝 记录交易: {symbol} {action}")
    
    def set_cooldown(self, symbol: str, minutes: int = 30):
        """设置冷却期"""
        self.symbol_cooldowns[symbol] = datetime.now() + timedelta(minutes=minutes)
        logger.info(f"❄️ {symbol}进入冷却期{minutes}分钟")
    
    def calculate_dynamic_stop_loss(
        self,
        entry_price: float,
        action: str,
        atr_pct: float,
        market_data: Dict[str, Any]
    ) -> float:
        """
        计算动态止损
        
        Args:
            entry_price: 入场价
            action: 'long' or 'short'
            atr_pct: ATR百分比
            market_data: 市场数据
            
        Returns:
            止损价格
        """
        from src.short_term_strategy import ShortTermStrategy
        
        # 基于ATR的止损
        if atr_pct > 0:
            # 低波动：ATR*2.5，高波动：ATR*3.0
            if atr_pct < 0.01:
                multiplier = 2.5
            elif atr_pct < 0.02:
                multiplier = 2.75
            else:
                multiplier = 3.0
            
            stop_loss_distance = atr_pct * multiplier
        else:
            # 默认止损
            stop_loss_distance = 0.008  # 0.8%
        
        # 限制在最小/最大范围内
        stop_loss_distance = max(ShortTermStrategy.MIN_STOP_LOSS, stop_loss_distance)
        stop_loss_distance = min(ShortTermStrategy.MAX_STOP_LOSS, stop_loss_distance)
        
        # 计算止损价
        if action == 'long':
            stop_loss = entry_price * (1 - stop_loss_distance)
        else:
            stop_loss = entry_price * (1 + stop_loss_distance)
        
        logger.info(f"🛡️ 动态止损: {action} {entry_price} -> SL={stop_loss} (距离={stop_loss_distance*100:.2f}%)")
        
        return stop_loss

