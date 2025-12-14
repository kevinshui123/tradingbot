"""
持仓实时监控模块
为每个持仓提供AI实时建议
"""
from typing import Dict, List, Any
from loguru import logger


class PositionMonitor:
    """持仓监控器"""
    
    def __init__(self):
        self.alerts = {}  # 持仓警报
        
    def analyze_position(
        self, 
        position: Dict[str, Any],
        current_price: float,
        market_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        分析单个持仓并生成警报
        
        Returns:
            {
                'alert_level': 'critical/warning/info/none',
                'message': '警报信息',
                'suggestion': 'add/reduce/close/hold',
                'reasons': []
            }
        """
        alerts = []
        alert_level = 'none'
        suggestion = 'hold'
        
        # 计算盈亏
        entry = position['entry_price']
        side = position['side']
        leverage = position.get('leverage', 1)
        
        if side == 'LONG':
            pnl_percent = (current_price - entry) / entry * leverage * 100
        else:
            pnl_percent = (entry - current_price) / entry * leverage * 100
        
        # 检查止损
        stop_loss = position.get('stop_loss', 0)
        if stop_loss > 0 and current_price > 0:
            if side == 'LONG' and current_price <= stop_loss:
                alerts.append("Price hit stop-loss!")
                alert_level = 'critical'
                suggestion = 'close'
            elif side == 'SHORT' and current_price >= stop_loss:
                alerts.append("Price hit stop-loss!")
                alert_level = 'critical'
                suggestion = 'close'
            elif side == 'LONG' and current_price > 0 and abs((stop_loss - current_price) / current_price) < 0.02:
                alerts.append(f"Approaching stop-loss ({abs((stop_loss - current_price) / current_price * 100):.1f}% away)")
                alert_level = 'warning' if alert_level != 'critical' else alert_level
        
        # 检查止盈
        take_profit = position.get('take_profit', 0)
        if take_profit > 0 and current_price > 0:
            if side == 'LONG' and current_price >= take_profit:
                alerts.append("Price reached take-profit!")
                alert_level = 'critical' if alert_level == 'none' else alert_level
                suggestion = 'reduce' if suggestion == 'hold' else suggestion
            elif side == 'SHORT' and current_price <= take_profit:
                alerts.append("Price reached take-profit!")
                alert_level = 'critical' if alert_level == 'none' else alert_level
                suggestion = 'reduce' if suggestion == 'hold' else suggestion
            elif side == 'LONG' and current_price > 0 and (take_profit - current_price) / current_price < 0.03:
                alerts.append(f"Near take-profit ({((take_profit - current_price) / current_price * 100):.1f}% away)")
                alert_level = 'info' if alert_level == 'none' else alert_level
        
        # 大额盈亏
        if pnl_percent > 20:
            alerts.append(f"Large profit: +{pnl_percent:.1f}% - Consider taking profit")
            alert_level = 'warning' if alert_level == 'none' else alert_level
            suggestion = 'reduce' if suggestion == 'hold' else suggestion
        elif pnl_percent < -10:
            alerts.append(f"Large loss: {pnl_percent:.1f}% - Review position")
            alert_level = 'warning' if alert_level == 'none' else alert_level
        
        # 技术指标检查
        tech = market_data.get('technical', {})
        if tech:
            rsi = tech.get('rsi', 50)
            if side == 'LONG' and rsi > 75:
                alerts.append(f"RSI overbought ({rsi:.0f}) - Risk of pullback")
                alert_level = 'info' if alert_level == 'none' else alert_level
            elif side == 'SHORT' and rsi < 25:
                alerts.append(f"RSI oversold ({rsi:.0f}) - Risk of bounce")
                alert_level = 'info' if alert_level == 'none' else alert_level
        
        return {
            'alert_level': alert_level,
            'message': ' | '.join(alerts) if alerts else 'Position healthy',
            'suggestion': suggestion,
            'reasons': alerts,
            'pnl_percent': pnl_percent
        }
