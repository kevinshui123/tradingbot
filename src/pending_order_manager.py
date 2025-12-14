# -*- coding: utf-8 -*-
"""
挂单管理器（Pending Order Manager）

基于Rayner Teo的Stop Order理念：
1. Stop Limit Order（突破挂单）
2. Limit Order（回调挂单）
3. Sweep Entry Order（流动性扫荡挂单）
4. Range Order（区间挂单）
"""

from typing import Dict, List, Any, Optional
from datetime import datetime, timedelta
from loguru import logger
import json
import os


class PendingOrderManager:
    """
    挂单管理器
    
    功能：
    - ✅ 生成挂单信号（Stop Limit / Limit）
    - ✅ 监控挂单状态（已触发/已过期/已取消）
    - ✅ 自动执行挂单
    - ✅ 订单簿管理
    """
    
    def __init__(self, orders_file: str = 'data/pending_orders.json'):
        """初始化"""
        self.orders_file = orders_file
        self.pending_orders = self._load_orders()
        logger.info("✅ PendingOrderManager initialized")
    
    def create_breakout_order(
        self,
        symbol: str,
        action: str,
        breakout_price: float,
        stop_loss: float,
        take_profit: float,
        leverage: int,
        position_size: float,
        pattern_type: str,
        expires_in_minutes: int = 60
    ) -> Dict[str, Any]:
        """
        创建突破挂单（Stop Limit Order）
        
        应用场景：楔形/三角形/旗形突破
        
        Args:
            symbol: 交易对
            action: 'long'/'short'
            breakout_price: 突破价（触发价）
            stop_loss: 止损价
            take_profit: 止盈价
            leverage: 杠杆
            position_size: 仓位大小
            pattern_type: 形态类型（如'rising_wedge'）
            expires_in_minutes: 有效期（分钟）
            
        Returns:
            订单信息
        """
        # 计算limit_price（防止滑点）
        if action == 'long':
            limit_price = breakout_price * 1.002  # 触发价上方0.2%
        else:
            limit_price = breakout_price * 0.998  # 触发价下方0.2%
        
        order = {
            'order_id': self._generate_order_id(symbol),
            'symbol': symbol,
            'order_type': 'stop_limit',
            'action': action,
            'trigger_price': breakout_price,
            'limit_price': limit_price,
            'stop_loss': stop_loss,
            'take_profit': take_profit,
            'leverage': leverage,
            'position_size': position_size,
            'status': 'pending',
            'reason': f'{pattern_type}突破挂单',
            'strategy': 'PATTERN_BREAKOUT',
            'created_at': datetime.now().isoformat(),
            'expires_at': (datetime.now() + timedelta(minutes=expires_in_minutes)).isoformat()
        }
        
        # 保存订单
        self.pending_orders[order['order_id']] = order
        self._save_orders()
        
        logger.info(f"📝 创建突破挂单：{symbol} {action.upper()} @ ${breakout_price:.6f} (有效期{expires_in_minutes}分钟)")
        logger.info(f"   触发：${breakout_price:.6f} → 限价：${limit_price:.6f} → 止损：${stop_loss:.6f}")
        
        return order
    
    def create_pullback_order(
        self,
        symbol: str,
        action: str,
        pullback_price: float,
        stop_loss: float,
        take_profit: float,
        leverage: int,
        position_size: float,
        pullback_level: str,  # '20MA' / 'OB' / 'Equilibrium'
        expires_in_minutes: int = 240
    ) -> Dict[str, Any]:
        """
        创建回调挂单（Limit Order）
        
        应用场景：趋势回调到关键位
        
        Args:
            pullback_level: 回调位置（'20MA'/'OB'/'Equilibrium'）
            expires_in_minutes: 有效期（默认4小时）
        """
        order = {
            'order_id': self._generate_order_id(symbol),
            'symbol': symbol,
            'order_type': 'limit',
            'action': action,
            'limit_price': pullback_price,
            'stop_loss': stop_loss,
            'take_profit': take_profit,
            'leverage': leverage,
            'position_size': position_size,
            'status': 'pending',
            'reason': f'回调{pullback_level}挂单',
            'strategy': 'TREND_FOLLOWING',
            'created_at': datetime.now().isoformat(),
            'expires_at': (datetime.now() + timedelta(minutes=expires_in_minutes)).isoformat()
        }
        
        self.pending_orders[order['order_id']] = order
        self._save_orders()
        
        logger.info(f"📝 创建回调挂单：{symbol} {action.upper()} @ ${pullback_price:.6f} ({pullback_level})")
        
        return order
    
    def create_sweep_entry_order(
        self,
        symbol: str,
        action: str,
        ob_zone: tuple,  # (low, high)
        sweep_target: float,
        stop_loss: float,
        take_profit: float,
        leverage: int,
        position_size: float,
        expires_in_minutes: int = 120
    ) -> Dict[str, Any]:
        """
        创建流动性扫荡入场挂单
        
        应用场景：ICT流动性扫荡
        
        原理：
        1. 检测到bullish OB @ $98-$100
        2. 预测扫荡目标：$97.5（OB下方）
        3. 挂单在OB内部$98.5
        4. 价格扫到$97.5后回升到$98.5 → 自动入场
        """
        ob_low, ob_high = ob_zone
        
        # 入场价：OB中部
        entry_price = (ob_low + ob_high) / 2
        
        order = {
            'order_id': self._generate_order_id(symbol),
            'symbol': symbol,
            'order_type': 'stop_limit',  # 需要先扫荡再反转
            'action': action,
            'trigger_price': sweep_target,  # 扫荡目标（触发）
            'limit_price': entry_price,     # OB内部（入场）
            'stop_loss': stop_loss,
            'take_profit': take_profit,
            'leverage': leverage,
            'position_size': position_size,
            'status': 'pending',
            'reason': f'流动性扫荡挂单（OB@${ob_low:.2f}-${ob_high:.2f}）',
            'strategy': 'ICT_SWEEP',
            'created_at': datetime.now().isoformat(),
            'expires_at': (datetime.now() + timedelta(minutes=expires_in_minutes)).isoformat(),
            'sweep_data': {
                'ob_low': ob_low,
                'ob_high': ob_high,
                'sweep_target': sweep_target
            }
        }
        
        self.pending_orders[order['order_id']] = order
        self._save_orders()
        
        logger.info(f"📝 创建扫荡挂单：{symbol} {action.upper()} 扫荡${sweep_target:.6f} → 入场${entry_price:.6f}")
        
        return order
    
    def create_range_orders(
        self,
        symbol: str,
        range_low: float,
        range_high: float,
        stop_buffer_pct: float = 0.005,
        leverage: int = 20,
        position_size: float = 300,
        expires_in_minutes: int = 480  # 8小时
    ) -> List[Dict]:
        """
        创建区间交易双向挂单
        
        应用场景：震荡区间交易
        
        原理：
        - 在区间底部挂Limit Buy
        - 在区间顶部挂Limit Sell
        - 触达边界自动入场
        
        Returns:
            [buy_order, sell_order]
        """
        orders = []
        
        # 🔥 买单（区间底部）
        buy_entry = range_low * 1.002  # 底部上方0.2%
        buy_stop = range_low * (1 - stop_buffer_pct)  # 区间外
        buy_tp = (range_low + range_high) / 2  # Equilibrium
        
        buy_order = {
            'order_id': self._generate_order_id(symbol, 'BUY'),
            'symbol': symbol,
            'order_type': 'limit',
            'action': 'long',
            'limit_price': buy_entry,
            'stop_loss': buy_stop,
            'take_profit': buy_tp,
            'leverage': leverage,
            'position_size': position_size,
            'status': 'pending',
            'reason': f'区间底部挂单@${buy_entry:.2f}',
            'strategy': 'RANGE_TRADING',
            'created_at': datetime.now().isoformat(),
            'expires_at': (datetime.now() + timedelta(minutes=expires_in_minutes)).isoformat()
        }
        
        # 🔥 卖单（区间顶部）
        sell_entry = range_high * 0.998  # 顶部下方0.2%
        sell_stop = range_high * (1 + stop_buffer_pct)  # 区间外
        sell_tp = (range_low + range_high) / 2  # Equilibrium
        
        sell_order = {
            'order_id': self._generate_order_id(symbol, 'SELL'),
            'symbol': symbol,
            'order_type': 'limit',
            'action': 'short',
            'limit_price': sell_entry,
            'stop_loss': sell_stop,
            'take_profit': sell_tp,
            'leverage': leverage,
            'position_size': position_size,
            'status': 'pending',
            'reason': f'区间顶部挂单@${sell_entry:.2f}',
            'strategy': 'RANGE_TRADING',
            'created_at': datetime.now().isoformat(),
            'expires_at': (datetime.now() + timedelta(minutes=expires_in_minutes)).isoformat()
        }
        
        # 保存
        self.pending_orders[buy_order['order_id']] = buy_order
        self.pending_orders[sell_order['order_id']] = sell_order
        orders = [buy_order, sell_order]
        
        self._save_orders()
        
        logger.info(f"📝 创建区间双向挂单：{symbol} 买@${buy_entry:.2f} / 卖@${sell_entry:.2f}")
        
        return orders
    
    def check_and_execute_orders(
        self,
        market_data_dict: Dict[str, Any]
    ) -> List[Dict]:
        """
        检查并执行挂单
        
        检查所有pending订单：
        1. 是否已触发（价格到达触发条件）
        2. 是否已过期
        3. 是否应该取消
        
        Args:
            market_data_dict: {symbol: market_data}
            
        Returns:
            需要执行的订单列表
        """
        executed_orders = []
        cancelled_orders = []
        
        for order_id, order in list(self.pending_orders.items()):
            if order['status'] != 'pending':
                continue
            
            symbol = order['symbol']
            market_data = market_data_dict.get(symbol)
            
            if not market_data:
                continue
            
            current_price = market_data.get('price', {}).get('current', 0)
            if current_price <= 0:
                continue
            
            # 检查过期
            expires_at = datetime.fromisoformat(order['expires_at'])
            if datetime.now() > expires_at:
                order['status'] = 'expired'
                cancelled_orders.append(order)
                logger.info(f"⏰ 挂单过期：{symbol} {order['action'].upper()} @ ${order.get('trigger_price', order.get('limit_price')):.6f}")
                continue
            
            # 检查触发条件
            triggered, reason = self._check_order_trigger(order, current_price, market_data)
            
            if triggered:
                order['status'] = 'triggered'
                order['executed_at'] = datetime.now().isoformat()
                order['executed_price'] = current_price
                executed_orders.append(order)
                logger.info(f"✅ 挂单触发：{symbol} {order['action'].upper()} @ ${current_price:.6f} ({reason})")
        
        # 清理过期订单
        if cancelled_orders:
            for order in cancelled_orders:
                if order['order_id'] in self.pending_orders:
                    del self.pending_orders[order['order_id']]
        
        # 保存更新
        if executed_orders or cancelled_orders:
            self._save_orders()
        
        return executed_orders
    
    def _check_order_trigger(
        self,
        order: Dict,
        current_price: float,
        market_data: Dict
    ) -> tuple:
        """
        检查订单是否触发
        
        Returns:
            (is_triggered, reason)
        """
        order_type = order['order_type']
        action = order['action']
        
        # ═════════════════════════════════════════
        # Stop Limit Order（需要先触发trigger，再检查limit）
        # ═════════════════════════════════════════
        
        if order_type == 'stop_limit':
            trigger_price = order.get('trigger_price')
            limit_price = order.get('limit_price')
            
            if action == 'long':
                # 做多：价格突破trigger_price向上
                if current_price >= trigger_price:
                    # 检查是否在limit范围内
                    if current_price <= limit_price:
                        return True, f"突破${trigger_price:.6f}，在限价${limit_price:.6f}内"
                    else:
                        # 价格已超过limit，错过了
                        order['status'] = 'missed'
                        logger.warning(f"⚠️ 挂单错过：{order['symbol']} 价格${current_price:.6f}超过限价${limit_price:.6f}")
                        return False, "价格超过限价"
            
            else:  # short
                # 做空：价格突破trigger_price向下
                if current_price <= trigger_price:
                    if current_price >= limit_price:
                        return True, f"跌破${trigger_price:.6f}，在限价${limit_price:.6f}内"
                    else:
                        order['status'] = 'missed'
                        logger.warning(f"⚠️ 挂单错过：{order['symbol']} 价格${current_price:.6f}低于限价${limit_price:.6f}")
                        return False, "价格低于限价"
        
        # ═════════════════════════════════════════
        # Limit Order（价格到达即触发）
        # ═════════════════════════════════════════
        
        elif order_type == 'limit':
            limit_price = order['limit_price']
            
            if action == 'long':
                # 做多：价格回落到limit或更低
                if current_price <= limit_price:
                    return True, f"回落到限价${limit_price:.6f}"
            else:
                # 做空：价格反弹到limit或更高
                if current_price >= limit_price:
                    return True, f"反弹到限价${limit_price:.6f}"
        
        return False, ""
    
    def cancel_order(self, order_id: str, reason: str = "手动取消"):
        """取消挂单"""
        if order_id in self.pending_orders:
            self.pending_orders[order_id]['status'] = 'cancelled'
            self.pending_orders[order_id]['cancelled_at'] = datetime.now().isoformat()
            self.pending_orders[order_id]['cancel_reason'] = reason
            
            symbol = self.pending_orders[order_id]['symbol']
            logger.info(f"🚫 取消挂单：{symbol} ({reason})")
            
            # 从pending中删除
            del self.pending_orders[order_id]
            self._save_orders()
    
    def cancel_all_for_symbol(self, symbol: str, reason: str = "价格偏离过大"):
        """取消某个币种的所有挂单"""
        cancelled = []
        for order_id, order in list(self.pending_orders.items()):
            if order['symbol'] == symbol and order['status'] == 'pending':
                self.cancel_order(order_id, reason)
                cancelled.append(order_id)
        
        if cancelled:
            logger.info(f"🚫 取消{symbol}的{len(cancelled)}个挂单")
        
        return cancelled
    
    def get_pending_orders(self, symbol: str = None) -> List[Dict]:
        """
        获取挂单列表
        
        Args:
            symbol: 指定币种（None=全部）
        """
        if symbol:
            return [o for o in self.pending_orders.values() if o['symbol'] == symbol and o['status'] == 'pending']
        else:
            return [o for o in self.pending_orders.values() if o['status'] == 'pending']
    
    def _generate_order_id(self, symbol: str, suffix: str = '') -> str:
        """生成订单ID"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        symbol_clean = symbol.replace('/', '_')
        if suffix:
            return f"ORDER_{symbol_clean}_{suffix}_{timestamp}"
        else:
            return f"ORDER_{symbol_clean}_{timestamp}"
    
    def _load_orders(self) -> Dict:
        """从文件加载挂单"""
        try:
            if os.path.exists(self.orders_file):
                with open(self.orders_file, 'r', encoding='utf-8') as f:
                    orders = json.load(f)
                
                # 只加载pending状态的订单
                pending = {k: v for k, v in orders.items() if v.get('status') == 'pending'}
                
                logger.info(f"📂 加载了{len(pending)}个待处理挂单")
                return pending
            else:
                return {}
        except Exception as e:
            logger.error(f"❌ 加载挂单失败: {e}")
            return {}
    
    def _save_orders(self):
        """保存挂单到文件"""
        try:
            os.makedirs('data', exist_ok=True)
            
            # 保存所有订单（包括历史）
            all_orders = self.pending_orders.copy()
            
            # 如果有历史订单，也加载进来
            if os.path.exists(self.orders_file):
                with open(self.orders_file, 'r', encoding='utf-8') as f:
                    existing = json.load(f)
                    # 只保留非pending的历史订单
                    for k, v in existing.items():
                        if v.get('status') != 'pending' and k not in all_orders:
                            all_orders[k] = v
            
            with open(self.orders_file, 'w', encoding='utf-8') as f:
                json.dump(all_orders, f, indent=2, ensure_ascii=False)
        
        except Exception as e:
            logger.error(f"❌ 保存挂单失败: {e}")

