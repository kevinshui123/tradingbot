# -*- coding: utf-8 -*-
"""
短线持仓管理（Short-Term Position Manager）- V2.0

基于Rayner Teo的Price Action理念：
1. Trailing Stop（移动止损）
2. Reversal Exit（反转退出）
3. Time-Based Exit（时间止损）
4. Scaled Trailing（阶梯移动）
5. Dynamic Position Sizing（动态仓位）
"""

from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime, timedelta
from loguru import logger


class ShortTermPositionManager:
    """
    短线持仓管理器 V2.0
    
    新增功能（Rayner Teo风格）：
    - ✅ Trailing Stop（Chandelier Exit + Structure）
    - ✅ 反转退出（Opposite PA Signal）
    - ✅ 时间止损（不同策略不同时限）
    - ✅ 阶梯移动（配合分批止盈）
    - ✅ 动态仓位（Fixed Fractional）
    """
    
    def __init__(self):
        """初始化"""
        self.positions = {}  # 持仓记录
        
        # 🔥 导入Trailing Stop管理器
        from src.trailing_stop_manager import TrailingStopManager
        self.trailing_manager = TrailingStopManager()
        
        logger.info("✅ ShortTermPositionManager V2.0 initialized (Rayner Teo风格)")
        
    def add_position(self, symbol: str, position_data: Dict[str, Any]):
        """
        添加持仓
        
        🔥 新增：保存初始止损（用于阶梯移动）
        """
        self.positions[symbol] = {
            **position_data,
            'open_time': datetime.now(),
            'initial_stop_loss': position_data.get('stop_loss'),  # 🔥 保存初始止损
            'trailing_activated': False,  # 🔥 移动止损状态
            'closed_batches': 0,  # 🔥 已平仓批次（0/1/2）
            'trailing_method': None  # 🔥 使用的移动方法
        }
        logger.info(f"📊 添加短线持仓: {symbol}")
    
    def remove_position(self, symbol: str):
        """移除持仓"""
        if symbol in self.positions:
            del self.positions[symbol]
            logger.info(f"🗑️ 移除短线持仓: {symbol}")
    
    def check_position_health(
        self,
        symbol: str,
        current_price: float,
        market_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        🔥 检查持仓健康度（增强版）
        
        新增检查（Rayner Teo风格）：
        1. 反转退出（优先级最高）
        2. 时间止损
        3. Trailing Stop更新
        4. 传统止损止盈
        
        Returns:
            {
                'should_close': bool,
                'reason': str,
                'health_score': float,
                'urgency': 'critical'/'high'/'medium'/'low',
                'close_percentage': 100 或 部分平仓百分比
            }
        """
        from src.short_term_strategy import ShortTermStrategy
        
        if symbol not in self.positions:
            return {
                'should_close': False,
                'reason': '无持仓',
                'health_score': 0,
                'urgency': 'none',
                'close_percentage': 0
            }
        
        position = self.positions[symbol]
        entry_price = position.get('entry_price', 0)
        action = position.get('side', 'long').lower()
        open_time = position.get('open_time')
        
        if entry_price <= 0 or current_price <= 0:
            return {'should_close': False, 'reason': '价格数据无效', 'health_score': 0}
        
        # 计算持仓时间
        holding_minutes = (datetime.now() - open_time).total_seconds() / 60
        
        # 计算盈亏
        if action == 'long':
            pnl_pct = (current_price - entry_price) / entry_price
        else:
            pnl_pct = (entry_price - current_price) / entry_price
        
        # ═════════════════════════════════════════
        # 🔥 检查1：反转退出（最高优先级）
        # ═════════════════════════════════════════
        
        reversal_check = self._check_reversal_exit(position, current_price, market_data)
        if reversal_check['should_exit']:
            return {
                'should_close': True,
                'reason': f"🔄 反转退出：{reversal_check['reason']}",
                'health_score': 0,
                'urgency': reversal_check['urgency'],
                'close_percentage': 100
            }
        
        # ═════════════════════════════════════════
        # 🔥 检查2：时间止损
        # ═════════════════════════════════════════
        
        time_check = self._check_time_based_exit(position, holding_minutes, pnl_pct)
        if time_check['should_exit']:
            return {
                'should_close': True,
                'reason': f"⏰ 时间止损：{time_check['reason']}",
                'health_score': 20,
                'urgency': 'medium',
                'close_percentage': 100
            }
        
        # ═════════════════════════════════════════
        # 🔥 检查3：更新Trailing Stop
        # ═════════════════════════════════════════
        
        if pnl_pct >= self.trailing_manager.activation_threshold:
            # 尝试更新移动止损
            market_data_dict = {symbol: market_data}
            positions_dict = {f"{symbol}_{action}": position}
            self.trailing_manager.update_all_trailing_stops(positions_dict, market_data_dict)
        
        # ═════════════════════════════════════════
        # 检查4：传统止损
        # ═════════════════════════════════════════
        
        stop_loss = position.get('stop_loss', 0)
        if stop_loss > 0:
            if action == 'long' and current_price <= stop_loss:
                return {
                    'should_close': True,
                    'reason': f'触发止损（${current_price:.6f} <= ${stop_loss:.6f}）',
                    'health_score': 0,
                    'urgency': 'critical',
                    'close_percentage': 100
                }
            elif action == 'short' and current_price >= stop_loss:
                return {
                    'should_close': True,
                    'reason': f'触发止损（${current_price:.6f} >= ${stop_loss:.6f}）',
                    'health_score': 0,
                    'urgency': 'critical',
                    'close_percentage': 100
                }
        
        # ═════════════════════════════════════════
        # 检查5：分批止盈
        # ═════════════════════════════════════════
        
        tp_check = self._check_take_profit_levels(position, current_price, pnl_pct)
        if tp_check['should_close']:
            return tp_check
        
        # ═════════════════════════════════════════
        # 检查6：超时强平（最后的保险）
        # ═════════════════════════════════════════
        
        if holding_minutes > ShortTermStrategy.MAX_HOLDING_TIME:
            return {
                'should_close': True,
                'reason': f'持仓超时（{holding_minutes:.0f}分钟 > {ShortTermStrategy.MAX_HOLDING_TIME}分钟）',
                'health_score': 0,
                'urgency': 'high',
                'close_percentage': 100
            }
        
        # 健康持仓
        health_score = 50 + min(50, pnl_pct * 2000)  # 盈利1%=70分，2%=90分
        health_score = max(0, min(100, health_score))
        
        return {
            'should_close': False,
            'reason': f'持仓健康（PnL={pnl_pct*100:.2f}%, 持续{holding_minutes:.0f}分钟）',
            'health_score': health_score,
            'urgency': 'none',
            'close_percentage': 0
        }
    
    # ═══════════════════════════════════════════════════════════
    # 🔥 新增方法：反转退出检测（Rayner Teo核心）
    # ═══════════════════════════════════════════════════════════
    
    def _check_reversal_exit(
        self,
        position: Dict,
        current_price: float,
        market_data: Dict
    ) -> Dict[str, Any]:
        """
        反转退出检测 - 已禁用
        
        用户要求：永远不要自动平仓（除非触及止盈止损）
        
        Returns:
            {'should_exit': False, 'reason': '', 'urgency': 'low'}
        """
        # 🔥 2025-11-14: 用户要求禁用反转退出检测
        # 只通过止盈止损来管理持仓        
        return {'should_exit': False, 'reason': '', 'urgency': 'low'}
        """
        
        # 以下为原代码（已禁用）
        """
        try:
            action = position.get('side', 'long').lower()
            
            # 🔥 获取Layer3数据（PA分析）
            from src.short_term_strategy import ShortTermStrategy
            
            multi_tf = market_data.get('multi_timeframe', {})
            layer3_data = ShortTermStrategy.quantify_entry_timing(market_data)
            
            # ═════════════════════════════════════════
            # 检测1：Opposite Pin Bar（最强反转信号）
            # ═════════════════════════════════════════
            
            pa_analysis = layer3_data.get('price_action', {})
            pin_bar = pa_analysis.get('pin_bar', {})
            
            if pin_bar.get('quality') in ['excellent', 'good']:
                if action == 'long' and pin_bar.get('type') == 'bearish':
                    return {
                        'should_exit': True,
                        'reason': f"{pin_bar.get('quality')} Bearish Pin Bar出现",
                        'urgency': 'critical' if pin_bar.get('quality') == 'excellent' else 'high'
                    }
                elif action == 'short' and pin_bar.get('type') == 'bullish':
                    return {
                        'should_exit': True,
                        'reason': f"{pin_bar.get('quality')} Bullish Pin Bar出现",
                        'urgency': 'critical' if pin_bar.get('quality') == 'excellent' else 'high'
                    }
            
            # ═════════════════════════════════════════
            # 检测2：Engulfing反向
            # ═════════════════════════════════════════
            
            engulfing = pa_analysis.get('engulfing', {})
            if engulfing.get('quality') == 'excellent':
                if action == 'long' and engulfing.get('type') == 'bearish':
                    return {
                        'should_exit': True,
                        'reason': "Bearish Engulfing吞没信号",
                        'urgency': 'high'
                    }
                elif action == 'short' and engulfing.get('type') == 'bullish':
                    return {
                        'should_exit': True,
                        'reason': "Bullish Engulfing吞没信号",
                        'urgency': 'high'
                    }
            
            # ═════════════════════════════════════════
            # 检测3：Break of Structure（结构破坏）
            # ═════════════════════════════════════════
            
            k_annotations = layer3_data.get('k_annotations', {})
            
            if action == 'long':
                recent_low = k_annotations.get('recent_low', {})
                if recent_low and recent_low.get('price'):
                    swing_low = recent_low['price']
                    if current_price < swing_low:
                        return {
                            'should_exit': True,
                            'reason': f"跌破Swing Low {recent_low.get('label', '')}@${swing_low:.2f}",
                            'urgency': 'high'
                        }
            
            else:  # short
                recent_high = k_annotations.get('recent_high', {})
                if recent_high and recent_high.get('price'):
                    swing_high = recent_high['price']
                    if current_price > swing_high:
                        return {
                            'should_exit': True,
                            'reason': f"突破Swing High {recent_high.get('label', '')}@${swing_high:.2f}",
                            'urgency': 'high'
                        }
            
            # ═════════════════════════════════════════
            # 检测4：Momentum Shift（动量转向）
            # ═════════════════════════════════════════
            
            delta_5m = market_data.get('delta_analysis', {}).get('delta_5m', 0)
            entry_price = position['entry_price']
            
            # 做多时出现强卖压
            if action == 'long' and delta_5m < -5000:
                profit_pct = (current_price - entry_price) / entry_price
                if profit_pct > 0.01:  # 已有1%利润，保护它
                    return {
                        'should_exit': True,
                        'reason': f"强卖压（Delta:{delta_5m:.0f}），保护利润{profit_pct:.2%}",
                        'urgency': 'medium'
                    }
            
            # 做空时出现强买压
            elif action == 'short' and delta_5m > 5000:
                profit_pct = (entry_price - current_price) / entry_price
                if profit_pct > 0.01:
                    return {
                        'should_exit': True,
                        'reason': f"强买压（Delta:{delta_5m:.0f}），保护利润{profit_pct:.2%}",
                        'urgency': 'medium'
                    }
            
            # ═════════════════════════════════════════
            # 检测5：Premium/Discount极端反转
            # ═════════════════════════════════════════
            
            # 获取Layer2数据
            layer2_data = ShortTermStrategy.quantify_smc_structure(market_data, current_price)
            pd = layer2_data.get('premium_discount', {})
            position_pct = pd.get('current_position', 0.5)
            
            # 做多到达深度溢价区（>90%）且有反转信号
            if action == 'long' and position_pct > 0.9:
                if pin_bar.get('type') == 'bearish':
                    return {
                        'should_exit': True,
                        'reason': f"深度溢价区({position_pct*100:.0f}%) + Bearish Pin",
                        'urgency': 'medium'
                    }
            
            # 做空到达深度折扣区（<10%）且有反转信号
            elif action == 'short' and position_pct < 0.1:
                if pin_bar.get('type') == 'bullish':
                    return {
                        'should_exit': True,
                        'reason': f"深度折扣区({position_pct*100:.0f}%) + Bullish Pin",
                        'urgency': 'medium'
                    }
            
            # 无反转信号
            return {'should_exit': False, 'reason': '', 'urgency': 'none'}
        
        except Exception as e:
            logger.error(f"❌ 反转退出检测失败: {e}")
            return {'should_exit': False, 'reason': '', 'urgency': 'none'}
    
    # ═══════════════════════════════════════════════════════════
    # 🔥 新增方法：时间止损（Rayner：好信号应该快速获利）
    # ═══════════════════════════════════════════════════════════
    
    def _check_time_based_exit(
        self,
        position: Dict,
        holding_minutes: float,
        pnl_pct: float
    ) -> Dict[str, Any]:
        """
        时间止损检查 - 已禁用
        
        用户要求：永远不要自动平仓（除非触及止盈止损）
        
        Returns:
            {'should_exit': False, 'reason': ''}
        """
        # 🔥 2025-11-14: 用户要求禁用时间止损
        # 只通过止盈止损来管理持仓
        return {'should_exit': False, 'reason': ''}
        
        # 以下为原代码（已禁用）
        """
        strategy = position.get('trading_strategy', '')
        
        # 🔥 突破交易（形态突破）
        if 'PATTERN' in strategy or 'breakout' in strategy.lower():
            if holding_minutes > 150:  # 2.5小时
                if pnl_pct < 0.008:  # <0.8%
                    return {
                        'should_exit': True,
                        'reason': f"突破{holding_minutes:.0f}分钟未继续（仅{pnl_pct:.2%}）"
                    }
        
        # 🔥 趋势跟随
        elif 'TREND' in strategy or 'trend' in strategy.lower():
            if holding_minutes > 240:  # 4小时
                if pnl_pct < 0.012:  # <1.2%
                    return {
                        'should_exit': True,
                        'reason': f"趋势{holding_minutes:.0f}分钟未达标（仅{pnl_pct:.2%}）"
                    }
        
        # 🔥 区间交易（快进快出）
        elif 'RANGE' in strategy or 'range' in strategy.lower():
            if holding_minutes > 120:  # 2小时
                if pnl_pct < 0.006:  # <0.6%
                    return {
                        'should_exit': True,
                        'reason': f"区间{holding_minutes:.0f}分钟未反转（仅{pnl_pct:.2%}）"
                    }
        
        # 🔥 默认：短线通用（3小时）
        else:
            if holding_minutes > 180:
                if pnl_pct < 0.010:  # <1.0%
                    return {
                        'should_exit': True,
                        'reason': f"短线{holding_minutes:.0f}分钟盈利不足（仅{pnl_pct:.2%}）"
                    }
        
        return {'should_exit': False, 'reason': ''}
        """
    
    # ═══════════════════════════════════════════════════════════
    # 🔥 新增方法：分批止盈检查
    # ═══════════════════════════════════════════════════════════
    
    def _check_take_profit_levels(
        self,
        position: Dict,
        current_price: float,
        pnl_pct: float
    ) -> Dict[str, Any]:
        """
        检查分批止盈
        
        同时更新阶梯移动止损（Scaled Trailing）
        
        Returns:
            {
                'should_close': bool,
                'reason': str,
                'close_percentage': int,  # 平仓百分比
                'urgency': str
            }
        """
        # 获取止盈目标
        take_profit_levels = position.get('take_profit_levels', [])
        
        # 如果没有分批止盈配置，使用单一止盈
        if not take_profit_levels:
            take_profit = position.get('take_profit', 0)
            if take_profit > 0:
                action = position.get('side', 'long').lower()
                if action == 'long' and current_price >= take_profit:
                    return {
                        'should_close': True,
                        'reason': f'达到止盈（${current_price:.6f} >= ${take_profit:.6f}）',
                        'health_score': 100,
                        'urgency': 'low',
                        'close_percentage': 100
                    }
                elif action == 'short' and current_price <= take_profit:
                    return {
                        'should_close': True,
                        'reason': f'达到止盈（${current_price:.6f} <= ${take_profit:.6f}）',
                        'health_score': 100,
                        'urgency': 'low',
                        'close_percentage': 100
                    }
        
        # 🔥 分批止盈逻辑
        else:
            action = position.get('side', 'long').lower()
            closed_batches = position.get('closed_batches', 0)
            
            for i, tp_level in enumerate(take_profit_levels, 1):
                if i <= closed_batches:
                    continue  # 已平仓
                
                tp_price = tp_level.get('price', 0)
                tp_percentage = tp_level.get('percentage', 100)
                
                # 检查是否达到
                reached = False
                if action == 'long':
                    reached = current_price >= tp_price
                else:
                    reached = current_price <= tp_price
                
                if reached:
                    # 🔥 触发分批止盈
                    position['closed_batches'] = i
                    
                    # 🔥 同时更新阶梯移动止损
                    self.trailing_manager.update_scaled_trailing(
                        position, i, current_price
                    )
                    
                    return {
                        'should_close': True,
                        'reason': f'达到TP{i}（{tp_percentage:.0f}%仓@${tp_price:.6f}）',
                        'health_score': 100,
                        'urgency': 'low',
                        'close_percentage': int(tp_percentage)
                    }
        
        return {
            'should_close': False,
            'reason': '',
            'urgency': 'none',
            'close_percentage': 0
        }
    
    # ═══════════════════════════════════════════════════════════
    # 🔥 新增方法：动态仓位计算（Fixed Fractional）
    # ═══════════════════════════════════════════════════════════
    
    @staticmethod
    def calculate_dynamic_position_size(
        account_size: float,
        risk_pct: float,
        entry_price: float,
        stop_loss: float,
        confidence: float,
        leverage: int = 20
    ) -> Dict[str, Any]:
        """
        动态仓位计算（Rayner Teo的Fixed Fractional Method）
        
        核心原则：
        1. 每笔交易固定风险（如账户的1-2%）
        2. 根据止损距离调整仓位
        3. 根据信号质量微调
        
        Args:
            account_size: 账户总资金
            risk_pct: 风险百分比（0.01 = 1%）
            entry_price: 入场价
            stop_loss: 止损价
            confidence: 信号置信度
            leverage: 杠杆倍数
            
        Returns:
            {
                'position_size': 仓位大小（$）,
                'position_pct': 仓位百分比,
                'risk_amount': 风险金额（$）,
                'reason': 计算说明
            }
        """
        # ═════════════════════════════════════════
        # Step 1: 计算止损距离
        # ═════════════════════════════════════════
        
        stop_distance = abs(entry_price - stop_loss) / entry_price
        
        # ═════════════════════════════════════════
        # Step 2: Fixed Fractional计算基础仓位
        # ═════════════════════════════════════════
        
        # 风险金额
        risk_amount = account_size * risk_pct
        
        # 基础仓位 = 风险金额 / (止损距离 × 杠杆)
        # 例：账户$10000，风险1%=$100，止损1%，杠杆20x
        # 仓位 = $100 / (0.01 × 20) = $500
        base_position = risk_amount / (stop_distance * leverage)
        
        # ═════════════════════════════════════════
        # Step 3: 根据信号置信度调整
        # ═════════════════════════════════════════
        
        if confidence >= 0.85:
            multiplier = 1.5  # 高置信度加仓50%
            reason_confidence = "高置信度(≥85%)+50%"
        elif confidence >= 0.75:
            multiplier = 1.2  # 较高置信度加仓20%
            reason_confidence = "较高置信度(≥75%)+20%"
        elif confidence >= 0.65:
            multiplier = 1.0  # 标准仓位
            reason_confidence = "标准置信度"
        else:
            multiplier = 0.7  # 低置信度减仓30%
            reason_confidence = "低置信度(<65%)-30%"
        
        adjusted_position = base_position * multiplier
        
        # ═════════════════════════════════════════
        # Step 4: 限制范围（防止过度）
        # ═════════════════════════════════════════
        
        # 单笔最小：账户2%
        min_position = account_size * 0.02
        # 单笔最大：账户10%（防止过度集中）
        max_position = account_size * 0.10
        
        final_position = max(min_position, min(max_position, adjusted_position))
        
        # 计算百分比
        position_pct = final_position / account_size
        
        # ═════════════════════════════════════════
        # Step 5: 生成说明
        # ═════════════════════════════════════════
        
        reason = (
            f"Fixed Fractional: "
            f"风险{risk_pct:.1%}(${risk_amount:.0f}) / "
            f"止损{stop_distance:.2%} / {leverage}x杠杆 = "
            f"${base_position:.0f} → {reason_confidence} → "
            f"${final_position:.0f}({position_pct:.1%})"
        )
        
        logger.info(f"💰 动态仓位：{reason}")
        
        return {
            'position_size': final_position,
            'position_pct': position_pct,
            'risk_amount': risk_amount,
            'reason': reason
        }

