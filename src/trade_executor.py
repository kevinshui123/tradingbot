"""
交易执行器模块
负责订单管理、持仓追踪、风险控制和交易执行
"""
import asyncio
import json
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
from loguru import logger

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import config
from src.okx_adapter import OKXAdapter
from src.ai_analyzer import TradingDecision


@dataclass
class TradeRecord:
    """交易记录数据结构"""
    order_id: str
    symbol: str
    side: str  # 'BUY' or 'SELL'
    type: str  # 'LIMIT' or 'MARKET'
    price: float
    amount: float
    leverage: int
    status: str
    timestamp: datetime
    decision: Optional[TradingDecision] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        data = asdict(self)
        data['timestamp'] = self.timestamp.isoformat()
        if self.decision:
            data['decision'] = self.decision.to_dict()
        return data


@dataclass
class RiskStatus:
    """风险状态"""
    daily_loss: float  # 今日亏损比例
    max_drawdown: float  # 最大回撤
    consecutive_losses: int  # 连续亏损次数
    last_trade_time: Optional[datetime]  # 最后交易时间
    is_trading_allowed: bool  # 是否允许交易
    risk_warnings: List[str]  # 风险警告列表


class TradeExecutor:
    """交易执行器"""
    
    def __init__(self, adapter: OKXAdapter):
        """
        初始化交易执行器
        
        Args:
            adapter: OKX API适配器
        """
        self.adapter = adapter
        self.positions = {}  # 当前持仓
        self.orders = {}  # 当前订单
        self.trade_history = []  # 交易历史
        self.daily_stats = {
            'start_balance': 0,
            'trades_count': 0,
            'winning_trades': 0,
            'losing_trades': 0,
            'pnl': 0,
            'date': datetime.now().date()
        }
        self.consecutive_losses = 0
        self.max_balance = 0
        self.last_trade_time = None
        
        logger.info("交易执行器初始化完成")
    
    async def execute_decision(self, decision: TradingDecision) -> Optional[TradeRecord]:
        """
        【半自动模式】分析交易决策并显示建议，但不执行实际交易
        
        Args:
            decision: AI交易决策
            
        Returns:
            None（不执行实际交易）
        """
        try:
            # 1. 风险检查
            risk_passed = await self.risk_check(decision)
            
            # 2. 检查是否观望
            if decision.action == 'hold':
                logger.info(f"💤 AI建议观望: {decision.symbol}")
                self._display_hold_recommendation(decision)
                return None
            
            # 3. 获取当前余额（用于计算建议仓位）
            balance = await self.adapter.get_balance()
            usdt_balance = balance.get('USDT', {}).get('free', 0)
            
            # 4. 计算建议交易数量
            trade_amount = usdt_balance * decision.position_size / decision.entry_price
            trade_value = trade_amount * decision.entry_price
            
            # 5. 显示交易建议和警告
            self._display_trading_recommendation(
                decision=decision,
                trade_amount=trade_amount,
                trade_value=trade_value,
                usdt_balance=usdt_balance,
                risk_passed=risk_passed
            )
            
            # 6. 记录建议历史（不执行实际交易）
            logger.info(f"📊 交易建议已显示，等待手动执行")
            
            return None
            
        except Exception as e:
            logger.error(f"生成交易建议失败: {e}")
            return None
    
    def _display_hold_recommendation(self, decision: TradingDecision):
        """显示观望建议"""
        print("\n" + "="*70)
        print("💤 AI建议：观望")
        print("="*70)
        print(f"交易对: {decision.symbol}")
        print(f"置信度: {decision.confidence*100:.1f}%")
        print(f"\n理由: {decision.reasoning[:200]}...")
        print("="*70 + "\n")
    
    def _display_trading_recommendation(self, decision: TradingDecision, 
                                       trade_amount: float, trade_value: float,
                                       usdt_balance: float, risk_passed: bool):
        """显示交易建议和警告"""
        
        # 计算风险收益比
        if decision.action == 'long':
            risk = (decision.entry_price - decision.stop_loss) / decision.entry_price
            reward = (decision.take_profit - decision.entry_price) / decision.entry_price
        else:
            risk = (decision.stop_loss - decision.entry_price) / decision.entry_price
            reward = (decision.entry_price - decision.take_profit) / decision.entry_price
        
        risk_reward_ratio = reward / risk if risk > 0 else 0
        
        # 计算潜在盈亏金额
        potential_loss = trade_value * risk * decision.leverage
        potential_profit = trade_value * reward * decision.leverage
        
        print("\n" + "="*70)
        print("🎯 AI交易建议")
        print("="*70)
        
        # 基本信息
        action_emoji = "🟢" if decision.action == 'long' else "🔴"
        action_text = "做多 (LONG)" if decision.action == 'long' else "做空 (SHORT)"
        print(f"\n{action_emoji} 操作方向: {action_text}")
        print(f"📊 交易对: {decision.symbol}")
        print(f"💯 置信度: {decision.confidence*100:.1f}%")
        
        # 价格信息
        print(f"\n📍 价格设置:")
        print(f"  入场价: ${decision.entry_price:,.2f}")
        print(f"  止损价: ${decision.stop_loss:,.2f} ({(decision.stop_loss/decision.entry_price-1)*100:+.2f}%)")
        print(f"  止盈价: ${decision.take_profit:,.2f} ({(decision.take_profit/decision.entry_price-1)*100:+.2f}%)")
        
        # 仓位信息
        print(f"\n💰 仓位建议:")
        print(f"  账户余额: ${usdt_balance:,.2f} USDT")
        print(f"  建议仓位: {decision.position_size*100:.1f}% (${trade_value:,.2f})")
        print(f"  交易数量: {trade_amount:.6f} {decision.symbol.split('/')[0]}")
        print(f"  杠杆倍数: {decision.leverage}x")
        
        # 风险收益
        print(f"\n⚖️  风险收益:")
        print(f"  风险比例: {risk*100:.2f}%")
        print(f"  收益比例: {reward*100:.2f}%")
        print(f"  风险收益比: 1:{risk_reward_ratio:.2f}")
        print(f"  潜在亏损: -${potential_loss:,.2f}")
        print(f"  潜在盈利: +${potential_profit:,.2f}")
        
        # 风控检查结果
        print(f"\n🛡️  风控检查:")
        if risk_passed:
            print("  ✅ 通过所有风控检查")
        else:
            print("  ⚠️  未通过风控检查（建议谨慎）")
            risk_status = self.get_risk_status()
            if risk_status.risk_warnings:
                for warning in risk_status.risk_warnings:
                    print(f"     - {warning}")
        
        # AI分析理由
        print(f"\n🤖 AI分析:")
        reasoning_lines = decision.reasoning.split('\n')
        for line in reasoning_lines[:5]:  # 显示前5行
            if line.strip():
                print(f"  {line.strip()}")
        
        # 操作建议
        print(f"\n📋 手动操作建议:")
        if risk_passed and decision.confidence >= config.MIN_CONFIDENCE:
            print(f"  1️⃣  登录交易所")
            print(f"  2️⃣  选择 {decision.symbol}")
            print(f"  3️⃣  {'买入' if decision.action == 'long' else '卖出'} ${trade_value:,.2f}")
            print(f"  4️⃣  设置止损: ${decision.stop_loss:,.2f}")
            print(f"  5️⃣  设置止盈: ${decision.take_profit:,.2f}")
            print(f"  6️⃣  杠杆: {decision.leverage}x")
        else:
            print(f"  ⚠️  不建议交易（风险过高或置信度不足）")
        
        print("="*70 + "\n")
    
    async def update_positions(self) -> None:
        """更新持仓状态"""
        try:
            # 获取最新持仓信息
            current_positions = await self.adapter.get_positions()
            
            # 更新本地持仓数据
            for pos in current_positions:
                symbol = pos['symbol']
                if symbol in self.positions:
                    self.positions[symbol].update({
                        'current_price': pos['current_price'],
                        'pnl': pos['pnl'],
                        'pnl_percent': pos['pnl_percent']
                    })
            
            # 检查止损止盈
            await self.check_stop_loss()
            await self.check_take_profit()
            
        except Exception as e:
            logger.error(f"更新持仓失败: {e}")
    
    async def check_stop_loss(self) -> None:
        """检查并执行止损"""
        for symbol, position in list(self.positions.items()):
            try:
                # 获取当前价格
                ticker = await self.adapter.get_ticker(symbol)
                current_price = ticker['price']
                
                should_stop_loss = False
                
                if position['side'] == 'long':
                    # 做多止损：当前价格低于止损价
                    if current_price <= position['stop_loss']:
                        should_stop_loss = True
                else:  # short
                    # 做空止损：当前价格高于止损价
                    if current_price >= position['stop_loss']:
                        should_stop_loss = True
                
                # 检查止损百分比
                entry_price = position['entry_price']
                if position['side'] == 'long':
                    loss_pct = (entry_price - current_price) / entry_price
                else:
                    loss_pct = (current_price - entry_price) / entry_price
                
                if loss_pct >= config.STOP_LOSS_PCT:
                    should_stop_loss = True
                    
                if should_stop_loss:
                    logger.warning(f"触发止损: {symbol} 当前价格: ${current_price:,.2f} "
                                 f"止损价: ${position['stop_loss']:,.2f}")
                    await self.close_position(symbol, "触发止损")
                    
            except Exception as e:
                logger.error(f"检查止损失败 {symbol}: {e}")
    
    async def check_take_profit(self) -> None:
        """检查并执行止盈"""
        for symbol, position in list(self.positions.items()):
            try:
                # 获取当前价格
                ticker = await self.adapter.get_ticker(symbol)
                current_price = ticker['price']
                
                should_take_profit = False
                
                if position['side'] == 'long':
                    # 做多止盈：当前价格高于止盈价
                    if current_price >= position['take_profit']:
                        should_take_profit = True
                else:  # short
                    # 做空止盈：当前价格低于止盈价
                    if current_price <= position['take_profit']:
                        should_take_profit = True
                
                if should_take_profit:
                    logger.info(f"触发止盈: {symbol} 当前价格: ${current_price:,.2f} "
                              f"止盈价: ${position['take_profit']:,.2f}")
                    await self.close_position(symbol, "触发止盈")
                    
            except Exception as e:
                logger.error(f"检查止盈失败 {symbol}: {e}")
    
    async def close_position(self, symbol: str, reason: str) -> bool:
        """
        平仓
        
        Args:
            symbol: 交易对
            reason: 平仓原因
            
        Returns:
            是否成功平仓
        """
        try:
            position = self.positions.get(symbol)
            if not position:
                logger.warning(f"未找到持仓: {symbol}")
                return False
            
            # 计算平仓方向
            close_side = 'SELL' if position['side'] == 'long' else 'BUY'
            
            # 执行平仓
            order = await self.adapter.create_order(
                symbol=symbol,
                side=close_side,
                order_type='MARKET',
                amount=position['amount'],
                leverage=position['leverage']
            )
            
            # 计算盈亏
            exit_price = order['price']
            entry_price = position['entry_price']
            
            if position['side'] == 'long':
                pnl_pct = (exit_price - entry_price) / entry_price
            else:
                pnl_pct = (entry_price - exit_price) / entry_price
            
            pnl_amount = position['amount'] * entry_price * pnl_pct * position['leverage']
            
            # 更新统计
            self.daily_stats['pnl'] += pnl_amount
            if pnl_pct > 0:
                self.daily_stats['winning_trades'] += 1
                self.consecutive_losses = 0
            else:
                self.daily_stats['losing_trades'] += 1
                self.consecutive_losses += 1
            
            # 删除持仓
            del self.positions[symbol]
            
            logger.info(f"平仓成功: {symbol} 原因: {reason} "
                       f"盈亏: {pnl_pct*100:.2f}% (${pnl_amount:.2f})")
            
            return True
            
        except Exception as e:
            logger.error(f"平仓失败 {symbol}: {e}")
            return False
    
    async def risk_check(self, decision: TradingDecision) -> bool:
        """
        风险检查
        
        Args:
            decision: 交易决策
            
        Returns:
            是否通过风险检查
        """
        risk_status = await self.get_risk_status()
        
        # 检查是否允许交易
        if not risk_status.is_trading_allowed:
            logger.warning(f"风险控制：禁止交易 - {risk_status.risk_warnings}")
            return False
        
        # 检查置信度
        if decision.confidence < config.MIN_CONFIDENCE:
            logger.warning(f"置信度过低: {decision.confidence*100:.1f}% < {config.MIN_CONFIDENCE*100}%")
            return False
        
        # 检查仓位限制
        if decision.position_size > config.MAX_POSITION_SIZE:
            logger.warning(f"仓位过大: {decision.position_size*100:.1f}% > {config.MAX_POSITION_SIZE*100}%")
            return False
        
        # 检查杠杆限制
        if decision.leverage > config.MAX_LEVERAGE:
            logger.warning(f"杠杆过高: {decision.leverage}x > {config.MAX_LEVERAGE}x")
            return False
        
        # 检查交易冷却时间
        if self.last_trade_time:
            time_since_last = (datetime.now() - self.last_trade_time).total_seconds()
            if time_since_last < config.TRADE_COOLDOWN:
                logger.warning(f"交易冷却中: 还需等待 {config.TRADE_COOLDOWN - time_since_last:.0f} 秒")
                return False
        
        # 检查连续亏损
        if self.consecutive_losses >= 3:
            logger.warning(f"连续亏损 {self.consecutive_losses} 次，降低风险")
            # 降低仓位
            decision.position_size *= 0.5
            decision.leverage = min(decision.leverage, 5)
        
        return True
    
    async def get_risk_status(self) -> RiskStatus:
        """获取当前风险状态"""
        # 获取账户余额
        balance = await self.adapter.get_balance()
        current_balance = balance.get('USDT', {}).get('free', 0)
        
        # 更新最大余额
        if current_balance > self.max_balance:
            self.max_balance = current_balance
        
        # 计算日内亏损
        if self.daily_stats['start_balance'] == 0:
            self.daily_stats['start_balance'] = current_balance
        
        daily_loss = 0
        if self.daily_stats['start_balance'] > 0:
            daily_loss = (self.daily_stats['start_balance'] - current_balance) / self.daily_stats['start_balance']
        
        # 计算最大回撤
        max_drawdown = 0
        if self.max_balance > 0:
            max_drawdown = (self.max_balance - current_balance) / self.max_balance
        
        # 风险警告
        risk_warnings = []
        is_trading_allowed = True
        
        if daily_loss >= config.DAILY_LOSS_LIMIT:
            risk_warnings.append(f"日内亏损达到限制: {daily_loss*100:.1f}%")
            is_trading_allowed = False
        
        if max_drawdown >= config.MAX_DRAWDOWN:
            risk_warnings.append(f"最大回撤达到限制: {max_drawdown*100:.1f}%")
            is_trading_allowed = False
        
        if self.consecutive_losses >= 5:
            risk_warnings.append(f"连续亏损过多: {self.consecutive_losses} 次")
            is_trading_allowed = False
        
        # 检查是否需要重置日统计
        if datetime.now().date() != self.daily_stats['date']:
            self.reset_daily_stats(current_balance)
        
        return RiskStatus(
            daily_loss=daily_loss,
            max_drawdown=max_drawdown,
            consecutive_losses=self.consecutive_losses,
            last_trade_time=self.last_trade_time,
            is_trading_allowed=is_trading_allowed,
            risk_warnings=risk_warnings
        )
    
    def reset_daily_stats(self, current_balance: float) -> None:
        """重置日统计数据"""
        self.daily_stats = {
            'start_balance': current_balance,
            'trades_count': 0,
            'winning_trades': 0,
            'losing_trades': 0,
            'pnl': 0,
            'date': datetime.now().date()
        }
        logger.info("日统计数据已重置")
    
    async def get_account_status(self) -> Dict[str, Any]:
        """
        获取账户状态
        
        Returns:
            账户状态信息
        """
        # 获取余额
        balance = await self.adapter.get_balance()
        
        # 获取风险状态
        risk_status = await self.get_risk_status()
        
        # 计算持仓价值
        positions_value = 0
        for symbol, position in self.positions.items():
            ticker = await self.adapter.get_ticker(symbol)
            positions_value += position['amount'] * ticker['price']
        
        # 计算胜率
        total_closed = self.daily_stats['winning_trades'] + self.daily_stats['losing_trades']
        win_rate = self.daily_stats['winning_trades'] / total_closed if total_closed > 0 else 0
        
        return {
            'balance': balance,
            'positions': self.positions,
            'positions_count': len(self.positions),
            'positions_value': positions_value,
            'daily_stats': self.daily_stats,
            'win_rate': win_rate,
            'risk_status': {
                'daily_loss': risk_status.daily_loss,
                'max_drawdown': risk_status.max_drawdown,
                'consecutive_losses': risk_status.consecutive_losses,
                'is_trading_allowed': risk_status.is_trading_allowed,
                'warnings': risk_status.risk_warnings
            }
        }
    
    def get_trade_history(self, limit: int = 50) -> List[TradeRecord]:
        """获取交易历史"""
        return self.trade_history[-limit:]
    
    def export_trade_history(self, filepath: str) -> None:
        """导出交易历史到文件"""
        try:
            history_data = [trade.to_dict() for trade in self.trade_history]
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(history_data, f, ensure_ascii=False, indent=2)
            logger.info(f"交易历史导出成功: {filepath}")
        except Exception as e:
            logger.error(f"导出交易历史失败: {e}")


# 测试代码
async def main():
    """测试交易执行器"""
    from src.okx_adapter import OKXAdapter
    from src.ai_analyzer import TradingDecision
    
    # 创建适配器和执行器
    adapter = OKXAdapter()
    executor = TradeExecutor(adapter)
    
    try:
        # 创建模拟决策
        decision = TradingDecision(
            action='long',
            symbol='BTC/USDT',
            entry_price=67000,
            stop_loss=65000,
            take_profit=69000,
            position_size=0.1,
            leverage=5,
            confidence=0.75,
            reasoning="测试交易决策",
            timestamp=datetime.now()
        )
        
        # 执行交易
        print("执行交易决策...")
        trade_record = await executor.execute_decision(decision)
        if trade_record:
            print(f"交易执行成功: {trade_record.order_id}")
        
        # 获取账户状态
        status = await executor.get_account_status()
        print(f"\n账户状态:")
        print(f"余额: {status['balance']}")
        print(f"持仓数: {status['positions_count']}")
        print(f"日内交易: {status['daily_stats']['trades_count']}")
        print(f"风险状态: {status['risk_status']}")
        
    finally:
        await adapter.close()


if __name__ == "__main__":
    asyncio.run(main())
