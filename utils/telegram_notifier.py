"""
Telegram通知模块
用于推送交易信号和持仓管理建议到Telegram

使用方法：
1. 在config.py中设置TELEGRAM_ENABLED=True
2. 设置TELEGRAM_BOT_TOKEN和TELEGRAM_CHAT_ID
3. 安装依赖：pip install python-telegram-bot
"""

import asyncio
from typing import Dict, Any, Optional
from datetime import datetime
from loguru import logger
import requests

# 尝试导入telegram库，如果未安装则优雅降级
try:
    from telegram import Bot  # type: ignore
    from telegram.error import TelegramError  # type: ignore
    TELEGRAM_AVAILABLE = True
except ImportError:
    TELEGRAM_AVAILABLE = False
    logger.warning("⚠️ python-telegram-bot未安装，Telegram通知功能不可用")
    logger.warning("   安装方法：pip install python-telegram-bot")


class TelegramNotifier:
    """Telegram通知器"""
    
    def __init__(self, bot_token: str = None, chat_id: str = None, enabled: bool = False):
        """
        初始化Telegram通知器
        
        Args:
            bot_token: Telegram Bot Token
            chat_id: Telegram Chat ID
            enabled: 是否启用通知
        """
        self.enabled = enabled and TELEGRAM_AVAILABLE
        self.bot_token = bot_token
        self.chat_id = chat_id
        self.bot = None
        
        if self.enabled:
            if not bot_token or not chat_id:
                logger.warning("⚠️ Telegram配置不完整，通知功能已禁用")
                self.enabled = False
            else:
                try:
                    self.bot = Bot(token=bot_token)
                    logger.info("✅ Telegram通知器初始化成功")
                except Exception as e:
                    logger.error(f"❌ Telegram Bot初始化失败: {e}")
                    self.enabled = False
        else:
            if not TELEGRAM_AVAILABLE:
                logger.info("ℹ️ Telegram通知功能未启用（库未安装）")
            else:
                logger.info("ℹ️ Telegram通知功能未启用")
    
    async def send_message(self, message: str, parse_mode: str = None) -> bool:
        """
        发送Telegram消息
        
        Args:
            message: 消息内容
            parse_mode: 解析模式（Markdown/HTML）
            
        Returns:
            是否发送成功
        """
        if not self.enabled or not self.bot:
            return False
        
        try:
            await self.bot.send_message(
                chat_id=self.chat_id,
                text=message,
                parse_mode=parse_mode
            )
            logger.info("📱 Telegram消息发送成功")
            return True
        except TelegramError as e:
            logger.error(f"❌ Telegram消息发送失败: {e}")
            return False
        except Exception as e:
            logger.error(f"❌ 发送Telegram消息时出错: {e}")
            return False
    
    def send_message_sync(self, message: str) -> bool:
        """
        同步发送消息（用于非异步环境）
        
        Args:
            message: 消息内容
            
        Returns:
            是否发送成功
        """
        if not self.enabled:
            return False
        
        try:
            # 使用requests库进行同步HTTP请求
            url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
            
            # 确保消息是有效的UTF-8字符串
            if isinstance(message, str):
                # 移除或替换可能导致问题的字符
                message = message.encode('utf-8', errors='ignore').decode('utf-8')
            
            data = {
                "chat_id": self.chat_id,
                "text": message
            }
            
            response = requests.post(url, json=data, timeout=10)
            if response.status_code == 200:
                logger.info("📱 Telegram消息发送成功（同步）")
                return True
            else:
                logger.error(f"❌ Telegram消息发送失败: HTTP {response.status_code}")
                if response.text:
                    logger.error(f"Response: {response.text}")
                return False
        except Exception as e:
            logger.error(f"❌ 同步发送Telegram消息失败: {e}")
            return False
    
    def format_new_signal(self, signal: Dict[str, Any]) -> str:
        """
        格式化新交易信号消息
        
        Args:
            signal: 交易信号字典
            
        Returns:
            格式化的消息文本
        """
        symbol = signal.get('symbol', 'UNKNOWN')
        action = signal.get('action', 'HOLD').upper()
        entry_price = signal.get('entry_price', 0)
        stop_loss = signal.get('stop_loss', 0)
        take_profit = signal.get('take_profit', 0)
        confidence = signal.get('confidence', 0) * 100
        leverage = signal.get('leverage', 1)
        position_size = signal.get('position_size', 0) * 100
        strategy = signal.get('trading_strategy', 'unknown')
        reasoning = signal.get('reasoning', '无详细理由')
        
        # 方向emoji
        direction_emoji = '📈' if action == 'LONG' else '📉' if action == 'SHORT' else '⏸️'
        
        # 信号强度emoji
        if confidence >= 85:
            confidence_emoji = '🟢🟢🟢'
        elif confidence >= 75:
            confidence_emoji = '🟢🟢'
        elif confidence >= 65:
            confidence_emoji = '🟢'
        else:
            confidence_emoji = '🟡'
        
        # 清理reasoning中的Markdown特殊字符，避免解析错误
        reasoning_clean = reasoning.replace('`', "'").replace('*', '·').replace('_', '-')
        
        # Telegram消息最大长度为4096字符，需要预留其他内容的空间
        # 计算其他部分的长度
        base_message_length = len(f"""
🔔 【新交易信号】

🪙 币种: {symbol}
{direction_emoji} 方向: {action} {'做多' if action == 'LONG' else '做空' if action == 'SHORT' else '观望'}

💰 入场价: ${entry_price:,.8f}
🛡️ 止损: ${stop_loss:,.8f}
🎯 止盈: ${take_profit:,.8f}

📊 策略: {strategy}
{confidence_emoji} 置信度: {confidence:.0f}%
🔧 杠杆: {leverage}x
💵 建议仓位: {position_size:.1f}%

📝 AI分析:

⏰ 时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

提示: 请根据实际情况决定是否开仓
""")
        
        # 预留安全边距（约200字符）
        max_reasoning_length = 4096 - base_message_length - 200
        
        # 如果reasoning太长，截断并添加提示
        if len(reasoning_clean) > max_reasoning_length:
            reasoning_clean = reasoning_clean[:max_reasoning_length - 50] + "\n\n[AI分析内容较长，已截断部分内容...]"
        
        message = f"""
🔔 【新交易信号】

🪙 币种: {symbol}
{direction_emoji} 方向: {action} {'做多' if action == 'LONG' else '做空' if action == 'SHORT' else '观望'}

💰 入场价: ${entry_price:,.8f}
🛡️ 止损: ${stop_loss:,.8f}
🎯 止盈: ${take_profit:,.8f}

📊 策略: {strategy}
{confidence_emoji} 置信度: {confidence:.0f}%
🔧 杠杆: {leverage}x
💵 建议仓位: {position_size:.1f}%

📝 AI分析:
{reasoning_clean}

⏰ 时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

提示: 请根据实际情况决定是否开仓
"""
        return message
    
    def format_position_management(self, position: Dict[str, Any], recommendation: Dict[str, Any]) -> str:
        """
        格式化持仓管理建议消息
        
        Args:
            position: 持仓信息
            recommendation: AI建议
            
        Returns:
            格式化的消息文本
        """
        symbol = position.get('symbol', 'UNKNOWN')
        side = position.get('side', 'UNKNOWN')
        entry_price = position.get('entry_price', 0)
        current_price = recommendation.get('current_price', 0)
        amount = position.get('amount', 0)
        leverage = position.get('leverage', 1)
        
        # 计算盈亏
        if side.upper() in ['LONG', 'long']:
            pnl_percent = (current_price - entry_price) / entry_price * leverage * 100
        else:
            pnl_percent = (entry_price - current_price) / entry_price * leverage * 100
        
        pnl_amount = amount * pnl_percent / 100
        
        # AI建议
        action = recommendation.get('action', 'hold').upper()
        percent = recommendation.get('percent', 0)
        urgency = recommendation.get('urgency', 'none')
        reasoning = recommendation.get('reasoning', '无详细理由')
        
        # 盈亏emoji
        if pnl_amount > 0:
            pnl_emoji = '💚'
            pnl_text = f'+${pnl_amount:,.2f}'
        else:
            pnl_emoji = '❤️'
            pnl_text = f'${pnl_amount:,.2f}'
        
        # 建议emoji
        if action == 'CLOSE':
            action_emoji = '🚨'
            action_text = '全部平仓'
        elif action == 'REDUCE':
            action_emoji = '⚠️'
            action_text = f'减仓{percent}%'
        elif action == 'ADD':
            action_emoji = '➕'
            action_text = f'加仓{percent}%'
        else:
            action_emoji = '✅'
            action_text = '继续持有'
        
        # 紧急度emoji
        urgency_emoji = {
            'high': '🚨',
            'medium': '⚠️',
            'low': 'ℹ️',
            'none': '✅'
        }.get(urgency, '✅')
        
        # 清理reasoning中的Markdown特殊字符，避免解析错误
        reasoning_clean = reasoning.replace('`', "'").replace('*', '·').replace('_', '-')
        
        # Telegram消息最大长度为4096字符，需要预留其他内容的空间
        base_message_length = len(f"""
{action_emoji} 【持仓管理建议】

🪙 {symbol} {side.upper()} {leverage}x
💰 开仓价: ${entry_price:,.8f}
📊 当前价: ${current_price:,.8f}
💵 仓位: ${amount:,.2f}
{pnl_emoji} 盈亏: {pnl_text} ({pnl_percent:+.2f}%)

{action_emoji} AI建议: {action_text}
{urgency_emoji} 紧急度: {urgency.upper()}

📝 分析理由:

⏰ 时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

提示: 请谨慎决策
""")
        
        # 预留安全边距（约200字符）
        max_reasoning_length = 4096 - base_message_length - 200
        
        # 如果reasoning太长，截断并添加提示
        if len(reasoning_clean) > max_reasoning_length:
            reasoning_clean = reasoning_clean[:max_reasoning_length - 50] + "\n\n[分析理由内容较长，已截断部分内容...]"
        
        message = f"""
{action_emoji} 【持仓管理建议】

🪙 {symbol} {side.upper()} {leverage}x
💰 开仓价: ${entry_price:,.8f}
📊 当前价: ${current_price:,.8f}
💵 仓位: ${amount:,.2f}
{pnl_emoji} 盈亏: {pnl_text} ({pnl_percent:+.2f}%)

{action_emoji} AI建议: {action_text}
{urgency_emoji} 紧急度: {urgency.upper()}

📝 分析理由:
{reasoning_clean}

⏰ 时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

提示: 请谨慎决策
"""
        return message
    
    def format_position_alert(self, alert: Dict[str, Any]) -> str:
        """
        格式化持仓警报消息
        
        Args:
            alert: 警报信息
            
        Returns:
            格式化的消息文本
        """
        symbol = alert.get('symbol', 'UNKNOWN')
        message_text = alert.get('message', '未知警报')
        severity = alert.get('severity', 'medium')
        current_price = alert.get('current_price', 0)
        
        # 严重度emoji
        severity_emoji = {
            'high': '🚨🚨🚨',
            'medium': '⚠️⚠️',
            'low': 'ℹ️'
        }.get(severity, '⚠️')
        
        message = f"""
{severity_emoji} 【持仓警报】

🪙 币种: {symbol}
📊 当前价: ${current_price:,.8f}

⚠️ 警报内容:
{message_text}

⏰ 时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

请立即检查持仓状态！
"""
        return message
    
    def notify_new_signal(self, signal: Dict[str, Any], min_confidence: float = 0.01) -> bool:
        """
        发送新信号通知
        
        Args:
            signal: 交易信号
            min_confidence: 最低置信度阈值（默认0.01，基本不过滤）
            
        Returns:
            是否发送成功
        """
        if not self.enabled:
            if not TELEGRAM_AVAILABLE:
                logger.warning("⚠️ Telegram库未安装，无法发送通知。安装方法：pip install python-telegram-bot")
            else:
                logger.debug("📱 Telegram通知器未启用（配置未开启）")
            return False
        
        symbol = signal.get('symbol', 'UNKNOWN')
        action = signal.get('action', 'HOLD').upper()
        confidence = signal.get('confidence', 0)
        
        logger.info(f"📱 检查新信号通知: {symbol} {action} (置信度: {confidence*100:.0f}%)")
        
        # 检查置信度是否达到阈值（默认1%，基本不过滤，UI显示的信号都推送）
        if confidence < min_confidence:
            logger.warning(f"⏭️ 信号置信度{confidence*100:.0f}%低于阈值{min_confidence*100:.0f}%，跳过通知: {symbol}")
            return False
        
        logger.info(f"✅ 信号置信度{confidence*100:.0f}%通过验证（阈值{min_confidence*100:.0f}%）")
        
        # 只通知LONG和SHORT信号
        if action not in ['LONG', 'SHORT']:
            logger.info(f"⏭️ 信号动作为{action}，跳过通知（只通知LONG/SHORT）: {symbol}")
            return False
        
        # 🔥 验证信号完整性（确保可以直接执行）
        entry_price = signal.get('entry_price', 0)
        stop_loss = signal.get('stop_loss', 0)
        take_profit = signal.get('take_profit', 0)
        position_size = signal.get('position_size', 0)
        
        if entry_price <= 0:
            logger.warning(f"⏭️ 信号缺少有效入场价，跳过通知: {symbol} (entry_price={entry_price})")
            return False
        
        if stop_loss <= 0:
            logger.warning(f"⏭️ 信号缺少止损价，跳过通知: {symbol} (stop_loss={stop_loss})")
            return False
        
        if take_profit <= 0:
            logger.warning(f"⏭️ 信号缺少止盈价，跳过通知: {symbol} (take_profit={take_profit})")
            return False
        
        if position_size <= 0 or position_size > 1:
            logger.warning(f"⏭️ 信号仓位大小异常，跳过通知: {symbol} (position_size={position_size*100:.1f}%)")
            return False
        
        # 🔥 验证止损止盈合理性
        if action == 'LONG':
            if stop_loss >= entry_price:
                logger.warning(f"⏭️ 做多信号止损价高于入场价，跳过通知: {symbol} (SL={stop_loss} >= Entry={entry_price})")
                return False
            if take_profit <= entry_price:
                logger.warning(f"⏭️ 做多信号止盈价低于入场价，跳过通知: {symbol} (TP={take_profit} <= Entry={entry_price})")
                return False
        else:  # SHORT
            if stop_loss <= entry_price:
                logger.warning(f"⏭️ 做空信号止损价低于入场价，跳过通知: {symbol} (SL={stop_loss} <= Entry={entry_price})")
                return False
            if take_profit >= entry_price:
                logger.warning(f"⏭️ 做空信号止盈价高于入场价，跳过通知: {symbol} (TP={take_profit} >= Entry={entry_price})")
                return False
        
        logger.info(f"✅ 信号验证通过: {symbol} {action} (置信度{confidence*100:.0f}%, 仓位{position_size*100:.1f}%)")
        
        try:
            logger.info(f"📤 正在发送Telegram新信号通知: {symbol} {action}")
            message = self.format_new_signal(signal)
            success = self.send_message_sync(message)
            if success:
                logger.info(f"✅ Telegram新信号通知发送成功: {symbol}")
            return success
        except Exception as e:
            logger.error(f"❌ 发送新信号通知失败: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return False
    
    def notify_position_management(self, position: Dict[str, Any], recommendation: Dict[str, Any]) -> bool:
        """
        发送持仓管理通知
        
        Args:
            position: 持仓信息
            recommendation: AI建议
            
        Returns:
            是否发送成功
        """
        if not self.enabled:
            return False
        
        # 只在有明确建议时通知（不是HOLD）
        action = recommendation.get('action', 'hold').upper()
        if action == 'HOLD':
            return False
        
        try:
            message = self.format_position_management(position, recommendation)
            return self.send_message_sync(message)
        except Exception as e:
            logger.error(f"❌ 发送持仓管理通知失败: {e}")
            return False
    
    def notify_position_alert(self, alert: Dict[str, Any]) -> bool:
        """
        发送持仓警报通知
        
        Args:
            alert: 警报信息
            
        Returns:
            是否发送成功
        """
        if not self.enabled:
            return False
        
        try:
            message = self.format_position_alert(alert)
            return self.send_message_sync(message)
        except Exception as e:
            logger.error(f"❌ 发送持仓警报通知失败: {e}")
            return False


# 全局通知器实例（懒加载）
_notifier: Optional[TelegramNotifier] = None


def get_notifier() -> Optional[TelegramNotifier]:
    """
    获取全局通知器实例
    
    Returns:
        TelegramNotifier实例或None
    """
    global _notifier
    
    if _notifier is None:
        try:
            # 从config导入配置
            import sys
            import os
            sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            
            from config import config
            
            # 创建通知器实例
            _notifier = TelegramNotifier(
                bot_token=getattr(config, 'TELEGRAM_BOT_TOKEN', None),
                chat_id=getattr(config, 'TELEGRAM_CHAT_ID', None),
                enabled=getattr(config, 'TELEGRAM_ENABLED', False)
            )
        except Exception as e:
            logger.warning(f"⚠️ 无法初始化Telegram通知器: {e}")
            # 创建一个禁用的通知器
            _notifier = TelegramNotifier(enabled=False)
    
    return _notifier


def notify_new_signal(signal: Dict[str, Any]) -> bool:
    """
    便捷函数：发送新信号通知
    
    Args:
        signal: 交易信号
        
    Returns:
        是否发送成功
    """
    notifier = get_notifier()
    if notifier:
        try:
            from config import config
            min_confidence = getattr(config, 'TELEGRAM_MIN_CONFIDENCE', 0.01)  # 🔥 改为0.01，基本不过滤
            return notifier.notify_new_signal(signal, min_confidence)
        except:
            return notifier.notify_new_signal(signal)
    return False


def notify_position_management(position: Dict[str, Any], recommendation: Dict[str, Any]) -> bool:
    """
    便捷函数：发送持仓管理通知
    
    Args:
        position: 持仓信息
        recommendation: AI建议
        
    Returns:
        是否发送成功
    """
    notifier = get_notifier()
    if notifier:
        return notifier.notify_position_management(position, recommendation)
    return False


def notify_position_alert(alert: Dict[str, Any]) -> bool:
    """
    便捷函数：发送持仓警报通知
    
    Args:
        alert: 警报信息
        
    Returns:
        是否发送成功
    """
    notifier = get_notifier()
    if notifier:
        return notifier.notify_position_alert(alert)
    return False

