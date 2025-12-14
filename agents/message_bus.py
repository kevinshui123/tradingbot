"""
Message Bus - Agent间通信系统

提供高效的消息路由和分发机制，支持：
- 点对点消息
- 广播消息
- 优先级队列
- 消息持久化（可选）
- 消息追踪和监控
"""

import asyncio
import logging
from typing import Dict, List, Set, Optional, Callable
from collections import defaultdict
from datetime import datetime
import json

from .base_agent import AgentMessage, MessagePriority


class MessageBus:
    """
    消息总线
    
    负责在Agent之间路由消息
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        初始化消息总线
        
        Args:
            config: 配置字典
        """
        self.config = config or {}
        self.logger = logging.getLogger("MessageBus")
        
        # Agent注册表
        self.agents: Dict[str, any] = {}  # name -> agent
        
        # 订阅管理
        self.subscriptions: Dict[str, Set[str]] = defaultdict(set)  # message_type -> {agent_names}
        
        # 消息统计
        self.stats = {
            'total_messages': 0,
            'broadcast_messages': 0,
            'direct_messages': 0,
            'dropped_messages': 0,
        }
        
        # 消息历史（用于调试）
        self.message_history: List[AgentMessage] = []
        self.max_history = self.config.get('max_history', 1000)
        
        # 消息队列（按优先级）
        self.queues: Dict[MessagePriority, asyncio.Queue] = {
            priority: asyncio.Queue()
            for priority in MessagePriority
        }
        
        # 运行状态
        self._running = False
        self._dispatch_task: Optional[asyncio.Task] = None
        
        self.logger.info("📡 Message Bus initialized")
    
    def register_agent(self, agent: any):
        """
        注册Agent到消息总线
        
        Args:
            agent: Agent实例
        """
        self.agents[agent.name] = agent
        self.logger.info(f"✅ Registered agent: {agent.name}")
    
    def unregister_agent(self, agent_name: str):
        """
        注销Agent
        
        Args:
            agent_name: Agent名称
        """
        if agent_name in self.agents:
            del self.agents[agent_name]
            self.logger.info(f"❌ Unregistered agent: {agent_name}")
    
    def subscribe(self, agent_name: str, message_type: str):
        """
        订阅特定类型的消息
        
        Args:
            agent_name: Agent名称
            message_type: 消息类型
        """
        self.subscriptions[message_type].add(agent_name)
        self.logger.debug(f"📬 {agent_name} subscribed to {message_type}")
    
    def unsubscribe(self, agent_name: str, message_type: str):
        """
        取消订阅
        
        Args:
            agent_name: Agent名称
            message_type: 消息类型
        """
        self.subscriptions[message_type].discard(agent_name)
        self.logger.debug(f"📪 {agent_name} unsubscribed from {message_type}")
    
    async def publish(self, message: AgentMessage):
        """
        发布消息
        
        Args:
            message: 消息对象
        """
        # 放入对应优先级的队列
        await self.queues[message.priority].put(message)
        
        # 记录历史
        self.message_history.append(message)
        if len(self.message_history) > self.max_history:
            self.message_history.pop(0)
        
        self.stats['total_messages'] += 1
        
        if message.receiver == "*":
            self.stats['broadcast_messages'] += 1
        else:
            self.stats['direct_messages'] += 1
    
    async def _dispatch_messages(self):
        """
        分发消息（后台任务）
        
        按优先级从队列中取出消息并分发给目标Agent
        """
        self.logger.info("🚀 Message dispatcher started")
        
        while self._running:
            message = None
            
            try:
                # 按优先级顺序检查队列
                for priority in MessagePriority:
                    try:
                        message = self.queues[priority].get_nowait()
                        break
                    except asyncio.QueueEmpty:
                        continue
                
                # 如果所有队列都空，等待一小段时间
                if message is None:
                    await asyncio.sleep(0.01)
                    continue
                
                # 分发消息
                await self._deliver_message(message)
                
            except Exception as e:
                self.logger.error(f"❌ Error dispatching message: {e}")
                if message:
                    self.stats['dropped_messages'] += 1
        
        self.logger.info("🛑 Message dispatcher stopped")
    
    async def _deliver_message(self, message: AgentMessage):
        """
        投递消息到目标Agent
        
        Args:
            message: 消息对象
        """
        delivered = False
        
        # 广播消息
        if message.receiver == "*":
            # 发送给所有Agent
            for agent_name, agent in self.agents.items():
                if agent_name != message.sender:  # 不发送给自己
                    try:
                        await agent.receive_message(message)
                        delivered = True
                    except Exception as e:
                        self.logger.error(
                            f"❌ Failed to deliver message to {agent_name}: {e}"
                        )
        
        # 点对点消息
        else:
            receiver = self.agents.get(message.receiver)
            if receiver:
                try:
                    await receiver.receive_message(message)
                    delivered = True
                except Exception as e:
                    self.logger.error(
                        f"❌ Failed to deliver message to {message.receiver}: {e}"
                    )
            else:
                self.logger.warning(
                    f"⚠️ Receiver not found: {message.receiver}"
                )
                self.stats['dropped_messages'] += 1
        
        # 日志
        if delivered:
            self.logger.debug(
                f"📨 Delivered {message.message_type.value} "
                f"from {message.sender} to {message.receiver} "
                f"(priority: {message.priority.value}, msg_id: {message.message_id[:8]})"
            )
    
    async def start(self):
        """启动消息总线"""
        if self._running:
            self.logger.warning("Message bus already running")
            return
        
        self._running = True
        self._dispatch_task = asyncio.create_task(self._dispatch_messages())
        self.logger.info("✅ Message bus started")
    
    async def stop(self):
        """停止消息总线"""
        if not self._running:
            return
        
        self.logger.info("🛑 Stopping message bus...")
        self._running = False
        
        if self._dispatch_task:
            self._dispatch_task.cancel()
            try:
                await self._dispatch_task
            except asyncio.CancelledError:
                pass
        
        self.logger.info("✅ Message bus stopped")
    
    def get_stats(self) -> Dict:
        """
        获取统计信息
        
        Returns:
            Dict: 统计数据
        """
        queue_sizes = {
            priority.value: queue.qsize()
            for priority, queue in self.queues.items()
        }
        
        return {
            'total_messages': self.stats['total_messages'],
            'broadcast_messages': self.stats['broadcast_messages'],
            'direct_messages': self.stats['direct_messages'],
            'dropped_messages': self.stats['dropped_messages'],
            'registered_agents': len(self.agents),
            'queue_sizes': queue_sizes,
            'message_history_size': len(self.message_history),
        }
    
    def get_recent_messages(self, count: int = 10) -> List[Dict]:
        """
        获取最近的消息
        
        Args:
            count: 消息数量
            
        Returns:
            List[Dict]: 消息列表
        """
        recent = self.message_history[-count:]
        return [msg.to_dict() for msg in recent]
    
    def export_message_history(self, filepath: str):
        """
        导出消息历史到文件
        
        Args:
            filepath: 文件路径
        """
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(
                [msg.to_dict() for msg in self.message_history],
                f,
                indent=2,
                ensure_ascii=False
            )
        self.logger.info(f"📝 Exported message history to {filepath}")


class MessageBusMonitor:
    """
    消息总线监控器
    
    提供实时监控和统计功能
    """
    
    def __init__(self, message_bus: MessageBus):
        """
        初始化监控器
        
        Args:
            message_bus: 消息总线实例
        """
        self.bus = message_bus
        self.logger = logging.getLogger("MessageBusMonitor")
        self._running = False
        self._monitor_task: Optional[asyncio.Task] = None
    
    async def start(self, interval: int = 60):
        """
        启动监控
        
        Args:
            interval: 监控间隔（秒）
        """
        if self._running:
            return
        
        self._running = True
        self._monitor_task = asyncio.create_task(self._monitor_loop(interval))
        self.logger.info("✅ Message bus monitor started")
    
    async def stop(self):
        """停止监控"""
        if not self._running:
            return
        
        self._running = False
        if self._monitor_task:
            self._monitor_task.cancel()
            try:
                await self._monitor_task
            except asyncio.CancelledError:
                pass
        
        self.logger.info("🛑 Message bus monitor stopped")
    
    async def _monitor_loop(self, interval: int):
        """
        监控循环
        
        Args:
            interval: 间隔时间
        """
        while self._running:
            try:
                stats = self.bus.get_stats()
                
                self.logger.info("=" * 60)
                self.logger.info("📊 Message Bus Statistics")
                self.logger.info("=" * 60)
                self.logger.info(f"  Total Messages:     {stats['total_messages']}")
                self.logger.info(f"  Broadcast Messages: {stats['broadcast_messages']}")
                self.logger.info(f"  Direct Messages:    {stats['direct_messages']}")
                self.logger.info(f"  Dropped Messages:   {stats['dropped_messages']}")
                self.logger.info(f"  Registered Agents:  {stats['registered_agents']}")
                self.logger.info(f"  Queue Sizes:        {stats['queue_sizes']}")
                self.logger.info("=" * 60)
                
                await asyncio.sleep(interval)
                
            except Exception as e:
                self.logger.error(f"❌ Error in monitor loop: {e}")
                await asyncio.sleep(interval)

