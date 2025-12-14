"""
Base Agent Class

All agents in the system inherit from this base class, which provides:
- Message handling and routing
- State management
- Logging and monitoring
- Error handling and retry logic
- Performance metrics
"""

import asyncio
import uuid
from datetime import datetime
from typing import Dict, Any, Optional, List, Callable
from dataclasses import dataclass, field, asdict
from enum import Enum
import logging
import traceback


class AgentState(Enum):
    """Agent运行状态"""
    INITIALIZING = "initializing"
    READY = "ready"
    RUNNING = "running"
    PAUSED = "paused"
    ERROR = "error"
    STOPPED = "stopped"


class MessagePriority(Enum):
    """消息优先级"""
    CRITICAL = 0  # 紧急消息（风控、错误）
    HIGH = 1      # 高优先级（交易信号）
    NORMAL = 2    # 普通消息（分析报告）
    LOW = 3       # 低优先级（日志、统计）


class MessageType(Enum):
    """消息类型"""
    # 数据相关
    DATA_UPDATE = "data_update"
    DATA_REQUEST = "data_request"
    
    # 分析相关
    ANALYSIS_REPORT = "analysis_report"
    ANALYSIS_REQUEST = "analysis_request"
    
    # 研究相关
    RESEARCH_REPORT = "research_report"
    DEBATE_REQUEST = "debate_request"
    DEBATE_RESULT = "debate_result"
    
    # 交易相关
    TRADE_SIGNAL = "trade_signal"
    SIGNAL_GENERATED = "signal_generated"  # 🆕 信号生成（短线信号）
    TRADE_EXECUTION = "trade_execution"
    TRADE_RESULT = "trade_result"
    TRADE_EXECUTED = "trade_executed"  # 交易执行完成
    
    # 风险相关
    RISK_ALERT = "risk_alert"
    RISK_ASSESSMENT = "risk_assessment"
    
    # 持仓相关
    POSITION_UPDATE = "position_update"
    POSITION_REQUEST = "position_request"
    
    # 管理相关
    APPROVAL_REQUEST = "approval_request"
    APPROVAL_RESULT = "approval_result"
    SYSTEM_COMMAND = "system_command"
    
    # 状态相关
    HEALTH_CHECK = "health_check"
    STATUS_UPDATE = "status_update"
    ERROR = "error"  # 通用错误
    ERROR_REPORT = "error_report"


@dataclass
class AgentMessage:
    """Agent间通信消息"""
    message_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = field(default_factory=datetime.now)
    sender: str = ""
    receiver: str = ""  # "*" 表示广播
    message_type: MessageType = MessageType.STATUS_UPDATE
    priority: MessagePriority = MessagePriority.NORMAL
    data: Dict[str, Any] = field(default_factory=dict)
    reply_to: Optional[str] = None  # 回复的消息ID
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        d = asdict(self)
        d['timestamp'] = self.timestamp.isoformat()
        d['message_type'] = self.message_type.value
        d['priority'] = self.priority.value
        return d
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'AgentMessage':
        """从字典创建"""
        data['timestamp'] = datetime.fromisoformat(data['timestamp'])
        data['message_type'] = MessageType(data['message_type'])
        data['priority'] = MessagePriority(data['priority'])
        return cls(**data)


class BaseAgent:
    """
    Agent基类
    
    所有Agent都应继承此类并实现以下方法：
    - async def initialize(self): 初始化Agent
    - async def process_message(self, message: AgentMessage): 处理消息
    - async def main_loop(self): 主循环逻辑
    """
    
    def __init__(
        self,
        name: str,
        config: Dict[str, Any],
        message_bus: Optional[Any] = None
    ):
        """
        初始化Agent
        
        Args:
            name: Agent名称（唯一标识）
            config: Agent配置
            message_bus: 消息总线（用于Agent间通信）
        """
        self.name = name
        self.config = config
        self.message_bus = message_bus
        
        # 状态管理
        self.state = AgentState.INITIALIZING
        self.internal_state: Dict[str, Any] = {}
        
        # 消息队列
        self.inbox: asyncio.Queue = asyncio.Queue()
        self.message_handlers: Dict[MessageType, Callable] = {}
        
        # 性能指标
        self.metrics = {
            'messages_received': 0,
            'messages_sent': 0,
            'messages_processed': 0,
            'processing_time_total': 0.0,
            'errors': 0,
            'last_active': datetime.now(),
        }
        
        # 日志
        self.logger = logging.getLogger(f"Agent.{name}")
        self.logger.setLevel(config.get('log_level', 'INFO'))
        
        # 运行控制
        self._running = False
        self._tasks: List[asyncio.Task] = []
        
        self.logger.info(f"🤖 Agent '{name}' initialized")
    
    async def start(self):
        """启动Agent"""
        try:
            self.state = AgentState.INITIALIZING
            self.logger.info(f"🚀 Starting agent '{self.name}'...")
            
            # 初始化
            await self.initialize()
            
            self.state = AgentState.READY
            self._running = True
            
            # 启动消息处理循环
            message_task = asyncio.create_task(self._message_loop())
            self._tasks.append(message_task)
            
            # 启动主循环
            if self.config.get('has_main_loop', True):
                self.logger.info(f"🔄 Starting main loop for '{self.name}' (interval: {self.config.get('update_interval', 10)}s)")
                main_task = asyncio.create_task(self._run_main_loop())
                self._tasks.append(main_task)
            else:
                self.logger.info(f"⏸️ Main loop disabled for '{self.name}'")
            
            self.state = AgentState.RUNNING
            self.logger.info(f"✅ Agent '{self.name}' started successfully with {len(self._tasks)} tasks")
            
        except Exception as e:
            self.state = AgentState.ERROR
            self.logger.error(f"❌ Failed to start agent '{self.name}': {e}")
            self.logger.error(traceback.format_exc())
            raise
    
    async def stop(self):
        """停止Agent"""
        self.logger.info(f"🛑 Stopping agent '{self.name}'...")
        self._running = False
        
        # 取消所有任务
        for task in self._tasks:
            task.cancel()
        
        # 等待任务完成
        await asyncio.gather(*self._tasks, return_exceptions=True)
        
        # 清理
        await self.cleanup()
        
        self.state = AgentState.STOPPED
        self.logger.info(f"✅ Agent '{self.name}' stopped")
    
    async def initialize(self):
        """
        初始化Agent（子类应重写此方法）
        
        在这里进行：
        - 加载模型
        - 连接数据库
        - 注册消息处理器
        - 其他初始化工作
        """
        pass
    
    async def cleanup(self):
        """
        清理资源（子类可重写此方法）
        
        在这里进行：
        - 关闭连接
        - 保存状态
        - 释放资源
        """
        pass
    
    async def main_loop(self):
        """
        主循环（子类应重写此方法）
        
        在这里实现Agent的主要业务逻辑
        例如：
        - 定期采集数据
        - 定期分析市场
        - 定期检查风险
        """
        await asyncio.sleep(1)  # 默认实现
    
    async def process_message(self, message: AgentMessage) -> Optional[AgentMessage]:
        """
        处理消息（子类可重写此方法实现自定义逻辑）
        
        Args:
            message: 接收到的消息
            
        Returns:
            Optional[AgentMessage]: 回复消息（如果需要回复）
        """
        # 默认行为：根据消息类型分发到对应处理器
        handler = self.message_handlers.get(message.message_type)
        if handler:
            return await handler(message)
        else:
            self.logger.debug(f"No handler for message type: {message.message_type}")
            return None
    
    def register_handler(
        self,
        message_type: MessageType,
        handler: Callable[[AgentMessage], Any]
    ):
        """
        注册消息处理器
        
        Args:
            message_type: 消息类型
            handler: 处理函数
        """
        self.message_handlers[message_type] = handler
        self.logger.debug(f"Registered handler for {message_type}")
    
    async def send_message(
        self,
        receiver: str,
        message_type: MessageType,
        data: Dict[str, Any],
        priority: MessagePriority = MessagePriority.NORMAL,
        reply_to: Optional[str] = None
    ) -> AgentMessage:
        """
        发送消息给其他Agent
        
        Args:
            receiver: 接收者名称（"*"表示广播）
            message_type: 消息类型
            data: 消息数据
            priority: 优先级
            reply_to: 回复的消息ID
            
        Returns:
            AgentMessage: 发送的消息
        """
        message = AgentMessage(
            sender=self.name,
            receiver=receiver,
            message_type=message_type,
            priority=priority,
            data=data,
            reply_to=reply_to
        )
        
        # 通过消息总线发送
        if self.message_bus:
            await self.message_bus.publish(message)
            self.metrics['messages_sent'] += 1
            self.logger.debug(
                f"📤 Sent {message_type.value} to {receiver} "
                f"(msg_id: {message.message_id[:8]})"
            )
        else:
            self.logger.warning("No message bus configured, message not sent")
        
        return message
    
    async def broadcast(
        self,
        message_type: MessageType,
        data: Dict[str, Any],
        priority: MessagePriority = MessagePriority.NORMAL
    ):
        """
        广播消息给所有Agent
        
        Args:
            message_type: 消息类型
            data: 消息数据
            priority: 优先级
        """
        await self.send_message("*", message_type, data, priority)
    
    async def receive_message(self, message: AgentMessage):
        """
        接收消息（由消息总线调用）
        
        Args:
            message: 接收的消息
        """
        # 过滤：只接收发给自己或广播的消息
        if message.receiver != self.name and message.receiver != "*":
            return
        
        # 放入收件箱
        await self.inbox.put(message)
        self.metrics['messages_received'] += 1
    
    async def _message_loop(self):
        """消息处理循环"""
        self.logger.debug("Message loop started")
        
        while self._running:
            try:
                # 获取消息（带超时）
                try:
                    message = await asyncio.wait_for(
                        self.inbox.get(),
                        timeout=1.0
                    )
                except asyncio.TimeoutError:
                    continue
                
                # 记录处理开始时间
                start_time = datetime.now()
                
                # 处理消息
                try:
                    self.logger.debug(
                        f"📥 Processing {message.message_type.value} "
                        f"from {message.sender} (msg_id: {message.message_id[:8]})"
                    )
                    
                    reply = await self.process_message(message)
                    
                    # 如果有回复，发送回复
                    if reply:
                        reply.receiver = message.sender
                        reply.reply_to = message.message_id
                        if self.message_bus:
                            await self.message_bus.publish(reply)
                    
                    self.metrics['messages_processed'] += 1
                    
                except Exception as e:
                    self.logger.error(
                        f"❌ Error processing message {message.message_id}: {e}"
                    )
                    self.logger.error(traceback.format_exc())
                    self.metrics['errors'] += 1
                    
                    # 发送错误报告
                    await self.send_message(
                        "SupervisorAgent",
                        MessageType.ERROR_REPORT,
                        {
                            'agent': self.name,
                            'error': str(e),
                            'message_id': message.message_id,
                            'traceback': traceback.format_exc()
                        },
                        priority=MessagePriority.HIGH
                    )
                
                # 更新处理时间
                processing_time = (datetime.now() - start_time).total_seconds()
                self.metrics['processing_time_total'] += processing_time
                self.metrics['last_active'] = datetime.now()
                
            except Exception as e:
                self.logger.error(f"❌ Error in message loop: {e}")
                self.logger.error(traceback.format_exc())
                await asyncio.sleep(1)  # 避免快速循环错误
        
        self.logger.debug("Message loop stopped")
    
    async def _run_main_loop(self):
        """运行主循环"""
        # 优先使用 update_interval，其次是 main_loop_interval
        interval = self.config.get('update_interval', self.config.get('main_loop_interval', 10))  # 默认10秒
        
        self.logger.info(f"🔁 Main loop started for '{self.name}' (interval: {interval}s)")
        
        while self._running:
            try:
                self.logger.debug(f"⚙️ Executing main_loop() for '{self.name}'")
                await self.main_loop()
                self.logger.debug(f"✅ main_loop() completed for '{self.name}', sleeping {interval}s")
                await asyncio.sleep(interval)
                
            except Exception as e:
                self.logger.error(f"❌ Error in main loop: {e}")
                self.logger.error(traceback.format_exc())
                self.metrics['errors'] += 1
                
                # 发送错误报告
                await self.send_message(
                    "SupervisorAgent",
                    MessageType.ERROR_REPORT,
                    {
                        'agent': self.name,
                        'error': str(e),
                        'location': 'main_loop',
                        'traceback': traceback.format_exc()
                    },
                    priority=MessagePriority.HIGH
                )
                
                await asyncio.sleep(interval)  # 即使出错也继续循环
        
        self.logger.debug("Main loop stopped")
    
    def get_metrics(self) -> Dict[str, Any]:
        """
        获取性能指标
        
        Returns:
            Dict: 指标数据
        """
        avg_processing_time = 0.0
        if self.metrics['messages_processed'] > 0:
            avg_processing_time = (
                self.metrics['processing_time_total'] / 
                self.metrics['messages_processed']
            )
        
        return {
            'agent': self.name,
            'state': self.state.value,
            'messages_received': self.metrics['messages_received'],
            'messages_sent': self.metrics['messages_sent'],
            'messages_processed': self.metrics['messages_processed'],
            'avg_processing_time': round(avg_processing_time, 4),
            'errors': self.metrics['errors'],
            'last_active': self.metrics['last_active'].isoformat(),
            'inbox_size': self.inbox.qsize(),
        }
    
    def get_state(self) -> Dict[str, Any]:
        """
        获取Agent状态
        
        Returns:
            Dict: 状态数据
        """
        return {
            'name': self.name,
            'state': self.state.value,
            'metrics': self.get_metrics(),
            'config': self.config,
            'internal_state': self.internal_state,
        }
    
    async def health_check(self) -> bool:
        """
        健康检查
        
        Returns:
            bool: 是否健康
        """
        if self.state not in [AgentState.READY, AgentState.RUNNING]:
            return False
        
        # 检查是否长时间未活动
        inactive_seconds = (datetime.now() - self.metrics['last_active']).total_seconds()
        max_inactive = self.config.get('max_inactive_seconds', 300)  # 默认5分钟
        
        if inactive_seconds > max_inactive:
            self.logger.warning(
                f"⚠️ Agent inactive for {inactive_seconds:.0f} seconds"
            )
            return False
        
        return True
    
    def __repr__(self) -> str:
        return f"<{self.__class__.__name__}(name='{self.name}', state={self.state.value})>"

