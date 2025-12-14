"""
Supervisor Agent

系统总监和协调者：
- 启动和管理所有Agent
- 监控系统健康状态
- 协调Agent之间的工作流程
- 处理异常和降级
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import asyncio
from typing import Dict, Any, List, Optional, Type
from datetime import datetime

from agents.base_agent import BaseAgent, AgentMessage, MessageType, MessagePriority


class SupervisorAgent(BaseAgent):
    """
    系统监督Agent
    
    负责整个多Agent系统的协调和监控
    """
    
    def __init__(self, name: str, config: Dict[str, Any], message_bus=None):
        """
        初始化SupervisorAgent
        
        在__init__中就初始化internal_state，因为register_agent可能在start()之前被调用
        """
        super().__init__(name, config, message_bus)
        
        # 提前初始化这些字段，避免在register_agent时出现KeyError
        self.internal_state['agents'] = {}  # name -> agent_instance
        self.internal_state['agent_status'] = {}  # name -> status
        self.internal_state['agent_metrics'] = {}  # name -> metrics
        self.internal_state['system_status'] = 'starting'
        self.internal_state['start_time'] = datetime.now()
        
        # 🔥 新增：共享状态，供所有Agent读写
        self.shared_state = {
            'latest_market_data': {},  # 最新市场数据
            'technical_analysis': {},  # 技术分析结果
            'market_opportunities': [],  # 市场机会
            'portfolio_review': None,  # 持仓审查
            'signals': [],  # 交易信号列表
        }
    
    async def initialize(self):
        """初始化Agent"""
        self.logger.info("🔧 Initializing Supervisor Agent...")
        
        # internal_state已经在__init__中初始化，这里只注册消息处理器
        
        # 注册消息处理器
        self.register_handler(
            MessageType.STATUS_UPDATE,
            self._handle_status_update
        )
        
        self.register_handler(
            MessageType.ERROR,
            self._handle_error
        )
        
        self.logger.info("✅ Supervisor Agent initialized")
    
    async def main_loop(self):
        """
        主循环：监控所有Agent的健康状态
        """
        self.logger.debug("🔍 Monitoring agent health...")
        
        # 检查所有Agent的状态
        unhealthy_agents = []
        
        for name, agent in self.internal_state['agents'].items():
            try:
                status = self.internal_state['agent_status'].get(name, {})
                
                # 检查是否有心跳
                if 'last_heartbeat' in status:
                    last_heartbeat = status['last_heartbeat']
                    elapsed = (datetime.now() - last_heartbeat).total_seconds()
                    
                    # 超过60秒没有心跳认为不健康
                    if elapsed > 60:
                        unhealthy_agents.append((name, f'No heartbeat for {elapsed:.0f}s'))
                
                # 检查错误率
                metrics = self.internal_state['agent_metrics'].get(name, {})
                error_rate = metrics.get('error_rate', 0)
                
                if error_rate > 0.5:  # 超过50%错误率
                    unhealthy_agents.append((name, f'High error rate: {error_rate:.1%}'))
                    
            except Exception as e:
                self.logger.error(f"❌ Failed to check health of {name}: {e}")
        
        # 报告不健康的Agent
        if unhealthy_agents:
            self.logger.warning(f"⚠️ Unhealthy agents: {unhealthy_agents}")
            # TODO: 可以实现重启逻辑
        else:
            self.logger.debug("✅ All agents healthy")
        
        # 更新系统状态
        if self.internal_state['system_status'] == 'starting':
            # 检查所有Agent是否已启动
            all_running = all(
                self.internal_state['agent_status'].get(name, {}).get('running', False)
                for name in self.internal_state['agents'].keys()
            )
            
            if all_running:
                self.internal_state['system_status'] = 'running'
                self.logger.info("✅ All agents started, system is running")
    
    def register_agent(self, agent: BaseAgent):
        """
        注册一个Agent
        
        Args:
            agent: Agent实例
        """
        name = agent.name
        self.internal_state['agents'][name] = agent
        self.internal_state['agent_status'][name] = {
            'running': False,
            'start_time': None,
            'last_heartbeat': None,
        }
        self.internal_state['agent_metrics'][name] = {
            'messages_sent': 0,
            'messages_received': 0,
            'errors': 0,
            'error_rate': 0.0,
        }
        
        # 🔥 新增：给Agent设置supervisor引用，以便访问shared_state
        agent.supervisor = self
        
        self.logger.info(f"📝 Registered agent: {name}")
    
    def update_agent_status(self, name: str, running: bool):
        """
        更新Agent状态
        
        Args:
            name: Agent名称
            running: 是否运行中
        """
        if name not in self.internal_state['agent_status']:
            return
        
        status = self.internal_state['agent_status'][name]
        status['running'] = running
        status['last_heartbeat'] = datetime.now()
        
        if running and not status['start_time']:
            status['start_time'] = datetime.now()
    
    def update_agent_metrics(self, name: str, metric: str, value: Any):
        """
        更新Agent指标
        
        Args:
            name: Agent名称
            metric: 指标名称
            value: 指标值
        """
        if name not in self.internal_state['agent_metrics']:
            return
        
        metrics = self.internal_state['agent_metrics'][name]
        
        if metric == 'message_sent':
            metrics['messages_sent'] += 1
        elif metric == 'message_received':
            metrics['messages_received'] += 1
        elif metric == 'error':
            metrics['errors'] += 1
            # 计算错误率
            total = metrics['messages_sent'] + metrics['messages_received']
            if total > 0:
                metrics['error_rate'] = metrics['errors'] / total
    
    async def _handle_status_update(self, message: AgentMessage):
        """处理状态更新"""
        agent_name = message.sender
        status_data = message.data
        
        if agent_name in self.internal_state['agent_status']:
            self.internal_state['agent_status'][agent_name].update(status_data)
            self.internal_state['agent_status'][agent_name]['last_heartbeat'] = datetime.now()
        
        return None
    
    async def _handle_error(self, message: AgentMessage):
        """处理错误"""
        agent_name = message.sender
        error_data = message.data
        
        self.logger.error(
            f"❌ Error from {agent_name}: {error_data.get('error', 'Unknown error')}"
        )
        
        # 更新指标
        self.update_agent_metrics(agent_name, 'error', None)
        
        return None
    
    def get_system_status(self) -> Dict[str, Any]:
        """
        获取系统状态
        
        Returns:
            Dict: 系统状态信息
        """
        uptime = (datetime.now() - self.internal_state['start_time']).total_seconds()
        
        agent_statuses = {}
        for name in self.internal_state['agents'].keys():
            status = self.internal_state['agent_status'].get(name, {})
            metrics = self.internal_state['agent_metrics'].get(name, {})
            
            agent_statuses[name] = {
                'running': status.get('running', False),
                'uptime': (datetime.now() - status['start_time']).total_seconds() 
                         if status.get('start_time') else 0,
                'messages_sent': metrics.get('messages_sent', 0),
                'messages_received': metrics.get('messages_received', 0),
                'errors': metrics.get('errors', 0),
                'error_rate': metrics.get('error_rate', 0.0),
            }
        
        return {
            'system_status': self.internal_state['system_status'],
            'uptime_seconds': uptime,
            'agents': agent_statuses,
            'total_agents': len(self.internal_state['agents']),
            'running_agents': sum(
                1 for s in self.internal_state['agent_status'].values() 
                if s.get('running', False)
            ),
        }
    
    async def start_all_agents(self):
        """启动所有Agent"""
        self.logger.info("🚀 Starting all agents...")
        
        tasks = []
        for name, agent in self.internal_state['agents'].items():
            self.logger.info(f"   Starting {name}...")
            task = asyncio.create_task(agent.start())
            tasks.append(task)
        
        # 等待所有Agent启动完成
        await asyncio.gather(*tasks, return_exceptions=True)
        
        self.logger.info("✅ All agents started")
    
    async def stop_all_agents(self):
        """停止所有Agent"""
        self.logger.info("🛑 Stopping all agents...")
        
        tasks = []
        for name, agent in self.internal_state['agents'].items():
            self.logger.info(f"   Stopping {name}...")
            task = asyncio.create_task(agent.stop())
            tasks.append(task)
        
        # 等待所有Agent停止
        await asyncio.gather(*tasks, return_exceptions=True)
        
        self.logger.info("✅ All agents stopped")

