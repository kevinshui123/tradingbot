"""
Multi-Agent Trading System - Main Entry Point

这是多Agent交易系统的主入口文件，替代原有的web_ui.py中的后台循环。

系统架构：
- DataCollectorAgent: 数据采集
- TechnicalAnalystAgent: 技术分析
- OrderBookAnalystAgent: 订单簿分析
- DebateCoordinatorAgent: 信号生成（替代原"交易信号AI"）
- RiskManagerAgent: 风险管理和持仓监控（替代原"持仓监控AI"）
- SupervisorAgent: 系统监督和协调

使用方法：
    python agent_main.py
"""

import sys
import os
import asyncio
import signal
from typing import Dict, List

# 添加项目根目录到path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.config_loader import get_config_loader
from agents.message_bus import MessageBus

# 导入所有Agent
from agents.data.data_collector_agent import DataCollectorAgent
from agents.analysts.technical_analyst_agent import TechnicalAnalystAgent
from agents.analysts.orderbook_analyst_agent import OrderBookAnalystAgent
from agents.researchers.debate_coordinator_agent_v2 import DebateCoordinatorAgentV2 as DebateCoordinatorAgent
from agents.execution.risk_manager_agent import RiskManagerAgent
from agents.management.supervisor_agent import SupervisorAgent

import logging


# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(name)s | %(levelname)s | %(message)s',
    handlers=[
        logging.FileHandler('logs/agent_system.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


class AgentSystem:
    """
    多Agent交易系统
    
    负责启动、管理和协调所有Agent
    """
    
    def __init__(self):
        """初始化系统"""
        logger.info("=" * 80)
        logger.info("🚀 Multi-Agent Trading System Starting...")
        logger.info("=" * 80)
        
        # 加载配置
        self.config_loader = get_config_loader()
        
        # 创建消息总线
        self.message_bus = MessageBus()
        
        # Agent列表
        self.agents: Dict[str, object] = {}
        
        # 停止标志
        self.should_stop = False
    
    def create_agents(self):
        """创建所有Agent"""
        logger.info("📦 Creating agents...")
        
        # 1. 数据采集Agent
        if self.config_loader.is_agent_enabled('data_collector'):
            logger.info("   Creating DataCollectorAgent...")
            self.agents['DataCollectorAgent'] = DataCollectorAgent(
                name='DataCollectorAgent',
                config=self.config_loader.get_agent_config('data_collector'),
                message_bus=self.message_bus
            )
        
        # 2. 技术分析Agent
        if self.config_loader.is_agent_enabled('technical_analyst'):
            logger.info("   Creating TechnicalAnalystAgent...")
            self.agents['TechnicalAnalystAgent'] = TechnicalAnalystAgent(
                name='TechnicalAnalystAgent',
                config=self.config_loader.get_agent_config('technical_analyst'),
                message_bus=self.message_bus
            )
        
        # 3. 订单簿分析Agent
        if self.config_loader.is_agent_enabled('orderbook_analyst'):
            logger.info("   Creating OrderBookAnalystAgent...")
            self.agents['OrderBookAnalystAgent'] = OrderBookAnalystAgent(
                name='OrderBookAnalystAgent',
                config=self.config_loader.get_agent_config('orderbook_analyst'),
                message_bus=self.message_bus
            )
        
        # 4. 辩论协调Agent（信号生成）
        if self.config_loader.is_agent_enabled('debate_coordinator'):
            logger.info("   Creating DebateCoordinatorAgent...")
            self.agents['DebateCoordinatorAgent'] = DebateCoordinatorAgent(
                name='DebateCoordinatorAgent',
                config=self.config_loader.get_agent_config('debate_coordinator'),
                message_bus=self.message_bus
            )
        
        # 5. 风险管理Agent（持仓监控）
        if self.config_loader.is_agent_enabled('risk_manager'):
            logger.info("   Creating RiskManagerAgent...")
            self.agents['RiskManagerAgent'] = RiskManagerAgent(
                name='RiskManagerAgent',
                config=self.config_loader.get_agent_config('risk_manager'),
                message_bus=self.message_bus
            )
        
        # 6. 监督Agent
        if self.config_loader.is_agent_enabled('supervisor'):
            logger.info("   Creating SupervisorAgent...")
            supervisor = SupervisorAgent(
                name='SupervisorAgent',
                config=self.config_loader.get_agent_config('supervisor'),
                message_bus=self.message_bus
            )
            self.agents['SupervisorAgent'] = supervisor
            
            # 将所有其他Agent注册到Supervisor
            for agent in self.agents.values():
                if agent != supervisor:
                    supervisor.register_agent(agent)
        
        logger.info(f"✅ Created {len(self.agents)} agents")
    
    async def start(self):
        """启动系统"""
        logger.info("🚀 Starting agent system...")
        
        try:
            # 创建Agent
            self.create_agents()
            
            # 启动消息总线
            logger.info("🔌 Starting message bus...")
            await self.message_bus.start()
            
            # 获取Supervisor
            supervisor = self.agents.get('SupervisorAgent')
            
            if supervisor:
                # 使用Supervisor启动所有Agent
                await supervisor.start_all_agents()
            else:
                # 没有Supervisor，手动启动所有Agent
                tasks = []
                for name, agent in self.agents.items():
                    logger.info(f"   Starting {name}...")
                    task = asyncio.create_task(agent.start())
                    tasks.append(task)
                
                await asyncio.gather(*tasks, return_exceptions=True)
            
            logger.info("=" * 80)
            logger.info("✅ All agents started successfully!")
            logger.info("=" * 80)
            
            # 持续运行
            await self._run_forever()
            
        except Exception as e:
            logger.error(f"❌ Failed to start system: {e}")
            import traceback
            logger.error(traceback.format_exc())
            await self.stop()
    
    async def _run_forever(self):
        """持续运行直到收到停止信号"""
        logger.info("🏃 System is running... (Press Ctrl+C to stop)")
        
        try:
            while not self.should_stop:
                await asyncio.sleep(1)
                
                # 定期打印系统状态
                if 'SupervisorAgent' in self.agents:
                    supervisor = self.agents['SupervisorAgent']
                    status = supervisor.get_system_status()
                    
                    # 每60秒打印一次状态
                    if int(status['uptime_seconds']) % 60 == 0:
                        logger.info(
                            f"📊 System Status: {status['running_agents']}/{status['total_agents']} agents running, "
                            f"uptime: {status['uptime_seconds']:.0f}s"
                        )
        
        except asyncio.CancelledError:
            logger.info("🛑 Received cancellation signal")
        except KeyboardInterrupt:
            logger.info("🛑 Received keyboard interrupt")
        finally:
            await self.stop()
    
    async def stop(self):
        """停止系统"""
        if self.should_stop:
            return
        
        self.should_stop = True
        
        logger.info("=" * 80)
        logger.info("🛑 Stopping agent system...")
        logger.info("=" * 80)
        
        try:
            # 获取Supervisor
            supervisor = self.agents.get('SupervisorAgent')
            
            if supervisor:
                # 使用Supervisor停止所有Agent
                await supervisor.stop_all_agents()
            else:
                # 没有Supervisor，手动停止所有Agent
                tasks = []
                for name, agent in self.agents.items():
                    logger.info(f"   Stopping {name}...")
                    task = asyncio.create_task(agent.stop())
                    tasks.append(task)
                
                await asyncio.gather(*tasks, return_exceptions=True)
            
            # 停止消息总线
            logger.info("🔌 Stopping message bus...")
            await self.message_bus.stop()
            
            logger.info("=" * 80)
            logger.info("✅ System stopped successfully")
            logger.info("=" * 80)
            
        except Exception as e:
            logger.error(f"❌ Error during shutdown: {e}")
            import traceback
            logger.error(traceback.format_exc())
    
    def setup_signal_handlers(self):
        """设置信号处理器"""
        def signal_handler(sig, frame):
            logger.info(f"🛑 Received signal {sig}")
            self.should_stop = True
        
        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)


async def main():
    """主函数"""
    # 创建系统
    system = AgentSystem()
    
    # 设置信号处理
    system.setup_signal_handlers()
    
    # 启动系统
    await system.start()


if __name__ == "__main__":
    # 运行系统
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("🛑 Interrupted by user")
    except Exception as e:
        logger.error(f"❌ Fatal error: {e}")
        import traceback
        logger.error(traceback.format_exc())
        sys.exit(1)

