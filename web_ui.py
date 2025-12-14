"""
Web UI for Multi-Agent Trading System
使用Flask创建Web界面，直接集成多Agent系统
"""
import asyncio
import sys
import os
import json
import logging
from datetime import datetime
from flask import Flask, render_template, jsonify, request
from threading import Thread
from loguru import logger
import signal

# 配置loguru (只输出到终端，避免文件锁定冲突)
logger.remove()
logger.add(
    sys.stderr,
    level="INFO",
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan> - <level>{message}</level>"
)

# 🔥 配置标准logging (BaseAgent和其他组件使用) - 添加日志轮转
import os
from logging.handlers import RotatingFileHandler
os.makedirs('logs', exist_ok=True)

# 自定义错误处理器，忽略Windows文件权限错误
class SafeRotatingFileHandler(RotatingFileHandler):
    def handleError(self, record):
        # 忽略Windows文件权限错误
        if sys.platform == 'win32':
            exc_type, exc_value = sys.exc_info()[:2]
            if exc_type == PermissionError:
                # 静默忽略权限错误
                return
        super().handleError(record)

# 创建轮转文件处理器 - 每个文件最大10MB，保留5个备份
# delay=True 解决Windows文件锁定问题
rotating_handler = SafeRotatingFileHandler(
    'logs/trading_bot.log',
    maxBytes=10*1024*1024,  # 10MB
    backupCount=5,
    encoding='utf-8',
    delay=True  # 延迟打开文件，避免Windows权限错误
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(name)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    handlers=[
        logging.StreamHandler(sys.stderr),
        rotating_handler
    ]
)

# 添加项目路径
sys.path.insert(0, '.')

from config import config

# 导入Agent系统
from agents.message_bus import MessageBus
from agents.base_agent import MessageType, MessagePriority
from agents.data.data_collector_agent import DataCollectorAgent
from agents.analysts.technical_analyst_agent import TechnicalAnalystAgent
from agents.analysts.orderbook_analyst_agent import OrderBookAnalystAgent
from agents.analysts.daily_chart_analyst_agent import DailyChartAnalystAgent  # 🔥 日线图表分析师
from agents.researchers.bullish_researcher_agent import BullishResearcherAgent  # 🔥 研究层
from agents.researchers.bearish_researcher_agent import BearishResearcherAgent  # 🔥 研究层
from agents.researchers.debate_coordinator_agent_v2 import DebateCoordinatorAgentV2  # 🔥 研究层（辩论协调V2）
from agents.execution.trading_executor_agent import TradingExecutorAgent  # ⚠️ 执行层（占位）
from agents.execution.risk_manager_agent import RiskManagerAgent  # 🔥 执行层（风控）
from agents.management.supervisor_agent import SupervisorAgent
from utils.config_loader import get_config_loader
from src.signal_manager import SignalManager  # 🔥 导入信号管理器
from src.unified_signal_manager import unified_signal_manager  # 🔥 导入统一信号管理器

app = Flask(__name__)

# 全局Agent系统
agent_system = None
message_bus = None
agents = {}
signal_manager = SignalManager()  # 🔥 初始化信号管理器

# 全局数据状态
latest_data = {
    'last_update': None,
    'signals': {},
    'short_term_signals': {},  # 🔥 超短线信号（独立存储）
    'market_data': {},
    'status': 'Initializing...',
    'positions': [],
    'short_term_positions': [],  # 🔥 短线持仓（独立存储）
    'portfolio_review': None
}

# 🔥 信号管理已经由统一信号管理器处理
# 但仍保留一些全局变量以保持向后兼容

# Telegram通知记录（仅用于防止重复通知）
sent_telegram_signals = set()  # 格式: "{symbol}_{timestamp}_{action}"
MAX_TELEGRAM_SIGNALS = 500  # 最多保留500个记录

# 兼容性保留
processed_short_signals = set()  # 暂时保留，用于兼容
MAX_PROCESSED_SIGNALS = 1000
active_short_term_signals = {}  # 暂时保留，用于兼容
SIGNAL_EXPIRY_HOURS = 8

logger.info(f"🧹 使用统一信号管理器")

# 已移到上面

# 🔥 信号文件缓存 - 避免重复读取
signal_files_cache = {}  # {filename: (mtime, content)}
CACHE_EXPIRY_SECONDS = 60  # 缓存60秒

# 🗑️ 用户已删除的短线信号（防止删除后重新出现）


def _record_ai_executed_action(action_data: dict):
    """记录已执行的AI建议操作"""
    global active_short_term_signals  # 🔥 添加对活跃信号池的引用
    try:
        executed_file = 'data/ai_executed_actions.json'
        
        # 读取现有记录
        executed_actions = []
        if os.path.exists(executed_file):
            try:
                with open(executed_file, 'r', encoding='utf-8') as f:
                    executed_actions = json.load(f)
            except:
                executed_actions = []
        
        # 添加新记录
        executed_actions.append(action_data)
        
        # 只保留最近100条记录
        if len(executed_actions) > 100:
            executed_actions = executed_actions[-100:]
        
        # 保存记录
        with open(executed_file, 'w', encoding='utf-8') as f:
            json.dump(executed_actions, f, indent=2, ensure_ascii=False)
        
        # 🔥 从活跃信号池中移除已执行的信号
        symbol = action_data.get('symbol')
        if symbol and symbol in active_short_term_signals:
            del active_short_term_signals[symbol]
            logger.info(f"🗑️ 从活跃池移除已执行的信号: {symbol}")
        
        logger.info(f"💾 Recorded AI executed action: {action_data['symbol']} {action_data['action']} {action_data.get('percentage', '')}%")
    except Exception as e:
        logger.error(f"Failed to record AI executed action: {e}")


class AgentSystem:
    """多Agent交易系统管理器"""
    
    def __init__(self):
        """初始化Agent系统"""
        logger.info("=" * 80)
        logger.info("🚀 Initializing Multi-Agent Trading System for Web UI...")
        logger.info("=" * 80)
        
        # 加载配置
        self.config_loader = get_config_loader()
        
        # 创建消息总线
        self.message_bus = MessageBus()
        
        # Agent字典
        self.agents = {}
        
        # 停止标志
        self.should_stop = False
        self.loop = None
    
    async def start(self):
        """启动Agent系统"""
        logger.info("🔌 Starting message bus...")
        await self.message_bus.start()
        
        # 创建所有Agent
        logger.info("📦 Creating agents...")
        
        # 1. 数据采集Agent
        data_collector = DataCollectorAgent(
            name='DataCollectorAgent',
            config=self.config_loader.get_agent_config('data_collector'),
            message_bus=self.message_bus
        )
        self.agents['DataCollectorAgent'] = data_collector
        self.message_bus.register_agent(data_collector)  # 🔥 注册到MessageBus
        
        # 2. 技术分析Agent
        technical_analyst = TechnicalAnalystAgent(
            name='TechnicalAnalystAgent',
            config=self.config_loader.get_agent_config('technical_analyst'),
            message_bus=self.message_bus
        )
        self.agents['TechnicalAnalystAgent'] = technical_analyst
        self.message_bus.register_agent(technical_analyst)  # 🔥 注册到MessageBus
        
        # 2.5. 日线图表分析Agent（分析层）
        daily_chart_analyst = DailyChartAnalystAgent(
            name='DailyChartAnalystAgent',
            config=self.config_loader.get_agent_config('daily_chart_analyst') or {
                'lookback_days': 60,
                'ema_periods': [20, 50, 200],
                'rsi_period': 14,
                'volume_ma_period': 20
            },
            message_bus=self.message_bus
        )
        self.agents['DailyChartAnalystAgent'] = daily_chart_analyst
        self.message_bus.register_agent(daily_chart_analyst)
        
        # 3. 订单簿分析Agent（分析层）
        orderbook_analyst = OrderBookAnalystAgent(
            name='OrderBookAnalystAgent',
            config=self.config_loader.get_agent_config('orderbook_analyst'),
            message_bus=self.message_bus
        )
        self.agents['OrderBookAnalystAgent'] = orderbook_analyst
        self.message_bus.register_agent(orderbook_analyst)
        
        # ============ 研究层 (Research Layer) ============
        # 4. 看涨研究员Agent
        bullish_researcher = BullishResearcherAgent(
            name='BullishResearcherAgent',
            config=self.config_loader.get_agent_config('bullish_researcher') or {},
            message_bus=self.message_bus
        )
        self.agents['BullishResearcherAgent'] = bullish_researcher
        self.message_bus.register_agent(bullish_researcher)
        
        # 5. 看跌研究员Agent
        bearish_researcher = BearishResearcherAgent(
            name='BearishResearcherAgent',
            config=self.config_loader.get_agent_config('bearish_researcher') or {},
            message_bus=self.message_bus
        )
        self.agents['BearishResearcherAgent'] = bearish_researcher
        self.message_bus.register_agent(bearish_researcher)
        
        # 6. 辩论协调员Agent（研究层核心 V2）
        debate_config = self.config_loader.get_agent_config('debate_coordinator') or {}
        if 'update_interval' not in debate_config:
            debate_config['update_interval'] = 1  # 🔥 每秒检查一次是否有完整报告
        debate_coordinator = DebateCoordinatorAgentV2(
            name='DebateCoordinatorAgent',  # 🔥 使用旧名称以兼容分析层agents
            config=debate_config,
            message_bus=self.message_bus
        )
        self.agents['DebateCoordinatorAgent'] = debate_coordinator  # 🔥 使用旧key兼容现有代码
        self.message_bus.register_agent(debate_coordinator)
        
        # ============ 执行层 (Execution Layer) ============
        
        # 暂时禁用TradingExecutorAgent
        # TODO: 需要重构以匹配BaseAgent的接口
        
        # # 7. 交易执行Agent（占位）
        # trading_executor = TradingExecutorAgent(
        #     agent_id='TradingExecutorAgent'
        # )
        # trading_executor.message_bus = self.message_bus
        # self.agents['TradingExecutorAgent'] = trading_executor
        # self.message_bus.register_agent(trading_executor)
        
        # 8. 风险管理Agent（执行层核心）
        risk_manager = RiskManagerAgent(
            name='RiskManagerAgent',
            config=self.config_loader.get_agent_config('risk_manager'),
            message_bus=self.message_bus
        )
        self.agents['RiskManagerAgent'] = risk_manager
        self.message_bus.register_agent(risk_manager)
        
        # ============ 管理层 (Management Layer) ============
        
        # 9. 监督Agent
        supervisor = SupervisorAgent(
            name='SupervisorAgent',
            config=self.config_loader.get_agent_config('supervisor'),
            message_bus=self.message_bus
        )
        self.agents['SupervisorAgent'] = supervisor
        self.message_bus.register_agent(supervisor)  # 🔥 注册到MessageBus
        
        # 注册所有Agent到Supervisor
        for agent in self.agents.values():
            if agent != supervisor:
                supervisor.register_agent(agent)
        
        logger.info(f"✅ Created {len(self.agents)} agents")
        logger.info(f"✅ Agent list: {list(self.agents.keys())}")
        logger.info(f"✅ Registered {len(self.agents)} agents to MessageBus")
        
        # 启动所有Agent
        logger.info("🚀 Starting all agents...")
        await supervisor.start_all_agents()
        
        logger.info("=" * 80)
        logger.info("✅ Agent System Started Successfully!")
        logger.info(f"   📊 Data Collection Layer: DataCollectorAgent")
        logger.info(f"   🔬 Analysis Layer: TechnicalAnalystAgent, OrderBookAnalystAgent")
        logger.info(f"   🎓 Research Layer: BullishResearcher, BearishResearcher, DebateCoordinatorAgent (V2)")
        logger.info(f"   ⚙️ Execution Layer: RiskManagerAgent (风控)")
        logger.info(f"   👨‍💼 Management Layer: SupervisorAgent")
        logger.info("=" * 80)
        logger.info("⚠️ Note: TradingExecutor暂未启用（占位Agent）")
        logger.info("   研究层已完全启用：看涨/看跌研究员 → 辩论协调器 → 最终信号")
    
    async def stop(self):
        """停止Agent系统"""
        if self.should_stop:
            return
        
        self.should_stop = True
        
        logger.info("🛑 Stopping agent system...")
        
        supervisor = self.agents.get('SupervisorAgent')
        if supervisor:
            await supervisor.stop_all_agents()
        
        await self.message_bus.stop()
        
        logger.info("✅ Agent system stopped")
    
    def get_latest_data(self):
        """获取最新数据"""
        global sent_telegram_signals  # 🔥 使用全局变量
        global processed_short_signals  # 🔥 移到函数开头
        
        data = {
            'market_data': {},
            'signals': {},
            'positions': [],
            'portfolio_review': None,
            'timestamp': datetime.now().isoformat()
        }
        
        try:
            # 从DataCollectorAgent获取市场数据
            if 'DataCollectorAgent' in self.agents:
                agent = self.agents['DataCollectorAgent']
                if hasattr(agent, 'internal_state') and 'market_data' in agent.internal_state:
                    market_data = agent.get_latest_data()
                    logger.info(f"📊 Retrieved {len(market_data)} symbols from DataCollectorAgent")
                    data['market_data'] = market_data
                else:
                    logger.warning(f"⚠️ DataCollectorAgent has no internal_state or market_data")
        except Exception as e:
            logger.error(f"❌ DataCollectorAgent error: {e}")
            import traceback
            logger.error(traceback.format_exc())
        
        # 🔥 初始化信号字典
        regular_signals = {}
        short_term_signals = {}
        
        # 🔥 读取持仓数据（用于过滤已开仓的信号）
        import json
        import os
        existing_positions = []
        positions_file = 'data/positions.json'
        if os.path.exists(positions_file):
            try:
                with open(positions_file, 'r', encoding='utf-8') as f:
                    existing_positions = json.load(f)
            except:
                pass
        
        # 🔥 更新持仓状态到统一信号管理器
        unified_signal_manager.update_from_positions(existing_positions)
        
        # 🔥 读取已执行信号记录（避免重复显示已平仓的信号）
        executed_signals = set()
        executed_signals_file = 'data/executed_signals.json'
        if os.path.exists(executed_signals_file):
            try:
                with open(executed_signals_file, 'r', encoding='utf-8') as f:
                    executed_records = json.load(f)
                    for record in executed_records:
                        # 使用symbol+entry_price作为唯一标识
                        key = f"{record['symbol']}_{record['entry_price']:.6f}"
                        executed_signals.add(key)
                logger.info(f"📝 加载了 {len(executed_signals)} 个已执行信号记录")
            except Exception as e:
                logger.warning(f"⚠️ 读取已执行信号记录失败: {e}")
        
        # 🔥 清空信号文件缓存，确保读取最新文件
        global signal_files_cache
        signal_files_cache = {}
        
        # 🔥 使用统一信号管理器读取信号
        logger.info(f"🔥 使用统一信号管理器获取信号...")
        
        try:
            import time
            import glob
            from datetime import datetime as dt, timedelta
            
            # 🔥 查找当前短线信号文件（新格式：每个币种只有一个）
            current_signal_files = glob.glob('signals/*_short_term_current.json')
            # 同时兼容旧格式
            old_signal_files = glob.glob('signals/*_short_term_*.json')
            # 排除current文件，避免重复
            old_signal_files = [f for f in old_signal_files if not f.endswith('_current.json')]
            signal_files = current_signal_files + old_signal_files
            
            # 调试：打印找到的信号文件
            if signal_files:
                logger.debug(f"📁 Found {len(signal_files)} signal files: {[os.path.basename(f) for f in signal_files]}")
            
            # 过期时间检查
            hours_to_look_back = 8  
            one_hour_ago = dt.now() - timedelta(hours=hours_to_look_back)
            
            # 只在日志级别为DEBUG时打印文件数量
            if logger.level == logging.DEBUG:
                logger.info(f"🔥 找到 {len(signal_files)} 个短线信号文件")
            
            # 清理过期的缓存
            current_time = time.time()
            expired_files = [f for f, (mtime, _) in signal_files_cache.items() 
                           if current_time - mtime > CACHE_EXPIRY_SECONDS]
            for f in expired_files:
                del signal_files_cache[f]
            
            for signal_file in signal_files:
                try:
                    # 从文件名提取信息
                    filename = os.path.basename(signal_file)
                    
                    # 🔥 处理新格式: SYMBOL_short_term_current.json
                    if filename.endswith('_short_term_current.json'):
                        symbol = filename.replace('_short_term_current.json', '').replace('_', '/')
                        # 新格式没有时间戳，使用文件修改时间
                        file_stat = os.stat(signal_file)
                        file_time = dt.fromtimestamp(file_stat.st_mtime)
                    else:
                        # 处理旧格式: 20251117_132056_BTC_USDT_short_term_short.json
                        parts = filename.split('_')
                        if len(parts) >= 6:
                            date_str = parts[0]
                            time_str = parts[1]
                            symbol = f"{parts[2]}/{parts[3]}"
                            
                            # 解析时间
                            file_time = dt.strptime(f"{date_str}_{time_str}", '%Y%m%d_%H%M%S')
                        else:
                            continue
                    
                    # 如果文件是最近内的
                    if file_time > one_hour_ago:
                            # 检查缓存
                            file_stat = os.stat(signal_file)
                            file_mtime = file_stat.st_mtime
                            
                            if signal_file in signal_files_cache:
                                cached_mtime, cached_data = signal_files_cache[signal_file]
                                if cached_mtime == file_mtime:
                                    # 使用缓存数据
                                    signal_data = cached_data
                                else:
                                    # 文件已更新，重新读取
                                    with open(signal_file, 'r', encoding='utf-8') as f:
                                        signal_data = json.load(f)
                                    signal_files_cache[signal_file] = (file_mtime, signal_data)
                            else:
                                # 首次读取，加入缓存
                                with open(signal_file, 'r', encoding='utf-8') as f:
                                    signal_data = json.load(f)
                                signal_files_cache[signal_file] = (file_mtime, signal_data)
                                
                            # 跳过已有持仓的币种
                            if any(pos.get('symbol') == symbol for pos in existing_positions):
                                logger.debug(f"⏭️ 跳过{symbol}短线信号：已有持仓")
                                continue
                            
                            # 🚫 跳过被屏蔽的币种（永久不显示）
                            if symbol in unified_signal_manager.blocked_symbols:
                                logger.info(f"🚫 跳过{symbol}短线信号：已屏蔽")
                                continue
                            
                            # 🔥 检查是否已执行过（已平仓）- 改进匹配逻辑
                            entry_price = signal_data.get('entry_price', 0)
                            if entry_price > 0:
                                # 使用价格范围匹配（允许1%的价格差异）
                                is_executed = False
                                for executed_key in executed_signals:
                                    exec_symbol, exec_price_str = executed_key.rsplit('_', 1)
                                    if exec_symbol == symbol:
                                        try:
                                            exec_price = float(exec_price_str)
                                            # 允许0.5%的价格差异
                                            if abs(exec_price - entry_price) / entry_price < 0.005:
                                                is_executed = True
                                                break
                                        except:
                                            pass
                                
                                if is_executed:
                                    logger.info(f"⏭️ 跳过{symbol}短线信号：已执行过类似价格的信号（入场价{entry_price}）")
                                    continue
                            
                            # 🔥 额外检查：如果当前有开仓状态的相同信号，也跳过
                            skip_signal = False
                            if 'executed_records' in locals():
                                for record in executed_records:
                                    if (record.get('symbol') == symbol and 
                                        record.get('status') == 'open' and
                                        abs(record.get('entry_price', 0) - entry_price) / entry_price < 0.005):
                                        logger.info(f"⏭️ 跳过{symbol}短线信号：已有开仓中的相同信号")
                                        skip_signal = True
                                        break
                            
                            if skip_signal:
                                continue
                            
                            # 检查信号时间（统一管理器会处理过期）
                            
                            # 🔥 使用统一信号管理器添加信号
                            if signal_data.get('signal_type') == 'short_term':
                                # 添加时间戳
                                signal_data['file_time'] = file_time.isoformat()
                                
                                # 添加到统一信号管理器
                                if unified_signal_manager.add_signal(symbol, signal_data, source='file'):
                                    logger.info(f"🔥 从文件读取短线信号: {symbol} - {signal_data.get('action', 'unknown')} - 置信度{signal_data.get('confidence', 0)*100:.0f}%")
                                else:
                                    logger.debug(f"⏭️ 信号被统一管理器拒绝: {symbol}")
                                
                                # 🔔 发送Telegram通知（从文件读取的短线信号）
                                try:
                                    from config import config
                                    if config.TELEGRAM_ENABLED and config.TELEGRAM_NOTIFY_NEW_SIGNAL:
                                        action = signal_data.get('action', '').lower()
                                        # 生成信号唯一标识，避免重复发送
                                        today_date = datetime.now().strftime('%Y%m%d')
                                        telegram_signal_id = f"{symbol}_{action}_{today_date}_short_term_file"
                                        
                                        # 检查是否已发送过
                                        if telegram_signal_id not in sent_telegram_signals:
                                            from utils.telegram_notifier import notify_new_signal
                                            
                                            logger.info(f"📱 准备发送Telegram短线信号通知(从文件): {symbol} {action.upper()}")
                                            
                                            # 准备通知数据
                                            notification_data = {
                                                'symbol': symbol,
                                                'action': action,
                                                'entry_price': signal_data.get('entry_price', 0),
                                                'stop_loss': signal_data.get('stop_loss', 0),
                                                'take_profit': signal_data.get('take_profit', 0),
                                                'confidence': signal_data.get('confidence', 0),
                                                'leverage': signal_data.get('leverage', 10),
                                                'position_size': signal_data.get('position_size', 0),
                                                'trading_strategy': signal_data.get('trading_strategy', 'short_term'),
                                                'reasoning': signal_data.get('reasoning', ''),
                                                'expected_duration': signal_data.get('expected_duration', '1-2 HOURS')
                                            }
                                            
                                            # 发送通知
                                            success = notify_new_signal(notification_data)
                                            if success:
                                                logger.info(f"✅ Telegram短线信号通知已发送(从文件): {symbol}")
                                                # 记录已发送，避免重复
                                                sent_telegram_signals.add(telegram_signal_id)
                                                # 清理旧记录（控制集合大小）
                                                if len(sent_telegram_signals) > MAX_TELEGRAM_SIGNALS:
                                                    # 删除最旧的记录（基于日期排序）
                                                    sorted_signals = sorted(sent_telegram_signals, 
                                                                          key=lambda x: x.split('_')[2])  # 按日期排序
                                                    # 保留最新的记录，清理集合内容而不是重新赋值
                                                    oldest_to_remove = sorted_signals[:len(sorted_signals) - MAX_TELEGRAM_SIGNALS//2]
                                                    for sig in oldest_to_remove:
                                                        sent_telegram_signals.discard(sig)
                                            else:
                                                logger.warning(f"⚠️ Telegram短线信号通知未发送(从文件): {symbol} (可能因置信度过滤)")
                                        else:
                                            logger.debug(f"🔔 信号{telegram_signal_id}已发送过Telegram通知，跳过")
                                    else:
                                        logger.debug(f"📱 Telegram通知未启用或新信号通知已禁用")
                                except Exception as telegram_error:
                                    logger.warning(f"⚠️ Telegram短线信号通知发送失败(从文件): {telegram_error}")
                except Exception as file_err:
                    logger.debug(f"处理信号文件{signal_file}失败: {file_err}")
                    continue
        except Exception as read_err:
            logger.warning(f"⚠️ 从文件读取短线信号失败: {read_err}")
        
        # 🔥 清理过期信号
        unified_signal_manager.clean_expired_signals()
        
        # 🔥 从统一信号管理器获取所有活跃信号
        active_signals = unified_signal_manager.get_active_signals(include_short_term=True)
        
        # 分类短线和常规信号
        for symbol, signal in active_signals.items():
            if signal.get('signal_type') == 'short_term':
                short_term_signals[symbol] = signal
        
        # 只在有信号时记录
        if len(short_term_signals) > 0:
            logger.info(f"🔥 统一管理器中活跃短线信号: {len(short_term_signals)} 个")
        
        # 🔥 从DebateCoordinatorAgent获取常规信号
        try:
            if 'DebateCoordinatorAgent' in self.agents:
                signals = self.agents['DebateCoordinatorAgent'].get_latest_signal()
                if signals:
                    for symbol, signal in signals.items():
                        # 🔥 最重要：只处理 LONG/SHORT 信号，跳过 HOLD 信号
                        action = signal.get('action', '').lower()
                        if action not in ['long', 'short']:
                            logger.info(f"⚠️ 跳过非开仓信号: {symbol} action={action}")
                            continue
                        
                        strategy = signal.get('trading_strategy', '')
                        # 🔥 判断短线信号：
                        # 只有 short_term 开头的才是短线信号
                        # smc_hybrid/smc_ranging/smc_trend 是常规SMC策略
                        expected_duration = signal.get('expected_duration', '')
                        is_short_term = False
                        
                        # 明确判断：只有short_term开头的才是短线
                        if strategy and strategy.startswith('short_term'):
                            is_short_term = True
                            logger.debug(f"   ✅ {symbol} 短线信号：strategy={strategy}")
                        else:
                            # 所有其他策略都是常规信号
                            is_short_term = False
                            logger.debug(f"   ✅ {symbol} 常规信号：strategy={strategy}")
                        
                        if is_short_term:
                            # 🔥 使用统一信号管理器添加信号
                            if unified_signal_manager.add_signal(symbol, signal, source='debate'):
                                logger.info(f"🔥 短线信号分类到UI: {symbol} - {strategy} - {expected_duration} - action={action}")
                                # 🔥 调试：打印信号数据
                                logger.info(f"   📊 Signal data: entry_price={signal.get('entry_price', 'MISSING')}, entry={signal.get('entry', 'MISSING')}, stop_loss={signal.get('stop_loss', 'MISSING')}, take_profit={signal.get('take_profit', 'MISSING')}")
                            else:
                                logger.debug(f"⏭️ 信号被统一管理器拒绝: {symbol}")
                            
                            # 🔥 保存短线信号到文件（用于signal history）
                            try:
                                signal_dir = 'signals'
                                if not os.path.exists(signal_dir):
                                    os.makedirs(signal_dir)
                                
                                # 生成文件名
                                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                                filename = f"{timestamp}_{symbol.replace('/', '_')}_short_term_{action}.json"
                                filepath = os.path.join(signal_dir, filename)
                                
                                # 保存信号数据
                                signal_data = signal.copy()
                                signal_data['timestamp'] = datetime.now().isoformat()
                                signal_data['signal_type'] = 'short_term'
                                signal_data['trading_strategy'] = strategy
                                
                                with open(filepath, 'w', encoding='utf-8') as f:
                                    json.dump(signal_data, f, indent=2, ensure_ascii=False)
                                
                                logger.info(f"✅ 短线信号已保存到文件: {filename}")
                                
                                # 🔥 从AI分析器的短线信号队列中删除（避免重复处理）
                                try:
                                    technical_analyst = agent_system.agents.get('TechnicalAnalystAgent')
                                    if technical_analyst and hasattr(technical_analyst, 'ai_analyzer'):
                                        if hasattr(technical_analyst.ai_analyzer, 'short_term_signals_queue'):
                                            if symbol in technical_analyst.ai_analyzer.short_term_signals_queue:
                                                del technical_analyst.ai_analyzer.short_term_signals_queue[symbol]
                                                logger.info(f"✅ {symbol} 从短线信号队列中删除")
                                except Exception as del_err:
                                    logger.warning(f"⚠️ 无法从队列删除 {symbol}: {del_err}")
                                
                                # 🔔 发送Telegram通知（短线信号）
                                try:
                                    from config import config
                                    if config.TELEGRAM_ENABLED and config.TELEGRAM_NOTIFY_NEW_SIGNAL:
                                        # 🔥 生成信号唯一标识，避免重复发送
                                        # 使用symbol+action+今天日期作为唯一标识（忽略具体时间）
                                        today_date = datetime.now().strftime('%Y%m%d')
                                        signal_id = f"{symbol}_{action}_{today_date}_short_term"
                                        
                                        # 🔥 检查是否已发送过
                                        if signal_id not in sent_telegram_signals:
                                            from utils.telegram_notifier import notify_new_signal
                                            
                                            logger.info(f"📱 准备发送Telegram短线信号通知: {symbol} {action.upper()} (策略: {strategy})")
                                            
                                            # 准备通知数据
                                            notification_data = {
                                                'symbol': symbol,
                                                'action': action,
                                                'entry_price': signal.get('entry_price', 0),
                                                'stop_loss': signal.get('stop_loss', 0),
                                                'take_profit': signal.get('take_profit', 0),
                                                'confidence': signal.get('confidence', 0),
                                                'leverage': signal.get('leverage', 10),
                                                'position_size': signal.get('position_size', 0),
                                                'trading_strategy': strategy,
                                                'reasoning': signal.get('reasoning', ''),
                                                'expected_duration': expected_duration
                                            }
                                            
                                            # 发送通知
                                            success = notify_new_signal(notification_data)
                                            if success:
                                                logger.info(f"✅ Telegram短线信号通知已发送: {symbol}")
                                                # 🔥 记录已发送，避免重复
                                                sent_telegram_signals.add(signal_id)
                                                # 🔥 清理旧记录（控制集合大小）
                                                if len(sent_telegram_signals) > MAX_TELEGRAM_SIGNALS:
                                                    # 删除最旧的记录（基于日期排序）
                                                    sorted_signals = sorted(sent_telegram_signals, 
                                                                          key=lambda x: x.split('_')[2])  # 按日期排序
                                                    # 保留最新的记录，清理集合内容而不是重新赋值
                                                    oldest_to_remove = sorted_signals[:len(sorted_signals) - MAX_TELEGRAM_SIGNALS//2]
                                                    for sig in oldest_to_remove:
                                                        sent_telegram_signals.discard(sig)
                                            else:
                                                logger.warning(f"⚠️ Telegram短线信号通知未发送: {symbol} (可能因置信度过滤)")
                                        else:
                                            logger.debug(f"🔔 信号{signal_id}已发送过Telegram通知，跳过")
                                    else:
                                        logger.debug(f"📱 Telegram通知未启用或新信号通知已禁用")
                                except Exception as telegram_error:
                                    logger.warning(f"⚠️ Telegram短线信号通知发送失败: {telegram_error}")
                            except Exception as e:
                                logger.error(f"❌ 保存短线信号文件失败: {e}")
                        else:
                            regular_signals[symbol] = signal
                            logger.info(f"🔥 常规信号分类到UI: {symbol} - {strategy} - action={action}")
                    
                    logger.info(f"🔥 分类完成: {len(regular_signals)} 常规信号, {len(short_term_signals)} 短线信号")
        except Exception as e:
            logger.debug(f"DebateCoordinatorAgent not ready: {e}")
        
        # 🔥 从统一信号管理器获取所有活跃信号
        active_signals = unified_signal_manager.get_active_signals(include_short_term=True)
        
        # 重新分类信号（确保包括所有来源）
        short_term_signals = {}
        regular_signals = {}
        for symbol, signal in active_signals.items():
            if signal.get('signal_type') == 'short_term':
                short_term_signals[symbol] = signal
            else:
                regular_signals[symbol] = signal
        
        # 将信号数据设置到返回值
        data['signals'] = regular_signals
        data['short_term_signals'] = short_term_signals
        
        # 🔥 调试：打印短线信号详情
        if short_term_signals:
            logger.info(f"🔍 返回短线信号详情: {list(short_term_signals.keys())}")
            for symbol, signal in short_term_signals.items():
                logger.info(f"   📊 {symbol}: action={signal.get('action')}, price={signal.get('entry_price')}, confidence={signal.get('confidence')}")
        
        try:
            # 从RiskManagerAgent获取持仓和建议
            if 'RiskManagerAgent' in self.agents:
                positions_dict = self.agents['RiskManagerAgent'].get_positions()
                all_positions = list(positions_dict.values())
                
                # 🔥 分离短线持仓和常规持仓
                regular_positions = []
                short_term_positions = []
                
                for pos in all_positions:
                    strategy = pos.get('trading_strategy', '')
                    # 🔥 判断短线持仓：短线策略（short_term_batch）+ SMC策略
                    if strategy and (strategy.startswith('short_term_') or strategy.startswith('scalping_') or strategy in ['smc_ranging', 'smc_hybrid', 'smc_trend']):
                        short_term_positions.append(pos)
                    else:
                        regular_positions.append(pos)
                
                data['positions'] = regular_positions
                data['short_term_positions'] = short_term_positions
                data['portfolio_review'] = self.agents['RiskManagerAgent'].get_portfolio_review()
                
                if short_term_positions:
                    logger.info(f"🔥 短线持仓: {len(short_term_positions)}个")
        except Exception as e:
            logger.debug(f"RiskManagerAgent not ready: {e}")
        
        try:
            # 🔥 计算交易统计 (Performance Analytics)
            # 从decision_history.json读取历史交易数据
            decision_history_file = 'data/decision_history.json'
            if os.path.exists(decision_history_file):
                with open(decision_history_file, 'r', encoding='utf-8') as f:
                    decisions = json.load(f)
                    
                # 计算胜率统计
                closed_trades = [d for d in decisions if d.get('status') == 'closed']
                total_trades = len(closed_trades)
                winning_trades = len([t for t in closed_trades if t.get('realized_pnl', 0) > 0])
                win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0
                
                # 计算已实现盈亏
                realized_pnl = sum(t.get('realized_pnl', 0) for t in closed_trades)
                
                data['trading_stats'] = {
                    'total_trades': total_trades,
                    'win_rate': win_rate,
                    'winning_trades': winning_trades,
                    'losing_trades': total_trades - winning_trades
                }
                data['realized_pnl'] = realized_pnl
            else:
                # 默认值
                data['trading_stats'] = {
                    'total_trades': 0,
                    'win_rate': 0,
                    'winning_trades': 0,
                    'losing_trades': 0
                }
                data['realized_pnl'] = 0
        except Exception as e:
            logger.debug(f"Error calculating trading stats: {e}")
            data['trading_stats'] = {
                'total_trades': 0,
                'win_rate': 0,
                'winning_trades': 0,
                'losing_trades': 0
            }
            data['realized_pnl'] = 0
        
        return data
    
    def get_system_status(self):
        """获取系统状态"""
        supervisor = self.agents.get('SupervisorAgent')
        if supervisor:
            return supervisor.get_system_status()
        return {'status': 'unknown'}


def run_agent_system(loop):
    """在后台线程中运行Agent系统"""
    global agent_system, agents, message_bus
    
    asyncio.set_event_loop(loop)
    
    try:
        # 创建Agent系统
        agent_system = AgentSystem()
        agents = agent_system.agents
        message_bus = agent_system.message_bus
        
        # 启动系统
        loop.run_until_complete(agent_system.start())
        
        # 持续运行
        loop.run_forever()
    
    except Exception as e:
        logger.error(f"❌ Agent system error: {e}")
        import traceback
        logger.error(traceback.format_exc())
    finally:
        # 清理
        if agent_system:
            loop.run_until_complete(agent_system.stop())
        loop.close()


def update_latest_data_loop():
    """定期从Agent系统更新数据到latest_data"""
    import time
    global agent_system, latest_data, sent_telegram_signals  # 🔥 添加sent_telegram_signals到global声明
    
    # 等待agent_system初始化
    while not agent_system:
        time.sleep(1)
    
    logger.info("✅ Agent system ready, starting data update loop")
    
    error_count = 0
    max_errors = 10
    
    while True:
        try:
            if agent_system:
                # 设置超时，避免get_latest_data卡死
                import signal as sig
                
                def timeout_handler(signum, frame):
                    raise TimeoutError("get_latest_data超时")
                
                # Windows不支持signal.alarm，使用简单的错误计数
                try:
                    data = agent_system.get_latest_data()
                    error_count = 0  # 成功后重置错误计数
                except Exception as e:
                    error_count += 1
                    if error_count > max_errors:
                        logger.error(f"❌ 错误次数过多({error_count})，可能系统卡死，建议重启")
                    raise e
                
                # 更新全局状态
                if data:
                    latest_data['market_data'] = data.get('market_data', {})
                    latest_data['signals'] = data.get('signals', {})
                    latest_data['short_term_signals'] = data.get('short_term_signals', {})  # 🔥 超短线信号
                    latest_data['positions'] = data.get('positions', [])
                    latest_data['short_term_positions'] = data.get('short_term_positions', [])  # 🔥 短线持仓
                    latest_data['portfolio_review'] = data.get('portfolio_review')
                    latest_data['last_update'] = data.get('timestamp')
                    latest_data['status'] = 'Running'
                    
                    # 🔥 调试：检查短线信号是否被更新到latest_data
                    if data.get('short_term_signals'):
                        logger.info(f"💫 更新latest_data中的短线信号: {list(data['short_term_signals'].keys())}")
                    else:
                        logger.debug(f"💫 没有短线信号更新到latest_data")
                    latest_data['trading_stats'] = data.get('trading_stats', {})  # 🔥 更新trading_stats
                    latest_data['realized_pnl'] = data.get('realized_pnl', 0)  # 🔥 更新realized_pnl
        except Exception as e:
            logger.error(f"❌ Update data error: {e}")
            import traceback
            logger.error(traceback.format_exc())
            time.sleep(5)
            continue
        
        time.sleep(2)  # 每2秒更新一次


# ==================== Flask API Routes ====================

@app.route('/')
def index():
    """主页"""
    return render_template('index.html')


@app.route('/api/latest')
def api_latest():
    """获取最新数据"""
    try:
        # 清理market_data（移除无效价格）
        sanitized_market_data = {}
        raw_count = len(latest_data.get('market_data', {}))
        logger.info(f"🔍 API /latest: Processing {raw_count} raw symbols")
        
        for symbol, data in latest_data.get('market_data', {}).items():
            if not data:
                logger.warning(f"⚠️ {symbol}: Empty data")
                continue
            
            # 检查价格有效性（暂时禁用过滤，查看数据结构）
            price = data.get('price', {})
            if isinstance(price, dict):
                current = price.get('current', 0)
            else:
                current = price
            
            # 🔧 手动提取主要字段（避免循环引用）
            try:
                price_obj = data.get('price', {})
                current_price = float(price_obj.get('current', 0))
                change_24h = float(price_obj.get('change_24h', 0))
                
                # 🔥 数据源头（data_collector.py）已经将百分比转换为小数格式
                # 例如：45% 的涨幅在数据库中存储为 0.45
                # 前端会乘以100来显示，所以这里直接使用原值
                
                cleaned_data = {
                    'symbol': str(data.get('symbol', symbol)),
                    'timestamp': str(data.get('timestamp', '')),
                    # 🔥 兼容旧格式：price可以是数字或字典
                    'price': current_price,  # 顶层提供简化访问
                    # 🔥 提升常用字段到顶层供前端直接访问
                    # change_24h 已经是小数格式（0.45 = 45%），前端会乘以100显示
                    'change_24h': change_24h,
                    'volume_24h': float(price_obj.get('volume_24h', 0)),
                    'high_24h': float(price_obj.get('high_24h', 0)),
                    'low_24h': float(price_obj.get('low_24h', 0)),
                }
                
                # 🔥 添加技术指标（供Market Analysis标签页使用）
                if 'technical' in data and isinstance(data['technical'], dict):
                    tech = data['technical']
                    cleaned_data['rsi'] = float(tech.get('rsi', 0))
                    cleaned_data['trend'] = str(tech.get('trend', 'unknown'))
                    cleaned_data['volatility'] = float(tech.get('volatility', 0))
                    
                    # 🔥 只提取MACD的简单值，不保留整个对象
                    macd = tech.get('macd', {})
                    if isinstance(macd, dict):
                        cleaned_data['macd'] = {
                            'trend': str(macd.get('trend', 'unknown')),
                            'histogram': float(macd.get('histogram', 0))
                        }
                    
                    # 🔥 只提取advanced中的关键指标
                    advanced = tech.get('advanced', {})
                    if isinstance(advanced, dict):
                        cleaned_data['advanced'] = {
                            'adx': float(advanced.get('adx', 0)),
                            'mfi': float(advanced.get('mfi', 0))
                        }
                
                # 🔥 添加情绪指标
                if 'sentiment' in data and isinstance(data['sentiment'], dict):
                    sent = data['sentiment']
                    cleaned_data['sentiment'] = sent.get('overall_signal', 'neutral')
                
                # 如果有orderbook，尝试提取
                if 'orderbook' in data and isinstance(data['orderbook'], dict):
                    ob = data['orderbook']
                    cleaned_data['orderbook'] = {
                        'bid_price': float(ob.get('bid_price', 0)),
                        'ask_price': float(ob.get('ask_price', 0)),
                        'spread': float(ob.get('spread', 0)),
                    }
                
                sanitized_market_data[symbol] = cleaned_data
                
                if not (current and current > 0):
                    logger.debug(f"⚠️ {symbol}: price.current={current}")
            except Exception as clean_error:
                logger.error(f"❌ Error cleaning {symbol}: {clean_error}")
                import traceback
                logger.error(traceback.format_exc())
        
        # 🔥 从supervisor获取AI分析结果（完整协作架构）
        technical_analysis = {}
        debate_signals = []  # 🔥 DebateCoordinatorAgent生成的最终信号
        market_opportunities = []  # RiskManagerAgent生成的市场机会（备选）
        ai_portfolio_review = None
        
        if agent_system and hasattr(agent_system, 'agents'):
            supervisor = agent_system.agents.get('SupervisorAgent')
            if supervisor and hasattr(supervisor, 'shared_state'):
                # 只提取必要字段，避免循环引用
                raw_tech = supervisor.shared_state.get('technical_analysis', {})
                for symbol, analysis in raw_tech.items():
                    if isinstance(analysis, dict):
                        technical_analysis[symbol] = {
                            'score': analysis.get('score', 0),
                            'confidence': analysis.get('confidence', 0),
                            'recommendation': analysis.get('recommendation', 'HOLD'),
                            'reasoning': analysis.get('reasoning', ''),
                            'timestamp': analysis.get('timestamp', '')
                        }
                
                # 🔥 优先使用DebateCoordinatorAgent的最终信号（完整协作架构）
                debate_signals = supervisor.shared_state.get('signals', [])
                # 备选：RiskManagerAgent的市场机会（简化架构）
                market_opportunities = supervisor.shared_state.get('market_opportunities', [])
                ai_portfolio_review = supervisor.shared_state.get('portfolio_review')
        
        # 🔥 格式化portfolio_review为前端期望的格式
        formatted_portfolio_review = None
        if ai_portfolio_review or latest_data.get('portfolio_review'):
            raw_review = ai_portfolio_review or latest_data.get('portfolio_review')
            formatted_portfolio_review = {
                'timestamp': datetime.now().isoformat(),
                'review_data': raw_review
            }
        
        # 🔥 过滤信号：只显示long/short信号，不显示hold信号
        # 🔥 只使用DebateCoordinatorAgent的信号，不使用其他来源（market_opportunities, latest_data）
        all_signals = debate_signals if debate_signals else []
        filtered_signals = [s for s in all_signals if s.get('action') in ['long', 'short']]
        
        # 🔥 获取短线信号和常规信号（从latest_data中获取，已在update_latest_data_loop中分类）
        short_term_signals_dict = latest_data.get('short_term_signals', {})
        regular_signals_list = latest_data.get('signals', {})
        
        # 🔥 日志：显示短线信号数量
        logger.info(f"🔥 API /latest: 返回 {len(short_term_signals_dict)} 个短线信号, {len(regular_signals_list)} 个常规信号")
        
        return jsonify({
            'status': 'success',
            'data': {
                'market_data': sanitized_market_data,
                'signals': filtered_signals,  # 🔥 只返回long/short信号（所有信号）
                'short_term_signals': short_term_signals_dict,  # 🔥 短线信号（单独字段）
                'positions': latest_data.get('positions', []),
                'short_term_positions': latest_data.get('short_term_positions', []),  # 🔥 短线持仓
                'portfolio_review': formatted_portfolio_review,
                'technical_analysis': technical_analysis,  # 技术分析结果
                'market_opportunities': market_opportunities,  # 市场机会（备选）
                'last_update': latest_data.get('last_update'),
                'system_status': latest_data.get('status', 'Unknown'),
                'trading_stats': latest_data.get('trading_stats', {'total_trades': 0, 'win_rate': 0, 'winning_trades': 0, 'losing_trades': 0}),  # 🔥 交易统计
                'realized_pnl': latest_data.get('realized_pnl', 0)  # 🔥 已实现盈亏
            }
        })
    except Exception as e:
        logger.error(f"❌ API /latest error: {e}")
        return jsonify({'status': 'error', 'error': str(e)}), 500


@app.route('/api/scalping/signals')
def api_short_term_signals():
    """🔥 获取超短线信号（独立API）"""
    try:
        short_term_signals = latest_data.get('short_term_signals', {})
        logger.info(f"🔥 API /scalping/signals: {len(short_term_signals)} 超短线信号")
        
        return jsonify({
            'status': 'ok',
            'signals': short_term_signals,
            'count': len(short_term_signals),
            'timestamp': latest_data.get('last_update')
        })
    except Exception as e:
        logger.error(f"❌ API /scalping/signals error: {e}")
        return jsonify({'status': 'error', 'error': str(e)}), 500


@app.route('/api/scalping/positions')
def api_short_term_positions():
    """🔥 获取短线持仓（独立API）"""
    try:
        short_term_positions = latest_data.get('short_term_positions', [])
        logger.info(f"🔥 API /scalping/positions: {len(short_term_positions)} 短线持仓")
        
        return jsonify({
            'status': 'ok',
            'positions': short_term_positions,
            'count': len(short_term_positions),
            'timestamp': latest_data.get('last_update')
        })
    except Exception as e:
        logger.error(f"❌ API /scalping/positions error: {e}")
        return jsonify({'status': 'error', 'error': str(e)}), 500


@app.route('/api/coins/monitored', methods=['GET', 'POST'])
def api_monitored_coins():
    """获取或更新监控中的币种列表"""
    if request.method == 'POST':
        # 🔥 新增POST方法：保存币种选择
        try:
            data = request.get_json()
            selected_pairs = data.get('pairs', [])
            
            if not selected_pairs:
                return jsonify({
                    'status': 'error',
                    'message': 'No pairs selected'
                }), 400
            
            # 更新监控列表
            if agent_system and 'DataCollectorAgent' in agent_system.agents:
                data_collector = agent_system.agents['DataCollectorAgent']
                data_collector.monitored_pairs = selected_pairs
                logger.info(f"✅ Updated monitored pairs: {selected_pairs}")
                
                # 保存到文件
                import json
                monitored_file = 'data/monitored_coins.json'
                os.makedirs('data', exist_ok=True)
                with open(monitored_file, 'w', encoding='utf-8') as f:
                    json.dump({
                        'pairs': selected_pairs,
                        'updated_at': datetime.now().isoformat()
                    }, f, indent=2)
                
                return jsonify({
                    'status': 'ok',
                    'message': f'Successfully monitoring {len(selected_pairs)} coins',
                    'monitored_pairs': selected_pairs
                })
            else:
                return jsonify({
                    'status': 'error',
                    'message': 'System not ready'
                }), 503
                
        except Exception as e:
            logger.error(f"❌ API POST /coins/monitored error: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return jsonify({'status': 'error', 'message': str(e)}), 500
    
    # GET方法：获取当前监控列表
    try:
        if agent_system and 'DataCollectorAgent' in agent_system.agents:
            monitored_pairs = agent_system.agents['DataCollectorAgent'].monitored_pairs
            return jsonify({
                # 兼容旧前端：返回ok与monitored_pairs
                'status': 'ok',
                'monitored_pairs': monitored_pairs,
                # 新字段：便于UI/调试
                'coins': monitored_pairs,
                'count': len(monitored_pairs)
            })
        else:
            return jsonify({
                'status': 'ok',
                'monitored_pairs': [],
                'coins': [],
                'count': 0
            })
    except Exception as e:
        logger.error(f"❌ API /coins/monitored error: {e}")
        return jsonify({'status': 'error', 'error': str(e)}), 500


@app.route('/api/signals/unified/delete/<symbol>', methods=['POST'])
def api_delete_signal(symbol):
    """🔥 删除信号（统一信号管理器）"""
    logger.info(f"🗑️ API DELETE called for: {symbol}")
    try:
        # 将URL中的下划线转换回斜杠
        symbol = symbol.replace('_', '/')
        logger.info(f"🗑️ Deleting signal for symbol: {symbol}")
        
        # 使用统一信号管理器删除信号
        if unified_signal_manager.delete_signal(symbol):
            logger.info(f"✅ 信号删除成功: {symbol}")
            
            # 🔥 立即从latest_data中移除该信号
            if 'short_term_signals' in latest_data and symbol in latest_data['short_term_signals']:
                del latest_data['short_term_signals'][symbol]
                logger.info(f"📊 从latest_data中移除 {symbol} 信号")
                
            return jsonify({
                'status': 'success',
                'message': f'Signal {symbol} deleted successfully'
            })
        else:
            return jsonify({
                'status': 'error',
                'message': f'Signal {symbol} not found'
            }), 404
    except Exception as e:
        logger.error(f"❌ API /signals/delete error: {e}")
        return jsonify({'status': 'error', 'error': str(e)}), 500


@app.route('/api/signals/unified/execute/<symbol>', methods=['POST'])
def api_execute_signal(symbol):
    """🔥 执行信号（标记为已执行）"""
    try:
        # 将URL中的下划线转换回斜杠
        symbol = symbol.replace('_', '/')
        
        # 使用统一信号管理器标记执行
        if unified_signal_manager.execute_signal(symbol):
            logger.info(f"✅ 信号标记为已执行: {symbol}")
            
            # 🚫 通知AI分析器，防止重新生成（60分钟内）
            try:
                technical_analyst = agent_system.agents.get('TechnicalAnalystAgent')
                if technical_analyst and hasattr(technical_analyst, 'ai_analyzer'):
                    technical_analyst.ai_analyzer.mark_signal_executed(symbol)
                    logger.info(f"🚫 {symbol} 已通知AI分析器，60分钟内不再生成新信号")
            except Exception as e:
                logger.warning(f"⚠️ 通知AI分析器失败: {e}")
                
            return jsonify({
                'status': 'success',
                'message': f'Signal {symbol} marked as executed'
            })
        else:
            return jsonify({
                'status': 'error',
                'message': f'Signal {symbol} not found'
            }), 404
    except Exception as e:
        logger.error(f"❌ API /signals/execute error: {e}")
        return jsonify({'status': 'error', 'error': str(e)}), 500


@app.route('/api/symbols/block/<symbol>', methods=['POST'])
def api_block_symbol(symbol):
    """🚫 永久屏蔽币种（不再接收任何信号）"""
    try:
        # 将URL中的下划线转回斜杠
        symbol = symbol.replace('_', '/')
        logger.info(f"🚫 API BLOCK called for: {symbol}")
        
        # 使用统一信号管理器屏蔽币种
        if unified_signal_manager.block_symbol(symbol):
            logger.info(f"✅ 币种屏蔽成功: {symbol}")
            
            # 立即从latest_data中移除该信号
            if 'short_term_signals' in latest_data and symbol in latest_data['short_term_signals']:
                del latest_data['short_term_signals'][symbol]
                logger.info(f"📊 从latest_data中移除 {symbol} 信号")
                
            return jsonify({
                'status': 'success',
                'message': f'Symbol {symbol} blocked successfully'
            })
        else:
            return jsonify({
                'status': 'error',
                'message': f'Failed to block symbol {symbol}'
            }), 400
    except Exception as e:
        logger.error(f"屏蔽币种时出错: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


@app.route('/api/symbols/unblock/<symbol>', methods=['POST'])
def api_unblock_symbol(symbol):
    """✅ 解除币种屏蔽"""
    try:
        # 将URL中的下划线转回斜杠
        symbol = symbol.replace('_', '/')
        logger.info(f"✅ API UNBLOCK called for: {symbol}")
        
        # 使用统一信号管理器解除屏蔽
        if unified_signal_manager.unblock_symbol(symbol):
            logger.info(f"✅ 币种解除屏蔽成功: {symbol}")
            
            return jsonify({
                'status': 'success',
                'message': f'Symbol {symbol} unblocked successfully'
            })
        else:
            return jsonify({
                'status': 'error',
                'message': f'Symbol {symbol} was not blocked'
            }), 400
    except Exception as e:
        logger.error(f"解除屏蔽时出错: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


@app.route('/api/system/status')
def api_system_status():
    """获取系统状态"""
    try:
        if agent_system:
            status = agent_system.get_system_status()
            # 🔥 添加信号管理器统计
            signal_stats = unified_signal_manager.get_statistics()
            status['signal_manager'] = signal_stats
            
            return jsonify({
                'status': 'success',
                'data': status
            })
        else:
            return jsonify({
                'status': 'success',
                'data': {'system_status': 'starting'}
            })
    except Exception as e:
        logger.error(f"❌ API /system/status error: {e}")
        return jsonify({'status': 'error', 'error': str(e)}), 500


@app.route('/api/system/reset', methods=['POST'])
def api_system_reset():
    """重置系统 - 清除所有数据"""
    try:
        import os
        import shutil
        import json
        
        logger.warning("⚠️ System reset requested")
        
        # 1. 清空持仓
        positions_file = 'data/positions.json'
        if os.path.exists(positions_file):
            with open(positions_file, 'w', encoding='utf-8') as f:
                json.dump([], f)
            logger.info("✅ Cleared all positions")
        
        # 2. 清空决策历史
        decision_file = 'data/decision_history.json'
        if os.path.exists(decision_file):
            with open(decision_file, 'w', encoding='utf-8') as f:
                json.dump([], f)
            logger.info("✅ Cleared decision history")
        
        # 3. 清空AI记忆
        ai_memory_file = 'data/ai_memory_portfolio_review.json'
        if os.path.exists(ai_memory_file):
            os.remove(ai_memory_file)
            logger.info("✅ Cleared AI memory")
        
        # 4. 删除所有信号文件
        signals_dir = 'signals'
        deleted_signals = 0
        if os.path.exists(signals_dir):
            for filename in os.listdir(signals_dir):
                if filename.endswith('.json'):
                    file_path = os.path.join(signals_dir, filename)
                    os.remove(file_path)
                    deleted_signals += 1
            logger.info(f"✅ Deleted {deleted_signals} signal files")
        
        # 5. 重置内存中的状态
        if agent_system:
            # 重置RiskManagerAgent的持仓
            if 'RiskManagerAgent' in agent_system.agents:
                risk_manager = agent_system.agents['RiskManagerAgent']
                risk_manager.internal_state['positions'] = {}
                logger.info("✅ Reset RiskManagerAgent positions")
            
            # 清空TechnicalAnalystAgent的信号队列
            if 'TechnicalAnalystAgent' in agent_system.agents:
                tech_analyst = agent_system.agents['TechnicalAnalystAgent']
                if hasattr(tech_analyst, 'signal_queue'):
                    tech_analyst.signal_queue.clear()
                    logger.info("✅ Cleared signal queue")
        
        # 6. 重置统计数据
        global latest_data
        latest_data['positions'] = []
        latest_data['realized_pnl'] = 0
        latest_data['today_pnl'] = 0
        latest_data['trading_stats'] = {
            'total_trades': 0,
            'winning_trades': 0,
            'losing_trades': 0,
            'win_rate': 0,
            'avg_profit': 0,
            'avg_loss': 0,
            'total_pnl': 0
        }
        
        logger.warning("✅ System reset completed successfully")
        
        return jsonify({
            'status': 'ok',
            'message': 'System reset successfully',
            'deleted_signals': deleted_signals,
            'portfolio_value': 100000  # 初始资金
        })
        
    except Exception as e:
        logger.error(f"❌ API /system/reset error: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return jsonify({
            'status': 'error',
            'message': f'Reset failed: {str(e)}'
        }), 500


@app.route('/api/positions', methods=['GET', 'POST'])
def api_positions():
    """获取或更新持仓列表"""
    if request.method == 'GET':
        try:
            positions = latest_data.get('positions', [])
            short_term_positions = latest_data.get('short_term_positions', [])
            return jsonify({
                'status': 'success',
                'positions': positions,
                'short_term_positions': short_term_positions  # 🔥 添加短线持仓
            })
        except Exception as e:
            logger.error(f"❌ API GET /positions error: {e}")
            return jsonify({'status': 'error', 'error': str(e)}), 500
    
    elif request.method == 'POST':
        try:
            data = request.get_json()
            positions = data.get('positions', [])
            
            logger.info(f"💾 Saving {len(positions)} positions from frontend")
            
            # 🔥🔥🔥 验证并修正每个持仓的止盈止损
            fixed_count = 0
            for pos in positions:
                symbol = pos.get('symbol')
                side = pos.get('side', '').lower()
                entry_price = pos.get('entry_price', 0)
                stop_loss = pos.get('stop_loss', 0)
                take_profit = pos.get('take_profit', 0)
                
                if entry_price <= 0:
                    continue
                
                fixed = False
                
                # 验证做多的止盈止损
                if side == 'long':
                    if stop_loss >= entry_price or stop_loss == 0:
                        old_sl = stop_loss
                        pos['stop_loss'] = entry_price * 0.988
                        logger.warning(f"⚠️ {symbol} 做多止损修正：{old_sl:.6f} -> {pos['stop_loss']:.6f}")
                        fixed = True
                    if take_profit <= entry_price or take_profit == 0:
                        old_tp = take_profit
                        pos['take_profit'] = entry_price * 1.024
                        logger.warning(f"⚠️ {symbol} 做多止盈修正：{old_tp:.6f} -> {pos['take_profit']:.6f}")
                        fixed = True
                
                # 验证做空的止盈止损
                elif side == 'short':
                    if stop_loss <= entry_price or stop_loss == 0:
                        old_sl = stop_loss
                        pos['stop_loss'] = entry_price * 1.012
                        logger.warning(f"⚠️ {symbol} 做空止损修正：{old_sl:.6f} -> {pos['stop_loss']:.6f}")
                        fixed = True
                    if take_profit >= entry_price or take_profit == 0:
                        old_tp = take_profit
                        pos['take_profit'] = entry_price * 0.976
                        logger.warning(f"⚠️ {symbol} 做空止盈修正：{old_tp:.6f} -> {pos['take_profit']:.6f}")
                        fixed = True
                
                if fixed:
                    fixed_count += 1
            
            if fixed_count > 0:
                logger.warning(f"🔧 修正了 {fixed_count} 个持仓的止盈止损")
            
            # 保存到文件
            import json
            positions_file = 'data/positions.json'
            os.makedirs('data', exist_ok=True)
            with open(positions_file, 'w', encoding='utf-8') as f:
                json.dump(positions, f, indent=2, ensure_ascii=False)
            
            # 更新到RiskManagerAgent
            if agent_system and 'RiskManagerAgent' in agent_system.agents:
                risk_manager = agent_system.agents['RiskManagerAgent']
                # 将列表转换为字典格式（key为symbol_side）
                positions_dict = {}
                for pos in positions:
                    key = f"{pos['symbol']}_{pos['side']}"
                    positions_dict[key] = pos
                risk_manager.internal_state['positions'] = positions_dict
                logger.info(f"✅ Updated RiskManagerAgent with {len(positions)} positions")
            
            # 更新latest_data缓存
            latest_data['positions'] = positions
            
            # 🔥 更新统一信号管理器的黑名单
            unified_signal_manager.update_from_positions(positions)
            
            return jsonify({
                'status': 'success',
                'message': f'Saved {len(positions)} positions (fixed {fixed_count})',
                'count': len(positions),
                'fixed_count': fixed_count
            })
        except Exception as e:
            logger.error(f"❌ API POST /positions error: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return jsonify({'status': 'error', 'error': str(e)}), 500


@app.route('/api/positions/reduce', methods=['POST'])
def api_reduce_position():
    """减仓"""
    try:
        data = request.get_json()
        symbol = data.get('symbol')
        side = data.get('side')
        percentage = float(data.get('percentage', 50))
        
        logger.info(f"🔻 User requested reduce: {symbol} {side} {percentage}%")
        
        # 🔥 从文件读取持仓
        positions_file = 'data/positions.json'
        positions = []
        if os.path.exists(positions_file):
            try:
                with open(positions_file, 'r', encoding='utf-8') as f:
                    positions = json.load(f)
            except:
                positions = []
        
        # 🔥 找到对应的持仓并修改
        position_found = False
        for pos in positions:
            if pos.get('symbol') == symbol and pos.get('side') == side:
                old_amount = pos.get('amount', 0)
                reduce_amount = old_amount * (percentage / 100)
                new_amount = old_amount - reduce_amount
                
                # 更新仓位
                pos['amount'] = new_amount
                position_found = True
                
                logger.info(f"🔻 Reduced {symbol} {side}: ${old_amount:.2f} -> ${new_amount:.2f} (-{percentage}%)")
                
                # 记录已执行的AI建议操作
                _record_ai_executed_action({
                    'symbol': symbol,
                    'side': side,
                    'action': 'reduce',
                    'percentage': percentage,
                    'old_amount': old_amount,
                    'new_amount': new_amount,
                    'executed_at': datetime.now().isoformat()
                })
                break
        
        if not position_found:
            logger.warning(f"⚠️ Position not found: {symbol} {side}")
            return jsonify({
                'status': 'error',
                'error': f'Position not found: {symbol} {side}'
            }), 404
        
        # 🔥 保存更新后的持仓到文件
        with open(positions_file, 'w', encoding='utf-8') as f:
            json.dump(positions, f, indent=2, ensure_ascii=False)
        
        # 🔥 更新RiskManagerAgent的持仓数据
        if agent_system and 'RiskManagerAgent' in agent_system.agents:
            risk_manager = agent_system.agents['RiskManagerAgent']
            
            # 将列表转换为字典格式
            positions_dict = {}
            for pos in positions:
                key = f"{pos['symbol']}_{pos['side']}"
                positions_dict[key] = pos
            risk_manager.internal_state['positions'] = positions_dict
            
            # 清空portfolio_review强制重新生成
            risk_manager.internal_state['portfolio_review'] = None
            logger.info(f"🔄 Updated RiskManager and cleared portfolio_review")
        
        # 🔥 更新latest_data缓存
        latest_data['positions'] = positions
        
        return jsonify({
            'status': 'success',
            'message': f'Reduce position {symbol} {side} {percentage}% confirmed',
            'new_amount': new_amount
        })
    except Exception as e:
        logger.error(f"❌ API /positions/reduce error: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return jsonify({'status': 'error', 'error': str(e)}), 500


@app.route('/api/positions/add', methods=['POST'])
def api_add_position():
    """加仓"""
    try:
        data = request.get_json()
        symbol = data.get('symbol')
        side = data.get('side')
        percentage = float(data.get('percentage', 50))
        
        logger.info(f"🔺 User requested add: {symbol} {side} {percentage}%")
        
        # 🔥 读取并更新positions.json文件
        positions_file = 'data/positions.json'
        positions = []
        new_amount = None
        
        if os.path.exists(positions_file):
            try:
                with open(positions_file, 'r', encoding='utf-8') as f:
                    positions = json.load(f)
            except:
                positions = []
        
        # 查找对应的持仓并加仓
        position_found = False
        for pos in positions:
            if pos.get('symbol') == symbol and pos.get('side', '').upper() == side.upper():
                old_amount = float(pos.get('amount', 0))
                add_amount = old_amount * (percentage / 100)
                new_amount = old_amount + add_amount
                pos['amount'] = new_amount
                position_found = True
                
                logger.info(f"🔺 Increased {symbol} {side}: ${old_amount:.2f} -> ${new_amount:.2f} (+{percentage}%)")
                
                # 记录已执行的AI建议操作
                _record_ai_executed_action({
                    'symbol': symbol,
                    'side': side,
                    'action': 'add',
                    'percentage': percentage,
                    'old_amount': old_amount,
                    'new_amount': new_amount,
                    'executed_at': datetime.now().isoformat()
                })
                break
        
        if not position_found:
            logger.warning(f"⚠️ Position not found: {symbol} {side}")
            return jsonify({
                'status': 'error',
                'error': f'Position not found: {symbol} {side}'
            }), 404
        
        # 保存更新后的持仓到文件
        with open(positions_file, 'w', encoding='utf-8') as f:
            json.dump(positions, f, indent=2, ensure_ascii=False)
        
        # 发送消息给RiskManager清空建议并更新持仓数据
        if agent_system and 'RiskManagerAgent' in agent_system.agents:
            risk_manager = agent_system.agents['RiskManagerAgent']
            
            # 将列表转换为字典格式
            positions_dict = {}
            for pos in positions:
                key = f"{pos['symbol']}_{pos['side']}"
                positions_dict[key] = pos
            risk_manager.internal_state['positions'] = positions_dict
            
            # 清空portfolio_review强制重新生成
            risk_manager.internal_state['portfolio_review'] = None
            logger.info(f"🔄 Updated RiskManager and cleared portfolio_review")
        
        # 🔥 更新latest_data缓存
        latest_data['positions'] = positions
        
        return jsonify({
            'status': 'success',
            'message': f'Add position {symbol} {side} {percentage}% confirmed',
            'new_amount': new_amount
        })
    except Exception as e:
        logger.error(f"❌ API /positions/add error: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return jsonify({'status': 'error', 'error': str(e)}), 500


@app.route('/api/positions/move-stop-loss', methods=['POST'])
def api_move_stop_loss():
    """移动止损"""
    try:
        data = request.get_json()
        symbol = data.get('symbol')
        new_stop_loss = float(data.get('new_stop_loss', 0))
        
        if not symbol or new_stop_loss <= 0:
            return jsonify({
                'status': 'error',
                'message': '无效的参数'
            }), 400
        
        logger.info(f"🛡️ Moving stop loss for {symbol} to ${new_stop_loss:.2f}")
        
        # 读取持仓数据
        positions_file = 'data/positions.json'
        positions = []
        if os.path.exists(positions_file):
            try:
                with open(positions_file, 'r', encoding='utf-8') as f:
                    positions = json.load(f)
            except:
                positions = []
        
        # 查找并更新对应的持仓
        position_found = False
        for pos in positions:
            if pos.get('symbol') == symbol:
                old_stop_loss = pos.get('stop_loss', 0)
                pos['stop_loss'] = new_stop_loss
                position_found = True
                logger.info(f"✅ Updated {symbol} stop loss: ${old_stop_loss:.2f} -> ${new_stop_loss:.2f}")
                break
        
        if not position_found:
            return jsonify({
                'status': 'error',
                'message': f'未找到{symbol}的持仓'
            }), 404
        
        # 保存更新后的持仓
        with open(positions_file, 'w', encoding='utf-8') as f:
            json.dump(positions, f, indent=2, ensure_ascii=False)
        
        # 更新latest_data缓存
        latest_data['positions'] = positions
        
        return jsonify({
            'status': 'success',
            'message': f'{symbol}止损已移动至${new_stop_loss:.2f}'
        })
    except Exception as e:
        logger.error(f"❌ API /positions/move-stop-loss error: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return jsonify({'status': 'error', 'error': str(e)}), 500


@app.route('/api/positions/move-take-profit', methods=['POST'])
def api_move_take_profit():
    """移动止盈"""
    try:
        data = request.get_json()
        symbol = data.get('symbol')
        new_take_profit = float(data.get('new_take_profit', 0))
        
        if not symbol or new_take_profit <= 0:
            return jsonify({
                'status': 'error',
                'message': '无效的参数'
            }), 400
        
        logger.info(f"🎯 Moving take profit for {symbol} to ${new_take_profit:.2f}")
        
        # 读取持仓数据
        positions_file = 'data/positions.json'
        positions = []
        if os.path.exists(positions_file):
            try:
                with open(positions_file, 'r', encoding='utf-8') as f:
                    positions = json.load(f)
            except:
                positions = []
        
        # 查找并更新对应的持仓
        position_found = False
        for pos in positions:
            if pos.get('symbol') == symbol:
                old_take_profit = pos.get('take_profit', 0)
                pos['take_profit'] = new_take_profit
                position_found = True
                logger.info(f"✅ Updated {symbol} take profit: ${old_take_profit:.2f} -> ${new_take_profit:.2f}")
                break
        
        if not position_found:
            return jsonify({
                'status': 'error',
                'message': f'未找到{symbol}的持仓'
            }), 404
        
        # 保存更新后的持仓
        with open(positions_file, 'w', encoding='utf-8') as f:
            json.dump(positions, f, indent=2, ensure_ascii=False)
        
        # 更新latest_data缓存
        latest_data['positions'] = positions
        
        return jsonify({
            'status': 'success',
            'message': f'{symbol}止盈已移动至${new_take_profit:.2f}'
        })
    except Exception as e:
        logger.error(f"❌ API /positions/move-take-profit error: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return jsonify({'status': 'error', 'error': str(e)}), 500


@app.route('/api/positions/close', methods=['POST'])
def api_close_position():
    """平仓"""
    try:
        data = request.get_json()
        idx = data.get('index')
        current_price = float(data.get('current_price', 0))
        
        logger.info(f"🔴 Closing position at index {idx}, current_price: ${current_price:.2f}")
        
        # 从文件读取持仓
        positions_file = 'data/positions.json'
        positions = []
        if os.path.exists(positions_file):
            try:
                with open(positions_file, 'r', encoding='utf-8') as f:
                    positions = json.load(f)
            except:
                positions = []
        
        if idx is None or idx < 0 or idx >= len(positions):
            logger.error(f"❌ Invalid position index: {idx}")
            return jsonify({
                'status': 'error',
                'message': 'Invalid position index'
            }), 400
        
        position = positions[idx]
        symbol = position.get('symbol', 'Unknown')
        side = position.get('side', 'LONG')
        entry_price = float(position.get('entry_price', current_price))
        amount = float(position.get('amount', 0))
        leverage = float(position.get('leverage', 1))
        
        # 🔥 验证平仓价格合理性
        price_change_ratio = abs(current_price - entry_price) / entry_price
        if price_change_ratio > 0.5:  # 价格变化超过50%，可能是错误
            logger.warning(f"⚠️ 平仓价格异常: {symbol} entry=${entry_price}, close=${current_price}, 变化率={price_change_ratio*100:.1f}%")
            # 对于某些低价币种（如TRUMP），50%的变化是可能的，但ETH/BTC这样的币种不应该有如此大的变化
            if symbol in ['BTC/USDT', 'ETH/USDT'] and price_change_ratio > 0.2:  # 主流币种20%以上的变化视为异常
                logger.error(f"❌ 拒绝异常的平仓价格: {symbol} 不可能从 ${entry_price} 变化到 ${current_price}")
                return jsonify({
                    'status': 'error',
                    'message': f'平仓价格异常，请检查当前价格（变化率{price_change_ratio*100:.1f}%）'
                }), 400
        
        # 计算已实现盈亏
        if side.upper() == 'LONG':
            realized_pnl = amount * ((current_price - entry_price) / entry_price) * leverage
        else:
            realized_pnl = amount * ((entry_price - current_price) / entry_price) * leverage
        
        logger.info(f"🔴 Closing {symbol} {side}: Entry=${entry_price:.2f}, Current=${current_price:.2f}, PnL=${realized_pnl:.2f}")
        
        # 🔥 使用SignalManager更新执行记录状态
        try:
            global signal_manager
            signal_manager.update_execution_status(
                symbol=symbol,
                entry_price=entry_price,
                exit_price=current_price,
                pnl=realized_pnl
            )
            logger.info(f"   ✅ SignalManager: Updated execution record for {symbol}")
        except Exception as e:
            logger.warning(f"   ⚠️ SignalManager: Failed to update execution record: {e}")
        
        # 从持仓列表中移除
        positions.pop(idx)
        
        # 记录已执行的AI建议操作（平仓）
        _record_ai_executed_action({
            'symbol': symbol,
            'side': side,
            'action': 'close',
            'percentage': 100,  # 平仓相当于减仓100%
            'old_amount': amount,
            'new_amount': 0,
            'exit_price': current_price,
            'realized_pnl': realized_pnl,
            'executed_at': datetime.now().isoformat()
        })
        
        # 保存更新后的持仓
        with open(positions_file, 'w', encoding='utf-8') as f:
            json.dump(positions, f, indent=2, ensure_ascii=False)
        
        # 读取现有的交易历史
        decision_history_file = 'data/decision_history.json'
        os.makedirs('data', exist_ok=True)
        
        decisions = []
        if os.path.exists(decision_history_file):
            try:
                with open(decision_history_file, 'r', encoding='utf-8') as f:
                    decisions = json.load(f)
            except:
                decisions = []
        
        # 记录已实现盈亏
        decision_entry = {
            'symbol': symbol,
            'side': side,
            'action': 'close',
            'entry_price': entry_price,
            'close_price': current_price,
            'amount': amount,
            'leverage': leverage,
            'realized_pnl': realized_pnl,
            'timestamp': datetime.now().isoformat(),
            'status': 'closed'
        }
        decisions.append(decision_entry)
        
        # 保存交易历史
        with open(decision_history_file, 'w', encoding='utf-8') as f:
            json.dump(decisions, f, indent=2, ensure_ascii=False)
        
        # 计算累计已实现盈亏
        total_realized_pnl = sum(d.get('realized_pnl', 0) for d in decisions if d.get('status') == 'closed')
        
        # 更新RiskManagerAgent的持仓数据
        if agent_system and 'RiskManagerAgent' in agent_system.agents:
            risk_manager = agent_system.agents['RiskManagerAgent']
            
            # 将列表转换为字典格式
            positions_dict = {}
            for pos in positions:
                key = f"{pos['symbol']}_{pos['side']}"
                positions_dict[key] = pos
            risk_manager.internal_state['positions'] = positions_dict
            
            # 清空portfolio_review强制重新生成
            risk_manager.internal_state['portfolio_review'] = None
            logger.info(f"🔄 Updated RiskManager and cleared portfolio_review")
        
        # 更新latest_data缓存
        latest_data['positions'] = positions
        
        # 🔥 平仓后从统一信号管理器的黑名单中移除，恢复分析
        unified_signal_manager.on_position_closed(symbol)
        
            
        # 🔄 清除执行记录，允许重新生成信号
        try:
            technical_analyst = agent_system.agents.get('TechnicalAnalystAgent')
            if technical_analyst and hasattr(technical_analyst, 'ai_analyzer'):
                if symbol in technical_analyst.ai_analyzer.executed_signals:
                    del technical_analyst.ai_analyzer.executed_signals[symbol]
                    logger.info(f"🔄 {symbol} 执行记录已清除，允许重新生成信号")
        except Exception as e:
            logger.warning(f"⚠️ 清除执行记录失败: {e}")
        
        logger.info(f"✅ Position closed. Realized PnL: ${realized_pnl:.2f}, Total: ${total_realized_pnl:.2f}")
        
        return jsonify({
            'status': 'ok',
            'message': f'Position {symbol} {side} closed',
            'realized_pnl': realized_pnl,
            'total_realized_pnl': total_realized_pnl
        })
    except Exception as e:
        logger.error(f"❌ API /positions/close error: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return jsonify({
            'status': 'error',
            'error': str(e)
        }), 500


@app.route('/api/coins/config')
def api_coins_config():
    """获取币种配置"""
    try:
        all_pairs = []
        monitored_pairs = []
        
        if agent_system and 'DataCollectorAgent' in agent_system.agents:
            data_collector = agent_system.agents['DataCollectorAgent']
            # 🔥 获取所有可用币种（固定列表）
            all_pairs = getattr(data_collector, 'all_available_pairs', [])
            # 🔥 获取当前监控的币种（可变列表）
            monitored_pairs = data_collector.monitored_pairs
            
            # 如果all_available_pairs不存在（旧版本），使用默认列表
            if not all_pairs:
                all_pairs = [
                    'BTC/USDT', 'ETH/USDT', 'SOL/USDT', 'DOGE/USDT', 
                    'BNB/USDT', 'XRP/USDT', 'ADA/USDT', 'AVAX/USDT',
                    'DOT/USDT', 'MATIC/USDT', 'UNI/USDT', 'LINK/USDT',
                    'TRUMP/USDT', 'WLD/USDT', 'ARB/USDT', 'OP/USDT',
                    'NEAR/USDT', 'FIL/USDT', 'APT/USDT', 'SUI/USDT',
                    'SEI/USDT', 'TIA/USDT', 'PENDLE/USDT', 'ENA/USDT'
                ]
        
        # 🔥 返回前端期望的格式
        return jsonify({
            'status': 'success',
            'all_pairs': all_pairs,  # 所有可用币种（固定）
            'monitored_pairs': monitored_pairs,  # 当前监控的币种（可变）
            'total_available': len(all_pairs),
            'total_monitored': len(monitored_pairs)
        })
    except Exception as e:
        logger.error(f"❌ API /coins/config error: {e}")
        return jsonify({'status': 'error', 'error': str(e)}), 500


@app.route('/api/signals/clear_history', methods=['POST'])
def api_clear_signal_history():
    """清空所有信号历史"""
    try:
        import os
        import shutil
        
        cleared_count = 0
        
        # 清空signals目录下的所有.json文件
        signal_dir = 'signals'
        if os.path.exists(signal_dir):
            for filename in os.listdir(signal_dir):
                if filename.endswith('.json'):
                    filepath = os.path.join(signal_dir, filename)
                    try:
                        os.remove(filepath)
                        cleared_count += 1
                        logger.info(f"✅ 删除信号文件: {filename}")
                    except Exception as e:
                        logger.error(f"❌ 删除文件失败 {filename}: {e}")
        
        # 清空signals/executed目录
        executed_dir = 'signals/executed'
        if os.path.exists(executed_dir):
            try:
                shutil.rmtree(executed_dir)
                os.makedirs(executed_dir)  # 重新创建目录
                logger.info("✅ 清空executed目录")
            except Exception as e:
                logger.error(f"❌ 清空executed目录失败: {e}")
        
        return jsonify({
            'status': 'success',
            'message': f'成功清空 {cleared_count} 个信号文件',
            'cleared_count': cleared_count
        })
    except Exception as e:
        logger.error(f"❌ 清空信号历史失败: {e}")
        return jsonify({'status': 'error', 'error': str(e)}), 500


@app.route('/api/signals/history')
def api_signals_history():
    """获取交易信号历史（包括executed信号）"""
    try:
        # 从文件读取信号历史
        signal_history = []
        try:
            import os
            import json
            signal_dir = 'signals'
            executed_dir = 'signals/executed'
            
            # 🔥 读取已执行的信号（优先显示）
            if os.path.exists(executed_dir):
                files = sorted([f for f in os.listdir(executed_dir) if f.endswith('.json')], reverse=True)
                for filename in files[:50]:  # 最近50个executed信号
                    filepath = os.path.join(executed_dir, filename)
                    try:
                        with open(filepath, 'r', encoding='utf-8') as f:
                            signal = json.load(f)
                            
                            # 标准化格式
                            if 'decision' in signal and 'action' in signal['decision']:
                                signal['action'] = signal['decision']['action']
                            elif 'action' not in signal:
                                signal['action'] = 'hold'
                            
                            # 只添加long/short信号
                            if signal['action'] in ['long', 'short']:
                                if 'time' not in signal and 'timestamp' in signal:
                                    signal['time'] = signal['timestamp']
                                signal['status'] = signal.get('status', 'executed')
                                signal_history.append(signal)
                    except Exception as file_err:
                        logger.debug(f"跳过损坏的executed信号 {filename}: {file_err}")
            
            # 🔥 读取未执行的信号（待执行）
            if os.path.exists(signal_dir):
                files = sorted([f for f in os.listdir(signal_dir) if f.endswith('.json')], reverse=True)
                for filename in files[:20]:
                    filepath = os.path.join(signal_dir, filename)
                    try:
                        with open(filepath, 'r', encoding='utf-8') as f:
                            signal = json.load(f)
                            
                            # 标准化格式
                            if 'decision' in signal and 'action' in signal['decision']:
                                signal['action'] = signal['decision']['action']
                            elif 'action' not in signal:
                                signal['action'] = 'hold'
                            
                            if signal['action'] in ['long', 'short']:
                                if 'time' not in signal and 'timestamp' in signal:
                                    signal['time'] = signal['timestamp']
                                signal['status'] = signal.get('status', 'pending')
                                signal_history.append(signal)
                    except Exception as file_err:
                        logger.debug(f"跳过损坏的信号文件 {filename}: {file_err}")
        except Exception as e:
            logger.warning(f"读取信号历史失败: {e}")
        
        return jsonify({
            'status': 'success',
            'signals': signal_history,
            'count': len(signal_history)
        })
    except Exception as e:
        logger.error(f"❌ API /signals/history error: {e}")
        return jsonify({'status': 'error', 'error': str(e)}), 500


@app.route('/api/signals/delete', methods=['POST'])
def api_delete_signal_legacy():
    """删除/执行交易信号（旧版本兼容）"""
    try:
        data = request.get_json()
        symbol = data.get('symbol')
        time = data.get('time')
        full_time = data.get('full_time')  # 完整时间戳
        entry_price = data.get('entry_price', 0)  # 🔥 获取入场价格
        action = data.get('action', '')  # 🔥 获取操作类型
        
        if not symbol or not time:
            return jsonify({
                'success': False,
                'error': 'Missing symbol or time'
            }), 400
        
        logger.info(f"🗑️ Deleting signal: {symbol} @ {time} (entry: {entry_price})")
        
        # 🔥 首先调用统一信号管理器删除信号
        unified_deleted = False
        try:
            unified_deleted = unified_signal_manager.delete_signal(symbol)
            if unified_deleted:
                logger.info(f"✅ 统一信号管理器已删除 {symbol} 信号")
                logger.info(f"🗑️ {symbol} 已删除")
        except Exception as e:
            logger.warning(f"⚠️ 统一信号管理器删除失败: {e}")
        
        # 1. 从supervisor的shared_state中删除信号
        deleted_from_memory = False
        deleted_from_short_term = False
        
        if agent_system and hasattr(agent_system, 'agents'):
            supervisor = agent_system.agents.get('SupervisorAgent')
            if supervisor and hasattr(supervisor, 'shared_state'):
                signals = supervisor.shared_state.get('signals', [])
                original_count = len(signals)
                
                # 删除匹配的信号
                supervisor.shared_state['signals'] = [
                    s for s in signals 
                    if not (s.get('symbol') == symbol and s.get('time') == time)
                ]
                
                deleted_from_memory = len(supervisor.shared_state['signals']) < original_count
                logger.info(f"   Memory: {'✅' if deleted_from_memory else '⚠️'} {original_count} -> {len(supervisor.shared_state['signals'])}")
                
                # 🔥 标记信号已执行（防止重复生成）
                try:
                    technical_analyst = agent_system.agents.get('TechnicalAnalystAgent')
                    if technical_analyst and hasattr(technical_analyst, 'ai_analyzer'):
                        technical_analyst.ai_analyzer.mark_signal_executed(symbol)
                        logger.info(f"   ✅ Marked {symbol} signal as executed")
                        
                        # 🔥🔥🔥 同时从短线信号队列中删除
                        if hasattr(technical_analyst.ai_analyzer, 'short_term_signals_queue'):
                            if symbol in technical_analyst.ai_analyzer.short_term_signals_queue:
                                del technical_analyst.ai_analyzer.short_term_signals_queue[symbol]
                                deleted_from_short_term = True
                                logger.info(f"   ✅ Deleted {symbol} from short_term_signals_queue")
                except Exception as e:
                    logger.warning(f"   ⚠️ Failed to mark signal as executed: {e}")
        
        # 🔥 从latest_data缓存中删除
        global latest_data
        if latest_data:
            # 删除常规信号
            if 'signals' in latest_data:
                original_signals = len(latest_data['signals'])
                latest_data['signals'] = [
                    s for s in latest_data['signals']
                    if isinstance(s, dict) and not (s.get('symbol') == symbol and s.get('time') == time)
                ]
                if len(latest_data['signals']) < original_signals:
                    logger.info(f"   Cache: ✅ Deleted from signals cache")
            
            # 删除短线信号
            if 'short_term_signals' in latest_data and isinstance(latest_data['short_term_signals'], dict):
                if symbol in latest_data['short_term_signals']:
                    del latest_data['short_term_signals'][symbol]
                    logger.info(f"   Cache: ✅ Deleted from short_term_signals cache")
        
        # 🔥 使用SignalManager记录信号执行
        signal_recorded = False
        if entry_price > 0 and action:
            try:
                global signal_manager
                signal_manager.mark_signal_executed(
                    symbol=symbol,
                    entry_price=entry_price,
                    action=action,
                    signal_type='short_term'
                )
                signal_recorded = True
                logger.info(f"   ✅ SignalManager: Recorded {symbol} @ {entry_price} as executed")
            except Exception as e:
                logger.warning(f"   ⚠️ SignalManager: Failed to record execution: {e}")
        
        # 2. 从signals/目录标记为已执行（移动到executed子目录）
        deleted_from_file = False
        try:
            import os
            import json
            import shutil
            signal_dir = 'signals'
            executed_dir = 'signals/executed'
            
            # 确保executed目录存在
            os.makedirs(executed_dir, exist_ok=True)
            
            if os.path.exists(signal_dir):
                # 尝试多种文件名格式
                possible_filenames = []
                
                # 格式1: symbol_timestamp.json
                if full_time:
                    possible_filenames.append(f"{symbol.replace('/', '-')}_{full_time}.json")
                
                # 格式2: symbol_time.json（时间格式化）
                if time:
                    time_str = time.replace(':', '').replace(' ', '_').replace('-', '')
                    possible_filenames.append(f"{symbol.replace('/', '-')}_{time_str}.json")
                
                # 遍历所有可能的文件名
                for filename in possible_filenames:
                    filepath = os.path.join(signal_dir, filename)
                    if os.path.exists(filepath):
                        # 🔥 标记信号状态为executed
                        try:
                            with open(filepath, 'r', encoding='utf-8') as f:
                                signal_data = json.load(f)
                            signal_data['status'] = 'executed'
                            signal_data['executed_at'] = datetime.now().isoformat()
                            
                            # 保存到executed目录
                            executed_filepath = os.path.join(executed_dir, filename)
                            with open(executed_filepath, 'w', encoding='utf-8') as f:
                                json.dump(signal_data, f, indent=2, ensure_ascii=False)
                            
                            # 删除原文件
                            os.remove(filepath)
                            deleted_from_file = True
                            logger.info(f"   File: ✅ Moved {filename} to executed/")
                        except:
                            # 如果标记失败，直接删除
                            os.remove(filepath)
                            deleted_from_file = True
                            logger.info(f"   File: ✅ Deleted {filename}")
                        break
                
                # 如果找不到精确匹配，尝试模糊匹配
                if not deleted_from_file:
                    files = [f for f in os.listdir(signal_dir) if f.endswith('.json')]
                    for filename in files:
                        filepath = os.path.join(signal_dir, filename)
                        try:
                            with open(filepath, 'r', encoding='utf-8') as f:
                                signal = json.load(f)
                                if signal.get('symbol') == symbol and signal.get('time') == time:
                                    # 移动到executed
                                    signal['status'] = 'executed'
                                    signal['executed_at'] = datetime.now().isoformat()
                                    executed_filepath = os.path.join(executed_dir, filename)
                                    with open(executed_filepath, 'w', encoding='utf-8') as f2:
                                        json.dump(signal, f2, indent=2, ensure_ascii=False)
                                    os.remove(filepath)
                                    deleted_from_file = True
                                    logger.info(f"   File: ✅ Moved {filename} to executed/ (fuzzy match)")
                                    break
                        except:
                            continue
                
                if not deleted_from_file:
                    logger.warning(f"   File: ⚠️ Signal file not found for {symbol} @ {time}")
        
        except Exception as file_err:
            logger.error(f"   File: ❌ Error processing signal file: {file_err}")
        
        # 返回结果
        success = deleted_from_memory or deleted_from_file or deleted_from_short_term
        
        logger.info(f"🗑️ Delete result: success={success}, memory={deleted_from_memory}, file={deleted_from_file}, short_term={deleted_from_short_term}")
        
        return jsonify({
            'success': success,
            'deleted_from_memory': deleted_from_memory,
            'deleted_from_file': deleted_from_file,
            'deleted_from_short_term': deleted_from_short_term,
            'message': f"Deleted {symbol} @ {time}" if success else f"Signal not found: {symbol} @ {time}"
        })
    except Exception as e:
        logger.error(f"❌ API /signals/delete error: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/analytics')
def api_analytics():
    """获取分析数据"""
    try:
        analytics = {
            'win_rate': 0.0,
            'total_trades': 0,
            'profitable_trades': 0,
            'total_pnl': 0.0,
            'sharpe_ratio': 0.0,
            'max_drawdown': 0.0,
            'recent_7_days': 0,
            'recent_30_days': 0
        }
        
        # 🔥 从decision_history.json读取历史交易数据（已平仓交易）
        decision_history_file = 'data/decision_history.json'
        if os.path.exists(decision_history_file):
            try:
                with open(decision_history_file, 'r', encoding='utf-8') as f:
                    decisions = json.load(f)
                    
                # 计算胜率统计（只统计已平仓交易）
                closed_trades = [d for d in decisions if d.get('status') == 'closed']
                total_trades = len(closed_trades)
                winning_trades = len([t for t in closed_trades if t.get('realized_pnl', 0) > 0])
                win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0.0
                
                # 计算已实现盈亏
                realized_pnl = sum(t.get('realized_pnl', 0) for t in closed_trades)
                
                # 更新analytics数据
                analytics['total_trades'] = total_trades
                analytics['profitable_trades'] = winning_trades
                analytics['win_rate'] = round(win_rate, 1)
                analytics['total_pnl'] = round(realized_pnl, 2)
                
            except Exception as file_err:
                logger.warning(f"读取decision_history.json失败: {file_err}")
        
        # 🔥 从decision_history.json统计最近7天/30天的交易数量（实际执行的交易）
        from datetime import timedelta
        now = datetime.now()
        recent_7_days = 0
        recent_30_days = 0
        
        if os.path.exists(decision_history_file):
            try:
                with open(decision_history_file, 'r', encoding='utf-8') as f:
                    decisions = json.load(f)
                    
                for decision in decisions:
                    if 'timestamp' in decision:
                        try:
                            decision_time = datetime.fromisoformat(decision['timestamp'].replace('Z', '+00:00'))
                            days_diff = (now - decision_time.replace(tzinfo=None)).days
                            
                            if days_diff <= 7:
                                recent_7_days += 1
                            if days_diff <= 30:
                                recent_30_days += 1
                        except Exception as parse_err:
                            logger.debug(f"解析决策时间失败: {parse_err}")
                            pass
            except Exception as history_err:
                logger.warning(f"读取decision_history.json失败: {history_err}")
        
        analytics['recent_7_days'] = recent_7_days
        analytics['recent_30_days'] = recent_30_days
        
        # 🔥🔥🔥 计算每个币种的详细统计
        symbol_stats = {}
        if os.path.exists(decision_history_file):
            try:
                with open(decision_history_file, 'r', encoding='utf-8') as f:
                    decisions = json.load(f)
                    
                # 按币种分组统计
                for decision in decisions:
                    if decision.get('status') != 'closed':
                        continue
                    
                    symbol = decision.get('symbol', 'UNKNOWN')
                    pnl = decision.get('realized_pnl', 0)
                    
                    if symbol not in symbol_stats:
                        symbol_stats[symbol] = {
                            'total_trades': 0,
                            'winning_trades': 0,
                            'losing_trades': 0,
                            'total_pnl': 0,
                            'win_rate': 0,
                            'avg_win': 0,
                            'avg_loss': 0,
                            'best_trade': 0,
                            'worst_trade': 0
                        }
                    
                    symbol_stats[symbol]['total_trades'] += 1
                    symbol_stats[symbol]['total_pnl'] += pnl
                    
                    if pnl > 0:
                        symbol_stats[symbol]['winning_trades'] += 1
                        if pnl > symbol_stats[symbol]['best_trade']:
                            symbol_stats[symbol]['best_trade'] = pnl
                    elif pnl < 0:
                        symbol_stats[symbol]['losing_trades'] += 1
                        if pnl < symbol_stats[symbol]['worst_trade']:
                            symbol_stats[symbol]['worst_trade'] = pnl
                
                # 计算每个币种的派生指标
                for symbol, stats in symbol_stats.items():
                    total = stats['total_trades']
                    if total > 0:
                        stats['win_rate'] = round((stats['winning_trades'] / total) * 100, 1)
                    
                    # 计算平均盈利和平均亏损
                    winning_pnls = [d.get('realized_pnl', 0) for d in decisions 
                                   if d.get('symbol') == symbol and d.get('status') == 'closed' and d.get('realized_pnl', 0) > 0]
                    losing_pnls = [d.get('realized_pnl', 0) for d in decisions 
                                  if d.get('symbol') == symbol and d.get('status') == 'closed' and d.get('realized_pnl', 0) < 0]
                    
                    if winning_pnls:
                        stats['avg_win'] = round(sum(winning_pnls) / len(winning_pnls), 2)
                    if losing_pnls:
                        stats['avg_loss'] = round(sum(losing_pnls) / len(losing_pnls), 2)
                    
                    # 四舍五入总盈亏
                    stats['total_pnl'] = round(stats['total_pnl'], 2)
                    stats['best_trade'] = round(stats['best_trade'], 2)
                    stats['worst_trade'] = round(stats['worst_trade'], 2)
                    
            except Exception as symbol_stats_err:
                logger.warning(f"计算币种统计失败: {symbol_stats_err}")
        
        # 🔥 返回前端期望的格式
        return jsonify({
            'status': 'success',
            'stats_7d': {
                'total_decisions': analytics['recent_7_days']
            },
            'stats_30d': {
                'total_decisions': analytics['recent_30_days']
            },
            'trading_stats': {
                'win_rate': analytics['win_rate'],
                'total_trades': analytics['total_trades'],
                'winning_trades': analytics['profitable_trades'],
                'losing_trades': analytics['total_trades'] - analytics['profitable_trades']
            },
            'realized_pnl': analytics['total_pnl'],
            'symbol_stats': symbol_stats,  # 🔥🔥🔥 新增：每个币种的详细统计
            'insights': []  # 预留给AI洞察功能
        })
    except Exception as e:
        logger.error(f"❌ API /analytics error: {e}")
        return jsonify({'status': 'error', 'error': str(e)}), 500


@app.route('/api/daily-chart/analyze/<symbol>', methods=['POST'])
def api_daily_chart_analyze(symbol):
    """触发日线图表分析"""
    try:
        if agent_system is None or 'DailyChartAnalystAgent' not in agent_system.agents:
            return jsonify({'status': 'error', 'error': 'DailyChartAnalystAgent not available'}), 500
        
        # 发送分析请求
        asyncio.run(agent_system.agents['DailyChartAnalystAgent'].send_message(
            'DailyChartAnalystAgent',
            MessageType.ANALYSIS_REQUEST,
            {'symbol': symbol},
            priority=MessagePriority.HIGH
        ))
        
        return jsonify({'status': 'success', 'message': f'Daily chart analysis requested for {symbol}'})
    except Exception as e:
        logger.error(f"❌ API /daily-chart/analyze error: {e}")
        return jsonify({'status': 'error', 'error': str(e)}), 500


@app.route('/api/daily-chart/<symbol>', methods=['GET'])
def api_daily_chart(symbol):
    """获取日线图表分析结果"""
    try:
        if agent_system is None or 'DailyChartAnalystAgent' not in agent_system.agents:
            return jsonify({'status': 'error', 'error': 'DailyChartAnalystAgent not available'}), 500
        
        daily_analyst = agent_system.agents['DailyChartAnalystAgent']
        analysis = daily_analyst.get_daily_analysis(symbol)
        chart = daily_analyst.get_daily_chart(symbol)
        
        if analysis is None:
            return jsonify({
                'status': 'pending',
                'message': 'Analysis not available yet. Please trigger analysis first.'
            })
        
        return jsonify({
            'status': 'success',
            'analysis': {
                'symbol': analysis.get('symbol'),
                'timestamp': analysis.get('timestamp'),
                'trend_analysis': analysis.get('trend_analysis', {}),
                'ai_analysis': analysis.get('ai_analysis', {}),
                'trading_filter': analysis.get('trading_filter', {}),
                'key_levels': analysis.get('key_levels', {}),
                'chart_image': chart  # Base64编码的图片
            }
        })
    except Exception as e:
        logger.error(f"❌ API /daily-chart error: {e}")
        return jsonify({'status': 'error', 'error': str(e)}), 500


# ==================== Main ====================

if __name__ == '__main__':
    # 🔥 启动时清理旧的信号文件（已移除，使用新的信号管理机制）
    # 旧的信号文件已经移到 signals/history/ 目录
    
    # 创建事件循环用于Agent系统
    loop = asyncio.new_event_loop()
    
    # 在后台线程启动Agent系统
    agent_thread = Thread(target=run_agent_system, args=(loop,), daemon=True)
    agent_thread.start()
    
    # 等待Agent系统初始化
    logger.info("⏳ Waiting for agent system to initialize...")
    import time
    time.sleep(5) 
    
    # 启动数据更新循环（在另一个线程）
    update_thread = Thread(target=update_latest_data_loop, daemon=True)
    update_thread.start()
    
    # 启动Flask
    logger.info("=" * 80)
    logger.info("🌐 Starting Web UI on http://localhost:5000")
    logger.info("=" * 80)
    
    try:
        app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
    except KeyboardInterrupt:
        logger.info("🛑 Shutting down...")
        if agent_system:
            loop.call_soon_threadsafe(loop.stop)
        sys.exit(0)
