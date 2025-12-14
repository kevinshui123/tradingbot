"""
配置管理模块
管理所有交易机器人的配置参数
"""
import os
from dotenv import load_dotenv
from typing import List, Dict

# 加载环境变量
load_dotenv()


class Config:
    """配置管理类"""
    
    # API配置（使用OKX公开API，全球可访问，更稳定）
    ICOINEX_API_KEY: str = os.getenv('ICOINEX_API_KEY', 'public')
    ICOINEX_API_SECRET: str = os.getenv('ICOINEX_API_SECRET', 'public')
    # 使用OKX公开API获取市场数据（免费，全球可访问，更稳定）
    ICOINEX_BASE_URL: str = os.getenv('ICOINEX_BASE_URL', 'https://www.okx.com')
    ICOINEX_WS_URL: str = os.getenv('ICOINEX_WS_URL', 'wss://ws.okx.com:8443/ws/v5/public')
    
    # AI配置（只使用DeepSeek）
    AI_API_KEY: str = os.getenv('DEEPSEEK_API_KEY', 'sk-NP92oOlZvmB7wRWoU2qpSxJYTs88etxFoV65OOBn0fomtXBQ')  # 用户提供的API密钥
    AI_MODEL: str = os.getenv('AI_MODEL', 'deepseek-v3.1')  # DeepSeek v3.1 模型（更快的响应速度）
    
    # CoinGlass API配置（用于深度订单簿数据）
    COINGLASS_API_KEY: str = os.getenv('COINGLASS_API_KEY', '')
    COINGLASS_BASE_URL: str = 'https://open-api-v4.coinglass.com/api'
    
    # 交易配置
    TRADING_PAIRS: List[str] = [
        # 主流币（市值前10）
        'BTC/USDT',   # Bitcoin - 市值第1
        'ETH/USDT',   # Ethereum - 市值第2
        'SOL/USDT',   # Solana - 市值第5
        'BNB/USDT',   # Binance Coin - 市值第4
        'XRP/USDT',   # Ripple - 市值第7
        
        # DeFi & Layer1（热门赛道）
        'AVAX/USDT',  # Avalanche - Layer1
        # 'MATIC/USDT', # ⚠️ Binance.US不支持
        'DOT/USDT',   # Polkadot - 跨链
        'LINK/USDT',  # Chainlink - 预言机
        'HBAR/USDT',  # Hedera - 企业级公链
        
        # 老牌主流 & Meme
        'LTC/USDT',   # Litecoin - 老牌
        'ADA/USDT',   # Cardano - 老牌Layer1
        'DOGE/USDT',  # Dogecoin - Meme龙头
        'TRUMP/USDT', # Trump Meme Coin - 热门Meme
        'UNI/USDT',   # Uniswap - DEX龙头
        
        # AI相关
        'WLD/USDT'    # Worldcoin - AI相关项目
        # 'ZEC/USDT',   # ⚠️ OKX不支持ZEC/USDT交易对
    ]  # 共15个币种
    
    # 🆕 监控币种配置（用户可在UI中选择，默认监控所有币种）
    MONITORED_PAIRS: List[str] = None  # None表示监控所有币种，否则只监控列表中的币种
    INITIAL_CAPITAL: float = float(os.getenv('INITIAL_CAPITAL', '10000'))
    PAPER_TRADING: bool = os.getenv('PAPER_TRADING', 'True').lower() == 'true'
    
    # 风控参数
    MAX_POSITION_SIZE: float = float(os.getenv('MAX_POSITION_SIZE', '0.3'))  # 单笔最大仓位 30%
    MAX_LEVERAGE: int = int(os.getenv('MAX_LEVERAGE', '20'))  # 最大杠杆 20x（动态调整：短期20x，中期15x，长期10x）
    DAILY_LOSS_LIMIT: float = float(os.getenv('DAILY_LOSS_LIMIT', '0.05'))  # 日亏损限制 5%
    MAX_DRAWDOWN: float = float(os.getenv('MAX_DRAWDOWN', '0.15'))  # 最大回撤 15%
    MIN_CONFIDENCE: float = float(os.getenv('MIN_CONFIDENCE', '0.01'))  # 最小置信度 1%（几乎不过滤，让AI自主判断）
    STOP_LOSS_PCT: float = float(os.getenv('STOP_LOSS_PCT', '0.03'))  # 默认止损 3%
    TAKE_PROFIT_PCT: float = float(os.getenv('TAKE_PROFIT_PCT', '0.06'))  # 默认止盈 6%
    
    # 交易控制
    ANALYSIS_INTERVAL: int = 5  # 分析间隔(秒) - 5秒（实时更新）固定值，不使用环境变量
    TRADE_COOLDOWN: int = int(os.getenv('TRADE_COOLDOWN', '0'))  # 🔥 交易冷却时间已禁用（设为0）
    MIN_ORDER_SIZE: float = float(os.getenv('MIN_ORDER_SIZE', '10'))  # 最小订单金额(USDT)
    
    # 🆕 日内交易系统配置（1-4小时超短线）
    INTRADAY_ENABLED: bool = True  # 是否启用日内交易系统
    INTRADAY_INTERVAL: int = 60  # 日内交易分析间隔(秒) - 1分钟
    INTRADAY_MIN_HOLDING: int = 60  # 最小持仓时间(分钟) - 1小时
    INTRADAY_MAX_HOLDING: int = 240  # 最大持仓时间(分钟) - 4小时
    
    # 🔥 短线策略配置（一键开关）
    SHORT_TERM_USE_QUANT_ANALYSIS: bool = os.getenv('USE_QUANT_ANALYSIS', 'False').lower() == 'true'  # 🔥 是否使用量化分析（False=直接使用AI输出，True=使用三层量化分析）
    SHORT_TERM_AI_MEMORY_ENABLED: bool = os.getenv('AI_MEMORY_ENABLED', 'True').lower() == 'true'  # 🔥 是否启用AI记忆功能
    SHORT_TERM_MEMORY_FILE: str = os.getenv('AI_MEMORY_FILE', 'data/ai_trend_memory.json')  # AI记忆文件路径
    SHORT_TERM_ENTRY_TOLERANCE_PCT: float = float(os.getenv('ENTRY_TOLERANCE_PCT', '0.5'))  # 入场价格容差（0.5%）
    
    # 技术指标参数
    RSI_PERIOD: int = int(os.getenv('RSI_PERIOD', '14'))
    MA_SHORT_PERIOD: int = int(os.getenv('MA_SHORT_PERIOD', '20'))
    MA_LONG_PERIOD: int = int(os.getenv('MA_LONG_PERIOD', '50'))
    MACD_FAST: int = int(os.getenv('MACD_FAST', '12'))
    MACD_SLOW: int = int(os.getenv('MACD_SLOW', '26'))
    MACD_SIGNAL: int = int(os.getenv('MACD_SIGNAL', '9'))
    
    # 日志配置
    LOG_LEVEL: str = os.getenv('LOG_LEVEL', 'INFO')
    LOG_TO_FILE: bool = os.getenv('LOG_TO_FILE', 'True').lower() == 'true'
    LOG_FILE_PATH: str = os.getenv('LOG_FILE_PATH', 'logs/trading_bot.log')
    
    # 通知配置（可选）
    ENABLE_NOTIFICATIONS: bool = os.getenv('ENABLE_NOTIFICATIONS', 'False').lower() == 'true'
    NOTIFICATION_WEBHOOK: str = os.getenv('NOTIFICATION_WEBHOOK', '')
    
    # 🔔 Telegram通知配置（增量功能，不影响原有系统）
    TELEGRAM_ENABLED: bool = os.getenv('TELEGRAM_ENABLED', 'True').lower() == 'true'  # 已启用 ✅
    TELEGRAM_BOT_TOKEN: str = os.getenv('TELEGRAM_BOT_TOKEN', '8399366735:AAHBDBEK_-ZlX_7no5DVSNFxsIk2Km1Qxp8')  # Telegram Bot Token ✅
    TELEGRAM_CHAT_ID: str = os.getenv('TELEGRAM_CHAT_ID', '-5099801452')  # Telegram群组Chat ID (trading) ✅
    TELEGRAM_MIN_CONFIDENCE: float = float(os.getenv('TELEGRAM_MIN_CONFIDENCE', '0.01'))  # 最低通知置信度 1% (UI上显示的信号都推送)
    TELEGRAM_NOTIFY_NEW_SIGNAL: bool = os.getenv('TELEGRAM_NOTIFY_NEW_SIGNAL', 'True').lower() == 'true'  # 新信号通知
    TELEGRAM_NOTIFY_POSITION_MANAGEMENT: bool = os.getenv('TELEGRAM_NOTIFY_POSITION_MANAGEMENT', 'True').lower() == 'true'  # 持仓管理通知
    TELEGRAM_NOTIFY_POSITION_ALERT: bool = os.getenv('TELEGRAM_NOTIFY_POSITION_ALERT', 'True').lower() == 'true'  # 持仓警报通知
    
    # API限流配置
    API_RATE_LIMIT: int = int(os.getenv('API_RATE_LIMIT', '60'))  # 每分钟请求限制
    WS_RECONNECT_DELAY: int = int(os.getenv('WS_RECONNECT_DELAY', '5'))  # WebSocket重连延迟(秒)
    
    @classmethod
    def validate(cls) -> Dict[str, bool]:
        """验证配置的有效性"""
        validations = {
            'market_data': True,  # 使用公开API，不需要验证
            'ai_key': bool(cls.AI_API_KEY),  # 只需要AI密钥
            'trading_pairs': len(cls.TRADING_PAIRS) > 0,
            'capital': cls.INITIAL_CAPITAL > 0,
            'risk_params': 0 < cls.MAX_POSITION_SIZE <= 1 and cls.MAX_LEVERAGE > 0,
            'intervals': cls.ANALYSIS_INTERVAL > 0 and cls.TRADE_COOLDOWN > 0
        }
        
        return validations
    
    @classmethod
    def display(cls) -> None:
        """显示当前配置（隐藏敏感信息）"""
        print("\n===== 交易机器人配置 =====")
        print(f"交易模式: {'模拟盘' if cls.PAPER_TRADING else '实盘'}")
        print(f"交易对: {', '.join(cls.TRADING_PAIRS)}")
        print(f"初始资金: ${cls.INITIAL_CAPITAL}")
        print(f"最大仓位: {cls.MAX_POSITION_SIZE * 100}%")
        print(f"最大杠杆: {cls.MAX_LEVERAGE}x")
        print(f"AI模型: {cls.AI_MODEL}")
        print(f"分析间隔: {cls.ANALYSIS_INTERVAL}秒")
        print("=========================\n")


# 导出配置实例
config = Config()
