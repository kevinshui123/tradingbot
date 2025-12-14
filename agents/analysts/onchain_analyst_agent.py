"""
OnChain Analyst Agent - 链上数据分析专家 (占位)

职责：
1. 监控交易所净流入流出
2. 追踪巨鲸钱包活动
3. 分析活跃地址和链上指标
4. 输出基本面健康度评分

⚠️ 注意：当前为占位实现，等待链上数据源接入
"""

import asyncio
from typing import Dict, Any
from loguru import logger

from agents.base_agent import BaseAgent, MessageType


class OnChainAnalystAgent(BaseAgent):
    """
    链上数据分析Agent (占位)
    
    ⚠️ 当前返回默认值，等待链上数据API接入（例如：
    - Glassnode API
    - CryptoQuant API  
    - Nansen API
    - 自建节点数据抓取
    """
    
    def __init__(self, agent_id: str = "OnChainAnalystAgent"):
        super().__init__(agent_id)
        self.update_interval = 60  # 链上数据更新较慢，60秒一次
        
        # 内部状态
        self.internal_state = {
            'latest_analysis': {},  # symbol -> analysis
            'enabled': False        # ⚠️ 当前禁用
        }
        
        logger.warning("⚠️ OnChain Analyst Agent initialized (PLACEHOLDER - NO DATA SOURCE)")
    
    async def start(self):
        """启动Agent"""
        await super().start()
        logger.warning(f"⚠️ {self.agent_id} started (DISABLED - waiting for onchain data source)")
    
    async def main_loop(self):
        """主循环：定期分析链上数据"""
        while self.running:
            try:
                await asyncio.sleep(self.update_interval)
                
                # ⚠️ 当前禁用，直接跳过
                if not self.internal_state['enabled']:
                    continue
                
                # TODO: 实现链上数据分析
                # 1. 获取交易所净流入流出
                # 2. 分析巨鲸钱包活动
                # 3. 计算活跃地址数
                # 4. 生成健康度评分
                
            except Exception as e:
                logger.error(f"Error in OnChainAnalyst main loop: {e}")
                await asyncio.sleep(1)
    
    def _analyze_onchain_data(self, symbol: str) -> Dict[str, Any]:
        """
        分析链上数据 (占位实现)
        
        ⚠️ 返回默认值，等待真实数据接入
        """
        return {
            'symbol': symbol,
            'score': 0,
            'recommendation': 'HOLD',
            'confidence': 0.0,
            'reasoning': '链上数据源暂未接入',
            'metrics': {
                'exchange_netflow': 0,      # 交易所净流入（BTC/ETH数量）
                'whale_movements': [],       # 巨鲸转账记录
                'active_addresses': 0,       # 活跃地址数
                'network_growth': 0.0,       # 网络增长率
                'holder_distribution': {}    # 持币分布
            },
            'health_score': 50,  # 基本面健康度（0-100）
            'status': 'disabled'
        }
    
    async def handle_message(self, message: Dict[str, Any]):
        """处理接收到的消息"""
        # ⚠️ 当前不处理任何消息
        pass


# 🔌 数据源接入指南
"""
推荐的链上数据API：

1. **Glassnode** (推荐)
   - 最专业的链上分析平台
   - 提供交易所余额、SOPR、MVRV等指标
   - API: https://docs.glassnode.com/api/

2. **CryptoQuant**
   - 专注于交易所数据
   - 提供实时净流入流出
   - API: https://docs.cryptoquant.com/

3. **Nansen**
   - 巨鲸追踪
   - 智能钱包标签
   - 需要订阅高级版

4. **自建节点**
   - 运行ETH/BTC全节点
   - 直接读取区块链数据
   - 成本高但数据最准确

接入步骤：
1. 选择数据源并获取API密钥
2. 在config.py中添加配置
3. 实现_fetch_onchain_data()方法
4. 设置self.internal_state['enabled'] = True
5. 启动Agent
"""

