"""
Order Book Analyst Agent

订单簿分析专家：
- 订单簿深度分析
- 买卖压力失衡度
- 巨鲸订单墙检测
- 流动性评分

完全重用现有的订单簿分析代码
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import asyncio
from typing import Dict, Any, Optional
from datetime import datetime

from agents.base_agent import BaseAgent, AgentMessage, MessageType, MessagePriority


class OrderBookAnalystAgent(BaseAgent):
    """
    订单簿分析Agent
    
    重用现有的订单簿分析逻辑
    """
    
    async def initialize(self):
        """初始化Agent"""
        self.logger.info("🔧 Initializing OrderBook Analyst Agent...")
        
        # 配置
        self.depth_levels = self.config.get('depth_levels', 50)
        self.whale_threshold = self.config.get('whale_threshold', 100)  # BTC等值
        
        # 注册消息处理器
        self.register_handler(
            MessageType.ANALYSIS_REQUEST,
            self._handle_analysis_request
        )
        
        self.register_handler(
            MessageType.DATA_UPDATE,
            self._handle_data_update
        )
        
        self.logger.info("✅ OrderBook Analyst Agent initialized")
    
    async def _handle_analysis_request(self, message: AgentMessage):
        """处理分析请求"""
        symbol = message.data.get('symbol')
        market_data = message.data.get('market_data')
        
        if not market_data:
            return None
        
        # 分析订单簿
        analysis = await self._analyze_orderbook(symbol, market_data)
        
        # 发送分析报告
        await self.send_message(
            message.data.get('reply_to', 'DebateCoordinatorAgent'),
            MessageType.ANALYSIS_REPORT,
            {
                'symbol': symbol,
                'analyst': 'orderbook',
                'score': analysis['score'],
                'confidence': analysis['confidence'],
                'buy_pressure': analysis['buy_pressure'],
                'sell_pressure': analysis['sell_pressure'],
                'imbalance': analysis['imbalance'],
                'liquidity_rating': analysis['liquidity_rating'],
                'whale_orders': analysis['whale_orders'],
                'recommendation': analysis['recommendation'],
                'reasoning': analysis['reasoning'],
            },
            priority=MessagePriority.HIGH,
            reply_to=message.message_id
        )
        
        self.logger.info(
            f"✅ {symbol} orderbook analysis: score={analysis['score']}, "
            f"imbalance={analysis['imbalance']:.1f}"
        )
    
    async def _handle_data_update(self, message: AgentMessage):
        """
        处理数据更新（主动分析订单簿）
        
        🔥 在完整协作架构中，收到数据后立即分析并发送报告
        """
        symbol = message.data.get('symbol')
        market_data = message.data.get('market_data')
        
        if not symbol or not market_data:
            return None
        
        # 🔥🔥🔥 核心修改：检查是否有持仓，有则跳过分析
        import json
        import os
        try:
            positions_file = 'data/positions.json'
            if os.path.exists(positions_file):
                with open(positions_file, 'r', encoding='utf-8') as f:
                    positions = json.load(f)
                    # 检查是否有这个币的持仓
                    if any(pos.get('symbol') == symbol for pos in positions):
                        self.logger.info(f"🔒 [OrderBook] {symbol} has position - SKIPPING ANALYSIS")
                        return None
        except Exception as pos_err:
            self.logger.debug(f"Position check error: {pos_err}")
        
        self.logger.info(f"📊 [OrderBook] Analyzing {symbol}...")
        
        # 🔥 主动分析订单簿
        analysis = await self._analyze_orderbook(symbol, market_data)
        
        # 🔥 输出订单簿分析结果
        self.logger.info(f"   买卖压力: {analysis['buy_pressure']:.1f}% / {analysis['sell_pressure']:.1f}%")
        self.logger.info(f"   失衡度: {analysis['imbalance']:.1f}% | 流动性: {analysis['liquidity_rating']}")
        self.logger.info(f"   建议: {analysis['recommendation']} | 评分: {analysis['score']}")
        if analysis['whale_orders']:
            self.logger.info(f"   🐋 检测到 {len(analysis['whale_orders'])} 个巨鲸订单")
        
        # 🔄 将订单簿分析写入 supervisor.shared_state，供研究层读取
        try:
            if hasattr(self, 'supervisor') and hasattr(self.supervisor, 'shared_state'):
                if 'orderbook_analysis' not in self.supervisor.shared_state:
                    self.supervisor.shared_state['orderbook_analysis'] = {}
                analysis_for_shared = dict(analysis)
                analysis_for_shared['timestamp'] = datetime.now().isoformat()
                self.supervisor.shared_state['orderbook_analysis'][symbol] = analysis_for_shared
        except Exception as e:
            self.logger.debug(f"orderbook_analysis shared_state update failed: {e}")
        
        # 🔥 发送分析报告给DebateCoordinatorAgent
        await self.send_message(
            'DebateCoordinatorAgent',
            MessageType.ANALYSIS_REPORT,
            {
                'symbol': symbol,
                'analyst': 'orderbook',
                'score': analysis['score'],
                'confidence': analysis['confidence'],
                'buy_pressure': analysis['buy_pressure'],
                'sell_pressure': analysis['sell_pressure'],
                'imbalance': analysis['imbalance'],
                'liquidity_rating': analysis['liquidity_rating'],
                'whale_orders': analysis['whale_orders'],
                'recommendation': analysis['recommendation'],
                'reasoning': analysis['reasoning'],
                'timestamp': datetime.now().isoformat()
            },
            priority=MessagePriority.HIGH
        )
        
        self.logger.info(
            f"✅ {symbol} orderbook analysis complete and sent to DebateCoordinator"
        )
        
        return None
    
    async def _analyze_orderbook(self, symbol: str, market_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        分析订单簿
        
        重用现有的_analyze_liquidity逻辑
        """
        orderbook = market_data.get('orderbook', {})
        
        # 🔥 修复：data_collector返回的orderbook没有'status'字段，直接检查是否为空
        if not orderbook:
            return {
                'score': 0,
                'confidence': 0.0,
                'buy_pressure': 50.0,
                'sell_pressure': 50.0,
                'imbalance': 0.0,
                'liquidity_rating': 'unknown',
                'whale_orders': [],
                'recommendation': 'HOLD',
                'reasoning': '订单簿数据不可用'
            }
        
        # 提取订单簿数据
        bids = orderbook.get('bids', [])
        asks = orderbook.get('asks', [])
        
        if not bids or not asks:
            return {
                'score': 0,
                'confidence': 0.0,
                'buy_pressure': 50,
                'sell_pressure': 50,
                'imbalance': 0,
                'liquidity_rating': 'low',
                'whale_orders': [],
                'recommendation': 'HOLD',
                'reasoning': '订单簿为空'
            }
        
        # 计算买卖压力
        bid_volume = sum(float(bid[1]) for bid in bids[:self.depth_levels])
        ask_volume = sum(float(ask[1]) for ask in asks[:self.depth_levels])
        total_volume = bid_volume + ask_volume
        
        if total_volume == 0:
            buy_pressure = 50
            sell_pressure = 50
        else:
            buy_pressure = (bid_volume / total_volume) * 100
            sell_pressure = (ask_volume / total_volume) * 100
        
        # 计算失衡度
        if ask_volume > 0:
            imbalance = ((bid_volume - ask_volume) / ask_volume) * 100
        else:
            imbalance = 100.0 if bid_volume > 0 else 0.0
        
        # 检测巨鲸订单
        whale_orders = self._detect_whale_orders(bids, asks, market_data)
        
        # 流动性评级
        if bid_volume + ask_volume > 1000:  # 根据实际情况调整
            liquidity_rating = 'high'
        elif bid_volume + ask_volume > 100:
            liquidity_rating = 'medium'
        else:
            liquidity_rating = 'low'
        
        # 计算评分
        score = self._calculate_orderbook_score(
            buy_pressure, sell_pressure, imbalance, whale_orders
        )
        
        # 生成建议
        recommendation = self._generate_recommendation(score, imbalance, liquidity_rating)
        
        # 生成理由
        reasoning = self._generate_reasoning(
            buy_pressure, sell_pressure, imbalance, whale_orders, liquidity_rating
        )
        
        # 置信度
        confidence = min(liquidity_rating == 'high', 0.8) if liquidity_rating != 'low' else 0.4
        
        return {
            'score': score,
            'confidence': confidence,
            'buy_pressure': round(buy_pressure, 1),
            'sell_pressure': round(sell_pressure, 1),
            'imbalance': round(imbalance, 1),
            'liquidity_rating': liquidity_rating,
            'whale_orders': whale_orders,
            'recommendation': recommendation,
            'reasoning': reasoning,
        }
    
    def _detect_whale_orders(
        self, 
        bids: list, 
        asks: list, 
        market_data: Dict
    ) -> list:
        """检测巨鲸订单"""
        whale_orders = []
        current_price = market_data.get('price', {}).get('current', 0)
        
        if current_price == 0:
            return whale_orders
        
        # 检查买单
        for bid in bids[:20]:  # 检查前20档
            price = float(bid[0])
            volume = float(bid[1])
            value_btc = volume * price / 50000  # 粗略估算BTC等值
            
            if value_btc > self.whale_threshold:
                whale_orders.append({
                    'type': 'bid',
                    'price': price,
                    'volume': volume,
                    'value_btc': value_btc,
                    'distance_pct': ((price - current_price) / current_price) * 100
                })
        
        # 检查卖单
        for ask in asks[:20]:
            price = float(ask[0])
            volume = float(ask[1])
            value_btc = volume * price / 50000
            
            if value_btc > self.whale_threshold:
                whale_orders.append({
                    'type': 'ask',
                    'price': price,
                    'volume': volume,
                    'value_btc': value_btc,
                    'distance_pct': ((price - current_price) / current_price) * 100
                })
        
        return whale_orders
    
    def _calculate_orderbook_score(
        self, 
        buy_pressure: float, 
        sell_pressure: float, 
        imbalance: float,
        whale_orders: list
    ) -> int:
        """
        计算订单簿评分
        
        Returns:
            int: -100到+100
        """
        # 基础分数（基于失衡度）
        score = imbalance  # -100到+100
        
        # 巨鲸订单影响
        for whale in whale_orders:
            if whale['type'] == 'bid' and abs(whale['distance_pct']) < 2:
                score += 10  # 接近当前价的大买单是支撑
            elif whale['type'] == 'ask' and abs(whale['distance_pct']) < 2:
                score -= 10  # 接近当前价的大卖单是压力
        
        # 限制范围
        return int(max(min(score, 100), -100))
    
    def _generate_recommendation(
        self, 
        score: int, 
        imbalance: float,
        liquidity_rating: str
    ) -> str:
        """生成建议"""
        if liquidity_rating == 'low':
            return 'HOLD'  # 流动性低不建议交易
        
        threshold = self.config.get('recommendation_threshold', 30)
        
        if score > threshold:
            return 'BUY'
        elif score < -threshold:
            return 'SELL'
        else:
            return 'HOLD'
    
    def _generate_reasoning(
        self,
        buy_pressure: float,
        sell_pressure: float,
        imbalance: float,
        whale_orders: list,
        liquidity_rating: str
    ) -> str:
        """生成分析理由"""
        reasons = []
        
        # 买卖压力
        if buy_pressure > 60:
            reasons.append(f"买盘压力强劲({buy_pressure:.1f}%)")
        elif sell_pressure > 60:
            reasons.append(f"卖盘压力强劲({sell_pressure:.1f}%)")
        else:
            reasons.append("买卖压力均衡")
        
        # 失衡度
        if abs(imbalance) > 30:
            direction = "买方" if imbalance > 0 else "卖方"
            reasons.append(f"订单簿失衡度{abs(imbalance):.1f}%，偏向{direction}")
        
        # 巨鲸订单
        if whale_orders:
            bid_whales = sum(1 for w in whale_orders if w['type'] == 'bid')
            ask_whales = sum(1 for w in whale_orders if w['type'] == 'ask')
            reasons.append(f"检测到巨鲸订单：{bid_whales}个买单, {ask_whales}个卖单")
        
        # 流动性
        reasons.append(f"流动性: {liquidity_rating}")
        
        return "; ".join(reasons) if reasons else "订单簿数据正常"

