"""
数据采集器模块
整合多数据源，计算技术指标，获取市场情绪
"""
import asyncio
import aiohttp
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional
from datetime import datetime, timedelta
import talib
from loguru import logger
import json
from tenacity import retry, stop_after_attempt, wait_exponential

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import config
from src.okx_adapter import OKXAdapter
from src.advanced_indicators import AdvancedIndicators
from src.smart_money_analyzer import SmartMoneyAnalyzer  # 🔥 新增：Smart Money Concepts分析器
from src.tradingview_compatible_indicators import TradingViewCompatibleIndicators  # 🔥 新增：TradingView兼容技术指标


class DataCollector:
    """数据采集器"""
    
    def __init__(self, adapter: OKXAdapter):
        """
        初始化数据采集器
        
        Args:
            adapter: OKX API适配器
        """
        self.adapter = adapter
        self.cache = {}  # 数据缓存
        self.cache_ttl = 30  # 缓存生存时间（秒）
        self.smc_analyzer = SmartMoneyAnalyzer()  # 🔥 新增：Smart Money Concepts分析器
        self._include_1m_data = False  # 🔥 超短线：是否包含1m数据（默认关闭）
        logger.info("Data collector initialized with SMC analyzer")
    
    def enable_short_term_mode(self, enabled: bool = True):
        """
        启用/禁用超短线模式（包含1m数据）
        
        Args:
            enabled: 是否启用
        """
        self._include_1m_data = enabled
        if enabled:
            logger.info("🔥 超短线模式已启用：将收集1m数据")
        else:
            logger.info("⚪ 超短线模式已禁用：不收集1m数据")
    
    def _is_cache_valid(self, key: str) -> bool:
        """检查缓存是否有效"""
        if key not in self.cache:
            return False
        
        cached_data = self.cache[key]
        if 'timestamp' not in cached_data:
            return False
        
        # 检查缓存是否过期
        cache_age = datetime.now() - cached_data['timestamp']
        return cache_age.total_seconds() < self.cache_ttl
    
    def _get_from_cache(self, key: str) -> Optional[Any]:
        """从缓存获取数据"""
        if self._is_cache_valid(key):
            return self.cache[key]['data']
        return None
    
    def _save_to_cache(self, key: str, data: Any) -> None:
        """保存数据到缓存"""
        self.cache[key] = {
            'data': data,
            'timestamp': datetime.now()
        }
    
    async def collect_market_data(self, symbol: str) -> Dict[str, Any]:
        """
        采集指定交易对的所有市场数据
        
        Args:
            symbol: 交易对（如 'BTC/USDT'）
            
        Returns:
            综合市场数据
        """
        # 🔥 临时禁用缓存，强制实时获取
        # cache_key = f"market_data_{symbol}"
        # cached_data = self._get_from_cache(cache_key)
        # if cached_data:
        #     logger.debug(f"使用缓存数据: {cache_key}")
        #     return cached_data
        
        logger.info(f"Collecting market data for {symbol}")
        
        # 第一阶段：获取基础数据（需要current_price）
        price_data = await self._get_price_data(symbol)
        current_price = price_data.get('current', 0)
        
        # 第二阶段：并行采集所有数据（包括Delta分析）
        tasks = [
            self._get_orderbook_data(symbol),
            self._get_technical_indicators(symbol),
            self._get_market_sentiment(),
            self._get_futures_data(symbol),  # 期货市场数据（资金费率、持仓量、清算）
            self._get_multi_timeframe_klines(symbol),  # 多时间周期K线数据
            self._analyze_delta(symbol, current_price)  # 🔥 新增：Delta订单流分析
        ]
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # 处理结果
        orderbook_data = results[0] if not isinstance(results[0], Exception) else {}
        technical_data = results[1] if not isinstance(results[1], Exception) else {}
        sentiment_data = results[2] if not isinstance(results[2], Exception) else {}
        futures_data = results[3] if not isinstance(results[3], Exception) else {}
        multi_timeframe_data = results[4] if not isinstance(results[4], Exception) else {}
        delta_analysis = results[5] if not isinstance(results[5], Exception) else {}
        
        # 组合数据
        market_data = {
            'symbol': symbol,
            'timestamp': datetime.now().isoformat(),
            'price': price_data,
            'orderbook': orderbook_data,
            'technical': technical_data,
            'indicators': technical_data,  # 🔥🔥🔥 关键修复：indicators在顶层，供MarketStateAnalyzer使用
            'sentiment': sentiment_data,
            'futures': futures_data,  # 期货市场数据
            'multi_timeframe_data': multi_timeframe_data,  # 🔥🔥🔥 关键修复：multi_timeframe_data在顶层
            'multi_timeframe': multi_timeframe_data,  # 🔥 多时间周期K线数据（兼容旧代码）
            'klines': technical_data.get('klines', []),  # 兼容旧代码：1小时K线数据
            'delta_analysis': delta_analysis  # 🔥 新增：订单流Delta分析
        }
        
        # 🔥 新增：执行完整的Smart Money Concepts分析
        try:
            logger.info(f"🔍 开始执行SMC完整分析: {symbol}")
            smc_analysis = await self.smc_analyzer.analyze_all(
                symbol=symbol,
                multi_tf_data=multi_timeframe_data,
                orderbook_data=orderbook_data
            )
            market_data['smc_analysis'] = smc_analysis
            # 🔥 日志已移至smart_money_analyzer.py，避免重复输出
        except Exception as smc_error:
            logger.error(f"❌ SMC分析失败 {symbol}: {smc_error}")
            import traceback
            logger.error(traceback.format_exc())
            market_data['smc_analysis'] = {
                'error': str(smc_error),
                'structures': {},
                'order_blocks': {'bullish': [], 'bearish': []},
                'fvgs': {'s_grade': {'bullish': [], 'bearish': []}, 'a_grade': {'bullish': [], 'bearish': []}, 'b_grade': {'bullish': [], 'bearish': []}},
                'liquidity': {'buy_side': [], 'sell_side': [], 'sweeps_detected': []},
                'premium_discount': {'current_position': 'unknown', 'current_level': 50.0}
            }
        
        # 🔥🔥🔥 新增：计算多时间周期技术指标（实时）
        technical_indicators = {}
        timeframes = ['1m', '5m', '15m', '30m', '1h', '2h', '4h', '1d']  # 支持所有时间周期
        
        for tf in timeframes:
            try:
                # 从multi_timeframe_data获取K线数据
                klines_list = multi_timeframe_data.get(tf, [])
                
                # 如果没有数据，尝试从adapter获取（需要足够的数据，至少200根）
                if not klines_list or len(klines_list) < 50:
                    # 尝试获取更多K线数据
                    klines_df = await self.adapter.get_klines(symbol, tf, 200)
                    if klines_df is not None and len(klines_df) >= 50:
                        # 转换为DataFrame（如果还不是）
                        if isinstance(klines_df, pd.DataFrame):
                            pass  # 已经是DataFrame
                        else:
                            klines_df = pd.DataFrame(klines_df, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
                    else:
                        logger.debug(f"⚠️ {symbol} {tf} K线数据不足（{len(klines_df) if klines_df is not None else 0}根），跳过技术指标计算")
                        continue
                else:
                    # 将列表转换为DataFrame
                    klines_df = pd.DataFrame(klines_list, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
                
                # 确保数据类型正确
                for col in ['open', 'high', 'low', 'close', 'volume']:
                    if col in klines_df.columns:
                        klines_df[col] = pd.to_numeric(klines_df[col], errors='coerce')
                
                # 计算技术指标
                indicators = TradingViewCompatibleIndicators.calculate_all_indicators(
                    klines_df,
                    timeframe=tf,
                    current_price=current_price
                )
                
                if indicators:
                    technical_indicators[tf] = indicators
                    logger.debug(f"✅ {symbol} {tf} 技术指标计算完成")
            except Exception as e:
                logger.warning(f"⚠️ {symbol} {tf} 技术指标计算失败: {e}")
                import traceback
                logger.debug(traceback.format_exc())
        
        # 🔥 输出技术指标分析结论
        if technical_indicators:
            logger.info(f"📊 {symbol} 技术指标分析结论：")
            
            # 入场时机技术指标（1m, 5m）
            entry_timeframes = ['1m', '5m']
            entry_summary = []
            for tf in entry_timeframes:
                if tf in technical_indicators:
                    summary = technical_indicators[tf].get('summary', {})
                    overall_signal = summary.get('overall_signal', 'neutral')
                    trend_strength = summary.get('trend_strength', 0.5)
                    overall = summary.get('overall', {})
                    entry_summary.append(f"{tf.upper()}: {overall_signal} (强度{trend_strength:.2f}, 买入{overall.get('buy', 0)}/中立{overall.get('neutral', 0)}/卖出{overall.get('sell', 0)})")
            if entry_summary:
                logger.info(f"   📊 入场时机: {', '.join(entry_summary)}")
            
            # 做单趋势技术指标（15m, 1h）
            trend_timeframes = ['15m', '1h']
            trend_summary = []
            for tf in trend_timeframes:
                if tf in technical_indicators:
                    summary = technical_indicators[tf].get('summary', {})
                    overall_signal = summary.get('overall_signal', 'neutral')
                    trend_strength = summary.get('trend_strength', 0.5)
                    overall = summary.get('overall', {})
                    trend_summary.append(f"{tf.upper()}: {overall_signal} (强度{trend_strength:.2f}, 买入{overall.get('buy', 0)}/中立{overall.get('neutral', 0)}/卖出{overall.get('sell', 0)})")
            if trend_summary:
                logger.info(f"   📈 做单趋势: {', '.join(trend_summary)}")
            
            # 背景技术指标（4h, 1d）
            background_timeframes = ['4h', '1d']
            background_summary = []
            for tf in background_timeframes:
                if tf in technical_indicators:
                    summary = technical_indicators[tf].get('summary', {})
                    overall_signal = summary.get('overall_signal', 'neutral')
                    trend_strength = summary.get('trend_strength', 0.5)
                    overall = summary.get('overall', {})
                    background_summary.append(f"{tf.upper()}: {overall_signal} (强度{trend_strength:.2f}, 买入{overall.get('buy', 0)}/中立{overall.get('neutral', 0)}/卖出{overall.get('sell', 0)})")
            if background_summary:
                logger.info(f"   🌐 背景趋势: {', '.join(background_summary)}")
        
        # 添加到market_data
        market_data['technical_indicators'] = technical_indicators
        
        # 🔥 临时禁用缓存保存
        # self._save_to_cache(cache_key, market_data)
        
        logger.info(f"Completed collecting data for {symbol} (with SMC analysis and technical indicators)")
        return market_data
    
    async def _get_price_data(self, symbol: str) -> Dict[str, Any]:
        """获取价格数据"""
        try:
            # 使用 OKX adapter 获取价格数据
            ticker = await self.adapter.get_ticker(symbol)
            
            # 🔥 OKX 返回的 priceChangePercent 是百分比数值（如 2.5 表示 2.5%）
            # 为了统一格式，我们将其转换为小数格式（0.025 表示 2.5%）
            # 这样所有下游模块（AI分析器等）在使用时乘以100即可得到正确的百分比显示
            raw_change_pct = float(ticker.get('priceChangePercent', ticker.get('change', 0)))
            normalized_change_24h = raw_change_pct / 100.0  # 转换为小数格式
            
            price_data = {
                'current': float(ticker.get('lastPrice', ticker.get('last', 0))),
                'volume_24h': float(ticker.get('volume_24h', ticker.get('vol24h', 0))),
                'change_24h': normalized_change_24h,  # 🔥 统一为小数格式
                'high_24h': float(ticker.get('highPrice', ticker.get('high', 0))),
                'low_24h': float(ticker.get('lowPrice', ticker.get('low', 0)))
            }
            
            # 🔥 添加详细的价格日志（包含格式转换信息）
            logger.info(f"📊 实时价格 | {symbol} = ${price_data['current']:.10f} | 24h变化: {raw_change_pct:+.2f}% -> {normalized_change_24h:+.4f} (小数) | 时间: {datetime.now().strftime('%H:%M:%S')}")
            
            return price_data
        except Exception as e:
            logger.error(f"获取价格失败: {e}")
            return {
                'current': 0,
                'volume_24h': 0,
                'change_24h': 0,
                'high_24h': 0,
                'low_24h': 0
            }
    
    async def _get_orderbook_data(self, symbol: str) -> Dict[str, Any]:
        """获取订单簿数据"""
        try:
            # 🔥 增加订单簿深度到400档（OKX最大支持），提供更全面的流动性分析
            logger.info(f"📊 [OrderBook] Fetching 400-depth orderbook for {symbol}...")
            orderbook = await self.adapter.get_orderbook(symbol, limit=400)
            
            # 🔥 日志检查
            logger.info(f"📊 [OrderBook] {symbol} - bids={len(orderbook.get('bids', []))}, asks={len(orderbook.get('asks', []))}")
            
            # 计算订单簿指标
            bids = orderbook['bids']
            asks = orderbook['asks']
            
            if not bids or not asks:
                logger.error(f"❌ [OrderBook] {symbol} - Empty bids or asks!")
                raise Exception(f"Empty orderbook data")
            
            # 🔥 计算买卖压力 - 使用前50档（原来只用10档）
            bid_volume = sum(bid[1] for bid in bids[:50])
            ask_volume = sum(ask[1] for ask in asks[:50])  # 🔥 修复typo
            bid_ask_ratio = bid_volume / ask_volume if ask_volume > 0 else 1
            
            logger.info(f"📊 [OrderBook] {symbol} - bid_volume_50={bid_volume:.2f}, ask_volume_50={ask_volume:.2f}, ratio={bid_ask_ratio:.2f}")
            
            # 计算价差
            if bids and asks:
                best_bid = bids[0][0]
                best_ask = asks[0][0]
                spread = (best_ask - best_bid) / best_bid * 100
            else:
                spread = 0
            
            # 计算深度（5%价格范围内的订单量）
            depth_5_percent = self._calculate_depth(bids, asks, 0.05)
            
            # 🔥 新增：计算更多深度档位的压力
            bid_volume_100 = sum(bid[1] for bid in bids[:100]) if len(bids) >= 100 else bid_volume
            ask_volume_100 = sum(ask[1] for ask in asks[:100]) if len(asks) >= 100 else ask_volume
            bid_volume_200 = sum(bid[1] for bid in bids[:200]) if len(bids) >= 200 else bid_volume_100
            ask_volume_200 = sum(ask[1] for ask in asks[:200]) if len(asks) >= 200 else ask_volume_100
            
            # 🔥 深度分析：识别大额订单墙、成交量分布、关键价位
            depth_analysis = self._analyze_orderbook_depth(bids, asks, best_bid)
            
            return {
                'bid_ask_ratio': bid_ask_ratio,
                'spread_percent': spread,
                'depth_5_percent': depth_5_percent,
                'best_bid': bids[0][0] if bids else 0,
                'best_ask': asks[0][0] if asks else 0,
                'bid_volume_10': sum(bid[1] for bid in bids[:10]),  # 前10档（快速参考）
                'ask_volume_10': sum(ask[1] for ask in asks[:10]),  # 前10档（快速参考）
                'bid_volume_50': bid_volume,  # 前50档（主要分析）
                'ask_volume_50': ask_volume,  # 前50档（主要分析）
                'bid_volume_100': bid_volume_100,  # 前100档（深度分析）
                'ask_volume_100': ask_volume_100,  # 前100档（深度分析）
                'bid_volume_200': bid_volume_200,  # 前200档（完整深度）
                'ask_volume_200': ask_volume_200,  # 前200档（完整深度）
                'total_depth': len(bids) + len(asks),  # 总深度档位数
                # 🔥 重要：添加原始bids/asks数据供AI深度分析使用
                'bids': bids,
                'asks': asks,
                # 🔥 深度分析结果
                'depth_analysis': depth_analysis
            }
        except Exception as e:
            logger.error(f"多源订单簿失败，使用adapter: {e}")
            try:
                # 🔥 备用方案也增加深度到400档（OKX最大支持）
                orderbook = await self.adapter.get_orderbook(symbol, limit=400)
                bids = orderbook.get('bids', [])
                asks = orderbook.get('asks', [])
                
                # 🔥 备用方案也使用更多档位计算
                bid_volume_10 = sum(bid[1] for bid in bids[:10]) if bids else 0
                ask_volume_10 = sum(ask[1] for ask in asks[:10]) if asks else 0
                bid_volume_50 = sum(bid[1] for bid in bids[:50]) if bids else 0
                ask_volume_50 = sum(ask[1] for ask in asks[:50]) if asks else 0
                bid_volume_100 = sum(bid[1] for bid in bids[:100]) if bids else 0
                ask_volume_100 = sum(ask[1] for ask in asks[:100]) if asks else 0
                bid_volume_200 = sum(bid[1] for bid in bids[:200]) if bids else 0
                ask_volume_200 = sum(ask[1] for ask in asks[:200]) if asks else 0
                
                bid_ask_ratio = bid_volume_50 / ask_volume_50 if ask_volume_50 > 0 else 1
                
                if bids and asks:
                    spread = (asks[0][0] - bids[0][0]) / bids[0][0] * 100
                    best_bid = bids[0][0]
                else:
                    spread = 0
                    best_bid = 0
                
                # 🔥 深度分析（备用方案）
                depth_analysis = self._analyze_orderbook_depth(bids, asks, best_bid) if bids and asks and best_bid > 0 else {'status': 'error'}
                
                return {
                    'bid_ask_ratio': bid_ask_ratio,
                    'spread_percent': spread,
                    'depth_5_percent': self._calculate_depth(bids, asks, 0.05),
                    'bid_volume_10': bid_volume_10,
                    'ask_volume_10': ask_volume_10,
                    'bid_volume_50': bid_volume_50,
                    'ask_volume_50': ask_volume_50,
                    'bid_volume_100': bid_volume_100,
                    'ask_volume_100': ask_volume_100,
                    'bid_volume_200': bid_volume_200,
                    'ask_volume_200': ask_volume_200,
                    'best_bid': best_bid,
                    'best_ask': asks[0][0] if asks else 0,
                    'total_depth': len(bids) + len(asks),
                    # 🔥 重要：添加原始bids/asks数据供AI深度分析使用（备用方案）
                    'bids': bids,
                    'asks': asks,
                    # 🔥 深度分析结果
                    'depth_analysis': depth_analysis
                }
            except Exception as e2:
                logger.error(f"所有订单簿源失败: {e2}")
                return {
                    'bid_ask_ratio': 1,
                    'spread_percent': 0,
                    'depth_5_percent': {'bid_depth': 0, 'ask_depth': 0},
                    'bid_volume_10': 0,
                    'ask_volume_10': 0,
                    'bid_volume_50': 0,
                    'ask_volume_50': 0,
                    'bid_volume_100': 0,
                    'ask_volume_100': 0,
                    'best_bid': 0,
                    'best_ask': 0,
                    'total_depth': 0,
                    # 🔥 重要：即使失败也返回空列表，保持数据结构一致性
                    'bids': [],
                    'asks': []
                }
    
    def _calculate_depth(self, bids: List, asks: List, percent: float) -> Dict[str, float]:
        """计算指定百分比的深度"""
        if not bids or not asks:
            return {'bid_depth': 0, 'ask_depth': 0}
        
        mid_price = (bids[0][0] + asks[0][0]) / 2
        target_bid_price = mid_price * (1 - percent)
        target_ask_price = mid_price * (1 + percent)
        
        bid_depth = 0
        for price, amount in bids:
            if price >= target_bid_price:
                bid_depth += amount
            else:
                break
        
        ask_depth = 0
        for price, amount in asks:
            if price <= target_ask_price:
                ask_depth += amount
            else:
                break
        
        return {
            'bid_depth': bid_depth,
            'ask_depth': ask_depth
        }
    
    def _analyze_orderbook_depth(self, bids: List, asks: List, current_price: float) -> Dict[str, Any]:
        """
        深度分析订单簿，识别关键价位和大额订单墙
        
        功能：
        1. 识别大额订单墙（Whale Walls）
        2. 计算成交量分布（Volume Profile）
        3. 识别关键支撑/阻力位
        4. 检测流动性陷阱
        """
        try:
            if not bids or not asks or current_price <= 0:
                return {'status': 'error', 'message': 'Invalid orderbook data'}
            
            # 1. 识别大额订单墙（单笔订单量超过平均值3倍）
            all_volumes = [bid[1] for bid in bids[:100]] + [ask[1] for ask in asks[:100]]
            avg_volume = sum(all_volumes) / len(all_volumes) if all_volumes else 0
            large_order_threshold = avg_volume * 3  # 3倍平均值算大单
            
            # 买单墙（支撑）
            bid_walls = []
            for price, volume in bids[:100]:
                if volume >= large_order_threshold:
                    distance_pct = (current_price - price) / current_price * 100
                    bid_walls.append({
                        'price': price,
                        'volume': volume,
                        'distance_pct': distance_pct,
                        'size_ratio': volume / avg_volume if avg_volume > 0 else 0
                    })
            
            # 卖单墙（阻力）
            ask_walls = []
            for price, volume in asks[:100]:
                if volume >= large_order_threshold:
                    distance_pct = (price - current_price) / current_price * 100
                    ask_walls.append({
                        'price': price,
                        'volume': volume,
                        'distance_pct': distance_pct,
                        'size_ratio': volume / avg_volume if avg_volume > 0 else 0
                    })
            
            # 2. 成交量分布分析（Volume Profile）- 找出成交量最密集的价位
            # 将价格分为50个区间
            all_prices = [bid[0] for bid in bids[:200]] + [ask[0] for ask in asks[:200]]
            if all_prices:
                min_price = min(all_prices)
                max_price = max(all_prices)
                price_range = max_price - min_price
                
                if price_range > 0:
                    bin_size = price_range / 50
                    volume_profile = {}
                    
                    # 统计每个价格区间的成交量
                    for price, volume in bids[:200] + asks[:200]:
                        bin_index = int((price - min_price) / bin_size)
                        volume_profile[bin_index] = volume_profile.get(bin_index, 0) + volume
                    
                    # 找出最大成交量区间（POC - Point of Control）
                    if volume_profile:
                        poc_bin = max(volume_profile, key=volume_profile.get)
                        poc_price = min_price + (poc_bin + 0.5) * bin_size
                        poc_volume = volume_profile[poc_bin]
                        poc_distance_pct = (poc_price - current_price) / current_price * 100
                    else:
                        poc_price = current_price
                        poc_volume = 0
                        poc_distance_pct = 0
                else:
                    poc_price = current_price
                    poc_volume = 0
                    poc_distance_pct = 0
            else:
                poc_price = current_price
                poc_volume = 0
                poc_distance_pct = 0
            
            # 3. 识别最近的支撑/阻力位（基于订单簿密集区）
            # 最强买单支撑（距离当前价格最近的大额买单）
            nearest_support = None
            for wall in sorted(bid_walls, key=lambda x: x['distance_pct']):
                if 0 < wall['distance_pct'] < 5:  # 5%以内
                    nearest_support = wall
                    break
            
            # 最强卖单阻力（距离当前价格最近的大额卖单）
            nearest_resistance = None
            for wall in sorted(ask_walls, key=lambda x: x['distance_pct']):
                if 0 < wall['distance_pct'] < 5:  # 5%以内
                    nearest_resistance = wall
                    break
            
            # 4. 流动性质量评估
            # 计算不同深度的流动性衰减
            bid_vol_10 = sum(bid[1] for bid in bids[:10]) if len(bids) >= 10 else 0
            bid_vol_50 = sum(bid[1] for bid in bids[:50]) if len(bids) >= 50 else 0
            bid_vol_100 = sum(bid[1] for bid in bids[:100]) if len(bids) >= 100 else 0
            
            ask_vol_10 = sum(ask[1] for ask in asks[:10]) if len(asks) >= 10 else 0
            ask_vol_50 = sum(ask[1] for ask in asks[:50]) if len(asks) >= 50 else 0
            ask_vol_100 = sum(ask[1] for ask in asks[:100]) if len(asks) >= 100 else 0
            
            # 流动性衰减率（深度越深，衰减越慢越好）
            bid_decay_50_10 = (bid_vol_50 / bid_vol_10 - 1) if bid_vol_10 > 0 else 0
            ask_decay_50_10 = (ask_vol_50 / ask_vol_10 - 1) if ask_vol_10 > 0 else 0
            
            # 流动性集中度（前10档占比，越高说明流动性越集中在盘口）
            bid_concentration = bid_vol_10 / bid_vol_100 if bid_vol_100 > 0 else 0
            ask_concentration = ask_vol_10 / ask_vol_100 if ask_vol_100 > 0 else 0
            
            # 5. 生成交易建议
            signals = []
            
            if nearest_support and nearest_support['distance_pct'] < 2:
                signals.append(f"强支撑位在{nearest_support['distance_pct']:.1f}%下方${nearest_support['price']:.2f}（{nearest_support['size_ratio']:.1f}倍均量）")
            
            if nearest_resistance and nearest_resistance['distance_pct'] < 2:
                signals.append(f"强阻力位在{nearest_resistance['distance_pct']:.1f}%上方${nearest_resistance['price']:.2f}（{nearest_resistance['size_ratio']:.1f}倍均量）")
            
            if len(bid_walls) > len(ask_walls) * 2:
                signals.append(f"买单墙明显多于卖单墙（{len(bid_walls)} vs {len(ask_walls)}），下方支撑强")
            elif len(ask_walls) > len(bid_walls) * 2:
                signals.append(f"卖单墙明显多于买单墙（{len(ask_walls)} vs {len(bid_walls)}），上方阻力大")
            
            if bid_concentration > 0.5 or ask_concentration > 0.5:
                signals.append("流动性集中在盘口，可能有快速波动")
            
            return {
                'status': 'ok',
                # 大额订单墙
                'bid_walls': bid_walls[:5],  # 前5个最大买单墙
                'ask_walls': ask_walls[:5],  # 前5个最大卖单墙
                'bid_walls_count': len(bid_walls),
                'ask_walls_count': len(ask_walls),
                # 成交量分布
                'poc_price': poc_price,
                'poc_volume': poc_volume,
                'poc_distance_pct': poc_distance_pct,
                # 关键价位
                'nearest_support': nearest_support,
                'nearest_resistance': nearest_resistance,
                # 流动性质量
                'liquidity_quality': {
                    'bid_decay_rate': bid_decay_50_10,
                    'ask_decay_rate': ask_decay_50_10,
                    'bid_concentration': bid_concentration,
                    'ask_concentration': ask_concentration,
                    'avg_order_size': avg_volume
                },
                # 交易信号
                'signals': signals
            }
            
        except Exception as e:
            logger.error(f"订单簿深度分析失败: {e}")
            return {'status': 'error', 'message': str(e)}
    
    async def _get_technical_indicators(self, symbol: str) -> Dict[str, Any]:
        """计算技术指标"""
        try:
            # 获取K线数据（ADX需要至少27根，获取50根足够）
            klines = await self.adapter.get_klines(symbol, '1h', 50)
            
            if klines is None or len(klines) < 30:
                logger.warning(f"⚠️ {symbol} K线数据不足（获取到{len(klines) if klines is not None else 0}根，需要至少30根）")
                return {}
            
            logger.info(f"📊 {symbol} 获取到{len(klines)}根1小时K线，开始计算技术指标...")
            
            # 🔥 获取5分钟K线（用于短线ATR计算）
            klines_5m = await self.adapter.get_klines(symbol, '5m', 50)
            
            # 转换为numpy数组
            close_prices = klines['close'].values
            high_prices = klines['high'].values
            low_prices = klines['low'].values
            volume = klines['volume'].values
            
            # 计算技术指标
            indicators = {}
            
            # RSI
            indicators['rsi'] = talib.RSI(close_prices, timeperiod=config.RSI_PERIOD)[-1]
            indicators['rsi_signal'] = self._get_rsi_signal(indicators['rsi'])
            
            # MACD
            macd, macd_signal, macd_hist = talib.MACD(
                close_prices, 
                fastperiod=config.MACD_FAST,
                slowperiod=config.MACD_SLOW,
                signalperiod=config.MACD_SIGNAL
            )
            indicators['macd'] = {
                'macd': macd[-1],
                'signal': macd_signal[-1],
                'histogram': macd_hist[-1],
                'trend': 'bullish' if macd_hist[-1] > 0 else 'bearish'
            }
            
            # 移动平均线
            indicators['ma20'] = talib.SMA(close_prices, timeperiod=config.MA_SHORT_PERIOD)[-1]
            indicators['ma50'] = talib.SMA(close_prices, timeperiod=config.MA_LONG_PERIOD)[-1]
            indicators['ma_trend'] = 'bullish' if indicators['ma20'] > indicators['ma50'] else 'bearish'
            
            # 布林带
            upper, middle, lower = talib.BBANDS(close_prices, timeperiod=20)
            indicators['bollinger'] = {
                'upper': upper[-1],
                'middle': middle[-1],
                'lower': lower[-1],
                'position': self._get_bb_position(close_prices[-1], upper[-1], middle[-1], lower[-1])
            }
            
            # ATR（平均真实波幅）- 1小时周期用于日内策略
            indicators['atr'] = talib.ATR(high_prices, low_prices, close_prices, timeperiod=14)[-1]
            indicators['volatility'] = indicators['atr'] / close_prices[-1] * 100
            
            # 🔥 5分钟ATR（专用于超短线策略）
            if klines_5m is not None and len(klines_5m) >= 20:
                close_5m = klines_5m['close'].values
                high_5m = klines_5m['high'].values
                low_5m = klines_5m['low'].values
                
                indicators['atr_5m'] = talib.ATR(high_5m, low_5m, close_5m, timeperiod=14)[-1]
                indicators['atr_5m_pct'] = (indicators['atr_5m'] / close_5m[-1]) * 100
                
                logger.info(f"📊 {symbol} 5m ATR: ${indicators['atr_5m']:.4f} ({indicators['atr_5m_pct']:.3f}%)")
            else:
                indicators['atr_5m'] = 0
                indicators['atr_5m_pct'] = 0
                logger.warning(f"⚠️ {symbol} 5分钟K线不足，无法计算5m ATR")
            
            # 🔥 ADX（平均趋向指标）- 用于判断趋势强度
            adx_raw = talib.ADX(high_prices, low_prices, close_prices, timeperiod=14)[-1]
            # 🔥 检查NaN（数据不足时会返回NaN）
            if adx_raw is None or (isinstance(adx_raw, float) and (adx_raw != adx_raw)):  # NaN检查
                indicators['ADX'] = 0.0
                logger.warning(f"⚠️ {symbol} ADX计算返回NaN，数据不足（K线数量={len(klines)}，需要>27根）")
            else:
                indicators['ADX'] = float(adx_raw)
                logger.info(f"✅ {symbol} ADX计算成功: {indicators['ADX']:.1f} (K线数量={len(klines)})")
            
            # 成交量分析
            indicators['volume_sma'] = talib.SMA(volume, timeperiod=20)[-1]
            indicators['volume_ratio'] = volume[-1] / indicators['volume_sma']
            
            # 趋势判断
            indicators['trend'] = self._determine_trend(klines, indicators)
            
            # 计算高级指标
            try:
                advanced = AdvancedIndicators.calculate_all(klines)
                indicators['advanced'] = advanced
                logger.debug(f"高级指标计算成功")
            except Exception as e:
                logger.warning(f"高级指标计算失败: {e}")
                indicators['advanced'] = {}
            
            # 🔥 重要：返回原始K线数据供AI分析使用
            # 转换DataFrame为列表格式 [[timestamp, open, high, low, close, volume], ...]
            indicators['klines'] = klines[['timestamp', 'open', 'high', 'low', 'close', 'volume']].values.tolist()
            
            return indicators
            
        except Exception as e:
            logger.error(f"计算技术指标失败: {e}")
            return {}
    
    def _get_rsi_signal(self, rsi: float) -> str:
        """获取RSI信号"""
        if rsi >= 70:
            return 'overbought'
        elif rsi <= 30:
            return 'oversold'
        else:
            return 'neutral'
    
    def _get_bb_position(self, price: float, upper: float, middle: float, lower: float) -> str:
        """获取布林带位置"""
        if price >= upper:
            return 'above_upper'
        elif price <= lower:
            return 'below_lower'
        elif price >= middle:
            return 'upper_half'
        else:
            return 'lower_half'
    
    def _determine_trend(self, klines: pd.DataFrame, indicators: Dict) -> str:
        """综合判断市场趋势"""
        score = 0
        
        # MA趋势
        if indicators.get('ma_trend') == 'bullish':
            score += 1
        else:
            score -= 1
        
        # MACD趋势
        if indicators.get('macd', {}).get('trend') == 'bullish':
            score += 1
        else:
            score -= 1
        
        # 价格相对MA20的位置
        current_price = klines['close'].iloc[-1]
        if current_price > indicators.get('ma20', current_price):
            score += 1
        else:
            score -= 1
        
        # 近期价格变化
        price_change_5 = (klines['close'].iloc[-1] - klines['close'].iloc[-5]) / klines['close'].iloc[-5]
        if price_change_5 > 0.02:
            score += 1
        elif price_change_5 < -0.02:
            score -= 1
        
        # 综合判断
        if score >= 2:
            return 'strong_bullish'
        elif score == 1:
            return 'bullish'
        elif score == -1:
            return 'bearish'
        elif score <= -2:
            return 'strong_bearish'
        else:
            return 'sideways'
    
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    async def _get_market_sentiment(self) -> Dict[str, Any]:
        """获取市场情绪数据"""
        sentiment_data = {}
        
        # 获取恐惧贪婪指数
        try:
            fear_greed = await self._fetch_fear_greed_index()
            sentiment_data['fear_greed'] = fear_greed
        except Exception as e:
            logger.error(f"获取恐惧贪婪指数失败: {e}")
            sentiment_data['fear_greed'] = {'value': 50, 'classification': 'neutral'}
        
        # 获取新闻情绪（可选）
        sentiment_data['news_score'] = 0.5  # 默认中性
        
        # 计算综合情绪分数
        fg_value = sentiment_data['fear_greed']['value']
        news_score = sentiment_data['news_score']
        
        sentiment_data['overall_score'] = (fg_value / 100 * 0.7 + news_score * 0.3)
        sentiment_data['overall_signal'] = self._get_sentiment_signal(sentiment_data['overall_score'])
        
        return sentiment_data
    
    async def _fetch_fear_greed_index(self) -> Dict[str, Any]:
        """获取恐惧贪婪指数"""
        url = "https://api.alternative.me/fng/"
        
        async with aiohttp.ClientSession() as session:
            async with session.get(url) as response:
                if response.status == 200:
                    data = await response.json()
                    fng_data = data['data'][0]
                    
                    return {
                        'value': int(fng_data['value']),
                        'classification': fng_data['value_classification'],
                        'timestamp': fng_data['timestamp']
                    }
                else:
                    raise Exception(f"API请求失败: {response.status}")
    
    async def _get_futures_data(self, symbol: str) -> Dict[str, Any]:
        """
        获取期货市场数据（资金费率、持仓量、清算数据）
        """
        try:
            # 并行获取三个数据
            funding_task = self.adapter.get_funding_rate(symbol)
            oi_task = self.adapter.get_open_interest(symbol)
            liq_task = self.adapter.get_liquidations(symbol)
            
            funding, oi, liq = await asyncio.gather(
                funding_task, oi_task, liq_task, 
                return_exceptions=True
            )
            
            # 处理异常和数据类型转换
            if isinstance(funding, Exception):
                logger.debug(f"获取资金费率失败: {funding}")
                fr = 0.0
            else:
                # OKX adapter 返回的是 float，不是字典
                fr = funding if isinstance(funding, (int, float)) else 0.0
            
            if isinstance(oi, Exception):
                logger.debug(f"获取持仓量失败: {oi}")
                oi_value = 0.0
            else:
                # OKX adapter 返回的是 float，不是字典
                oi_value = oi if isinstance(oi, (int, float)) else 0.0
            
            if isinstance(liq, Exception):
                logger.debug(f"获取清算数据失败: {liq}")
                liq = []
            
            # 分析资金费率信号
            if fr > 0.0001:  # >0.01%
                fr_signal = 'overheated_long'  # 多头过热
                fr_advice = '资金费率偏高，多头过热，警惕回调'
            elif fr < -0.0001:  # <-0.01%
                fr_signal = 'overheated_short'  # 空头过热
                fr_advice = '资金费率为负，空头过热，可能反弹'
            else:
                fr_signal = 'neutral'
                fr_advice = '资金费率正常'
            
            # 分析清算信号（OKX暂不支持，使用空列表）
            liq_side = 'neutral'
            liq_ratio = 1.0
            long_liq = 0
            short_liq = 0
            
            if liq_side == 'long' and long_liq > 1000000:  # 多单爆仓>100万
                liq_signal = 'long_cascade'
                liq_advice = f'多单爆仓严重(${long_liq/1e6:.1f}M)，价格可能继续下跌'
            elif liq_side == 'short' and short_liq > 1000000:  # 空单爆仓>100万
                liq_signal = 'short_cascade'
                liq_advice = f'空单爆仓严重(${short_liq/1e6:.1f}M)，价格可能继续上涨'
            else:
                liq_signal = 'normal'
                liq_advice = '清算情况正常'
            
            return {
                'funding_rate': fr,
                'funding_rate_pct': fr * 100,  # 转换为百分比
                'funding_signal': fr_signal,
                'funding_advice': fr_advice,
                'funding_time': 0,  # OKX API暂不提供
                
                'open_interest': oi_value,
                'open_interest_value': oi_value,
                'oi_value_millions': oi_value / 1e6,  # 转换为百万
                
                'long_liquidations': long_liq,
                'short_liquidations': short_liq,
                'liquidation_ratio': liq_ratio,
                'liquidation_signal': liq_signal,
                'liquidation_advice': liq_advice,
                'dominant_liquidation_side': liq_side
            }
        
        except Exception as e:
            logger.error(f"获取期货数据失败: {e}")
            return {
                'funding_rate': 0,
                'funding_rate_pct': 0,
                'funding_signal': 'unknown',
                'funding_advice': '数据获取失败',
                'open_interest': 0,
                'open_interest_value': 0,
                'oi_value_millions': 0,
                'long_liquidations': 0,
                'short_liquidations': 0,
                'liquidation_ratio': 1.0,
                'liquidation_signal': 'unknown',
                'liquidation_advice': '数据获取失败',
                'dominant_liquidation_side': 'neutral'
            }
    
    async def _analyze_delta(self, symbol: str, current_price: float) -> Dict[str, Any]:
        """
        分析订单流Delta（买卖压力）
        
        Delta = 主动买入量 - 主动卖出量
        CVD (Cumulative Volume Delta) = 累积Delta
        
        时间窗口：1m/5m/15m/1h（🔥 超短线增加1m）
        
        Args:
            symbol: 交易对
            current_price: 当前价格
            
        Returns:
            {
                'status': 'ok' / '数据不足',
                'delta_5m': 5分钟Delta（短期买卖压力）,
                'delta_15m': 15分钟Delta（中期趋势）,
                'delta_1h': 1小时Delta（长期趋势确认）,
                'cvd': CVD累积值,
                'cvd_trend': 'bullish' / 'bearish' / 'neutral',
                'buy_volume': 买入成交量,
                'sell_volume': 卖出成交量,
                'buy_sell_ratio': 买卖比,
                'delta_divergence': 是否存在背离,
                'signal': 'strong_buy' / 'buy' / 'neutral' / 'sell' / 'strong_sell',
                'confidence': 0-1（信号强度）
            }
        """
        try:
            # 获取最近500笔成交记录
            trades = await self.adapter.get_recent_trades(symbol, limit=500)
            
            if not trades or len(trades) < 50:
                logger.warning(f"⚠️ {symbol} 成交数据不足（{len(trades) if trades else 0}笔），无法计算Delta")
                return {
                    'status': '数据不足',
                    'delta_5m': 0,
                    'delta_15m': 0,
                    'delta_1h': 0,
                    'cvd': 0,
                    'cvd_trend': 'neutral',
                    'buy_volume': 0,
                    'sell_volume': 0,
                    'buy_sell_ratio': 1,
                    'delta_divergence': False,
                    'signal': 'neutral',
                    'confidence': 0
                }
            
            # 获取当前时间和时间窗口（🔥 超短线增加1m）
            now = trades[0]['timestamp']  # 最新成交时间
            t_1m = now - 1 * 60 * 1000      # 🔥 1分钟前（超短线）
            t_5m = now - 5 * 60 * 1000      # 5分钟前
            t_15m = now - 15 * 60 * 1000    # 15分钟前
            t_1h = now - 60 * 60 * 1000     # 1小时前
            
            # 计算不同时间窗口的Delta
            buy_vol_1m = sell_vol_1m = 0    # 🔥 超短线
            buy_vol_5m = sell_vol_5m = 0
            buy_vol_15m = sell_vol_15m = 0
            buy_vol_1h = sell_vol_1h = 0
            buy_vol_total = sell_vol_total = 0
            
            cvd = 0  # 累积Delta
            
            for trade in trades:
                ts = trade['timestamp']
                vol = trade['amount']
                side = trade['side']
                
                # 累积CVD
                if side == 'buy':
                    cvd += vol
                    buy_vol_total += vol
                else:
                    cvd -= vol
                    sell_vol_total += vol
                
                # 🔥 1分钟窗口（超短线）
                if ts >= t_1m:
                    if side == 'buy':
                        buy_vol_1m += vol
                    else:
                        sell_vol_1m += vol
                
                # 5分钟窗口
                if ts >= t_5m:
                    if side == 'buy':
                        buy_vol_5m += vol
                    else:
                        sell_vol_5m += vol
                
                # 15分钟窗口
                if ts >= t_15m:
                    if side == 'buy':
                        buy_vol_15m += vol
                    else:
                        sell_vol_15m += vol
                
                # 1小时窗口
                if ts >= t_1h:
                    if side == 'buy':
                        buy_vol_1h += vol
                    else:
                        sell_vol_1h += vol
            
            # 计算Delta值
            delta_1m = buy_vol_1m - sell_vol_1m  # 🔥 超短线
            delta_5m = buy_vol_5m - sell_vol_5m
            delta_15m = buy_vol_15m - sell_vol_15m
            delta_1h = buy_vol_1h - sell_vol_1h
            
            # 计算买卖比
            buy_sell_ratio = buy_vol_total / sell_vol_total if sell_vol_total > 0 else 1
            
            # 判断CVD趋势（基于15m中期趋势）
            if cvd > 0 and delta_15m > 0:
                cvd_trend = 'bullish'
            elif cvd < 0 and delta_15m < 0:
                cvd_trend = 'bearish'
            else:
                cvd_trend = 'neutral'
            
            # 生成交易信号（优化：基于5m/15m/1h三周期确认）
            signal = 'neutral'
            confidence = 0
            
            # 信号强度计算（三周期同向 = 强信号）
            if delta_5m > 0 and delta_15m > 0 and cvd > 0:
                if delta_1h > 0:
                    # 三周期完全一致 = 强买入
                    signal = 'strong_buy'
                    confidence = min(0.85 + (buy_sell_ratio - 1) * 0.1, 0.95)
                else:
                    # 短中期看多，长期未确认 = 买入
                    signal = 'buy'
                    confidence = min(0.60 + (buy_sell_ratio - 1) * 0.1, 0.75)
            elif delta_5m < 0 and delta_15m < 0 and cvd < 0:
                if delta_1h < 0:
                    # 三周期完全一致 = 强卖出
                    signal = 'strong_sell'
                    confidence = min(0.85 + (1 / buy_sell_ratio - 1) * 0.1, 0.95)
                else:
                    # 短中期看空，长期未确认 = 卖出
                    signal = 'sell'
                    confidence = min(0.60 + (1 / buy_sell_ratio - 1) * 0.1, 0.75)
            else:
                # 周期不一致，中性信号
                confidence = abs(delta_15m) / (buy_vol_15m + sell_vol_15m) if (buy_vol_15m + sell_vol_15m) > 0 else 0
            
            # Delta背离检测（优化：5m vs 1h背离）
            # 如果短期Delta与长期Delta方向相反，可能是背离信号
            delta_divergence = (delta_5m * delta_1h < 0) and abs(delta_5m) > abs(delta_15m) * 0.5
            
            logger.info(f"📊 {symbol} Delta分析: 1m={delta_1m:.2f}, 5m={delta_5m:.2f}, 15m={delta_15m:.2f}, 1h={delta_1h:.2f}, CVD={cvd:.2f}, 信号={signal}")
            
            return {
                'status': 'ok',
                'delta_1m': float(delta_1m),  # 🔥 超短线
                'delta_5m': float(delta_5m),
                'delta_15m': float(delta_15m),
                'delta_1h': float(delta_1h),
                'cvd': float(cvd),
                'cvd_trend': cvd_trend,
                'buy_volume': float(buy_vol_total),
                'sell_volume': float(sell_vol_total),
                'buy_sell_ratio': float(buy_sell_ratio),
                'delta_divergence': delta_divergence,
                'signal': signal,
                'confidence': float(confidence)
            }
            
        except Exception as e:
            logger.error(f"Delta分析失败: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return {
                'status': 'error',
                'delta_5m': 0,
                'delta_15m': 0,
                'delta_1h': 0,
                'cvd': 0,
                'cvd_trend': 'neutral',
                'buy_volume': 0,
                'sell_volume': 0,
                'buy_sell_ratio': 1,
                'delta_divergence': False,
                'signal': 'neutral',
                'confidence': 0
            }
    
    async def _get_multi_timeframe_klines(self, symbol: str) -> Dict[str, Any]:
        """
        获取多时间周期K线数据
        
        为AI提供完整的多周期历史数据，用于：
        - K线形态识别（双顶、头肩顶、三角形等）
        - 支撑/阻力位识别
        - 多周期趋势确认
        - 更精确的入场点判断
        
        时间周期设计（🔥 简化版 + 超短线支持）：
        - 1m:  120根 = 2小时（🔥 超短线专用，仅在需要时获取）⭐
        - 5m:  288根 = 24小时（V7入场时机，微观确认）⭐
        - 15m: 192根 = 48小时（V7入场时机，短期趋势）⭐
        - 1h:  100根 = 4天（V5核心周期，日内+中期）⭐
        - 4h:  120根 = 20天（V5核心周期，中期趋势）⭐
        - 8h:  60根 = 20天（历史OB位识别）⭐
        - 1d:  30根 = 30天（🔥 超短线市场状态识别）⭐
        
        移除的周期：
        - 12h: 与8h重复，增加混淆 ❌
        
        Args:
            symbol: 交易对
            include_1m: 是否包含1m数据（默认False，仅超短线使用）
        """
        try:
            # 🔥 基础时间周期（优化后：匹配策略实际需求）
            # 原则：数据获取量 = max(lookback) × 1.5（安全系数）
            timeframe_config = {
                # 短期周期：日内分析
                '5m': 144,   # 12小时（从288降低，短线需要12根×1.5=18根）
                '15m': 96,   # 24小时（从192降低，短线需要8根×1.5=12根）
                '30m': 72,   # 🔥 新增：36小时（技术指标需要）
                '1h': 48,    # 2天（从100降低，最大需求16根×1.5=24根）⭐
                '2h': 36,    # 🔥 新增：3天（技术指标需要）
                
                # 中期周期：波段分析
                '4h': 36,    # 6天（从120降低，最大需求18根×1.5=27根）⭐
                
                # 长期周期：历史OB位和背景趋势
                '8h': 18,    # 6天（从60降低，最大需求12根×1.5=18根）⭐
                '1d': 14,    # 2周（从30降低，最大需求7根×1.5=10.5根）⭐
            }
            
            # 🔥 超短线额外周期（条件性添加）
            # 检查是否需要1m数据（通过环境变量或配置）
            include_1m = getattr(self, '_include_1m_data', False)
            if include_1m:
                timeframe_config['1m'] = 120  # 2小时，超短线专用
            
            # 并行获取所有时间周期的K线数据
            tasks = []
            timeframes = []
            for tf, limit in timeframe_config.items():
                tasks.append(self.adapter.get_klines(symbol, tf, limit))
                timeframes.append(tf)
            
            results = await asyncio.gather(*tasks, return_exceptions=True)
            
            # 整理结果
            multi_tf_data = {}
            for i, tf in enumerate(timeframes):
                if isinstance(results[i], Exception):
                    logger.warning(f"获取{tf}周期K线失败: {results[i]}")
                    multi_tf_data[tf] = []
                else:
                    klines_df = results[i]
                    if klines_df is not None and len(klines_df) > 0:
                        # 转换为列表格式：[[timestamp, open, high, low, close, volume], ...]
                        klines_list = klines_df[['timestamp', 'open', 'high', 'low', 'close', 'volume']].values.tolist()
                        multi_tf_data[tf] = klines_list
                        logger.debug(f"✅ {symbol} {tf}: {len(klines_list)}根K线")
                    else:
                        multi_tf_data[tf] = []
            
            logger.info(f"📊 {symbol} 多周期K线数据获取完成: {len([k for k in multi_tf_data.values() if k])}个周期有数据")
            return multi_tf_data
            
        except Exception as e:
            logger.error(f"获取多时间周期K线失败: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return {}
    
    def _get_sentiment_signal(self, score: float) -> str:
        """获取情绪信号"""
        if score >= 0.75:
            return 'extreme_greed'
        elif score >= 0.60:
            return 'greed'
        elif score >= 0.40:
            return 'neutral'
        elif score >= 0.25:
            return 'fear'
        else:
            return 'extreme_fear'
    
    def format_for_ai(self, market_data: Dict[str, Any]) -> str:
        """
        格式化数据供AI分析
        
        Args:
            market_data: 市场数据
            
        Returns:
            格式化的文本
        """
        price_data = market_data.get('price', {})
        orderbook_data = market_data.get('orderbook', {})
        technical_data = market_data.get('technical', {})
        sentiment_data = market_data.get('sentiment', {})
        
        formatted_text = f"""
## 市场数据分析 - {market_data['symbol']}
时间: {market_data['timestamp']}

### 价格数据
- 当前价格: ${price_data.get('current', 0):,.2f}
- 24小时成交量: ${price_data.get('volume_24h', 0):,.0f}
- 24小时涨跌幅: {price_data.get('change_24h', 0):.2%}
- 24小时最高: ${price_data.get('high_24h', 0):,.2f}
- 24小时最低: ${price_data.get('low_24h', 0):,.2f}

### 订单簿分析
- 买卖比率: {orderbook_data.get('bid_ask_ratio', 1):.2f}
- 价差: {orderbook_data.get('spread_percent', 0):.3f}%
- 买单深度(10档): {orderbook_data.get('bid_volume_10', 0):.2f}
- 卖单深度(10档): {orderbook_data.get('ask_volume_10', 0):.2f}

### 技术指标
- RSI(14): {technical_data.get('rsi', 50):.1f} ({technical_data.get('rsi_signal', 'neutral')})
- MACD: {technical_data.get('macd', {}).get('trend', 'neutral')}
  - MACD线: {technical_data.get('macd', {}).get('macd', 0):.4f}
  - 信号线: {technical_data.get('macd', {}).get('signal', 0):.4f}
  - 柱状图: {technical_data.get('macd', {}).get('histogram', 0):.4f}
- MA20: ${technical_data.get('ma20', 0):.2f}
- MA50: ${technical_data.get('ma50', 0):.2f}
- 布林带位置: {technical_data.get('bollinger', {}).get('position', 'middle')}
- 波动率: {technical_data.get('volatility', 0):.2f}%
- 成交量比率: {technical_data.get('volume_ratio', 1):.2f}
- 趋势判断: {technical_data.get('trend', 'sideways')}

### 市场情绪
- 恐惧贪婪指数: {sentiment_data.get('fear_greed', {}).get('value', 50)} ({sentiment_data.get('fear_greed', {}).get('classification', 'neutral')})
- 新闻情绪: {sentiment_data.get('news_score', 0.5):.2f}
- 综合情绪: {sentiment_data.get('overall_signal', 'neutral')}
"""
        
        # 添加高级指标
        advanced = technical_data.get('advanced', {})
        if advanced:
            formatted_text += self._format_advanced_indicators(advanced)
        
        return formatted_text
    
    def _format_advanced_indicators(self, advanced: Dict[str, Any]) -> str:
        """格式化高级指标"""
        text = f"""
### 高级技术指标

**趋势强度指标:**
- ADX: {advanced.get('adx', 0):.1f} ({advanced.get('adx_signal', 'N/A')})
- EMA趋势: {advanced.get('ema_trend', 'N/A')}
- Aroon指标: {advanced.get('aroon_signal', 'N/A')}
- SAR信号: {advanced.get('sar_signal', 'N/A')}

**动量指标:**
- Stochastic: K={advanced.get('stoch_k', 0):.1f} D={advanced.get('stoch_d', 0):.1f} ({advanced.get('stoch_signal', 'N/A')})
- CCI: {advanced.get('cci', 0):.1f} ({advanced.get('cci_signal', 'N/A')})
- Williams %R: {advanced.get('willr', 0):.1f} ({advanced.get('willr_signal', 'N/A')})
- ROC: {advanced.get('roc', 0):.2f}% ({advanced.get('roc_signal', 'N/A')})

**成交量指标:**
- OBV信号: {advanced.get('obv_signal', 'N/A')}
- MFI: {advanced.get('mfi', 0):.1f} ({advanced.get('mfi_signal', 'N/A')})
- VWAP: ${advanced.get('vwap', 0):,.2f} (价格{advanced.get('vwap_signal', 'N/A')})
- ADOSC: {advanced.get('adosc_signal', 'N/A')}

**市场结构:**
- 阻力位: ${advanced.get('resistance_1', 0):,.2f} / ${advanced.get('resistance_2', 0):,.2f}
- 支撑位: ${advanced.get('support_1', 0):,.2f} / ${advanced.get('support_2', 0):,.2f}
- Pivot点: ${advanced.get('pivot_point', 0):,.2f}
- 接近阻力: {'是' if advanced.get('near_resistance') else '否'}
- 接近支撑: {'是' if advanced.get('near_support') else '否'}

**综合信号:**
- 信号: {advanced.get('composite_signal', {}).get('signal', 'N/A')}
- 强度: {advanced.get('composite_signal', {}).get('strength', 0):.2%}
- 得分: {advanced.get('composite_signal', {}).get('score', 0):+.2f}
"""
        return text
    
    def get_summary(self, market_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        获取市场数据摘要（包含完整技术指标用于深度分析）
        
        Args:
            market_data: 市场数据
            
        Returns:
            数据摘要（包含technical对象）
        """
        # 安全获取，防止KeyError
        price_data = market_data.get('price', {})
        tech_data = market_data.get('technical', {})
        sentiment_data = market_data.get('sentiment', {})
        orderbook_data = market_data.get('orderbook', {})
        
        return {
            'symbol': market_data.get('symbol', ''),
            'price': price_data.get('current', 0),
            'change_24h': price_data.get('change_24h', 0),
            'trend': tech_data.get('trend', 'unknown'),
            'rsi': tech_data.get('rsi', 50),
            'sentiment': sentiment_data.get('overall_signal', 'neutral'),
            'bid_ask_ratio': orderbook_data.get('bid_ask_ratio', 1),
            'technical': tech_data  # 添加完整技术指标
        }


# 使用示例
async def main():
    """测试数据采集器"""
    from src.okx_adapter import OKXAdapter
    
    # 创建适配器和采集器
    adapter = OKXAdapter()
    collector = DataCollector(adapter)
    
    try:
        # 采集BTC/USDT数据
        market_data = await collector.collect_market_data('BTC/USDT')
        
        # 打印摘要
        summary = collector.get_summary(market_data)
        print(f"\n市场数据摘要:")
        print(f"交易对: {summary['symbol']}")
        print(f"价格: ${summary['price']:,.2f} ({summary['change_24h']:+.2%})")
        print(f"趋势: {summary['trend']}")
        print(f"RSI: {summary['rsi']:.1f}")
        print(f"情绪: {summary['sentiment']}")
        
        # 打印AI格式化数据
        formatted_data = collector.format_for_ai(market_data)
        print(f"\nAI分析数据:\n{formatted_data}")
        
    finally:
        await adapter.close()


if __name__ == "__main__":
    asyncio.run(main())
