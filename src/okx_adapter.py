"""
OKX交易所API适配器
使用OKX公开API获取市场数据（更稳定、全球可访问）
"""
import asyncio
import aiohttp
import json
import time
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
import pandas as pd
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import config


class OKXAPIError(Exception):
    """OKX API错误"""
    pass


class RateLimiter:
    """API限流器"""
    
    def __init__(self, max_requests: int = 20, time_window: int = 2):
        self.max_requests = max_requests  # 每2秒20次
        self.time_window = time_window  # 秒
        self.requests = []
        self.min_interval = 0.1  # 最小请求间隔100ms
        self.last_request_time = 0
    
    async def acquire(self):
        """获取请求许可"""
        now = time.time()
        
        # 强制最小间隔
        time_since_last = now - self.last_request_time
        if time_since_last < self.min_interval:
            wait_time = self.min_interval - time_since_last
            await asyncio.sleep(wait_time)
            now = time.time()
        
        # 清理过期的请求记录
        self.requests = [req_time for req_time in self.requests 
                        if now - req_time < self.time_window]
        
        if len(self.requests) >= self.max_requests:
            # 计算需要等待的时间
            wait_time = self.time_window - (now - self.requests[0])
            logger.debug(f"达到限流上限，等待 {wait_time:.2f} 秒")
            await asyncio.sleep(wait_time)
            return await self.acquire()
        
        self.requests.append(now)
        self.last_request_time = now


class OKXAdapter:
    """OKX交易所API适配器（完全使用OKX公开API）"""
    
    def __init__(self):
        """
        初始化适配器 - 使用OKX公开API
        """
        # OKX公开API（无需密钥，全球可访问）
        self.base_url = "https://www.okx.com"
        
        # 限流器（OKX: 20请求/2秒）
        self.rate_limiter = RateLimiter(max_requests=20, time_window=2)
        
        logger.info(f"Market data adapter initialized - Source: OKX ({self.base_url})")
    
    def _format_symbol(self, symbol: str) -> str:
        """
        格式化交易对符号为OKX格式
        
        Args:
            symbol: 交易对 (如 'BTC/USDT')
            
        Returns:
            OKX格式 (如 'BTC-USDT')
        """
        return symbol.replace('/', '-').upper()
    
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=5))
    async def _okx_request(self, endpoint: str, params: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        发送OKX API请求（带重试）
        
        Args:
            endpoint: API端点
            params: 请求参数
            
        Returns:
            响应数据
        """
        await self.rate_limiter.acquire()
        
        url = f"{self.base_url}{endpoint}"
        timeout = aiohttp.ClientTimeout(total=10)
        
        async with aiohttp.ClientSession(timeout=timeout) as session:
            try:
                async with session.get(url, params=params) as response:
                    if response.status == 200:
                        data = await response.json()
                        # OKX返回格式: {"code":"0","msg":"","data":[...]}
                        if data.get('code') == '0':
                            return data.get('data', [])
                        else:
                            raise OKXAPIError(f"OKX API error: {data.get('msg', 'Unknown error')}")
                    else:
                        text = await response.text()
                        raise OKXAPIError(f"OKX API error {response.status}: {text}")
            except asyncio.TimeoutError:
                logger.error(f"Request timeout: {url}")
                raise OKXAPIError(f"Request timeout")
            except aiohttp.ClientError as e:
                logger.error(f"Network request failed: {e}")
                raise OKXAPIError(f"Network error: {e}")
    
    async def get_ticker(self, symbol: str) -> Dict[str, Any]:
        """
        获取实时行情（从OKX）
        
        Args:
            symbol: 交易对 (如 'BTC/USDT')
            
        Returns:
            {
                'symbol': 'BTC/USDT',
                'lastPrice': '67890.50',
                'volume_24h': '1234567890',
                'priceChangePercent': '2.5',
                'highPrice': '68500',
                'lowPrice': '66800',
                'timestamp': 1698345600000
            }
        """
        okx_symbol = self._format_symbol(symbol)
        
        try:
            # OKX ticker API
            data = await self._okx_request(
                '/api/v5/market/ticker',
                params={'instId': okx_symbol}
            )
            
            if data and len(data) > 0:
                ticker = data[0]
                
                # 🔥 手动计算24小时涨跌幅（OKX没有changePercent字段）
                last = float(ticker['last'])
                open_24h = float(ticker.get('open24h', ticker.get('sodUtc0', last)))
                change_pct = ((last - open_24h) / open_24h * 100) if open_24h > 0 else 0
                
                # 转换为统一格式
                return {
                    'symbol': symbol,
                    'lastPrice': ticker['last'],
                    'volume_24h': ticker['vol24h'],
                    'priceChangePercent': f"{change_pct:.2f}",
                    'highPrice': ticker['high24h'],
                    'lowPrice': ticker['low24h'],
                    'timestamp': int(ticker['ts'])
                }
            else:
                raise OKXAPIError(f"No ticker data for {symbol}")
                
        except Exception as e:
            logger.error(f"Failed to get ticker for {symbol}: {e}")
            raise
    
    async def get_klines(self, symbol: str, interval: str = '15m', limit: int = 100) -> pd.DataFrame:
        """
        获取K线数据（从OKX）
        
        Args:
            symbol: 交易对
            interval: 时间间隔 ('1m', '5m', '15m', '1h', '4h', '1d')
            limit: 数据条数
            
        Returns:
            DataFrame with columns: timestamp, open, high, low, close, volume
        """
        okx_symbol = self._format_symbol(symbol)
        
        # 转换时间间隔格式
        interval_map = {
            '1m': '1m',
            '5m': '5m',
            '15m': '15m',
            '1h': '1H',
            '4h': '4H',
            '1d': '1D'
        }
        okx_interval = interval_map.get(interval, '15m')
        
        try:
            # OKX candlesticks API
            data = await self._okx_request(
                '/api/v5/market/candles',
                params={
                    'instId': okx_symbol,
                    'bar': okx_interval,
                    'limit': str(limit)
                }
            )
            
            if data and len(data) > 0:
                # OKX返回: [timestamp, open, high, low, close, volume, ...]
                df = pd.DataFrame(data, columns=[
                    'timestamp', 'open', 'high', 'low', 'close', 
                    'volume', 'volCcy', 'volCcyQuote', 'confirm'
                ])
                
                # 转换数据类型（使用int64防止溢出）
                df['timestamp'] = pd.to_datetime(df['timestamp'].astype('int64'), unit='ms')
                df['open'] = df['open'].astype(float)
                df['high'] = df['high'].astype(float)
                df['low'] = df['low'].astype(float)
                df['close'] = df['close'].astype(float)
                df['volume'] = df['volume'].astype(float)
                
                # 按时间排序（从旧到新）
                df = df.sort_values('timestamp').reset_index(drop=True)
                
                # 只保留需要的列
                df = df[['timestamp', 'open', 'high', 'low', 'close', 'volume']]
                
                logger.info(f"Got {len(df)} klines from OKX for {symbol}")
                return df
            else:
                raise OKXAPIError(f"No kline data for {symbol}")
                
        except Exception as e:
            logger.error(f"Failed to get klines for {symbol}: {e}")
            raise
    
    async def get_orderbook(self, symbol: str, limit: int = 20) -> Dict[str, Any]:
        """
        获取订单簿深度数据（从OKX）
        
        Args:
            symbol: 交易对
            limit: 深度档位数量（OKX最大支持400档）
            
        Returns:
            订单簿数据
        """
        okx_symbol = self._format_symbol(symbol)
        okx_symbol += '-SWAP'  # 🔥 方案A: 使用永续合约订单簿（流动性更好）
        
        # 🔥 OKX支持最大400档深度
        limit = min(limit, 400)
        
        try:
            # OKX order book API
            data = await self._okx_request(
                '/api/v5/market/books',
                params={
                    'instId': okx_symbol,
                    'sz': str(limit)
                }
            )
            
            if data and len(data) > 0:
                book = data[0]
                return {
                    'bids': [[float(p), float(q)] for p, q, _, _ in book.get('bids', [])],
                    'asks': [[float(p), float(q)] for p, q, _, _ in book.get('asks', [])],
                    'timestamp': int(book['ts'])
                }
            else:
                raise OKXAPIError(f"No orderbook data for {symbol}")
                
        except Exception as e:
            logger.error(f"Failed to get orderbook for {symbol}: {e}")
            return {'bids': [], 'asks': [], 'timestamp': int(time.time() * 1000)}
    
    async def get_funding_rate(self, symbol: str) -> float:
        """
        获取永续合约资金费率（从OKX）
        
        Args:
            symbol: 交易对 (如 'BTC/USDT')
            
        Returns:
            资金费率（小数，如0.0001表示0.01%）
        """
        okx_symbol = self._format_symbol(symbol) + '-SWAP'  # 永续合约格式
        
        try:
            data = await self._okx_request(
                '/api/v5/public/funding-rate',
                params={'instId': okx_symbol}
            )
            
            if data and len(data) > 0:
                funding_rate = float(data[0]['fundingRate'])
                logger.info(f"Got funding rate from OKX for {symbol}: {funding_rate*100:.4f}%")
                return funding_rate
            else:
                return 0.0
                
        except Exception as e:
            logger.debug(f"Failed to get funding rate for {symbol}: {e}")
            return 0.0
    
    async def get_open_interest(self, symbol: str) -> float:
        """
        获取持仓量（从OKX）
        
        Args:
            symbol: 交易对
            
        Returns:
            持仓量（USD）
        """
        okx_symbol = self._format_symbol(symbol) + '-SWAP'
        
        try:
            data = await self._okx_request(
                '/api/v5/public/open-interest',
                params={'instId': okx_symbol}
            )
            
            if data and len(data) > 0:
                oi = float(data[0]['oiUsd'])
                oi_millions = oi / 1_000_000
                logger.info(f"Got open interest from OKX for {symbol}: ${oi_millions:.1f}M")
                return oi
            else:
                return 0.0
                
        except Exception as e:
            logger.debug(f"Failed to get open interest for {symbol}: {e}")
            return 0.0
    
    async def get_liquidations(self, symbol: str) -> List[Dict[str, Any]]:
        """
        获取爆仓数据（OKX不直接提供，返回空列表）
        
        Args:
            symbol: 交易对
            
        Returns:
            爆仓数据列表（空）
        """
        # OKX公开API不提供爆仓数据
        return []
    
    async def get_recent_trades(self, symbol: str, limit: int = 100) -> List[Dict[str, Any]]:
        """
        获取最近的成交记录（用于Delta分析）
        
        Args:
            symbol: 交易对 (如 'BTC/USDT')
            limit: 获取数量（OKX最大500）
            
        Returns:
            成交记录列表 [{
                'price': 价格,
                'amount': 数量,
                'side': 'buy'/'sell',  # 主动方向
                'timestamp': 时间戳(ms)
            }, ...]
        """
        okx_symbol = self._format_symbol(symbol)
        limit = min(limit, 500)  # OKX最大500条
        
        try:
            # OKX trades API
            data = await self._okx_request(
                '/api/v5/market/trades',
                params={
                    'instId': okx_symbol,
                    'limit': str(limit)
                }
            )
            
            if data and len(data) > 0:
                trades = []
                for trade in data:
                    trades.append({
                        'price': float(trade['px']),
                        'amount': float(trade['sz']),
                        'side': trade['side'],  # 'buy' or 'sell'
                        'timestamp': int(trade['ts'])
                    })
                
                logger.debug(f"Got {len(trades)} recent trades for {symbol}")
                return trades
            else:
                logger.warning(f"No trade data for {symbol}")
                return []
                
        except Exception as e:
            logger.error(f"Failed to get trades for {symbol}: {e}")
            return []

