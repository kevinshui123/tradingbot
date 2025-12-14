#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
信号生命周期管理器
负责跟踪信号从生成到执行完成的整个过程
"""

import os
import json
import shutil
import logging
from datetime import datetime
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)


class SignalManager:
    """信号管理器"""
    
    def __init__(self):
        self.executed_signals_file = 'data/executed_signals.json'
        self.signals_dir = 'signals'
        self.executed_dir = os.path.join(self.signals_dir, 'executed')
        
        # 确保目录存在
        os.makedirs(self.executed_dir, exist_ok=True)
        os.makedirs('data', exist_ok=True)
        
        # 初始化执行记录文件
        if not os.path.exists(self.executed_signals_file):
            with open(self.executed_signals_file, 'w') as f:
                json.dump([], f)
    
    def record_signal_execution(self, symbol: str, entry_price: float, 
                              action: str, signal_type: str = 'short_term',
                              additional_info: Optional[Dict[str, Any]] = None):
        """
        记录信号已被执行（开仓）
        
        Args:
            symbol: 交易对，如 'ETH/USDT'
            entry_price: 入场价格
            action: 'long' or 'short'
            signal_type: 信号类型，默认'short_term'
            additional_info: 额外信息
        """
        try:
            # 读取现有记录
            records = []
            if os.path.exists(self.executed_signals_file):
                with open(self.executed_signals_file, 'r', encoding='utf-8') as f:
                    records = json.load(f)
            
            # 添加新记录
            record = {
                'symbol': symbol,
                'entry_price': entry_price,
                'action': action,
                'signal_type': signal_type,
                'executed_at': datetime.now().isoformat(),
                'status': 'open',  # open, closed
            }
            
            if additional_info:
                record.update(additional_info)
            
            records.append(record)
            
            # 保存记录
            with open(self.executed_signals_file, 'w', encoding='utf-8') as f:
                json.dump(records, f, indent=2, ensure_ascii=False)
            
            logger.info(f"✅ 记录信号执行: {symbol} {action} @ {entry_price}")
            
        except Exception as e:
            logger.error(f"❌ 记录信号执行失败: {e}")
    
    def mark_signal_closed(self, symbol: str, entry_price: float, 
                          exit_price: float, pnl: float = 0.0):
        """
        标记信号已平仓
        
        Args:
            symbol: 交易对
            entry_price: 入场价格（用于匹配）
            exit_price: 出场价格
            pnl: 盈亏
        """
        try:
            # 读取记录
            records = []
            if os.path.exists(self.executed_signals_file):
                with open(self.executed_signals_file, 'r', encoding='utf-8') as f:
                    records = json.load(f)
            
            # 查找并更新记录
            updated = False
            for record in records:
                if (record['symbol'] == symbol and 
                    abs(record['entry_price'] - entry_price) < 0.001 and
                    record.get('status') == 'open'):
                    
                    record['status'] = 'closed'
                    record['closed_at'] = datetime.now().isoformat()
                    record['exit_price'] = exit_price
                    record['pnl'] = pnl
                    updated = True
                    break
            
            if updated:
                # 保存更新后的记录
                with open(self.executed_signals_file, 'w', encoding='utf-8') as f:
                    json.dump(records, f, indent=2, ensure_ascii=False)
                
                logger.info(f"✅ 标记信号已平仓: {symbol} @ {exit_price} (PnL: {pnl:.2f}%)")
                
                # 移动信号文件到executed目录
                self._move_signal_file_to_executed(symbol, entry_price)
            else:
                logger.warning(f"⚠️ 未找到匹配的开仓记录: {symbol} @ {entry_price}")
            
        except Exception as e:
            logger.error(f"❌ 标记信号平仓失败: {e}")
    
    def _move_signal_file_to_executed(self, symbol: str, entry_price: float):
        """移动信号文件到executed目录"""
        try:
            # 查找匹配的信号文件
            symbol_normalized = symbol.replace('/', '_')
            pattern = f"*_{symbol_normalized}_*_*.json"
            
            import glob
            signal_files = glob.glob(os.path.join(self.signals_dir, pattern))
            
            for signal_file in signal_files:
                # 读取文件检查入场价格
                try:
                    with open(signal_file, 'r', encoding='utf-8') as f:
                        signal_data = json.load(f)
                    
                    # 如果入场价格匹配，移动文件
                    if abs(signal_data.get('entry_price', 0) - entry_price) < 0.001:
                        filename = os.path.basename(signal_file)
                        destination = os.path.join(self.executed_dir, filename)
                        shutil.move(signal_file, destination)
                        logger.info(f"📁 已移动信号文件到executed: {filename}")
                        break
                except Exception as e:
                    logger.debug(f"处理信号文件失败 {signal_file}: {e}")
                    
        except Exception as e:
            logger.error(f"❌ 移动信号文件失败: {e}")
    
    def is_signal_executed(self, symbol: str, entry_price: float) -> bool:
        """
        检查信号是否已被执行
        
        Returns:
            True if executed, False otherwise
        """
        try:
            if os.path.exists(self.executed_signals_file):
                with open(self.executed_signals_file, 'r', encoding='utf-8') as f:
                    records = json.load(f)
                
                for record in records:
                    if (record['symbol'] == symbol and 
                        abs(record['entry_price'] - entry_price) < 0.001):
                        return True
            
            return False
            
        except Exception as e:
            logger.error(f"❌ 检查信号执行状态失败: {e}")
            return False
    
    def cleanup_old_records(self, days: int = 30):
        """清理旧的执行记录（默认30天）"""
        try:
            from datetime import datetime, timedelta
            
            if not os.path.exists(self.executed_signals_file):
                return
            
            with open(self.executed_signals_file, 'r', encoding='utf-8') as f:
                records = json.load(f)
            
            # 过滤出近期记录
            cutoff_date = datetime.now() - timedelta(days=days)
            new_records = []
            
            for record in records:
                try:
                    record_date = datetime.fromisoformat(record.get('executed_at', ''))
                    if record_date > cutoff_date:
                        new_records.append(record)
                except:
                    # 保留无法解析日期的记录
                    new_records.append(record)
            
            # 保存过滤后的记录
            with open(self.executed_signals_file, 'w', encoding='utf-8') as f:
                json.dump(new_records, f, indent=2, ensure_ascii=False)
            
            removed_count = len(records) - len(new_records)
            if removed_count > 0:
                logger.info(f"🧹 清理了 {removed_count} 条旧执行记录")
                
        except Exception as e:
            logger.error(f"❌ 清理旧记录失败: {e}")


# 单例实例
signal_manager = SignalManager()
