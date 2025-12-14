"""
统一信号管理器 - 管理所有交易信号的生命周期
"""

import json
import os
import glob
from datetime import datetime, timedelta
from typing import Dict, Set, Optional, List
from loguru import logger


class UnifiedSignalManager:
    """
    统一管理所有交易信号的生命周期
    
    功能：
    1. 信号更新：同币种新信号替换旧信号
    2. 执行管理：执行后停止该币种分析
    3. 删除管理：删除的信号不再显示
    4. 平仓恢复：平仓后恢复币种分析
    """
    
    def __init__(self):
        # 活跃信号池 {symbol: signal_data}
        self.active_signals: Dict[str, dict] = {}
        
        # 执行黑名单（正在持仓的币种，不再分析）
        self.execution_blacklist: Set[str] = set()
        
        # 已删除信号ID集合（特定信号ID）
        self.deleted_signal_ids: Set[str] = set()
        
        # 永久屏蔽的币种（不再接收任何信号）
        self.blocked_symbols: Set[str] = set()
        
        # 信号历史记录（所有信号）
        self.signal_history: List[dict] = []
        
        # 数据文件路径
        self.data_dir = 'data'
        self.blacklist_file = os.path.join(self.data_dir, 'execution_blacklist.json')
        self.deleted_file = os.path.join(self.data_dir, 'deleted_signal_ids.json')
        self.blocked_file = os.path.join(self.data_dir, 'blocked_symbols.json')
        self.history_file = os.path.join(self.data_dir, 'signal_history.json')
        
        # 兼容旧的deleted_signals文件（币种级别）
        self.old_deleted_file = os.path.join(self.data_dir, 'deleted_signals.json')
        
        # 加载持久化数据
        self._load_data()
        
        # 信号过期时间（小时）
        self.signal_expiry_hours = 8
        
        logger.info("✅ 统一信号管理器初始化完成")
    
    def _load_data(self):
        """加载持久化数据"""
        # 加载执行黑名单
        if os.path.exists(self.blacklist_file):
            try:
                with open(self.blacklist_file, 'r', encoding='utf-8') as f:
                    self.execution_blacklist = set(json.load(f))
                logger.info(f"📋 加载执行黑名单: {len(self.execution_blacklist)} 个币种")
            except Exception as e:
                logger.error(f"加载执行黑名单失败: {e}")
        
        # 加载已删除信号ID
        if os.path.exists(self.deleted_file):
            try:
                with open(self.deleted_file, 'r', encoding='utf-8') as f:
                    self.deleted_signal_ids = set(json.load(f))
                logger.info(f"📋 加载已删除信号ID: {len(self.deleted_signal_ids)} 个")
            except Exception as e:
                logger.error(f"加载已删除信号ID失败: {e}")
        
        # 兼容处理：迁移旧的删除数据到屏蔽列表
        if os.path.exists(self.old_deleted_file) and not os.path.exists(self.blocked_file):
            try:
                with open(self.old_deleted_file, 'r', encoding='utf-8') as f:
                    old_deleted = set(json.load(f))
                self.blocked_symbols = old_deleted
                logger.info(f"🔄 迁移旧删除列表到屏蔽列表: {len(self.blocked_symbols)} 个币种")
                # 保存到新文件
                with open(self.blocked_file, 'w', encoding='utf-8') as f:
                    json.dump(list(self.blocked_symbols), f, ensure_ascii=False)
                # 重命名旧文件
                os.rename(self.old_deleted_file, self.old_deleted_file + '.bak')
            except Exception as e:
                logger.error(f"迁移旧删除数据失败: {e}")
        
        # 加载屏蔽的币种
        if os.path.exists(self.blocked_file):
            try:
                with open(self.blocked_file, 'r', encoding='utf-8') as f:
                    self.blocked_symbols = set(json.load(f))
                logger.info(f"📋 加载屏蔽币种: {len(self.blocked_symbols)} 个")
            except Exception as e:
                logger.error(f"加载屏蔽币种失败: {e}")
        
        # 加载历史记录
        if os.path.exists(self.history_file):
            try:
                with open(self.history_file, 'r', encoding='utf-8') as f:
                    self.signal_history = json.load(f)
                # 只保留最近30天的历史
                cutoff_date = datetime.now() - timedelta(days=30)
                self.signal_history = [
                    s for s in self.signal_history 
                    if datetime.fromisoformat(s.get('timestamp', '')) > cutoff_date
                ]
                logger.info(f"📋 加载信号历史: {len(self.signal_history)} 条")
            except Exception as e:
                logger.error(f"加载信号历史失败: {e}")
    
    def _save_data(self):
        """保存持久化数据"""
        try:
            # 保存执行黑名单
            with open(self.blacklist_file, 'w', encoding='utf-8') as f:
                json.dump(list(self.execution_blacklist), f, ensure_ascii=False)
            
            # 保存已删除信号ID
            with open(self.deleted_file, 'w', encoding='utf-8') as f:
                json.dump(list(self.deleted_signal_ids), f, ensure_ascii=False)
            
            # 保存屏蔽的币种
            with open(self.blocked_file, 'w', encoding='utf-8') as f:
                json.dump(list(self.blocked_symbols), f, ensure_ascii=False)
            
            # 保存历史记录（限制大小）
            if len(self.signal_history) > 1000:
                self.signal_history = self.signal_history[-1000:]
            with open(self.history_file, 'w', encoding='utf-8') as f:
                json.dump(self.signal_history, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"保存数据失败: {e}")
    
    def _generate_signal_id(self, symbol: str, action: str, timestamp: datetime) -> str:
        """生成信号唯一ID"""
        return f"{symbol}_{action}_{timestamp.strftime('%Y%m%d_%H%M%S')}"
    
    def is_blacklisted(self, symbol: str) -> bool:
        """检查币种是否在执行黑名单中"""
        return symbol in self.execution_blacklist
    
    def add_signal(self, symbol: str, signal_data: dict, source: str = 'realtime') -> bool:
        """
        添加或更新信号
        
        规则：
        1. 如果币种在执行黑名单中，拒绝添加
        2. 如果是同币种的新信号，替换旧信号
        3. 记录到历史
        """
        # 检查黑名单
        if self.is_blacklisted(symbol):
            logger.info(f"⛔ {symbol} 在执行黑名单中，跳过信号")
            return False
        
        # 生成信号ID
        timestamp = datetime.now()
        action = signal_data.get('action', 'unknown')
        signal_id = self._generate_signal_id(symbol, action, timestamp)
        
        # 检查是否被永久屏蔽
        if symbol in self.blocked_symbols:
            logger.info(f"🚫 {symbol} 已被永久屏蔽，跳过信号")
            return False
        
        # 检查特定信号ID是否被删除
        if signal_id in self.deleted_signal_ids:
            logger.info(f"🗑️ 信号 {signal_id} 已被删除，跳过")
            return False
        
        # 检查是否需要更新
        if symbol in self.active_signals:
            old_signal = self.active_signals[symbol]
            logger.info(f"🔄 {symbol} 更新信号: {old_signal.get('signal_id')} -> {signal_id}")
        else:
            logger.info(f"➕ {symbol} 添加新信号: {signal_id}")
        
        # 更新信号
        self.active_signals[symbol] = {
            **signal_data,
            'signal_id': signal_id,
            'timestamp': timestamp.isoformat(),
            'source': source,
            'status': 'active'
        }
        
        # 记录历史
        self.signal_history.append({
            **self.active_signals[symbol],
            'event': 'add_or_update'
        })
        
        # 保存数据
        self._save_data()
        
        return True
    
    def execute_signal(self, symbol: str) -> bool:
        """
        执行信号
        
        1. 添加到执行黑名单
        2. 更新信号状态
        3. 停止该币种的后续分析
        """
        if symbol not in self.active_signals:
            logger.warning(f"❌ {symbol} 没有活跃信号")
            return False
        
        # 添加到黑名单
        self.execution_blacklist.add(symbol)
        logger.info(f"🚫 {symbol} 添加到执行黑名单，停止分析")
        
        # 更新信号状态
        self.active_signals[symbol]['status'] = 'executed'
        self.active_signals[symbol]['execution_time'] = datetime.now().isoformat()
        
        # 记录历史
        self.signal_history.append({
            **self.active_signals[symbol],
            'event': 'execute'
        })
        
        # 保存数据
        self._save_data()
        
        return True
    
    def delete_signal(self, symbol: str) -> bool:
        """
        删除当前信号（只删除当前信号，不影响后续信号生成）
        
        1. 从活跃信号中移除
        2. 记录已删除的信号ID
        3. 删除对应的信号文件
        """
        # 获取信号信息（如果存在）
        signal = self.active_signals.get(symbol, {})
        signal_id = signal.get('signal_id') if signal else None
        timestamp = signal.get('timestamp', '') if signal else ''
        
        # 如果有信号ID，添加到已删除信号ID集合（防止同一个信号重新出现）
        if signal_id:
            self.deleted_signal_ids.add(signal_id)
            logger.info(f"🗑️ 删除信号 {signal_id}")
        
        # 从活跃信号中移除
        if symbol in self.active_signals:
            del self.active_signals[symbol]
            logger.info(f"📋 从活跃列表移除 {symbol} 信号")
        
        # 删除当前信号文件（只删除当前信号，不删除历史）
        self._delete_current_signal_file(symbol)
        
        # 从活跃信号中移除（如果存在）
        if symbol in self.active_signals:
            del self.active_signals[symbol]
            logger.info(f"📊 从活跃信号中移除: {symbol}")
        
        # 记录历史（如果有信号信息）
        if signal:
            self.signal_history.append({
                **signal,
                'event': 'delete',
                'delete_time': datetime.now().isoformat()
            })
        
        # 保存数据
        self._save_data()
        
        return True
    
    def on_position_closed(self, symbol: str) -> bool:
        """
        平仓后恢复分析
        
        1. 从执行黑名单中移除
        2. 清理相关信号
        3. 恢复该币种的分析
        """
        if symbol not in self.execution_blacklist:
            logger.info(f"ℹ️ {symbol} 不在执行黑名单中")
            return False
        
        # 从黑名单中移除
        self.execution_blacklist.remove(symbol)
        logger.info(f"✅ {symbol} 从执行黑名单中移除，恢复分析")
        
        # 清理活跃信号
        if symbol in self.active_signals:
            del self.active_signals[symbol]
        
        # 记录历史
        self.signal_history.append({
            'symbol': symbol,
            'event': 'position_closed',
            'timestamp': datetime.now().isoformat()
        })
        
        # 保存数据
        self._save_data()
        
        return True
    
    def get_active_signals(self, include_short_term: bool = True) -> Dict[str, dict]:
        """
        获取所有活跃信号
        
        1. 过滤掉过期信号
        2. 过滤掉已执行信号
        3. 返回可显示的信号
        """
        active = {}
        now = datetime.now()
        
        for symbol, signal in self.active_signals.items():
            # 跳过已执行的信号
            if signal.get('status') == 'executed':
                continue
            
            # 检查过期
            timestamp = signal.get('timestamp')
            if timestamp:
                signal_time = datetime.fromisoformat(timestamp)
                age_hours = (now - signal_time).total_seconds() / 3600
                
                if age_hours > self.signal_expiry_hours:
                    logger.debug(f"⏰ {symbol} 信号已过期 ({age_hours:.1f}小时)")
                    continue
            
            # 过滤短线/长线
            is_short_term = signal.get('signal_type') == 'short_term'
            if not include_short_term and is_short_term:
                continue
            
            active[symbol] = signal
        
        return active
    
    def update_from_positions(self, positions: List[dict]):
        """
        根据持仓更新黑名单
        
        1. 有持仓的币种加入黑名单
        2. 无持仓的币种移出黑名单
        """
        current_positions = {pos.get('symbol') for pos in positions if pos.get('symbol')}
        
        # 新增的持仓
        new_positions = current_positions - self.execution_blacklist
        for symbol in new_positions:
            self.execution_blacklist.add(symbol)
            logger.info(f"🚫 {symbol} 检测到持仓，加入执行黑名单")
        
        # 已平仓的
        closed_positions = self.execution_blacklist - current_positions
        for symbol in closed_positions:
            self.on_position_closed(symbol)
        
        # 保存数据
        if new_positions or closed_positions:
            self._save_data()
    
    def clean_expired_signals(self):
        """清理过期信号"""
        now = datetime.now()
        expired = []
        
        for symbol, signal in self.active_signals.items():
            timestamp = signal.get('timestamp')
            if timestamp:
                signal_time = datetime.fromisoformat(timestamp)
                age_hours = (now - signal_time).total_seconds() / 3600
                
                if age_hours > self.signal_expiry_hours:
                    expired.append(symbol)
        
        for symbol in expired:
            logger.info(f"🧹 清理过期信号: {symbol}")
            del self.active_signals[symbol]
        
        if expired:
            self._save_data()
    
    def get_statistics(self) -> dict:
        """获取统计信息"""
        return {
            'active_signals': len(self.active_signals),
            'blacklisted_symbols': len(self.execution_blacklist),
            'deleted_signal_ids': len(self.deleted_signal_ids),
            'blocked_symbols': len(self.blocked_symbols),
            'history_records': len(self.signal_history),
            'blacklist': list(self.execution_blacklist)
        }


    def block_symbol(self, symbol: str) -> bool:
        """
        永久屏蔽币种（不再接收任何信号）
        """
        self.blocked_symbols.add(symbol)
        logger.info(f"🚫 {symbol} 已被永久屏蔽")
        
        # 如果有活跃信号，删除它
        if symbol in self.active_signals:
            del self.active_signals[symbol]
        
        # 删除该币种的所有信号文件
        self._delete_all_signal_files(symbol)
        
        # 记录历史
        self.signal_history.append({
            'symbol': symbol,
            'event': 'block',
            'timestamp': datetime.now().isoformat()
        })
        
        # 保存数据
        self._save_data()
        return True
    
    def unblock_symbol(self, symbol: str) -> bool:
        """
        解除币种屏蔽
        """
        if symbol in self.blocked_symbols:
            self.blocked_symbols.remove(symbol)
            logger.info(f"✅ {symbol} 已解除屏蔽")
            
            # 记录历史
            self.signal_history.append({
                'symbol': symbol,
                'event': 'unblock',
                'timestamp': datetime.now().isoformat()
            })
            
            # 保存数据
            self._save_data()
            return True
        return False
    
    def _delete_current_signal_file(self, symbol: str):
        """删除当前信号文件（不删除历史）"""
        try:
            # 转换symbol格式: "ETH/USDT" -> "ETH_USDT"
            symbol_str = symbol.replace('/', '_')
            
            # 删除当前信号文件
            current_file = os.path.join("signals", f"{symbol_str}_short_term_current.json")
            if os.path.exists(current_file):
                os.remove(current_file)
                logger.info(f"✅ 删除当前信号文件: {current_file}")
            
        except Exception as e:
            logger.error(f"删除当前信号文件失败: {e}")
    
    def _delete_all_signal_files(self, symbol: str):
        """删除指定币种的所有信号文件（用于屏蔽币种）"""
        try:
            import glob
            # 转换symbol格式: "ETH/USDT" -> "ETH_USDT"
            symbol_str = symbol.replace('/', '_')
            
            # 查找该币种的所有信号文件
            files_to_delete = []
            
            # 当前信号文件
            current_file = os.path.join("signals", f"{symbol_str}_short_term_current.json")
            if os.path.exists(current_file):
                files_to_delete.append(current_file)
                
            # 旧格式的文件
            old_pattern = os.path.join("signals", f"*{symbol_str}*short_term*.json")
            old_files = glob.glob(old_pattern)
            files_to_delete.extend(old_files)
            
            deleted_count = 0
            for file_path in files_to_delete:
                try:
                    # 不删除已执行的信号文件
                    if 'executed' in file_path:
                        continue
                        
                    os.remove(file_path)
                    logger.info(f"✅ 删除信号文件: {file_path}")
                    deleted_count += 1
                except Exception as e:
                    logger.warning(f"删除文件 {file_path} 时出错: {e}")
            
            if deleted_count > 0:
                logger.info(f"📁 共删除 {deleted_count} 个 {symbol} 的信号文件")
        except Exception as e:
            logger.error(f"删除所有信号文件失败: {e}")


# 全局实例
unified_signal_manager = UnifiedSignalManager()
