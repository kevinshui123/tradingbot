# 信号价格冲突问题分析与解决方案

## 问题描述

当前系统存在一个风险控制问题：

1. **场景**：AI持续产生信号，新信号会覆盖旧信号
2. **问题**：
   - SOL在137开空（信号A），没有开单
   - 过了一会儿在137.5开空（信号B），覆盖信号A
   - 一会儿之后在138开空（信号C），覆盖信号B
   - **但138可能接近信号A的止损位（假设止损在138）**
   - 如果信号A实际开单了，价格打到止损位138时，再在138开空是否合理？

3. **核心问题**：
   - 新信号没有检查旧信号的止损位
   - 如果新信号入场价接近旧信号止损位，说明市场已经朝着不利方向移动
   - 即使旧信号没有开单，在止损位附近开新单也可能不合理

## 当前代码逻辑

### 1. 信号生成流程
- `DebateCoordinatorAgentV2` 生成信号（包含 `entry_price`, `stop_loss`, `take_profit`）
- 通过 `unified_signal_manager.add_signal()` 添加信号
- `add_signal()` 方法目前只是简单地替换旧信号，**没有检查价格逻辑**

### 2. 持仓检查
- 系统会检查是否有持仓，如果有持仓就跳过信号生成
- 但问题是：**如果旧信号没有开单，新信号仍然会生成**

## 解决方案

### 方案1：在 `add_signal()` 中添加价格冲突检查（推荐）

**逻辑**：
1. 检查是否有旧信号
2. 如果有旧信号，检查新信号的入场价是否接近旧信号的止损位
3. 检查是否有持仓（从 `positions.json`）
4. 如果新信号入场价接近旧信号止损位：
   - **如果有持仓**：拒绝新信号（因为可能已经打到止损）
   - **如果没有持仓**：但价格已经移动到止损位附近，说明市场已经朝着不利方向移动，应该拒绝或降低置信度

**实现细节**：
- 定义"接近"的阈值：例如，新信号入场价与旧信号止损位的距离 < 0.5%（可配置）
- 检查持仓：从 `positions.json` 读取，检查是否有该币种的持仓
- 如果检测到冲突：
  - 记录日志
  - 拒绝新信号（返回 `False`）
  - 可选：降低旧信号的置信度或标记为"可能失效"

### 方案2：在信号生成阶段检查（备选）

在 `DebateCoordinatorAgentV2` 生成信号时，检查历史信号的价格逻辑。

**优点**：更早发现问题
**缺点**：需要访问信号管理器，可能增加耦合

## 推荐实现

### 修改 `src/unified_signal_manager.py` 的 `add_signal()` 方法

添加以下检查逻辑：

```python
def add_signal(self, symbol: str, signal_data: dict, source: str = 'realtime') -> bool:
    """
    添加或更新信号
    
    规则：
    1. 如果币种在执行黑名单中，拒绝添加
    2. 如果是同币种的新信号，替换旧信号
    3. 检查价格冲突：新信号入场价是否接近旧信号止损位
    4. 记录到历史
    """
    # ... 现有检查 ...
    
    # 🔥 新增：价格冲突检查
    if symbol in self.active_signals:
        old_signal = self.active_signals[symbol]
        
        # 检查价格冲突
        conflict_result = self._check_price_conflict(old_signal, signal_data, symbol)
        if not conflict_result['allowed']:
            logger.warning(
                f"⛔ {symbol} 新信号被拒绝: {conflict_result['reason']}\n"
                f"   旧信号: {old_signal.get('action')} @ {old_signal.get('entry_price')} "
                f"(止损: {old_signal.get('stop_loss')})\n"
                f"   新信号: {signal_data.get('action')} @ {signal_data.get('entry_price')} "
                f"(止损: {signal_data.get('stop_loss')})"
            )
            return False
    
    # ... 继续添加信号 ...
```

### 新增 `_check_price_conflict()` 方法

```python
def _check_price_conflict(
    self, 
    old_signal: dict, 
    new_signal: dict, 
    symbol: str
) -> dict:
    """
    检查新信号是否与旧信号存在价格冲突
    
    返回: {'allowed': bool, 'reason': str}
    """
    old_action = old_signal.get('action', '').lower()
    new_action = new_signal.get('action', '').lower()
    old_entry = old_signal.get('entry_price') or old_signal.get('entry')
    new_entry = new_signal.get('entry_price') or new_signal.get('entry')
    old_stop_loss = old_signal.get('stop_loss')
    
    # 如果缺少必要数据，允许通过（由其他检查处理）
    if not old_entry or not new_entry or not old_stop_loss:
        return {'allowed': True, 'reason': '缺少价格数据'}
    
    # 只检查同方向的信号（都是做空或都是做多）
    if old_action != new_action:
        return {'allowed': True, 'reason': '不同方向，无冲突'}
    
    # 检查是否有持仓
    has_position = self._check_has_position(symbol)
    
    # 计算新信号入场价与旧信号止损位的距离
    if old_action == 'short':
        # 做空：止损在上方，新信号入场价如果接近止损位，说明价格上涨了
        distance_to_sl = abs(new_entry - old_stop_loss) / old_entry
        if new_entry >= old_stop_loss * 0.995:  # 新入场价 >= 止损位的99.5%
            if has_position:
                return {
                    'allowed': False,
                    'reason': f'新信号入场价({new_entry})接近或超过旧信号止损位({old_stop_loss})，且已有持仓'
                }
            else:
                # 没有持仓，但价格已经移动到止损位附近，说明市场朝着不利方向移动
                return {
                    'allowed': False,
                    'reason': f'新信号入场价({new_entry})接近旧信号止损位({old_stop_loss})，市场已朝不利方向移动'
                }
    elif old_action == 'long':
        # 做多：止损在下方，新信号入场价如果接近止损位，说明价格下跌了
        distance_to_sl = abs(new_entry - old_stop_loss) / old_entry
        if new_entry <= old_stop_loss * 1.005:  # 新入场价 <= 止损位的100.5%
            if has_position:
                return {
                    'allowed': False,
                    'reason': f'新信号入场价({new_entry})接近或低于旧信号止损位({old_stop_loss})，且已有持仓'
                }
            else:
                return {
                    'allowed': False,
                    'reason': f'新信号入场价({new_entry})接近旧信号止损位({old_stop_loss})，市场已朝不利方向移动'
                }
    
    return {'allowed': True, 'reason': '无价格冲突'}

def _check_has_position(self, symbol: str) -> bool:
    """检查是否有持仓"""
    try:
        positions_file = os.path.join(self.data_dir, 'positions.json')
        if os.path.exists(positions_file):
            with open(positions_file, 'r', encoding='utf-8') as f:
                positions = json.load(f)
                return any(pos.get('symbol') == symbol for pos in positions)
    except Exception as e:
        logger.warning(f"检查持仓失败: {e}")
    return False
```

## 配置参数

可以在 `__init__` 中添加配置：

```python
# 价格冲突检查阈值（百分比）
self.price_conflict_threshold = 0.5  # 0.5%，可配置
```

## 测试场景

1. **场景1**：SOL在137开空（止损138），没有开单，新信号在138开空 → 应该拒绝
2. **场景2**：SOL在137开空（止损138），已开单，新信号在138开空 → 应该拒绝
3. **场景3**：SOL在137开空（止损138），新信号在137.2开空 → 应该允许（距离止损较远）
4. **场景4**：SOL在137开空（止损138），新信号在137做多 → 应该允许（不同方向）

## 注意事项

1. **阈值设置**：需要根据币种波动性调整，高波动币种可能需要更大的阈值
2. **历史信号**：只检查当前活跃信号，不检查历史信号（避免过度限制）
3. **日志记录**：详细记录拒绝原因，便于调试和优化
4. **性能影响**：检查持仓需要读取文件，但影响很小

