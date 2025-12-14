# 短线策略重构计划

## 需求概述

1. **禁止短线策略中的量化分析**：直接让trend AI输出理想入场价格和止损止盈
2. **价格检查逻辑**：如果价格没有到最佳入场价就hold
3. **AI记忆功能**：让AI参考上一次分析的结果和过程
4. **持仓监控AI必须开启**：确保不受影响
5. **量化分析开关**：能一键启动/关闭量化分析

---

## 详细修改计划

### 阶段1：配置开关设计

**文件：`config.py`**

添加配置项：
```python
# 短线策略配置
SHORT_TERM_USE_QUANT_ANALYSIS: bool = False  # 🔥 是否使用量化分析（False=直接使用AI输出）
SHORT_TERM_AI_MEMORY_ENABLED: bool = True   # 🔥 是否启用AI记忆功能
SHORT_TERM_MEMORY_FILE: str = 'data/ai_trend_memory.json'  # AI记忆文件路径
```

**修改位置：**
- 在 `Config` 类中添加上述配置项
- 支持环境变量覆盖：`USE_QUANT_ANALYSIS=false`

---

### 阶段2：AI记忆系统

**文件：`src/ai_trend_analyzer.py`**

**2.1 添加记忆存储方法**
```python
def _load_previous_analysis(self, symbol: str) -> Optional[Dict]:
    """加载上一次分析结果"""
    
def _save_analysis_memory(self, symbol: str, analysis_result: Dict):
    """保存分析结果到记忆文件"""
```

**2.2 修改 `_call_deepseek_api` 方法**
- 在构建prompt时，读取上一次分析结果
- 将上一次分析的关键信息（市场周期、Always In方向、入场价格、止损止盈等）添加到prompt中
- 要求AI参考上一次分析，说明变化和连续性

**2.3 修改 `analyze_trend` 方法**
- 在分析完成后，保存结果到记忆文件
- 记忆文件格式：`{symbol: {timestamp, analysis_result}}`

**记忆文件结构：**
```json
{
  "BTC/USDT": {
    "last_analysis_time": "2025-11-28T06:00:00",
    "market_cycle": "宽幅通道",
    "always_in_direction": "Always In Long",
    "trend_strength": "强",
    "entry_zone": {"min": 91500, "optimal": 91600, "max": 91700},
    "stop_loss": 91300,
    "take_profit": 92000,
    "suggestion": "long",
    "strategy_reasoning": "..."
  }
}
```

---

### 阶段3：修改Prompt要求AI输出价格

**文件：`src/ai_trend_analyzer.py` 和 `docs/optimized_ai_prompt.md`**

**3.1 在prompt中明确要求：**
- AI必须输出 `ideal_entry_price`（理想入场价格）
- AI必须输出 `stop_loss_price`（止损价格）
- AI必须输出 `take_profit_price`（止盈价格）
- AI必须说明为什么选择这些价格（基于Swing点、H2/L2架构等）

**3.2 在输出格式中添加：**
```json
{
  "trade_setup": {
    "ideal_entry_price": 91600.0,  // 🔥 理想入场价格（必须）
    "stop_loss_price": 91300.0,     // 🔥 止损价格（必须）
    "take_profit_price": 92000.0,   // 🔥 止盈价格（必须）
    "entry_zone": {"min": 91500, "optimal": 91600, "max": 91700},
    "entry_timing": "immediate/wait_pullback/wait_breakout/not_ready",
    "price_reasoning": "入场价基于H2架构在$91600，止损设在Swing Low $91300下方，止盈目标$92000（Swing High附近）"
  }
}
```

**3.3 添加上一次分析参考：**
```json
{
  "previous_analysis_reference": {
    "last_analysis_time": "2025-11-28T05:50:00",
    "last_market_cycle": "宽幅通道",
    "last_always_in": "Always In Long",
    "last_entry_price": 91500,
    "changes_since_last": "价格从$91500上涨到$91600，H2架构已形成，建议入场价格上调至$91600"
  }
}
```

---

### 阶段4：修改短线策略逻辑

**文件：`src/ai_analyzer.py` 的 `_analyze_short_term_parallel` 方法**

**4.1 添加量化分析开关检查**
```python
# 在方法开头添加
from config import config
USE_QUANT = config.SHORT_TERM_USE_QUANT_ANALYSIS

if not USE_QUANT:
    # 🔥 直接使用AI输出，跳过量化分析
    logger.info(f"⚡ {symbol} - 量化分析已禁用，直接使用AI趋势分析")
    # 直接调用AI趋势分析，获取价格和止损止盈
    # 检查价格是否到达理想入场价
    # 如果未到达，返回hold
else:
    # 原有的三层量化分析逻辑
    ...
```

**4.2 简化流程（当USE_QUANT=False时）：**
```python
# 1. 直接调用AI趋势分析
ai_result = ShortTermStrategy._ai_trend_analyzer.analyze_trend(...)

# 2. 从AI结果中提取价格信息
ideal_entry = ai_result.get('trade_setup', {}).get('ideal_entry_price')
stop_loss = ai_result.get('trade_setup', {}).get('stop_loss_price')
take_profit = ai_result.get('trade_setup', {}).get('take_profit_price')
current_price = market_data.get('price', {}).get('current', 0)

# 3. 价格检查逻辑
if ideal_entry:
    price_diff_pct = abs(current_price - ideal_entry) / ideal_entry * 100
    if price_diff_pct > 0.5:  # 如果价格差距>0.5%，hold
        logger.info(f"⏳ {symbol} - 价格未到达理想入场价（当前${current_price:.2f}，目标${ideal_entry:.2f}，差距{price_diff_pct:.2f}%）")
        return None  # 返回hold
    
    # 4. 如果价格到达，创建TradingDecision
    decision = TradingDecision(
        action=ai_result['suggestion'],
        symbol=symbol,
        entry_price=ideal_entry,
        stop_loss=stop_loss,
        take_profit=take_profit,
        ...
    )
    return decision
```

---

### 阶段5：价格检查逻辑

**文件：`src/ai_analyzer.py`**

**5.1 添加价格检查函数**
```python
def _check_entry_price_reached(
    self,
    current_price: float,
    ideal_entry: float,
    entry_zone: Dict = None,
    tolerance_pct: float = 0.5
) -> bool:
    """
    检查价格是否到达理想入场价
    
    Args:
        current_price: 当前价格
        ideal_entry: 理想入场价格
        entry_zone: 入场区间（可选）
        tolerance_pct: 容差百分比（默认0.5%）
    
    Returns:
        bool: True表示价格已到达，可以入场
    """
    if not ideal_entry or ideal_entry <= 0:
        return False
    
    # 如果有entry_zone，检查是否在区间内
    if entry_zone:
        min_price = entry_zone.get('min', ideal_entry)
        max_price = entry_zone.get('max', ideal_entry)
        if min_price <= current_price <= max_price:
            return True
        return False
    
    # 否则检查是否在容差范围内
    price_diff_pct = abs(current_price - ideal_entry) / ideal_entry * 100
    return price_diff_pct <= tolerance_pct
```

**5.2 在决策逻辑中使用**
- 如果价格未到达，返回 `None`（hold）
- 如果价格到达，继续生成交易决策

---

### 阶段6：确保持仓监控AI不受影响

**文件：`agents/execution/risk_manager_agent.py`**

**检查点：**
1. ✅ `RiskManagerAgent` 是独立的Agent，不依赖短线策略的量化分析
2. ✅ 持仓监控逻辑在 `_handle_position_update` 中，独立运行
3. ✅ 不需要修改，确保继续运行

**验证：**
- 检查 `risk_manager_agent.py` 中是否有对 `ShortTermStrategy` 的依赖
- 如果没有，则不受影响

---

## 实施步骤

### Step 1: 添加配置开关
- [ ] 在 `config.py` 中添加 `SHORT_TERM_USE_QUANT_ANALYSIS` 等配置
- [ ] 添加环境变量支持

### Step 2: 实现AI记忆系统
- [ ] 创建记忆文件读写方法
- [ ] 修改 `_call_deepseek_api` 添加上一次分析信息
- [ ] 修改 `analyze_trend` 保存分析结果

### Step 3: 更新Prompt
- [ ] 在prompt中要求AI输出理想入场价、止损、止盈
- [ ] 添加上一次分析参考部分
- [ ] 更新输出格式要求

### Step 4: 修改短线策略逻辑
- [ ] 在 `_analyze_short_term_parallel` 中添加开关检查
- [ ] 实现简化流程（直接使用AI输出）
- [ ] 添加价格检查逻辑

### Step 5: 测试和验证
- [ ] 测试量化分析关闭时的流程
- [ ] 测试价格检查逻辑
- [ ] 测试AI记忆功能
- [ ] 验证持仓监控AI不受影响

---

## 关键修改点总结

1. **config.py**: 添加 `SHORT_TERM_USE_QUANT_ANALYSIS = False`
2. **ai_trend_analyzer.py**: 
   - 添加记忆读写方法
   - 修改prompt添加上一次分析参考
   - 要求AI输出理想入场价、止损、止盈
3. **ai_analyzer.py**: 
   - 在 `_analyze_short_term_parallel` 中添加开关检查
   - 实现简化流程（跳过量化分析）
   - 添加价格检查逻辑
4. **docs/optimized_ai_prompt.md**: 更新prompt要求

---

## 风险点

1. **AI记忆文件可能很大**：需要定期清理（保留最近N次分析）
2. **价格检查可能过于严格**：需要可配置的容差
3. **持仓监控AI**：确保完全独立，不受影响

---

## 回滚方案

如果出现问题，可以通过设置 `SHORT_TERM_USE_QUANT_ANALYSIS = True` 快速回滚到原有逻辑。

