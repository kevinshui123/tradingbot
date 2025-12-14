# Prompt和代码修改详细方案

## 需要修改的文件清单

### 1. 核心文件
- ✅ `src/tradingview_compatible_indicators.py` - **新建**：技术指标计算模块
- ✅ `src/data_collector.py` - **修改**：集成技术指标计算
- ✅ `src/ai_analyzer.py` - **修改**：在prompt中添加技术指标章节
- ✅ `docs/ai_trend_analyzer_prompt.md` - **修改**：添加技术指标分析章节

### 2. 可选文件（如果需要）
- `src/ai_trend_analyzer.py` - 如果也使用技术指标，需要修改
- `agents/researchers/debate_coordinator_agent_v2.py` - 如果传递技术指标数据

---

## 第一部分：新建技术指标计算模块

### 文件：`src/tradingview_compatible_indicators.py`

**完整代码**：见 `docs/talib_complete_implementation_plan.md` 第一部分

**关键功能**：
- `calculate_all_indicators()` - 计算所有指标
- `calculate_oscillators()` - 计算震荡指标
- `calculate_moving_averages()` - 计算移动平均线
- `calculate_pivot_points()` - 计算枢轴点
- `generate_summary()` - 生成摘要和趋势强度

**输出格式**：
```python
{
    'oscillators': {...},  # 11个震荡指标
    'moving_averages': {...},  # 15个移动平均线
    'pivot_points': {...},  # 4种枢轴点
    'summary': {
        'overall_signal': 'buy',  # 综合信号
        'trend_strength': 0.65  # 趋势强度（基于综合信号）
    }
}
```

---

## 第二部分：修改DataCollector

### 文件：`src/data_collector.py`

### 修改点1：导入新模块

**位置**：文件开头，约第20-25行

**修改前**：
```python
from src.okx_adapter import OKXAdapter
from src.advanced_indicators import AdvancedIndicators
from src.smart_money_analyzer import SmartMoneyAnalyzer
```

**修改后**：
```python
from src.okx_adapter import OKXAdapter
from src.advanced_indicators import AdvancedIndicators
from src.smart_money_analyzer import SmartMoneyAnalyzer
from src.tradingview_compatible_indicators import TradingViewCompatibleIndicators  # 🔥 新增
```

### 修改点2：在`collect_market_data()`中添加技术指标计算

**位置**：`async def collect_market_data(self, symbol: str)` 函数中，约第82-130行

**找到位置**：在函数返回`market_data`之前，添加技术指标计算

**修改示例**：
```python
async def collect_market_data(self, symbol: str) -> Dict[str, Any]:
    """采集指定交易对的所有市场数据"""
    # ... 现有代码（获取价格、订单簿、Delta等）...
    
    # 🔥🔥🔥 新增：计算多时间周期技术指标
    technical_indicators = {}
    timeframes = ['5m', '15m', '30m', '1h', '2h', '4h', '1d']  # 不包括1w和1M
    
    current_price = price_data.get('current', 0)
    
    for tf in timeframes:
        try:
            # 获取K线数据（需要足够的数据，至少200根）
            klines_tf = await self.adapter.get_klines(symbol, tf, 200)
            
            if klines_tf is not None and len(klines_tf) >= 50:
                # 转换为DataFrame（如果还不是）
                if isinstance(klines_tf, pd.DataFrame):
                    klines_df = klines_tf
                else:
                    # 如果是列表格式，转换为DataFrame
                    klines_df = pd.DataFrame(klines_tf, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
                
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
                    logger.info(f"✅ {symbol} {tf} 技术指标计算完成 - 趋势强度: {indicators.get('summary', {}).get('trend_strength', 0):.2f}")
            else:
                logger.warning(f"⚠️ {symbol} {tf} K线数据不足（{len(klines_tf) if klines_tf is not None else 0}根，需要至少50根）")
        except Exception as e:
            logger.warning(f"⚠️ {symbol} {tf} 技术指标计算失败: {e}")
            import traceback
            logger.debug(traceback.format_exc())
    
    # 添加到返回数据
    market_data = {
        # ... 现有字段 ...
        'technical_indicators': technical_indicators,  # 🔥 新增：多时间周期技术指标
    }
    
    return market_data
```

**注意事项**：
- 确保K线数据格式正确（DataFrame格式，包含open, high, low, close, volume列）
- 如果K线数据是列表格式，需要转换为DataFrame
- 处理数据类型（确保数值类型正确）

---

## 第三部分：修改AI Analyzer - 添加技术指标到Prompt

### 文件：`src/ai_analyzer.py`

### 修改点1：创建技术指标格式化函数

**位置**：在`AIAnalyzer`类中添加新方法，约在第1400行附近（`_build_prompt_for_new_position_original`之前）

**新增函数**：
```python
def _build_technical_indicators_section(self, market_data: Dict[str, Any]) -> str:
    """
    构建技术指标分析章节（用于添加到prompt）
    
    Args:
        market_data: 市场数据（包含technical_indicators）
    
    Returns:
        格式化的技术指标文本
    """
    technical_indicators = market_data.get('technical_indicators', {})
    if not technical_indicators:
        return "\n### 【技术指标辅助验证】\n\n⚠️ 技术指标数据不可用，跳过验证。\n"
    
    sections = []
    sections.append("\n### 【技术指标辅助验证】🔥🔥🔥\n")
    sections.append("\n**⚠️ 重要说明：技术指标是辅助工具，不是决策依据！**\n")
    sections.append("\n**核心原则：**\n")
    sections.append("1. **价格行为分析是主要依据**：你仍然需要基于Al Brooks框架进行价格行为分析\n")
    sections.append("2. **技术指标用于验证**：技术指标可以验证你的价格行为分析是否正确\n")
    sections.append("3. **双重验证机制**：价格行为 + 技术指标 = 更准确的判断\n")
    
    # 按时间周期组织（5m, 15m, 1h, 4h最重要）
    priority_timeframes = ['5m', '15m', '1h', '4h']
    other_timeframes = ['30m', '2h', '1d']
    
    # 优先显示重要时间周期
    for tf in priority_timeframes:
        if tf not in technical_indicators:
            continue
        
        indicators = technical_indicators[tf]
        summary = indicators.get('summary', {})
        
        sections.append(f"\n**{tf.upper()}时间周期技术指标：**\n")
        
        # 震荡指标
        oscillators = indicators.get('oscillators', {})
        if oscillators:
            sections.append("- **震荡指标：**\n")
            for name, data in oscillators.items():
                value = data.get('value', 0)
                signal = data.get('signal', 'neutral')
                signal_emoji = {'buy': '🟢', 'sell': '🔴', 'neutral': '⚪', 'strong_buy': '🟢🟢', 'strong_sell': '🔴🔴'}.get(signal, '⚪')
                sections.append(f"  - {name}: {value:.2f} ({signal_emoji} {signal})\n")
        
        # 移动平均线（只显示关键的几个）
        moving_averages = indicators.get('moving_averages', {})
        if moving_averages:
            sections.append("- **移动平均线（关键）：**\n")
            # 只显示EMA(10, 20, 50, 200)和SMA(10, 20, 50, 200)
            key_mas = ['指数移动平均线(10)', '指数移动平均线(20)', '指数移动平均线(50)', 
                      '指数移动平均线(200)', '简单移动平均线(10)', '简单移动平均线(20)', 
                      '简单移动平均线(50)', '简单移动平均线(200)']
            for name in key_mas:
                if name in moving_averages:
                    data = moving_averages[name]
                    value = data.get('value', 0)
                    signal = data.get('signal', 'neutral')
                    signal_emoji = {'buy': '🟢', 'sell': '🔴', 'neutral': '⚪'}.get(signal, '⚪')
                    sections.append(f"  - {name}: {value:.2f} ({signal_emoji} {signal})\n")
        
        # 综合信号和趋势强度（关键！）
        overall = summary.get('overall', {})
        overall_signal = summary.get('overall_signal', 'neutral')
        trend_strength = summary.get('trend_strength', 0.5)
        
        sections.append(f"- **综合信号：**\n")
        sections.append(f"  - 震荡指标：买入 {overall.get('buy', 0)}个，中立 {overall.get('neutral', 0)}个，卖出 {overall.get('sell', 0)}个\n")
        sections.append(f"  - 综合信号：{overall_signal}\n")
        sections.append(f"  - **趋势强度：{trend_strength:.2f}** ({'强趋势' if trend_strength > 0.7 else '中等趋势' if trend_strength > 0.4 else '弱趋势'}) ← **关键：用于判断位置要求**\n")
    
    # 其他时间周期（简要显示）
    for tf in other_timeframes:
        if tf not in technical_indicators:
            continue
        
        indicators = technical_indicators[tf]
        summary = indicators.get('summary', {})
        trend_strength = summary.get('trend_strength', 0.5)
        overall_signal = summary.get('overall_signal', 'neutral')
        
        sections.append(f"\n**{tf.upper()}时间周期：** 综合信号={overall_signal}，趋势强度={trend_strength:.2f}\n")
    
    # 添加使用指引
    sections.append("\n**📋 技术指标使用指引：**\n")
    sections.append("1. **趋势强度决定位置要求**：\n")
    sections.append("   - 趋势强度 > 0.7（强趋势）：可以适当放宽位置要求\n")
    sections.append("   - 趋势强度 0.4-0.7（中等趋势）：位置要求正常\n")
    sections.append("   - 趋势强度 < 0.4（弱趋势）：严格执行位置要求，位置不佳时禁止开单\n")
    sections.append("2. **信号一致性检查**：\n")
    sections.append("   - 如果价格行为判断为long，技术指标也显示买入 → ✅ 增强置信度\n")
    sections.append("   - 如果价格行为判断为long，技术指标显示卖出 → ❌ 降低置信度，谨慎执行\n")
    sections.append("3. **5分钟入场时机检查**：\n")
    sections.append("   - 如果5M在15M低位做空，且趋势强度 < 0.4 → ❌ 绝对禁止\n")
    sections.append("   - 如果5M在15M高位做多，且趋势强度 < 0.4 → ❌ 绝对禁止\n")
    sections.append("   - 如果趋势强度 > 0.7，可以适当放宽位置要求（但位置不能太差）\n")
    
    return "".join(sections)
```

### 修改点2：在`_build_prompt_for_new_position_original()`中添加技术指标章节

**位置**：`_build_prompt_for_new_position_original()`函数中，约第1662行（构建prompt的地方）

**找到位置**：在`prompt = f"""你是一位拥有10年经验的...`之后，在V5-V7评分章节之后添加

**修改示例**：
```python
def _build_prompt_for_new_position_original(
    self, 
    market_data: Dict[str, Any], 
    positions: List[Dict[str, Any]] = None,
    v5_scores: Dict[str, Any] = None
) -> str:
    """为新开仓构建提示词（原始版本 + V5-V7评分系统）"""
    # ... 现有代码（计算V5-V7评分等）...
    
    # 🔥 新增：构建技术指标章节
    technical_indicators_section = self._build_technical_indicators_section(market_data)
    
    # 构建完整提示词（V5-V7评分前置）
    prompt = f"""你是一位拥有10年经验的加密货币合约交易专家和量化分析师。

你擅长：
1. 多时间框架技术分析（从1分钟到日线的全局视角）
2. 市场微观结构分析
3. 资金流向和多空力量对比
4. 合约交易风险管理
5. 最优杠杆倍数计算
6. 精确的入场和出场时机把握

⚠️ **重要：V5-V7评分系统已为你预先计算好**
- V5开仓条件评分告诉你信号是否有效（≥55分）
- V7入场时机评分告诉你现在能不能入场（≥65分，从70分降低）
- 你必须严格遵守这两层评分的决策逻辑
- 在reasoning中必须引用具体的评分维度和分数

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

{v5_v7_scoring_section}

{technical_indicators_section}  # 🔥 新增：技术指标章节

请基于以上V5-V7评分结果、技术指标验证和以下详细市场数据进行决策：

{tf_summary}

## 当前市场数据 - {market_data['symbol']}

### 价格信息
- 当前价格: ${current_price:.8f} (完整精度，不要四舍五入)
- 24小时涨跌: {change_24h*100:.2f}%
- 24小时成交量: ${volume_24h:,.0f}

# ... 其余现有代码保持不变 ...
"""
    return prompt
```

### 修改点3：在`synthesize_signal()`中传递技术指标数据

**位置**：`async def synthesize_signal()`函数中，约第2406行

**检查**：确保`market_data`包含`technical_indicators`字段

**如果market_data没有technical_indicators**：
- 检查`DataCollector`是否正确计算并传递了技术指标
- 确保数据流：`DataCollector.collect_market_data()` → `synthesize_signal()` → `_build_prompt_for_new_position_original()`

---

## 第四部分：修改AI Prompt文档

### 文件：`docs/ai_trend_analyzer_prompt.md`

### 修改点：在"【第二步】始终入场方向判断"之后添加技术指标章节

**位置**：约第198行（"### 【第二步】始终入场方向（Always In Direction）+ 趋势强度思考 🔥"之后）

**新增内容**：
```markdown
---

### 【第二步补充】技术指标辅助验证 🔥🔥🔥

**⚠️ 重要说明：技术指标是辅助工具，不是决策依据！**

**核心原则：**
1. **价格行为分析是主要依据**：你仍然需要基于Al Brooks框架进行价格行为分析
2. **技术指标用于验证**：技术指标可以验证你的价格行为分析是否正确
3. **双重验证机制**：价格行为 + 技术指标 = 更准确的判断

**你现在可以获得详细的技术指标数据（类似TradingView仪表板），包括：**

**1. 多时间周期技术指标：**
- **5分钟指标**：用于精确入场时机验证
- **15分钟指标**：用于主要决策周期验证
- **1小时指标**：用于趋势方向验证
- **4小时指标**：用于宏观背景验证

**2. 技术指标综合信号：**

每个时间周期都有综合信号，格式如下：

```
技术指标（5分钟）：
- 震荡指标：卖出 3个，中立 6个，买入 2个 → 综合：中立
- 移动平均线：卖出 6个，中立 1个，买入 8个 → 综合：买入
- 总结：卖出 9个，中立 7个，买入 10个 → 综合：中立
- 趋势强度：0.45（弱趋势）← **关键：趋势强度弱，严格执行位置要求**

技术指标（15分钟）：
- 总结：卖出 5个，中立 8个，买入 13个 → 综合：买入
- 趋势强度：0.65（中等趋势）

技术指标（1小时）：
- 总结：卖出 2个，中立 5个，买入 19个 → 综合：强烈买入
- 趋势强度：0.85（强趋势）← **关键：趋势强度强，可以适当放宽位置要求**
```

**3. 趋势强度判断（基于综合信号）：**

**趋势强度不是基于ADX，而是基于综合信号：**

- **强趋势（趋势强度 > 0.7）**：
  - 综合信号显示"强烈买入"或"强烈卖出"
  - 买入/卖出数量远大于对立数量（比例 > 60%）
  - **含义**：技术指标强烈支持某个方向
  - **影响**：可以适当放宽位置要求（但位置不能太差）

- **中等趋势（趋势强度 0.4-0.7）**：
  - 综合信号显示"买入"或"卖出"
  - 买入/卖出数量大于对立数量（比例 30-60%）
  - **含义**：技术指标支持某个方向，但不强烈
  - **影响**：位置要求正常，不能放宽

- **弱趋势（趋势强度 < 0.4）**：
  - 综合信号显示"中立"
  - 买入和卖出数量接近（比例 < 30%）
  - **含义**：技术指标没有明确方向
  - **影响**：严格执行位置要求，位置不佳时禁止开单

**4. 使用技术指标的流程：**

**步骤1：先进行价格行为分析（原有逻辑）**
- 分析市场周期
- 判断Always In方向
- 识别K线架构
- 分析Price Action模式
- 得出初步判断：long/short/hold

**步骤2：查看技术指标验证（新增）**
- 查看多时间周期的综合信号
- 计算趋势强度
- 检查技术指标是否支持价格行为判断

**步骤3：综合判断（双重验证）**

**情况A：价格行为和技术指标一致**
- ✅ **增强置信度**：如果价格行为判断为long，技术指标也显示买入
- ✅ **正常执行**：可以按照价格行为分析的结果执行
- ✅ **可以适当放宽位置要求**：如果趋势强度 > 0.7

**情况B：价格行为和技术指标部分一致**
- ⚠️ **保持谨慎**：如果价格行为判断为long，技术指标显示中立
- ⚠️ **正常执行**：可以执行，但需要更严格的位置要求
- ⚠️ **不能放宽位置要求**：即使趋势强度较高

**情况C：价格行为和技术指标冲突**
- ❌ **降低置信度**：如果价格行为判断为long，技术指标显示卖出
- ❌ **谨慎执行或拒绝**：需要重新审视价格行为分析
- ❌ **严格执行位置要求**：如果仍要执行，位置必须非常好

**情况D：技术指标显示弱趋势**
- ❌ **严格执行位置要求**：无论价格行为如何，位置不佳时禁止开单
- ❌ **5M在15M低位做空**：如果趋势强度 < 0.4，绝对禁止
- ❌ **5M在15M高位做多**：如果趋势强度 < 0.4，绝对禁止

**5. 5分钟入场时机的技术指标检查：**

在做5分钟入场时机判断时，必须检查技术指标：

- [ ] **技术指标综合信号是什么？**（买入/卖出/中立）
  - 如果与价格行为判断一致：✅ 支持
  - 如果与价格行为判断冲突：❌ 警告

- [ ] **趋势强度是多少？**（0-1）
  - 趋势强度 > 0.7：强趋势，可以适当放宽位置要求
  - 趋势强度 0.4-0.7：中等趋势，位置要求正常
  - 趋势强度 < 0.4：弱趋势，严格执行位置要求

- [ ] **如果位置不佳，趋势强度是否足够强？**
  - 如果5M在15M低位做空：
    - 趋势强度 > 0.7：可以开单（但需谨慎）
    - 趋势强度 < 0.4：**绝对禁止**
  - 如果5M在15M高位做多：
    - 趋势强度 > 0.7：可以开单（但需谨慎）
    - 趋势强度 < 0.4：**绝对禁止**

- [ ] **多时间周期是否一致？**
  - 5M、15M、1H指标都支持：✅ 信号更强
  - 5M、15M、1H指标不一致：⚠️ 需要谨慎

**6. 最终判断逻辑：**

```
价格行为分析结果 + 技术指标验证 = 最终判断

如果价格行为判断为long：
  - 技术指标也显示买入 → ✅ 增强置信度，正常执行
  - 技术指标显示中立 → ⚠️ 保持谨慎，正常执行
  - 技术指标显示卖出 → ❌ 降低置信度，谨慎执行或拒绝

如果价格行为判断为short：
  - 技术指标也显示卖出 → ✅ 增强置信度，正常执行
  - 技术指标显示中立 → ⚠️ 保持谨慎，正常执行
  - 技术指标显示买入 → ❌ 降低置信度，谨慎执行或拒绝

如果位置不佳：
  - 趋势强度 > 0.7 → ⚠️ 可以开单，但需谨慎
  - 趋势强度 < 0.4 → ❌ 绝对禁止开单
```

---

```

---

## 第五部分：修改位置检查逻辑（可选）

### 文件：`src/unified_signal_manager.py` 或 `src/ai_analyzer.py`

### 修改点：在5分钟入场时机检查时，考虑技术指标趋势强度

**位置**：在信号生成或验证的地方

**新增函数**（可选）：
```python
def check_5m_entry_timing_with_technical_indicators(
    self,
    symbol: str,
    action: str,
    entry_price: float,
    market_data: Dict
) -> Dict[str, Any]:
    """
    检查5分钟入场时机（结合技术指标）
    
    Returns:
        {
            'allowed': bool,
            'reason': str,
            'confidence_adjustment': float
        }
    """
    # 1. 原有的位置检查逻辑
    position_check = self._check_position_quality(symbol, action, entry_price, market_data)
    
    # 2. 获取技术指标
    technical_indicators = market_data.get('technical_indicators', {})
    indicators_15m = technical_indicators.get('15m', {})
    summary_15m = indicators_15m.get('summary', {}) if indicators_15m else {}
    trend_strength = summary_15m.get('trend_strength', 0.5)
    
    # 3. 根据趋势强度调整位置要求
    position_quality = position_check.get('quality', 0.5)
    
    if position_quality < 0.5:  # 位置不佳
        if trend_strength > 0.7:  # 强趋势
            return {
                'allowed': True,
                'reason': f'位置不佳但趋势强度强({trend_strength:.2f})，允许开单',
                'confidence_adjustment': -0.1
            }
        elif trend_strength < 0.4:  # 弱趋势
            return {
                'allowed': False,
                'reason': f'位置不佳且趋势强度弱({trend_strength:.2f})，禁止开单',
                'confidence_adjustment': -0.2
            }
        else:  # 中等趋势
            return {
                'allowed': False,
                'reason': f'位置不佳且趋势强度中等({trend_strength:.2f})，禁止开单',
                'confidence_adjustment': -0.15
            }
    else:  # 位置良好
        return {
            'allowed': True,
            'reason': '位置良好，允许开单',
            'confidence_adjustment': 0.0
        }
```

---

## 修改总结

### 必须修改的文件（3个）：
1. ✅ **新建** `src/tradingview_compatible_indicators.py` - 技术指标计算模块
2. ✅ **修改** `src/data_collector.py` - 集成技术指标计算
3. ✅ **修改** `src/ai_analyzer.py` - 添加技术指标到prompt

### 可选修改的文件（2个）：
4. ⚠️ **修改** `docs/ai_trend_analyzer_prompt.md` - 添加技术指标章节（文档更新）
5. ⚠️ **修改** `src/unified_signal_manager.py` - 位置检查逻辑（如果需要）

### 修改顺序：
1. 先创建 `tradingview_compatible_indicators.py`
2. 再修改 `data_collector.py` 集成计算
3. 最后修改 `ai_analyzer.py` 添加到prompt

---

## 测试验证

### 测试步骤：
1. 运行系统，检查技术指标是否计算成功
2. 查看日志，确认每个时间周期的指标都计算了
3. 检查prompt，确认技术指标章节已添加
4. 对比TradingView仪表板，验证计算准确性

### 验证点：
- ✅ 技术指标数据是否正确计算
- ✅ 趋势强度是否正确（基于综合信号）
- ✅ Prompt中是否包含技术指标章节
- ✅ AI是否使用技术指标进行判断

