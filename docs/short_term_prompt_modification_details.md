# 短线策略AI Prompt修改详细方案

## 需要修改的文件清单

### 1. 核心文件
- ✅ `src/tradingview_compatible_indicators.py` - **新建**：技术指标计算模块
- ✅ `src/data_collector.py` - **修改**：集成技术指标计算
- ✅ `src/ai_analyzer.py` - **修改**：在短线策略prompt中添加技术指标章节

### 2. 关键函数
- `_build_prompt_for_short_term_v2()` - 构建短线策略prompt（约第13101行）
- `_analyze_short_term_parallel()` - 短线策略分析入口（约第11234行）

---

## 第一部分：新建技术指标计算模块

### 文件：`src/tradingview_compatible_indicators.py`

**完整代码**：见 `docs/talib_complete_implementation_plan.md` 第一部分

**关键功能**：
- 计算所有TradingView显示的指标（11个震荡指标 + 15个移动平均线 + 4种枢轴点）
- 支持多时间周期：5m, 15m, 30m, 1h, 2h, 4h, 1d
- 生成综合信号和趋势强度（基于综合信号，不是ADX）

---

## 第二部分：修改DataCollector

### 文件：`src/data_collector.py`

### 修改点：在`collect_market_data()`中添加技术指标计算

**位置**：`async def collect_market_data(self, symbol: str)` 函数中，约第82-130行

**修改内容**：
```python
# 在文件开头导入
from src.tradingview_compatible_indicators import TradingViewCompatibleIndicators

# 在 collect_market_data() 函数中，返回之前添加：
# 🔥🔥🔥 新增：计算多时间周期技术指标
technical_indicators = {}
timeframes = ['5m', '15m', '30m', '1h', '2h', '4h', '1d']  # 不包括1w和1M

current_price = price_data.get('current', 0)

for tf in timeframes:
    try:
        klines_tf = await self.adapter.get_klines(symbol, tf, 200)
        if klines_tf is not None and len(klines_tf) >= 50:
            # 转换为DataFrame
            if isinstance(klines_tf, pd.DataFrame):
                klines_df = klines_tf
            else:
                klines_df = pd.DataFrame(klines_tf, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
            
            # 确保数据类型正确
            for col in ['open', 'high', 'low', 'close', 'volume']:
                if col in klines_df.columns:
                    klines_df[col] = pd.to_numeric(klines_df[col], errors='coerce')
            
            # 计算技术指标
            indicators = TradingViewCompatibleIndicators.calculate_all_indicators(
                klines_df, timeframe=tf, current_price=current_price
            )
            
            if indicators:
                technical_indicators[tf] = indicators
                logger.info(f"✅ {symbol} {tf} 技术指标计算完成")
    except Exception as e:
        logger.warning(f"⚠️ {symbol} {tf} 技术指标计算失败: {e}")

# 添加到返回数据
market_data['technical_indicators'] = technical_indicators
```

---

## 第三部分：修改短线策略AI Prompt

### 文件：`src/ai_analyzer.py`

### 修改点1：创建技术指标格式化函数（专门用于短线策略）

**位置**：在`_build_prompt_for_short_term_v2()`函数之前，约第13090行

**新增函数**：
```python
def _build_technical_indicators_section_for_short_term(
    self, 
    market_data: Dict[str, Any]
) -> str:
    """
    构建技术指标分析章节（专门用于短线策略prompt）
    
    Args:
        market_data: 市场数据（包含technical_indicators）
    
    Returns:
        格式化的技术指标文本
    """
    technical_indicators = market_data.get('technical_indicators', {})
    if not technical_indicators:
        return "\n═══════════════════════════════════════\n【技术指标辅助验证】\n⚠️ 技术指标数据不可用，跳过验证。\n"
    
    sections = []
    sections.append("\n═══════════════════════════════════════\n")
    sections.append("【技术指标辅助验证】🔥🔥🔥\n")
    sections.append("═══════════════════════════════════════\n")
    sections.append("\n**⚠️ 重要说明：技术指标是辅助工具，不是决策依据！**\n")
    sections.append("\n**核心原则：**\n")
    sections.append("1. **价格行为分析是主要依据**：你仍然需要基于三层量化分析（4h/1h趋势、15m SMC、5m入场）\n")
    sections.append("2. **技术指标用于验证**：技术指标可以验证你的价格行为分析是否正确\n")
    sections.append("3. **双重验证机制**：价格行为 + 技术指标 = 更准确的判断\n")
    sections.append("4. **趋势强度决定位置要求**：如果趋势强度弱，严格执行位置要求\n")
    
    # 按时间周期组织（5m, 15m, 1h最重要）
    priority_timeframes = ['5m', '15m', '1h']
    other_timeframes = ['30m', '2h', '4h', '1d']
    
    # 优先显示重要时间周期
    for tf in priority_timeframes:
        if tf not in technical_indicators:
            continue
        
        indicators = technical_indicators[tf]
        summary = indicators.get('summary', {})
        overall = summary.get('overall', {})
        overall_signal = summary.get('overall_signal', 'neutral')
        trend_strength = summary.get('trend_strength', 0.5)
        
        sections.append(f"\n**{tf.upper()}时间周期技术指标：**\n")
        
        # 震荡指标（只显示关键的几个）
        oscillators = indicators.get('oscillators', {})
        if oscillators:
            sections.append("- **震荡指标（关键）：**\n")
            key_oscillators = ['RSI(14)', '平均趋向指数ADX(14)', 'MACD Level (12, 26)', 'Stochastic %K (14, 3, 3)']
            for name in key_oscillators:
                if name in oscillators:
                    data = oscillators[name]
                    value = data.get('value', 0)
                    signal = data.get('signal', 'neutral')
                    signal_emoji = {'buy': '🟢', 'sell': '🔴', 'neutral': '⚪'}.get(signal, '⚪')
                    sections.append(f"  - {name}: {value:.2f} ({signal_emoji} {signal})\n")
        
        # 移动平均线（只显示关键的几个）
        moving_averages = indicators.get('moving_averages', {})
        if moving_averages:
            sections.append("- **移动平均线（关键）：**\n")
            key_mas = ['指数移动平均线(10)', '指数移动平均线(20)', '指数移动平均线(50)']
            for name in key_mas:
                if name in moving_averages:
                    data = moving_averages[name]
                    value = data.get('value', 0)
                    signal = data.get('signal', 'neutral')
                    signal_emoji = {'buy': '🟢', 'sell': '🔴', 'neutral': '⚪'}.get(signal, '⚪')
                    sections.append(f"  - {name}: {value:.2f} ({signal_emoji} {signal})\n")
        
        # 综合信号和趋势强度（关键！）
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
    
    # 添加使用指引（针对短线策略）
    sections.append("\n**📋 技术指标使用指引（短线策略专用）：**\n")
    sections.append("1. **趋势强度决定位置要求**：\n")
    sections.append("   - 趋势强度 > 0.7（强趋势）：可以适当放宽位置要求\n")
    sections.append("   - 趋势强度 0.4-0.7（中等趋势）：位置要求正常\n")
    sections.append("   - 趋势强度 < 0.4（弱趋势）：严格执行位置要求，位置不佳时禁止开单\n")
    sections.append("2. **5分钟入场时机的技术指标检查**：\n")
    sections.append("   - 如果5M在15M低位做空，且趋势强度 < 0.4 → ❌ 绝对禁止\n")
    sections.append("   - 如果5M在15M高位做多，且趋势强度 < 0.4 → ❌ 绝对禁止\n")
    sections.append("   - 如果趋势强度 > 0.7，可以适当放宽位置要求（但位置不能太差）\n")
    sections.append("3. **信号一致性检查**：\n")
    sections.append("   - 如果第1层建议方向与技术指标一致 → ✅ 增强置信度\n")
    sections.append("   - 如果第1层建议方向与技术指标冲突 → ❌ 降低置信度，谨慎执行\n")
    sections.append("4. **多时间周期验证**：\n")
    sections.append("   - 5M、15M、1H指标都支持 → ✅ 信号更强\n")
    sections.append("   - 5M、15M、1H指标不一致 → ⚠️ 需要谨慎\n")
    
    return "".join(sections)
```

### 修改点2：在`_build_prompt_for_short_term_v2()`中添加技术指标章节

**位置**：`_build_prompt_for_short_term_v2()`函数中，约第13144行（prompt开始的地方）

**找到位置**：在prompt构建的开始部分，在"【市场阅读】"之前或之后添加

**修改示例**：
```python
def _build_prompt_for_short_term_v2(
    self,
    symbol: str,
    market_data: Dict[str, Any],
    layer1: Dict[str, Any],
    layer2: Dict[str, Any],
    layer3: Dict[str, Any],
    reversal_info: Dict[str, Any],
    chart_patterns: Optional[Dict[str, List]] = None,
    volume_analysis: Optional[Dict[str, Any]] = None,
    breakout_analysis: Optional[Any] = None,
    mtf_confirmation: Optional[Dict[str, Any]] = None,
    v_reversal: Optional[Dict[str, Any]] = None,
    key_levels: Optional[Dict[str, Any]] = None,
    bounce_quality: Optional[Dict[str, Any]] = None
) -> str:
    """构建短线AI Prompt（三层量化 + AI决策权）"""
    current_price = market_data.get('price', {}).get('current', 0)
    
    # 🔥 新增：构建技术指标章节
    technical_indicators_section = self._build_technical_indicators_section_for_short_term(market_data)
    
    # 提取关键数据
    market_state = layer3.get('market_state', {})
    k_annotations = layer3.get('k_annotations', {})
    wedge = layer3.get('wedge', {})
    
    prompt = f"""
你是短线交易专家（10分钟-2小时持仓）。请像图表交易者一样思考。

{technical_indicators_section}  # 🔥 新增：技术指标章节（放在最前面）

═══════════════════════════════════════
【市场阅读】⭐ 第一步：理解当前市场
═══════════════════════════════════════

币种：{symbol} | 价格：${current_price:.2f}

# ... 其余现有代码保持不变 ...
"""
    return prompt
```

**或者放在"【综合决策】"之前**（更推荐的位置）：
```python
# 在prompt的最后部分，约第13700行（【综合决策】之前）添加：

prompt += f"""
{technical_indicators_section}  # 🔥 新增：技术指标章节

═══════════════════════════════════════════════════════════════
【综合决策 - 智能评分系统】
═══════════════════════════════════════════════════════════════
"""
```

### 修改点3：在综合决策部分添加技术指标验证逻辑

**位置**：在"【综合决策 - 智能评分系统】"章节中，约第13627行

**修改内容**：在评分计算说明中添加技术指标验证

**修改示例**：
```python
prompt += f"""
═══════════════════════════════════════════════════════════════
【综合决策 - 智能评分系统】
═══════════════════════════════════════════════════════════════

🔥🔥🔥 **新：智能评分框架（SMC + Price Action + 技术指标验证）**

**评分计算方法**：

```
基础分 = 50分

【SMC加分】（第1层+第2层）
+ 趋势清晰度 × 30分
+ 周期对齐度 × 15分
+ OB强度评分 × 15分
+ OB位置正确 = +10分
+ 在Discount Zone（做多）/Premium Zone（做空）= +10分
+ 流动性扫荡检测 × 15分
+ FVG同向（S级）= +8分
+ Delta支持（>3000）= +10分

【Price Action加分】（第3层）
+ Pin Bar检测 = +20-25分
+ Engulfing检测 = +20-25分
+ 20MA回调 = +0-15分

【技术指标验证加分/扣分】🔥 新增
+ 技术指标综合信号一致 = +5-10分（如果5M/15M/1H都支持）
+ 趋势强度 > 0.7 = +5分（可以放宽位置要求）
+ 趋势强度 < 0.4 = -10分（严格执行位置要求）
- 技术指标综合信号冲突 = -10-15分（如果5M/15M/1H都反对）
- 位置不佳且趋势强度 < 0.4 = -20分（绝对禁止）

【扣分项】
- 趋势线被突破 = -25分
- PA方向冲突 = -30分
- 反转检测（>50%置信度）= -20分
- Premium/Discount极端位置错误 = -15分

总分范围：0-150分（上限100分）
```

**🔥 技术指标验证规则（新增）**：

1. **位置要求与趋势强度的关系**：
   - 如果5M在15M低位做空：
     - 趋势强度 > 0.7：可以开单（但需谨慎），扣5分
     - 趋势强度 < 0.4：**绝对禁止**，扣20分
   - 如果5M在15M高位做多：
     - 趋势强度 > 0.7：可以开单（但需谨慎），扣5分
     - 趋势强度 < 0.4：**绝对禁止**，扣20分

2. **信号一致性检查**：
   - 如果第1层建议方向与技术指标一致（5M/15M/1H都支持）：
     - 加分：+5-10分
     - 增强置信度
   - 如果第1层建议方向与技术指标冲突（5M/15M/1H都反对）：
     - 扣分：-10-15分
     - 降低置信度，谨慎执行或拒绝

3. **多时间周期验证**：
   - 5M、15M、1H指标都支持 → 加分+10分，信号更强
   - 5M、15M、1H指标不一致 → 扣分-5分，需要谨慎

**🎯 开仓标准（更新）**：

| 总分 | 决策 | 置信度 | 仓位建议 | 技术指标要求 |
|------|------|-------|---------|------------|
| **≥90分** | ✅ 强烈推荐开仓 | 0.85-0.95 | 正常仓位（0.05-0.08）| 技术指标支持或中立 |
| **80-89分** | ✅ 推荐开仓 | 0.75-0.84 | 正常仓位（0.05）| 技术指标支持或中立 |
| **70-79分** | ⚠️ 可以开仓 | 0.70-0.74 | 小仓位（0.03-0.04）| 技术指标中立 |
| **60-69分** | ⚠️ 谨慎考虑 | 0.60-0.69 | 试探仓位（0.03）| 技术指标中立，位置必须好 |
| **<60分** | ❌ HOLD | 0 | 不开仓 | - |

**⚠️ 特殊规则（技术指标验证）**：

1. **如果位置不佳（5M在15M低位做空或高位做多）**：
   - 趋势强度 > 0.7：可以开单，但总分必须 ≥ 80分
   - 趋势强度 < 0.4：**绝对禁止**，无论总分多少

2. **如果技术指标综合信号冲突**：
   - 5M/15M/1H都反对你的方向 → 扣15分
   - 如果扣分后总分 < 70分 → HOLD

3. **如果技术指标综合信号一致**：
   - 5M/15M/1H都支持你的方向 → 加分10分
   - 可以适当放宽其他要求

**你的判断**：
- 技术指标是否支持你的交易方向？
- 如果位置不佳，趋势强度是否足够强？
- 多时间周期技术指标是否一致？
"""
```

---

## 第四部分：确保技术指标数据传递

### 检查点：`_analyze_short_term_parallel()`

**位置**：约第11234行

**检查**：确保`market_data`包含`technical_indicators`字段

**如果market_data没有technical_indicators**：
- 检查`DataCollector`是否正确计算并传递了技术指标
- 确保数据流：`DataCollector.collect_market_data()` → `_analyze_short_term_parallel()` → `_build_prompt_for_short_term_v2()`

---

## 修改总结

### 必须修改的文件（3个）：
1. ✅ **新建** `src/tradingview_compatible_indicators.py` - 技术指标计算模块
2. ✅ **修改** `src/data_collector.py` - 集成技术指标计算
3. ✅ **修改** `src/ai_analyzer.py` - 在短线策略prompt中添加技术指标章节

### 关键修改点：
1. **新建函数**：`_build_technical_indicators_section_for_short_term()` - 格式化技术指标数据
2. **修改函数**：`_build_prompt_for_short_term_v2()` - 添加技术指标章节
3. **增强逻辑**：在综合决策部分添加技术指标验证规则

### 修改位置：
- **函数1**：`_build_technical_indicators_section_for_short_term()` - 约第13090行（新建）
- **函数2**：`_build_prompt_for_short_term_v2()` - 约第13101行（修改）
- **函数3**：`_build_prompt_for_short_term_v2()` - 约第13627行（在综合决策部分添加验证规则）

---

## 预期效果

### 1. 技术指标数据
- ✅ 提供类似TradingView的详细技术指标
- ✅ 支持7个时间周期（5m到1d）
- ✅ 提供综合信号和趋势强度

### 2. 短线策略AI改进
- ✅ AI会重视技术指标，特别是趋势强度
- ✅ AI会根据趋势强度调整位置要求
- ✅ AI会避免在弱趋势且位置不佳时开单
- ✅ AI会利用技术指标验证三层量化分析

### 3. 5分钟入场时机改进
- ✅ 更严格的趋势强度判断
- ✅ 更准确的位置要求
- ✅ 避免在位置不佳时开单（除非趋势非常强）

---

## 注意事项

1. **技术指标是辅助工具**：不能完全依赖技术指标，三层量化分析仍然是核心
2. **趋势强度基于综合信号**：不是ADX，而是基于买入/卖出/中立数量
3. **位置要求动态调整**：根据趋势强度调整，但原有逻辑保持不变
4. **数据完整性**：确保K线数据足够（某些指标需要较多历史数据）

