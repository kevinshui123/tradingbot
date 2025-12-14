# 日线级别图表分析功能

## 概述

日线级别图表分析功能为短线交易（5分钟级别）提供更高时间框架的过滤条件。即使我们做的是短线，也需要关注日线级别的关键位置、趋势和动能，避免在日线级别不利时做逆势单。

## 设计理念

1. **指标作为参考，不完全依赖**：计算技术指标（EMA、RSI等）作为参考，但AI会综合分析价格行为、市场结构等多维度信息
2. **AI综合分析**：使用AI分析日线级别的趋势、动能、关键位置，提供更全面的市场视角
3. **交易过滤**：基于日线分析结果，为短线交易提供过滤条件，避免逆势操作

## 功能特性

### 1. 日线图表生成
- 自动获取日线K线数据（默认回看60天）
- 生成包含K线、EMA、RSI、成交量的完整图表
- 标注关键支撑/阻力位

### 2. 技术指标计算（参考）
- **EMA**：20、50、200周期（趋势参考）
- **RSI**：14周期（动能参考）
- **成交量均线**：20周期（流动性参考）
- **ATR**：14周期（波动性参考）
- **价格位置**：相对于最近20天的价格位置

### 3. 关键位置识别
- **支撑位**：识别被多次触及的局部低点
- **阻力位**：识别被多次触及的局部高点
- 自动标注在图表上

### 4. 趋势和动能分析
- **趋势方向**：基于EMA判断（up/down/neutral）
- **趋势强度**：0-100评分
- **动能状态**：strong_up/up/neutral/down/strong_down
- **动能强度**：0-100评分
- **价格位置**：high/middle/low
- **关键观察**：自动识别关键市场特征

### 5. AI综合分析
AI会从以下维度进行分析：
- **整体市场结构**：当前处于什么阶段？
- **动能评估**：上涨/下跌动能是否充足？
- **关键位置**：价格是否接近重要的支撑/阻力位？
- **风险提示**：是否存在明显的风险信号？
- **交易建议**：对于短线交易，日线级别提供了什么过滤条件？

### 6. 交易过滤建议
基于日线分析，自动生成交易过滤条件：
- **allow_long**：是否允许做多
- **allow_short**：是否允许做空
- **confidence**：过滤条件的置信度（high/medium/low）
- **reasoning**：过滤原因
- **warnings**：风险警告

## 使用方式

### 1. API调用

#### 触发日线分析
```bash
POST /api/daily-chart/analyze/<symbol>
```

#### 获取分析结果
```bash
GET /api/daily-chart/<symbol>
```

返回数据包括：
- `trend_analysis`：趋势和动能分析
- `ai_analysis`：AI综合分析
- `trading_filter`：交易过滤建议
- `key_levels`：关键位置
- `chart_image`：Base64编码的图表图片

### 2. 在交易决策中集成

在短线交易信号生成时，检查日线过滤条件：

```python
# 获取日线分析结果
daily_analysis = daily_analyst.get_daily_analysis(symbol)
if daily_analysis:
    trading_filter = daily_analysis.get('trading_filter', {})
    
    # 检查是否允许做多
    if signal_type == 'long' and not trading_filter.get('allow_long', True):
        logger.warning(f"日线级别过滤：不允许做多 - {trading_filter.get('reasoning', [])}")
        return None  # 过滤掉信号
    
    # 检查是否允许做空
    if signal_type == 'short' and not trading_filter.get('allow_short', True):
        logger.warning(f"日线级别过滤：不允许做空 - {trading_filter.get('reasoning', [])}")
        return None  # 过滤掉信号
    
    # 显示警告
    if trading_filter.get('warnings'):
        logger.warning(f"日线级别警告：{trading_filter.get('warnings')}")
```

## 过滤逻辑示例

### 场景1：日线强下跌趋势
- **条件**：趋势方向=down，动能=down/strong_down，趋势强度>50
- **过滤**：`allow_long = False`
- **原因**：日线级别处于强下跌趋势，动能强劲，不建议做多

### 场景2：价格高位但动能不足
- **条件**：价格位置=high，动能=neutral/down
- **警告**：价格处于近期高位，但上涨动能不足，做多需谨慎
- **如果趋势转跌**：`allow_long = False`

### 场景3：日线强上涨趋势
- **条件**：趋势方向=up，动能=up/strong_up，趋势强度>50
- **过滤**：`allow_short = False`
- **原因**：日线级别处于强上涨趋势，动能强劲，不建议做空

### 场景4：价格低位但动能不足
- **条件**：价格位置=low，动能=neutral/up
- **警告**：价格处于近期低位，但下跌动能不足，做空需谨慎
- **如果趋势转涨**：`allow_short = False`

## 配置

在 `config.yaml` 中配置：

```yaml
daily_chart_analyst:
  lookback_days: 60        # 回看天数
  ema_periods: [20, 50, 200]  # EMA周期
  rsi_period: 14           # RSI周期
  volume_ma_period: 20     # 成交量均线周期
```

## 注意事项

1. **指标仅供参考**：技术指标只是参考，AI会综合分析价格行为和市场结构
2. **不绝对化**：日线过滤是辅助工具，不是绝对规则，需要结合其他因素
3. **定期更新**：建议每天更新一次日线分析，或在重要市场事件后更新
4. **结合其他分析**：日线分析应与4小时、5分钟级别分析结合使用

## 未来优化方向

1. **多时间框架分析**：添加周线、月线分析
2. **动态阈值**：根据市场波动性动态调整过滤阈值
3. **历史回测**：验证日线过滤对交易绩效的影响
4. **可视化增强**：在Web UI中显示日线图表和分析结果

