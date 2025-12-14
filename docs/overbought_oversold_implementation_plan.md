# 超买超卖共振策略实现方案（灵活版）

## 一、核心设计理念

### 1.1 设计原则

**⚠️ 关键：不要定义死规则，让AI自主判断**

1. **提供量化数据，不强制规则**
   - 计算DPO值、历史超买超卖区域
   - 识别可能的共振区域（但不强制"至少3次"）
   - 检测可能的拐点信号（但不强制"连续2根"）
   - **让AI根据上下文自主判断**

2. **考虑趋势转换**
   - 上升趋势和下降趋势的超买超卖区域不同
   - 下降趋势：超卖越下面
   - 上升趋势：超卖越上面（接近平均）
   - **需要识别趋势转换，避免使用错误的共振区域**

3. **多维度验证**
   - DPO + 价格行为 + 成交量 + 其他指标
   - **让AI综合判断，不要求全部成立**

4. **跟随价格行为学**
   - 超买超卖共振是**辅助**，不是主要依据
   - 必须结合Al Brooks框架（Always In方向、价格位置、趋势强度等）

---

## 二、数据层设计

### 2.1 DPO计算

**功能**：计算DPO指标值

**实现**：
```python
def calculate_dpo(klines: List, period: int = 21) -> Dict[str, Any]:
    """
    计算DPO（Detrended Price Oscillator）
    
    DPO = Price - SMA(Price, N) 的 N/2+1 周期前
    
    Returns:
        {
            'dpo_values': [float, ...],  # 历史DPO值
            'current_dpo': float,        # 当前DPO值
            'dpo_ma': float,             # DPO的移动平均（可选）
            'dpo_std': float,            # DPO的标准差（用于识别超买超卖）
        }
    """
```

### 2.2 历史超买超卖区域识别（不强制规则）

**功能**：识别历史超买超卖区域，但不强制"至少3次触碰"

**实现**：
```python
def identify_historical_zones(
    dpo_values: List[float],
    klines: List,
    lookback: int = 100
) -> Dict[str, Any]:
    """
    识别历史超买超卖区域（让AI判断，不强制规则）
    
    Returns:
        {
            'oversold_zones': [
                {
                    'zone_min': -8.5,      # 区域下限
                    'zone_max': -7.0,      # 区域上限
                    'touch_points': [      # 触碰点（不强制数量）
                        {'index': 45, 'dpo': -7.5, 'price': 140.20, 'time': '...'},
                        {'index': 67, 'dpo': -7.8, 'price': 140.15, 'time': '...'},
                        {'index': 89, 'dpo': -7.2, 'price': 140.25, 'time': '...'},
                    ],
                    'touch_count': 3,      # 触碰次数（仅供参考）
                    'avg_price': 140.20,   # 平均价格
                    'first_touch': '...',  # 首次触碰时间
                    'last_touch': '...',   # 最后触碰时间
                    'time_span': 44,       # 时间跨度（K线数）
                },
                ...
            ],
            'overbought_zones': [
                {
                    'zone_min': 8.0,
                    'zone_max': 9.5,
                    'touch_points': [...],
                    'touch_count': 2,      # 可能只有2次，让AI判断
                    ...
                },
                ...
            ],
            'zone_statistics': {
                'oversold_avg': -7.5,     # 超卖区域平均值
                'overbought_avg': 8.5,    # 超买区域平均值
                'oversold_extreme': -10.0, # 极端超卖
                'overbought_extreme': 12.0, # 极端超买
            }
        }
    """
```

**关键**：
- ✅ 识别所有可能的超买超卖区域
- ✅ 记录触碰点（不强制数量）
- ✅ 提供统计信息（平均值、极值等）
- ❌ **不强制"至少3次触碰"**
- ❌ **不强制"容差±2%"**
- ✅ **让AI根据触碰次数、时间跨度、价格位置等自主判断**

### 2.3 趋势感知的共振区域识别

**功能**：根据当前趋势，识别相关的共振区域

**实现**：
```python
def identify_trend_aware_resonance(
    historical_zones: Dict,
    current_trend: str,  # 'up' / 'down' / 'ranging'
    current_dpo: float,
    klines: List
) -> Dict[str, Any]:
    """
    根据当前趋势识别相关的共振区域
    
    关键逻辑：
    - 上升趋势：关注超卖区域（但超卖越上面，接近平均）
    - 下降趋势：关注超买区域（但超买越下面，接近平均）
    - 需要考虑趋势转换的情况
    
    Returns:
        {
            'current_trend': 'up',
            'relevant_zones': {
                'oversold': [
                    {
                        'zone': {...},
                        'relevance_score': 0.8,  # 相关性评分（0-1）
                        'reason': '上升趋势中的超卖区域，接近平均位置',
                        'trend_context': 'up',  # 这个区域是在什么趋势中形成的
                    }
                ],
                'overbought': [...]
            },
            'trend_transition_signals': [
                {
                    'type': 'down_to_up',  # 趋势转换类型
                    'signal_strength': 0.7,
                    'indicators': {
                        'extreme_oversold': True,  # 极端超卖
                        'red_candles': 5,         # 连续红K线
                        'volume_spike': True,     # 成交量放大
                        'price_action': 'reversal_pattern',  # 价格行为反转
                    },
                    'reason': '巨大超卖 + 连续红K + 成交量放大，可能趋势转换'
                }
            ],
            'warning': '如果当前是上升趋势，但使用的共振区域是在下降趋势中形成的，需要谨慎'
        }
    """
```

**关键逻辑**：

1. **上升趋势中的超卖区域**：
   - 超卖越上面（接近平均），越可能是有效的支撑
   - 如果超卖区域是在下降趋势中形成的，需要谨慎（可能是趋势转换信号）

2. **下降趋势中的超买区域**：
   - 超买越下面（接近平均），越可能是有效的阻力
   - 如果超买区域是在上升趋势中形成的，需要谨慎（可能是趋势转换信号）

3. **趋势转换识别**：
   - 极端超卖 + 连续红K线 + 成交量放大 → 可能趋势转换（下降到上升）
   - 极端超买 + 连续绿K线 + 成交量放大 → 可能趋势转换（上升到下降）

### 2.4 拐点信号检测（多维度，不强制）

**功能**：检测可能的拐点信号，但不强制规则

**实现**：
```python
def detect_reversal_signals(
    current_dpo: float,
    dpo_history: List[float],
    klines: List,
    resonance_zones: Dict,
    volume_data: List[float] = None
) -> Dict[str, Any]:
    """
    检测可能的拐点信号（多维度验证，不强制全部成立）
    
    Returns:
        {
            'has_signal': True,
            'signal_type': 'bullish',  # 'bullish' / 'bearish' / None
            'signal_strength': 0.7,    # 信号强度（0-1）
            'confirmations': {
                'dpo_reversal': {
                    'confirmed': True,
                    'strength': 0.8,
                    'details': 'DPO从-7.5向上突破到-6.0（连续2根K线）',
                    'note': '仅供参考，不强制要求'
                },
                'price_reversal': {
                    'confirmed': True,
                    'strength': 0.7,
                    'details': '价格从140.20反弹到140.35（连续2根阳线）',
                    'note': '仅供参考，不强制要求'
                },
                'volume_confirmation': {
                    'confirmed': True,
                    'strength': 0.6,
                    'details': '成交量放大1.5倍',
                    'note': '仅供参考，不强制要求'
                },
                'price_action_pattern': {
                    'confirmed': False,
                    'strength': 0.0,
                    'details': '未发现明显的Price Action模式',
                    'note': '仅供参考，不强制要求'
                }
            },
            'overall_assessment': '多个信号确认，但不需要全部成立，让AI综合判断',
            'ai_guidance': '请AI根据这些信号，结合Al Brooks框架，自主判断是否真的出现拐点'
        }
    """
```

**关键**：
- ✅ 提供多个维度的信号（DPO、价格、成交量、Price Action等）
- ✅ 每个信号都有强度评分
- ✅ **不强制要求全部信号都成立**
- ✅ **让AI根据信号组合和上下文自主判断**

### 2.5 趋势过滤

**功能**：判断当前市场状态，确定是否可以使用超买超卖共振策略

**实现**：
```python
def filter_by_market_state(
    market_cycle: str,  # Al Brooks的市场周期
    always_in_direction: str,  # Always In方向
    trend_strength: str,  # 趋势强度
    klines: List
) -> Dict[str, Any]:
    """
    判断是否可以使用超买超卖共振策略
    
    Returns:
        {
            'can_use_strategy': True,
            'market_state': 'trending_up',  # 'trending_up' / 'trending_down' / 'ranging' / 'transitioning'
            'reason': '当前处于上升趋势（紧密通道），可以使用超买超卖共振策略',
            'guidance': {
                'trending_up': {
                    'focus': '只关注做多机会（超卖共振区域）',
                    'ignore': '忽略超买区域（上升趋势中可能极度超买）'
                },
                'trending_down': {
                    'focus': '只关注做空机会（超买共振区域）',
                    'ignore': '忽略超卖区域（下降趋势中可能极度超卖）'
                },
                'ranging': {
                    'focus': '谨慎使用，超买超卖信号在震荡市场可能失效',
                    'ignore': '避免在交易区间中使用'
                },
                'transitioning': {
                    'focus': '关注趋势转换信号（极端超买超卖 + 其他指标共振）',
                    'ignore': '避免使用旧的共振区域'
                }
            }
        }
    """
```

**使用场景判断**：

1. **上升趋势（突破/紧密通道）**：
   - ✅ 可以使用
   - 只关注做多机会（超卖共振区域）
   - 忽略超买区域（上升趋势中可能极度超买）

2. **下降趋势（突破/紧密通道）**：
   - ✅ 可以使用
   - 只关注做空机会（超买共振区域）
   - 忽略超卖区域（下降趋势中可能极度超卖）

3. **交易区间（震荡市场）**：
   - ⚠️ 谨慎使用
   - 超买超卖信号在震荡市场可能失效
   - 避免在交易区间中使用

4. **趋势转换期**：
   - ✅ 可以使用，但需要特别关注
   - 关注趋势转换信号（极端超买超卖 + 其他指标共振）
   - 避免使用旧的共振区域（可能失效）

---

## 三、整合到AI系统

### 3.1 数据提供给AI

**在 `_call_deepseek_api` 中添加**：

```python
overbought_oversold_info = f"""
**📊 超买超卖共振分析（辅助判断，不强制规则）：**

**当前DPO值**: {current_dpo:.2f}
**当前状态**: {'超卖' if is_oversold else '超买' if is_overbought else '中性'}

**历史超买超卖区域（仅供参考，让AI判断）：**
{format_historical_zones(historical_zones)}

**趋势感知的共振区域（关键！）：**
{format_trend_aware_resonance(trend_aware_zones)}

**可能的拐点信号（多维度，不强制全部成立）：**
{format_reversal_signals(reversal_signals)}

**市场状态过滤：**
{format_market_state_filter(market_state_filter)}

**⚠️ 重要提醒（必须遵守）：**
1. **这只是辅助数据，不要机械地跟随**
   - 不要因为"至少3次触碰"就认为有效
   - 不要因为"连续2根K线"就认为确认
   - 需要结合Al Brooks框架综合判断

2. **趋势感知（关键！）**
   - 上升趋势：只关注做多机会（超卖共振区域）
   - 下降趋势：只关注做空机会（超买共振区域）
   - 如果当前是上升趋势，但使用的共振区域是在下降趋势中形成的，需要谨慎（可能是趋势转换信号）

3. **趋势转换识别**
   - 极端超卖 + 连续红K线 + 成交量放大 → 可能趋势转换（下降到上升）
   - 极端超买 + 连续绿K线 + 成交量放大 → 可能趋势转换（上升到下降）
   - 需要结合其他指标（价格行为、成交量等）综合判断

4. **拐点确认（多维度，不强制）**
   - DPO反转、价格反弹、成交量放大、Price Action模式等
   - 不需要全部成立，让AI根据信号组合和上下文自主判断

5. **必须结合Al Brooks框架**
   - Always In方向是主要依据
   - 超买超卖共振是辅助
   - 如果Always In方向与超买超卖信号矛盾，以Always In方向为准
"""
```

### 3.2 Prompt指导AI

**在 `docs/optimized_ai_prompt.md` 中添加**：

```
## 📊 超买超卖共振分析（辅助判断，不强制规则）

**核心原理：**
- 超买超卖指标（如DPO）本身有滞后性，但如果在关键位置（共振区域），反转概率可能增加
- **但这只是辅助判断，不是主要依据**
- **必须结合Al Brooks框架综合判断**

**趋势感知（关键！）：**

1. **上升趋势中的超卖区域**：
   - 超卖越上面（接近平均），越可能是有效的支撑
   - 如果超卖区域是在下降趋势中形成的，需要谨慎（可能是趋势转换信号）
   - **只关注做多机会，忽略超买区域**

2. **下降趋势中的超买区域**：
   - 超买越下面（接近平均），越可能是有效的阻力
   - 如果超买区域是在上升趋势中形成的，需要谨慎（可能是趋势转换信号）
   - **只关注做空机会，忽略超卖区域**

3. **趋势转换识别**：
   - 极端超卖 + 连续红K线 + 成交量放大 → 可能趋势转换（下降到上升）
   - 极端超买 + 连续绿K线 + 成交量放大 → 可能趋势转换（上升到下降）
   - 需要结合其他指标（价格行为、成交量等）综合判断

**使用方法（让AI自主判断）：**

1. **识别共振区域（不强制规则）**：
   - 系统会提供历史超买超卖区域和触碰次数
   - **不要机械地要求"至少3次触碰"**
   - 需要根据触碰次数、时间跨度、价格位置、趋势上下文等综合判断
   - 如果只有2次触碰，但时间跨度长、价格位置关键，也可能有效

2. **等待拐点确认（多维度，不强制）**：
   - 系统会提供多个维度的信号（DPO反转、价格反弹、成交量放大等）
   - **不要机械地要求"连续2根K线"**
   - 需要根据信号组合和上下文自主判断
   - 如果多个信号都确认，信号更强；如果只有部分信号，需要更谨慎

3. **结合价格位置**：
   - 如果价格在Swing Low附近（折扣区），且DPO在超卖共振区域，且出现反转信号 → 可能做多机会
   - 如果价格在Swing High附近（溢价区），且DPO在超买共振区域，且出现反转信号 → 可能做空机会
   - **但必须结合Always In方向判断**

4. **趋势过滤**：
   - 只在趋势市场中使用（突破/紧密通道阶段）
   - 在震荡市场（交易区间）中，超买超卖信号可能失效
   - **上升趋势只看做多机会，下降趋势只看做空机会**

**⚠️ 重要提醒：**

1. **不要机械地跟随量化数据**
   - 不要因为"至少3次触碰"就认为有效
   - 不要因为"连续2根K线"就认为确认
   - 需要结合Al Brooks框架综合判断

2. **Always In方向是主要依据**
   - 如果Always In方向是"Always In Long"，即使有超买信号，也不要做空
   - 如果Always In方向是"Always In Short"，即使有超卖信号，也不要做多
   - 超买超卖共振是辅助，不是主要依据

3. **趋势感知（关键！）**
   - 上升趋势：只关注做多机会（超卖共振区域）
   - 下降趋势：只关注做空机会（超买共振区域）
   - 如果当前是上升趋势，但使用的共振区域是在下降趋势中形成的，需要谨慎（可能是趋势转换信号）

4. **止损止盈（跟随价格行为学）**
   - 可以借鉴共振区域设置止损止盈
   - 但主要依据是Al Brooks框架（Swing点、H2/L2架构等）
   - 超买超卖共振只是优化，不是主要依据
```

### 3.3 输出格式

**在 `trade_setup` 中包含**：

```python
'trade_setup': {
    'ideal_entry_price': ...,
    'stop_loss_price': ...,
    'take_profit_price': ...,
    'overbought_oversold_analysis': {  # 新增（辅助信息）
        'current_dpo': dpo_value,
        'resonance_zones': {
            'oversold': [...],
            'overbought': [...]
        },
        'reversal_signals': {
            'has_signal': True,
            'signal_type': 'bullish',
            'signal_strength': 0.7,
            'confirmations': {...}
        },
        'trend_context': {
            'current_trend': 'up',
            'zone_trend': 'down',  # 共振区域形成的趋势
            'warning': '如果zone_trend与current_trend不一致，需要谨慎'
        },
        'ai_reasoning': 'AI需要说明为什么使用或忽略这个信号'
    }
}
```

---

## 四、实现步骤

### 4.1 第一阶段：基础实现

1. **实现DPO计算**
   - `calculate_dpo()` 函数

2. **实现历史区域识别（不强制规则）**
   - `identify_historical_zones()` 函数
   - 识别所有可能的超买超卖区域
   - 不强制"至少3次触碰"

3. **实现趋势感知的共振区域识别**
   - `identify_trend_aware_resonance()` 函数
   - 考虑趋势转换

4. **实现拐点信号检测（多维度，不强制）**
   - `detect_reversal_signals()` 函数
   - 多维度验证，不强制全部成立

5. **实现趋势过滤**
   - `filter_by_market_state()` 函数
   - 判断使用场景

### 4.2 第二阶段：整合到AI

1. **在 `_call_deepseek_api` 中添加超买超卖信息**
2. **在prompt中指导AI使用（强调不强制规则）**
3. **在 `trade_setup` 中包含超买超卖分析**

### 4.3 第三阶段：测试和优化

1. **回测验证有效性**
2. **调整参数和逻辑**
3. **优化AI判断**

---

## 五、代码结构

```
src/
├── overbought_oversold_analyzer.py  # 新增
│   ├── calculate_dpo()              # DPO计算
│   ├── identify_historical_zones() # 历史区域识别（不强制规则）
│   ├── identify_trend_aware_resonance() # 趋势感知的共振区域
│   ├── detect_reversal_signals()   # 拐点信号检测（多维度）
│   └── filter_by_market_state()    # 趋势过滤
│
├── ai_trend_analyzer.py            # 修改
│   ├── _call_deepseek_api()        # 添加超买超卖信息到prompt
│   └── _convert_to_strategy_format() # 在trade_setup中包含分析
│
└── docs/
    └── optimized_ai_prompt.md      # 修改：添加超买超卖指导（强调不强制规则）
```

---

## 六、关键设计要点总结

1. **不强制规则**：
   - ❌ 不要"至少3次触碰"
   - ❌ 不要"连续2根K线"
   - ✅ 提供数据，让AI判断

2. **趋势感知**：
   - ✅ 上升趋势：只关注做多机会（超卖共振区域）
   - ✅ 下降趋势：只关注做空机会（超买共振区域）
   - ✅ 考虑趋势转换

3. **多维度验证**：
   - ✅ DPO + 价格 + 成交量 + Price Action
   - ✅ 不强制全部成立
   - ✅ 让AI综合判断

4. **跟随价格行为学**：
   - ✅ 超买超卖共振是辅助
   - ✅ Always In方向是主要依据
   - ✅ 止损止盈主要依据Al Brooks框架

5. **使用场景**：
   - ✅ 上升趋势（突破/紧密通道）：只做多
   - ✅ 下降趋势（突破/紧密通道）：只做空
   - ⚠️ 交易区间：谨慎使用
   - ✅ 趋势转换期：特别关注

