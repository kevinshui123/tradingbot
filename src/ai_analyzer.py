"""
AI分析引擎模块
使用Claude或GPT-4分析市场数据并生成交易决策
"""
import json
import asyncio
from typing import Dict, List, Optional, Any, Union
from datetime import datetime
from dataclasses import dataclass, asdict
import openai
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential
import pandas as pd  # 🔥 新增：用于K线数据处理

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import config
# from src.decision_tracker import get_tracker  # 已删除：决策追踪器不再使用

# 🔥🔥🔥 导入V5-V7评分系统
from src.v5_v7_scoring import V5V7Scoring
from src.dynamic_weighting import DynamicWeightingSystem  # 🔥 Phase 3

# 🔥🔥🔥 导入超短线系统
from src.short_term_strategy import ShortTermStrategy
from src.short_term_risk_control import ShortTermRiskControl
from src.chart_pattern_analyzer import ChartPatternAnalyzer

# 🆕🆕🆕 导入增强分析模块（融合到短线交易）
from src.chart_pattern_analyzer import ChartPatternAnalyzer
from src.volume_analyzer_enhanced import VolumeAnalyzerEnhanced
from src.breakout_filter import BreakoutFilter
# 🔥 导入信号管理器
from src.signal_manager import SignalManager
# 🔥 导入市场相关性分析
from src.market_correlation import MarketCorrelation
# 🔥🔥 导入趋势疲劳和状态转换检测器
from src.trend_exhaustion_detector import TrendExhaustionDetector
from src.market_state_transition_detector import MarketStateTransitionDetector


# 🔥 新增：区间状态枚举类
class RangeState:
    """区间状态管理"""
    ACTIVE = "active"           # 区间有效且价格在内部
    BREAKING = "breaking"       # 正在突破过程中
    BROKEN = "broken"          # 已突破失效
    DORMANT = "dormant"        # 休眠（被更小区间替代）
    FORMING = "forming"        # 新区间形成中
    WEAKENING = "weakening"    # 区间弱化（触碰次数减少）


def safe_float(value: Any, default: float) -> float:
    """
    安全地将值转换为float，过滤掉'N/A'等无效值
    
    Args:
        value: 要转换的值
        default: 转换失败时的默认值
    
    Returns:
        float: 转换后的浮点数或默认值
    """
    if value is None:
        return default
    
    # 如果是字符串，检查是否是'N/A'或空字符串
    if isinstance(value, str):
        value = value.strip()
        if not value or value.upper() in ['N/A', 'NA', 'NULL', 'NONE']:
            return default
    
    try:
        return float(value)
    except (ValueError, TypeError):
        return default


@dataclass
class TradingDecision:
    """交易决策数据结构"""
    action: str  # 'long', 'short', 'hold', 'wait' (新增观望)
    symbol: str
    entry_price: float
    stop_loss: float
    take_profit: float
    position_size: float  # 0.0-1.0 仓位比例
    leverage: int  # 杠杆倍数
    confidence: float  # 0.0-1.0 置信度
    reasoning: str  # AI分析理由
    timestamp: datetime
    market_regime: Optional[str] = None  # 新增：市场状态 ('trending', 'ranging', 'volatile', 'illiquid')
    decision_id: Optional[str] = None  # 新增：决策追踪ID
    trading_strategy: Optional[str] = None  # 🆕 交易策略 ('smc_ranging', 'smc_trend', 'smc_hybrid', 'scalping', etc.)
    expected_duration: Optional[str] = None  # 🆕 预期持仓时长 ('1h', '4h', '1d', '3d', '7d')
    strategy_details: Optional[Dict[str, Any]] = None  # 🔥 策略细节（用于持仓AI验证）
    # 🔥 方案C：AI动态计算价格区间
    entry_price_min: Optional[float] = None  # 入场价格下限
    entry_price_max: Optional[float] = None  # 入场价格上限
    entry_price_optimal: Optional[float] = None  # 最佳入场价格
    # 🔥🔥🔥 分批建仓系统
    batch: int = 1  # 批次号（1/2/3）
    batch_total: int = 1  # 总批次数（默认1，短线策略可能是3）
    batch_size: float = 0  # 本批仓位大小
    batch_condition: str = ""  # 触发条件（形态确认/突破确认/趋势确认）
    is_short_term: bool = False  # 是否为短线策略（供持仓管理识别）
    entry_range_reasoning: Optional[str] = None  # 价格区间理由
    chase_threshold: Optional[float] = None  # 追单阈值（超过此价格不建议追单）
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        data = asdict(self)
        data['timestamp'] = self.timestamp.isoformat()
        return data
    
    def is_valid(self) -> bool:
        """验证决策的有效性"""
        # hold和wait动作不需要验证价格
        if self.action in ['hold', 'wait']:
            return (
                0 <= self.position_size <= 1 and
                0 <= self.confidence <= 1
            )
        
        # long/short需要验证价格
        return (
            self.action in ['long', 'short'] and
            0 <= self.position_size <= 1 and
            1 <= self.leverage <= config.MAX_LEVERAGE and
            0 <= self.confidence <= 1 and
            self.stop_loss > 0 and
            self.take_profit > 0 and
            self.entry_price > 0
        )


class AIAnalyzer:
    """AI分析引擎"""
    
    def __init__(self, api_key: str = None, model: str = None):
        """
        初始化AI分析器 - 使用DeepSeek v3.1
        
        Args:
            api_key: DeepSeek API密钥
            model: 模型名称（默认：deepseek-v3.1，对应DeepSeek v3.1）
        """
        self.api_key = api_key or config.AI_API_KEY
        self.model = model or config.AI_MODEL or 'deepseek-v3.1'
        
        # 🔥 初始化观察列表（存储被延迟的信号）
        self.watch_list = {}  # {symbol: {'action': 'long/short', 'reason': str, 'score': int, 'timestamp': datetime}}
        
        # 初始化DeepSeek客户端（通过Probex代理）
        self.client = openai.OpenAI(
            api_key=self.api_key,
            base_url="https://api.probex.top/v1"
        )
        
        # 决策历史（用于AI学习和记忆）
        self.decision_history = []
        # 每个币种的分析历史（用于上下文连贯性）
        self.symbol_analysis_history = {}
        
        # 🔥🔥🔥 超短线风控系统
        self.short_term_risk_control = ShortTermRiskControl()
        
        # 🔥 交易模式配置（短线优化）
        self.trading_mode = 'short_term'  # 'short_term' or 'normal'
        logger.info(f"📊 AIAnalyzer初始化：交易模式={self.trading_mode}")
        
        # 🔥🔥🔥 超短线信号队列（独立存储）
        self.short_term_signals_queue = {}  # {symbol: TradingDecision}
        
        # 🔥 记录已执行的信号（避免重复开仓）
        self.executed_signals = {}
        
        # 🔥 新增：形态分析器
        self.chart_pattern_analyzer = ChartPatternAnalyzer()  # {symbol: timestamp}
        
        # 🔥 记录最近生成的信号时间（避免短时间内重复生成）
        self.recent_signals_time = {}  # {symbol_action: timestamp}
        
        # 🆕🆕🆕 初始化增强分析模块（融合到短线交易）
        self.chart_pattern_analyzer = ChartPatternAnalyzer()
        self.volume_analyzer = VolumeAnalyzerEnhanced()
        self.breakout_filter = BreakoutFilter()
        self.market_correlation = MarketCorrelation()
        
        # 🔥 初始化信号管理器
        self.signal_manager = SignalManager()
        
        # 🔥🔥 新增：市场状态转换检测器
        self.transition_detector = MarketStateTransitionDetector()
        
        logger.info(f"AI Analysis Engine initialized - DeepSeek {self.model} with Scalping Support + Enhanced Patterns + SignalManager + StateTransition")
    
    def _check_debate_agreement(self, ai_action: str, ai_confidence: float, technical_analysis: Dict[str, Any]) -> tuple:
        """
        检查AI决策是否与辩论结果一致
        
        这是核心BUG修复：确保AI尊重辩论系统的判断
        
        Args:
            ai_action: AI建议的方向 ('long', 'short', 'hold')
            ai_confidence: AI的置信度
            technical_analysis: 辩论系统的分析结果
            
        Returns:
            (final_action, final_confidence, warning_message)
        """
        debate_recommendation = technical_analysis.get('recommendation', 'HOLD')
        debate_confidence = technical_analysis.get('confidence', 0)
        
        # 🔥 方案D改进：降低阈值，增强否决权
        # 如果辩论置信度高（>0.7，从0.75降低），必须重视辩论意见
        if debate_confidence > 0.7:
            if ai_action != debate_recommendation.lower():
                warning = f"⚠️ AI建议{ai_action}（置信度{ai_confidence:.0%}），但辩论强烈建议{debate_recommendation}（置信度{debate_confidence:.0%}）"
                
                # 策略1: 如果辩论说HOLD → 强制HOLD（直接否决）
                if debate_recommendation == 'HOLD':
                    logger.warning(f"{warning} → 辩论否决：强制HOLD")
                    return 'hold', 0.0, f"{warning} → 辩论否决：强制HOLD"
                
                # 策略2: 如果辩论和AI方向完全相反 → 强制HOLD（直接否决）
                if (ai_action == 'long' and debate_recommendation == 'SHORT') or \
                   (ai_action == 'short' and debate_recommendation == 'LONG'):
                    logger.error(f"{warning} → 方向完全相反，辩论否决：强制HOLD")
                    return 'hold', 0.0, f"{warning} → 方向完全相反，辩论否决：强制HOLD"
                
                # 策略3: 方向有偏差但不完全相反，大幅降低置信度（50%而不是40%）
                logger.warning(f"{warning} → 大幅降低置信度")
                return ai_action, min(ai_confidence * 0.5, 0.45), f"{warning} → 置信度降低50%"
        
        # 辩论置信度中等（0.5-0.7，从0.6降低），如果冲突则大幅降低AI置信度
        elif debate_confidence > 0.5:
            if (ai_action == 'long' and debate_recommendation == 'SHORT') or \
               (ai_action == 'short' and debate_recommendation == 'LONG'):
                warning = f"⚠️ AI建议{ai_action}但辩论建议{debate_recommendation}"
                logger.warning(f"{warning} → 大幅降低置信度")
                # 🔥 从降低25%改为降低40%
                return ai_action, ai_confidence * 0.6, f"{warning} → 置信度降低40%"
        
        return ai_action, ai_confidence, ""
    
    def _detect_trend_exhaustion(self, symbol: str, market_data: Dict[str, Any], action: str, entry_timeframe: str = None) -> Dict[str, Any]:
        """
        检测趋势疲劳（防止追高追低）- 增强版
        
        这是核心优化：避免在趋势末期入场
        
        Args:
            symbol: 交易对
            market_data: 市场数据
            action: 拟执行的方向 ('long' or 'short')
            entry_timeframe: 入场时间框架 ('1h', '15m', '5m')
            
        Returns:
            {
                'is_exhausted': bool,
                'reason': str,
                'severity': 'high' | 'medium' | 'low',
                'suggested_action': 'hold' | 'reverse' | 'reduce_size'
            }
        """
        try:
            # 🔥 使用增强的趋势疲劳检测器
            # 调用新的检测器（短线模式）
            enhanced_result = TrendExhaustionDetector.detect_exhaustion(
                market_data=market_data,
                action=action,
                entry_timeframe=entry_timeframe,
                mode='short_term'  # 🔥 使用短线模式
            )
            
            # 如果新检测器发现疲劳，直接返回
            if enhanced_result.get('is_exhausted'):
                logger.info(f"🔥 增强检测发现趋势疲劳: {enhanced_result['reason']}")
                return enhanced_result
            
            # 保留原有逻辑作为补充
            smc_analysis = market_data.get('smc_analysis', {})
            structures = smc_analysis.get('structures', {})
            
            # 提取各周期结构
            h4_structure = structures.get('4h', {}).get('structure', 'unknown')
            h1_structure = structures.get('1h', {}).get('structure', 'unknown')
            m15_structure = structures.get('15m', {}).get('structure', 'unknown')
            m5_structure = structures.get('5m', {}).get('structure', 'unknown')
            
            h4_strength = structures.get('4h', {}).get('strength', 0)
            h1_strength = structures.get('1h', {}).get('strength', 0)
            m5_strength = structures.get('5m', {}).get('strength', 0)
            
            # 🔥 删除原规则1，统一使用基于入场时间框架的反转检测
            
            # 统一规则：根据入场时间框架，检查上一级周期的反转
            # 🔥 动态选择比较对象
            m15_strength = structures.get('15m', {}).get('strength', 0)
            
            # 根据入场时间框架选择比较逻辑
            if entry_timeframe == '1h':
                # 1h入场：比较4h和1h（检查大周期是否反转）
                if action == 'long':
                    if h4_structure == 'bullish' and h1_structure == 'bearish' and h1_strength > 0.85:
                        if h1_strength > 0.90:
                            severity = 'high'
                            suggested_action = 'hold'
                            logger.error(f"❌ {symbol} - [1h入场]强烈反转：4H上涨但1H强势下跌({h1_strength:.0%})≥90%")
                        else:
                            severity = 'medium'
                            suggested_action = 'reduce_size'
                            logger.warning(f"⚠️ {symbol} - [1h入场]中期反转：4H上涨但1H强势下跌({h1_strength:.0%})")
                        
                        return {
                            'is_exhausted': True,
                            'reason': f'4H上涨但1H强势下跌({h1_strength:.0%})，趋势反转',
                            'severity': severity,
                            'suggested_action': suggested_action
                        }
                
                if action == 'short':
                    if h4_structure == 'bearish' and h1_structure == 'bullish' and h1_strength > 0.85:
                        if h1_strength > 0.90:
                            severity = 'high'
                            suggested_action = 'hold'
                            logger.error(f"❌ {symbol} - [1h入场]强烈反转：4H下跌但1H强势上涨({h1_strength:.0%})≥90%")
                        else:
                            severity = 'medium'
                            suggested_action = 'reduce_size'
                            logger.warning(f"⚠️ {symbol} - [1h入场]中期反转：4H下跌但1H强势上涨({h1_strength:.0%})")
                        
                        return {
                            'is_exhausted': True,
                            'reason': f'4H下跌但1H强势上涨({h1_strength:.0%})，趋势反转',
                            'severity': severity,
                            'suggested_action': suggested_action
                        }
                        
            elif entry_timeframe == '15m':
                # 15m入场：比较1h和15m（检查上级周期是否反转）
                if action == 'long':
                    if h1_structure == 'bullish' and m15_structure == 'bearish' and m15_strength > 0.85:
                        if m15_strength > 0.90:
                            severity = 'high'
                            suggested_action = 'hold'
                            logger.error(f"❌ {symbol} - [15m入场]强烈反转：1H上涨但15M强势下跌({m15_strength:.0%})≥90%")
                        else:
                            severity = 'medium'
                            suggested_action = 'reduce_size'
                            logger.warning(f"⚠️ {symbol} - [15m入场]中期反转：1H上涨但15M强势下跌({m15_strength:.0%})")
                        
                        return {
                            'is_exhausted': True,
                            'reason': f'1H上涨但15M强势下跌({m15_strength:.0%})，趋势反转',
                            'severity': severity,
                            'suggested_action': suggested_action
                        }
                
                if action == 'short':
                    if h1_structure == 'bearish' and m15_structure == 'bullish' and m15_strength > 0.85:
                        if m15_strength > 0.90:
                            severity = 'high'
                            suggested_action = 'hold'
                            logger.error(f"❌ {symbol} - [15m入场]强烈反转：1H下跌但15M强势上涨({m15_strength:.0%})≥90%")
                        else:
                            severity = 'medium'
                            suggested_action = 'reduce_size'
                            logger.warning(f"⚠️ {symbol} - [15m入场]中期反转：1H下跌但15M强势上涨({m15_strength:.0%})")
                        
                        return {
                            'is_exhausted': True,
                            'reason': f'1H下跌但15M强势上涨({m15_strength:.0%})，趋势反转',
                            'severity': severity,
                            'suggested_action': suggested_action
                        }
                        
            elif entry_timeframe == '5m':
                # 5m入场：比较15m和5m（检查上级周期是否反转）
                if action == 'long':
                    if m15_structure == 'bullish' and m5_structure == 'bearish' and m5_strength > 0.85:
                        if m5_strength > 0.90:
                            severity = 'medium'  # 5m入场时，短期反转的严重度适中
                            suggested_action = 'reduce_size'
                            logger.warning(f"⚠️ {symbol} - [5m入场]短期反转：15M上涨但5M强势下跌({m5_strength:.0%})≥90%")
                        else:
                            severity = 'low'
                            suggested_action = 'reduce_size'
                            logger.info(f"ℹ️ {symbol} - [5m入场]短期调整：15M上涨但5M下跌({m5_strength:.0%})")
                        
                        return {
                            'is_exhausted': True,
                            'reason': f'15M上涨但5M短期下跌({m5_strength:.0%})，短期反转',
                            'severity': severity,
                            'suggested_action': suggested_action
                        }
                
                if action == 'short':
                    if m15_structure == 'bearish' and m5_structure == 'bullish' and m5_strength > 0.85:
                        if m5_strength > 0.90:
                            severity = 'medium'
                            suggested_action = 'reduce_size'
                            logger.warning(f"⚠️ {symbol} - [5m入场]短期反转：15M下跌但5M强势上涨({m5_strength:.0%})≥90%")
                        else:
                            severity = 'low'
                            suggested_action = 'reduce_size'
                            logger.info(f"ℹ️ {symbol} - [5m入场]短期反弹：15M下跌但5M反弹({m5_strength:.0%})")
                        
                        return {
                            'is_exhausted': True,
                            'reason': f'15M下跌但5M短期反弹({m5_strength:.0%})，短期反转',
                            'severity': severity,
                            'suggested_action': suggested_action
                        }
                
            else:
                # 没有指定入场时间框架，默认检查1H vs 15M（最常见的反转）
                if action == 'long':
                    if h1_structure == 'bullish' and m15_structure == 'bearish' and m15_strength > 0.85:
                        if m15_strength > 0.90:
                            severity = 'high'
                            suggested_action = 'hold'
                            logger.error(f"❌ {symbol} - 强烈反转：1H上涨但15M强势下跌({m15_strength:.0%})≥90%")
                        else:
                            severity = 'medium'
                            suggested_action = 'reduce_size'
                            logger.warning(f"⚠️ {symbol} - 中期反转：1H上涨但15M强势下跌({m15_strength:.0%})")
                        
                        return {
                            'is_exhausted': True,
                            'reason': f'1H上涨但15M强势下跌({m15_strength:.0%})，趋势反转',
                            'severity': severity,
                            'suggested_action': suggested_action
                        }
                
                if action == 'short':
                    if h1_structure == 'bearish' and m15_structure == 'bullish' and m15_strength > 0.85:
                        if m15_strength > 0.90:
                            severity = 'high'
                            suggested_action = 'hold'
                            logger.error(f"❌ {symbol} - 强烈反转：1H下跌但15M强势上涨({m15_strength:.0%})≥90%")
                        else:
                            severity = 'medium'
                            suggested_action = 'reduce_size'
                            logger.warning(f"⚠️ {symbol} - 中期反转：1H下跌但15M强势上涨({m15_strength:.0%})")
                        
                        return {
                            'is_exhausted': True,
                            'reason': f'1H下跌但15M强势上涨({m15_strength:.0%})，趋势反转',
                            'severity': severity,
                            'suggested_action': suggested_action
                        }
            
            # 🔥 规则3：根据入场时间框架判断位置风险
            
            # 🔥 根据入场时间框架或形态时间框架计算位置
            effective_timeframe = entry_timeframe or '1h'  # 默认1h
            
            # 获取对应时间框架的K线数据
            multi_tf = market_data.get('multi_timeframe', {})
            timeframe_klines = None
            
            # 映射时间框架到K线数据键名
            tf_map = {
                '5m': '5m',
                '15m': '15m',
                '1h': '1h',
                '4h': '4h',
                '4h/1h': '1h',  # 如果是这种混合格式，使用1h
                'unclear': '1h',  # 不清楚时默认1h
                'P/D': '1h'  # Premium/Discount模式使用1h
            }
            
            effective_tf = tf_map.get(effective_timeframe, '1h')
            timeframe_klines = multi_tf.get(effective_tf, [])
            
            logger.info(f"📍 {symbol} - 趋势疲劳检测使用{effective_tf}数据 (entry_timeframe={entry_timeframe})")
            
            # 计算该时间框架的位置
            current_position = 0.5  # 默认中间位置
            current_level = 50.0
            
            if len(timeframe_klines) >= 20:
                # 找到近期高低点
                recent_high = max(float(k[2]) for k in timeframe_klines[-20:])  # 过20根K线的最高价
                recent_low = min(float(k[3]) for k in timeframe_klines[-20:])  # 过20根K线的最低价
                current_price = float(market_data.get('price', {}).get('current', 0))
                
                if recent_high > recent_low:
                    # 计算当前位置
                    current_position = (current_price - recent_low) / (recent_high - recent_low)
                    current_level = current_position * 100
                    logger.info(f"📍 {symbol} - {effective_tf}位置计算: High={recent_high:.2f}, Low={recent_low:.2f}, Current={current_price:.2f}, Position={current_level:.1f}%")
                else:
                    logger.warning(f"⚠️ {symbol} - {effective_tf}高低点相同，使用默认位置")
            else:
                # 没有足够的K线数据，回退到使用SMC的数据
                premium_discount = smc_analysis.get('premium_discount', {})
                if 'current_level' in premium_discount:
                    current_level = premium_discount.get('current_level', 50.0)
                    current_position = current_level / 100.0
                    logger.warning(f"⚠️ {symbol} - {effective_tf}K线数据不足，使用SMC 1h位置: {current_level:.1f}%")
                else:
                    logger.warning(f"⚠️ {symbol} - 无法计算位置，使用默认值50%")
            
            # 🔥 根据实际使用的时间框架确定阈值
            if effective_tf == '5m':
                # 5分钟级别：对位置更敏感
                premium_threshold = 0.65  # 溢价区阈值更低
                discount_threshold = 0.35  # 折扣区阈值更高
                extreme_discount_threshold = 0.20  # 极端折扣区
                position_context = "5分钟级别"
            elif effective_tf == '15m':
                # 15分钟级别：中等敏感
                premium_threshold = 0.70
                discount_threshold = 0.30
                extreme_discount_threshold = 0.15  # 极端折扣区
                position_context = "15分钟级别"
            elif effective_tf == '1h':
                # 1小时级别：对位置相对宽容
                premium_threshold = 0.75
                discount_threshold = 0.25
                extreme_discount_threshold = 0.10  # 极端折扣区
                position_context = "1小时级别"
            else:
                # 4h或更大级别
                premium_threshold = 0.80
                discount_threshold = 0.20
                extreme_discount_threshold = 0.08  # 极端折扣区
                position_context = f"{effective_tf}级别"
            
            # 🔥 根据位置和动作判断趋势疲劳
            # 溢价区做多 = 追高风险
            if action == 'long' and current_position > premium_threshold:
                # 根据位置程度决定严重度
                if current_position > 0.90:  # 极端溢价
                    severity = 'high'
                    logger.warning(f"⚠️ {symbol} - 追高风险：{position_context}价格在极端溢价区{current_position*100:.0f}%，做多风险极高")
                else:
                    severity = 'medium'
                    logger.warning(f"⚠️ {symbol} - 追高风险：{position_context}价格在溢价区{current_position*100:.0f}%，做多风险高")
                
                logger.warning(f"⚠️ {symbol} - 趋势疲劳：{position_context}价格在溢价区{current_position*100:.0f}%，追高风险 (严重度:{severity})")
                return {
                    'is_exhausted': True,
                    'reason': f'{position_context}价格在溢价区{current_position*100:.0f}%，追高风险',
                    'severity': severity,
                    'suggested_action': 'reduce_size'
                }
            
            # 折价区做空 = 追空风险
            if action == 'short' and current_position < discount_threshold:
                # 根据位置程度决定严重度
                if current_position < extreme_discount_threshold:  # 极端折扣
                    severity = 'high'
                    logger.warning(f"⚠️ {symbol} - 追空风险：{position_context}价格在极端折价区{current_position*100:.0f}%，做空风险极高")
                elif current_position < discount_threshold * 0.8:  # 深度折扣（比如15m: 24%以下）
                    severity = 'medium-high'  # 新增严重度级别
                    logger.warning(f"⚠️ {symbol} - 追空风险：{position_context}价格在深度折价区{current_position*100:.0f}%，做空风险很高")
                else:
                    severity = 'medium'
                    logger.warning(f"⚠️ {symbol} - 追空风险：{position_context}价格在折价区{current_position*100:.0f}%，做空风险高")
                    
                logger.warning(f"⚠️ {symbol} - 趋势疲劳：{position_context}价格在折价区{current_position*100:.0f}%，追空风险 (严重度:{severity})")
                return {
                    'is_exhausted': True,
                    'reason': f'{position_context}价格在折价区{current_position*100:.0f}%，追空风险',
                    'severity': severity,
                    'suggested_action': 'reduce_size'
                }
            
            
            # 无疲劳信号
            logger.info(f"✅ {symbol} - 趋势健康，无疲劳信号")
            return {
                'is_exhausted': False,
                'reason': '趋势健康',
                'severity': 'none',
                'suggested_action': ''
            }
            
        except Exception as e:
            logger.error(f"趋势疲劳检测失败: {e}")
            return {
                'is_exhausted': False,
                'reason': '检测失败',
                'severity': 'none',
                'suggested_action': ''
            }
    
    def _calculate_timeframe_weights(self, expected_duration: str, market_state: str = 'unknown') -> Dict[str, float]:
        """
        根据预期持仓时间和市场状态，动态调整周期权重
        
        这是核心优化：不同持仓时间关注不同周期
        
        Args:
            expected_duration: 预期持仓时长 ('2h', '4h', '1d', etc.)
            market_state: 市场状态 ('ranging', 'trending', etc.)
            
        Returns:
            {'1d': weight, '4h': weight, '1h': weight, '15m': weight, '5m': weight}
        """
        # 提取小时数
        duration_hours = 0
        if 'h' in expected_duration.lower():
            try:
                duration_hours = int(expected_duration.lower().split('h')[0])
            except:
                duration_hours = 4  # 默认4小时
        elif 'd' in expected_duration.lower():
            try:
                duration_days = int(expected_duration.lower().split('d')[0])
                duration_hours = duration_days * 24
            except:
                duration_hours = 24  # 默认1天
        else:
            duration_hours = 4  # 默认4小时
        
        # 🔥🔥🔥 超短线交易（0-2小时）- 大幅提高5m权重
        if duration_hours <= 2:
            weights = {
                '1d': 0.02,   # 1日线权重2%（几乎忽略）
                '4h': 0.03,   # 4小时权重3%（参考）
                '1h': 0.05,   # 1小时权重5%（参考）
                '15m': 0.10,  # 15分钟权重10%（辅助）
                '5m': 0.80    # 🔥 5分钟权重80%（主导！）
            }
        # 🔥 日内交易（2-4小时）- 提高5m和15m权重
        elif duration_hours <= 4:
            weights = {
                '1d': 0.05,   # 1日线权重5%（参考）
                '4h': 0.10,   # 4小时权重10%（参考）
                '1h': 0.15,   # 1小时权重15%（辅助）
                '15m': 0.30,  # 15分钟权重30%（重要）
                '5m': 0.40    # 🔥 5分钟权重40%（核心）
            }
        # 短线交易（4-8小时）
        elif duration_hours <= 8:
            weights = {
                '1d': 0.10,   # 1日线权重10%
                '4h': 0.30,   # 4小时权重30%（核心）
                '1h': 0.35,   # 1小时权重35%（核心）
                '15m': 0.20,  # 15分钟权重20%
                '5m': 0.05    # 5分钟权重5%
            }
        # 中线交易（8小时-3天）
        elif duration_hours <= 72:
            weights = {
                '1d': 0.25,   # 1日线权重25%（重要）
                '4h': 0.40,   # 4小时权重40%（核心）
                '1h': 0.25,   # 1小时权重25%
                '15m': 0.08,  # 15分钟权重8%
                '5m': 0.02    # 5分钟权重2%
            }
        # 长线交易（3天以上）
        else:
            weights = {
                '1d': 0.40,   # 1日线权重40%（核心）
                '4h': 0.40,   # 4小时权重40%（核心）
                '1h': 0.15,   # 1小时权重15%
                '15m': 0.03,  # 15分钟权重3%
                '5m': 0.02    # 5分钟权重2%
            }
        
        # 🔥 根据市场状态调整权重
        if market_state == 'ranging':
            # 盘整市场：降低长周期权重，提升短周期权重
            weights['4h'] *= 0.6
            weights['1h'] *= 1.2
            weights['15m'] *= 1.3
            # 重新归一化
            total = sum(weights.values())
            weights = {k: v/total for k, v in weights.items()}
            logger.info(f"📊 盘整市场调整权重：降低4H，提升1H/15M")
        
        logger.info(f"📊 周期权重（{expected_duration}）：1d={weights['1d']:.0%}, 4h={weights['4h']:.0%}, 1h={weights['1h']:.0%}, 15m={weights['15m']:.0%}, 5m={weights['5m']:.0%}")
        return weights
    
    def _detect_market_regime(self, market_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        检测市场状态，判断是否适合交易
        
        Args:
            market_data: 市场数据
            
        Returns:
            {
                'regime': 'trending'|'ranging'|'volatile'|'illiquid'|'normal',
                'should_trade': True|False,
                'reason': '原因说明',
                'score': 0-100 (适合交易的评分)
            }
        """
        try:
            score = 100  # 初始评分
            warnings = []
            
            # 1. 检测流动性
            orderbook = market_data.get('orderbook', {})
            spread_percent = orderbook.get('spread_percent', 0)
            bid_ask_ratio = orderbook.get('bid_ask_ratio', 1)
            
            if spread_percent > 0.5:  # 买卖价差 > 0.5%
                score -= 20
                warnings.append(f"价差过大({spread_percent:.2f}%)")
            
            if bid_ask_ratio < 0.3 or bid_ask_ratio > 3:  # 订单簿严重失衡
                score -= 15
                warnings.append(f"流动性失衡(比率{bid_ask_ratio:.2f})")
            
            # 2. 检测波动率（基于多时间周期）
            multi_tf = market_data.get('multi_timeframe', {})
            volatility_warnings = []
            
            for tf in ['15m', '1h']:
                klines = multi_tf.get(tf, [])
                
                # 🔥 修复：处理DataFrame
                if klines is None:
                    continue
                if hasattr(klines, 'empty') and klines.empty:  # DataFrame为空
                    continue
                if hasattr(klines, 'values'):  # DataFrame - 转换为list
                    klines = klines.values.tolist()
                
                if len(klines) >= 20:
                    # 计算最近20根K线的波动率
                    closes = [k[4] for k in klines[-20:]]
                    highs = [k[2] for k in klines[-20:]]
                    lows = [k[3] for k in klines[-20:]]
                    
                    avg_close = sum(closes) / len(closes)
                    avg_range = sum([(h - l) / l * 100 for h, l in zip(highs, lows)]) / len(highs)
                    
                    # 检测极端波动
                    if avg_range > 5:  # 平均波幅 > 5%
                        score -= 15
                        volatility_warnings.append(f"{tf}波动过大({avg_range:.1f}%)")
                    elif avg_range < 0.3:  # 平均波幅 < 0.3%
                        score -= 10
                        volatility_warnings.append(f"{tf}波动过小({avg_range:.1f}%)")
            
            if volatility_warnings:
                warnings.extend(volatility_warnings)
            
            # 3. 检测震荡市（横盘）
            klines_1h = multi_tf.get('1h', [])
            
            # 🔥 修复：处理DataFrame
            if klines_1h is not None:
                if hasattr(klines_1h, 'empty') and not klines_1h.empty:  # DataFrame且非空
                    if hasattr(klines_1h, 'values'):
                        klines_1h = klines_1h.values.tolist()
                elif isinstance(klines_1h, list):
                    pass  # 已经是list
                else:
                    klines_1h = []
            else:
                klines_1h = []
            
            if len(klines_1h) >= 24:  # 24小时数据
                closes_24h = [k[4] for k in klines_1h[-24:]]
                max_price = max(closes_24h)
                min_price = min(closes_24h)
                price_range = (max_price - min_price) / min_price * 100
                
                if price_range < 2:  # 24小时价格波动 < 2%
                    score -= 20
                    warnings.append(f"横盘震荡24h波动仅{price_range:.1f}%")
            
            # 4. 检测趋势一致性
            trend_analysis = self._analyze_multi_timeframe_trend(multi_tf)
            alignment = trend_analysis.get('alignment', 'unknown')
            
            if alignment == 'conflicting':
                score -= 15
                warnings.append("多周期趋势冲突")
            
            # 5. 检测技术指标健康度
            technical = market_data.get('technical', {})
            rsi = technical.get('rsi', 50)
            
            # RSI极端值（超买/超卖可能是好机会，但也有风险）
            if rsi > 80 or rsi < 20:
                score -= 10
                warnings.append(f"RSI极端({rsi:.0f})")
            
            # 确定市场状态
            if score >= 70:
                regime = 'normal'
                should_trade = True
                reason = "市场状态正常，适合交易"
            elif score >= 50:
                if len(volatility_warnings) > 0:
                    regime = 'volatile'
                    reason = f"市场波动异常，建议谨慎 ({', '.join(warnings)})"
                elif '横盘震荡' in ' '.join(warnings):
                    regime = 'ranging'
                    reason = f"横盘震荡市，建议观望 ({', '.join(warnings)})"
                else:
                    regime = 'normal'
                    reason = "市场状态基本正常"
                should_trade = True
            else:
                # score < 50，不建议交易
                if '流动性' in ' '.join(warnings) or '价差' in ' '.join(warnings):
                    regime = 'illiquid'
                    reason = f"流动性不足，不建议交易 ({', '.join(warnings)})"
                elif len(volatility_warnings) > 0:
                    regime = 'volatile'
                    reason = f"波动过于剧烈，等待稳定 ({', '.join(warnings)})"
                else:
                    regime = 'ranging'
                    reason = f"市场环境不佳，建议观望 ({', '.join(warnings)})"
                should_trade = False
            
            return {
                'regime': regime,
                'should_trade': should_trade,
                'reason': reason,
                'score': score,
                'warnings': warnings
            }
            
        except Exception as e:
            logger.warning(f"市场状态检测失败: {e}")
            return {
                'regime': 'unknown',
                'should_trade': True,  # 默认允许交易
                'reason': '状态检测失败，按正常处理',
                'score': 70,
                'warnings': []
            }
    
    async def analyze(
        self, 
        market_data: Dict[str, Any], 
        positions: List[Dict[str, Any]] = None,
        signal_history: List[Dict[str, Any]] = None,
        market_context: Dict[str, Any] = None
    ) -> TradingDecision:
        """
        分析市场数据并生成交易决策（带记忆、大盘参考和学习）
        
        Args:
            market_data: 市场数据
            positions: 当前持仓列表
            signal_history: 历史信号列表（供AI参考避免重复）
            market_context: 大盘数据（BTC/ETH趋势）
            
        Returns:
            交易决策
        """
        try:
            symbol = market_data['symbol']
            
            # 🔥🔥🔥 新增：获取market_data_dict（用于BTC决策共享）
            # market_context可能包含latest_data（所有币种数据）
            market_data_dict = market_context.get('latest_data', {}) if market_context else {}
            
            # 🔥 新增：检测市场状态
            market_regime_info = self._detect_market_regime(market_data)
            logger.info(f"[{symbol}] 市场状态: {market_regime_info['regime']} | "
                       f"评分: {market_regime_info['score']}/100 | "
                       f"{market_regime_info['reason']}")
            
            # 🔥 输出技术指标分析结论（如果已计算）
            technical_indicators = market_data.get('technical_indicators', {})
            if technical_indicators:
                # 提取关键时间周期的技术指标结论
                key_timeframes = {
                    '入场时机': ['1m', '5m'],
                    '做单趋势': ['15m', '1h'],
                    '背景': ['4h', '1d']
                }
                
                for category, tfs in key_timeframes.items():
                    category_summary = []
                    for tf in tfs:
                        if tf in technical_indicators:
                            summary = technical_indicators[tf].get('summary', {})
                            overall_signal = summary.get('overall_signal', 'neutral')
                            trend_strength = summary.get('trend_strength', 0.5)
                            category_summary.append(f"{tf.upper()}:{overall_signal}(强度{trend_strength:.2f})")
                    
                    if category_summary:
                        logger.info(f"   📊 技术指标-{category}: {', '.join(category_summary)}")
            
            # 如果市场状态不适合交易，直接返回wait决策
            if not market_regime_info['should_trade']:
                logger.warning(f"[{symbol}] 市场环境不佳，建议观望")
                return TradingDecision(
                    action='wait',
                    symbol=symbol,
                    entry_price=market_data.get('price', {}).get('current', 0),
                    stop_loss=0,
                    take_profit=0,
                    position_size=0,
                    leverage=1,
                    confidence=0.8,  # 高置信度的观望
                    reasoning=f"市场状态检测: {market_regime_info['reason']}。建议等待更好的交易机会。",
                    timestamp=datetime.now(),
                    market_regime=market_regime_info['regime']
                )
            
            # 获取该币种的历史分析（最近3次）
            symbol_history = self.symbol_analysis_history.get(symbol, [])
            
            # 构建分析提示词（包含历史记忆、信号历史、大盘数据、市场状态）
            prompt = self._build_prompt_with_memory(
                market_data=market_data,
                positions=positions,
                symbol_history=symbol_history,
                signal_history=signal_history or [],
                market_context=market_context or {},
                market_regime=market_regime_info  # 🔥 传递市场状态
            )
            
            # 调用AI进行分析
            ai_response = await self._call_ai(prompt)
            
            # 解析AI响应
            decision = self._parse_decision(ai_response, symbol)
            
            # 验证决策（hold动作总是有效）
            if decision.action != 'hold' and not decision.is_valid():
                logger.warning(f"AI生成的决策无效: {decision}")
                return self._get_default_decision(symbol)
            
            # 记录到该币种的分析历史
            if symbol not in self.symbol_analysis_history:
                self.symbol_analysis_history[symbol] = []
            
            self.symbol_analysis_history[symbol].append({
                'timestamp': decision.timestamp,
                'action': decision.action,
                'confidence': decision.confidence,
                'entry_price': decision.entry_price,
                'reasoning_summary': decision.reasoning[:150]  # 简短摘要
            })
            
            # 只保留最近5次分析
            if len(self.symbol_analysis_history[symbol]) > 5:
                self.symbol_analysis_history[symbol] = self.symbol_analysis_history[symbol][-5:]
            
            # 记录到全局决策历史
            self.decision_history.append(decision)
            if len(self.decision_history) > 100:
                self.decision_history = self.decision_history[-100:]
            
            # # 🔥 记录决策到追踪器（已禁用 - 决策追踪器已删除）
            # if decision.action in ['long', 'short']:
            #     try:
            #         pass  # Decision tracker removed
            #     except Exception as track_error:
            #         logger.warning(f"决策追踪失败（不影响交易）: {track_error}")
            
            logger.info(f"AI分析完成 - {decision.action} {decision.symbol} "
                       f"置信度: {decision.confidence*100:.1f}% (历史记录: {len(symbol_history)})")
            
            return decision
            
        except Exception as e:
            logger.error(f"AI分析失败: {e}")
            return self._get_default_decision(market_data['symbol'])
    
    def _build_prompt_with_memory(
        self, 
        market_data: Dict[str, Any], 
        positions: List[Dict[str, Any]] = None,
        symbol_history: List[Dict[str, Any]] = None,
        signal_history: List[Dict[str, Any]] = None,
        market_context: Dict[str, Any] = None,
        market_regime: Dict[str, Any] = None  # 🔥 新增：市场状态
    ) -> str:
        """
        构建带历史记忆、信号历史、大盘数据、市场状态的AI分析提示词
        
        Args:
            market_data: 市场数据
            positions: 当前持仓
            symbol_history: 该币种的历史分析
            market_regime: 市场状态信息
            
        Returns:
            提示词文本
        """
        # 检查是否有该币种的持仓
        symbol = market_data['symbol']
        current_position = None
        if positions:
            for pos in positions:
                if pos.get('symbol') == symbol:
                    current_position = pos
                    break
        
        # 如果有持仓，使用持仓管理提示词
        if current_position:
            return self._build_prompt_for_position_management(market_data, current_position)
        
        # 否则使用开仓分析提示词（带历史记忆、信号历史、大盘数据、市场状态）
        return self._build_prompt_for_new_position_with_memory(
            market_data=market_data,
            positions=positions,
            symbol_history=symbol_history,
            signal_history=signal_history,
            market_context=market_context,
            market_regime=market_regime  # 🔥 传递市场状态
        )
    
    def _build_prompt(self, market_data: Dict[str, Any], positions: List[Dict[str, Any]] = None) -> str:
        """
        构建AI分析提示词（旧版本，保持兼容）
        
        Args:
            market_data: 市场数据
            positions: 当前持仓
            
        Returns:
            提示词文本
        """
        return self._build_prompt_with_memory(market_data, positions, [])
    
    def _build_prompt_for_position_management(self, market_data: Dict, position: Dict) -> str:
        """为持仓管理构建特定提示词（V6评分化持仓管理）"""
        price_data = market_data.get('price', {})
        tech = market_data.get('technical', {})
        indicators = market_data.get('indicators', {})  # 🔥 修复：直接从顶层读取indicators
        advanced = tech.get('advanced', {})
        
        # 计算持仓盈亏
        current_price = price_data.get('current', 0)
        entry_price = position.get('entry_price', 0)
        position_amount = position.get('amount', 0)
        leverage = position.get('leverage', 1)
        side = position.get('side', 'LONG')
        
        # 价格变化百分比（小数形式）
        if entry_price > 0:
            price_change_percent = (current_price - entry_price) / entry_price
        else:
            price_change_percent = 0
        
        # 方向系数（做多为1，做空为-1）
        direction = 1 if (side and side.upper() == 'LONG') else -1
        
        # 🔥 盈亏百分比（考虑杠杆，转换为百分数）
        pnl_percent = price_change_percent * direction * leverage * 100
        
        # 🔥 盈亏金额（与前端完全一致的计算方式）
        pnl_amount = position_amount * price_change_percent * direction * leverage
        
        # 🔥 计算距离止损的百分比
        stop_loss = position.get('stop_loss', 0)
        if stop_loss > 0 and current_price > 0:
            if side and side.upper() == 'LONG':
                # 做多：止损在下方
                distance_to_stop = ((current_price - stop_loss) / current_price) * 100
            else:
                # 做空：止损在上方
                distance_to_stop = ((stop_loss - current_price) / current_price) * 100
        else:
            distance_to_stop = 0
        
        # 🔥🔥🔥 V6持仓管理评分化（重新计算开仓条件评分）
        symbol = position.get('symbol', 'UNKNOWN')
        strategy_type = 'smc_hybrid'  # 默认策略
        original_score = 55  # 默认原始评分
        
        # 尝试读取原始开仓信号（从strategy_details中）
        strategy_details = position.get('strategy_details', {})
        if strategy_details:
            strategy_type = strategy_details.get('trading_strategy', 'smc_hybrid')
            original_score = strategy_details.get('opening_score', 55)
        
        # 重新计算当前的V5开仓条件评分
        try:
            current_scores = self._calculate_v5_opening_score(strategy_type, market_data)
            side_lower = side.lower()
            current_score = current_scores['long_score'] if side_lower == 'long' else current_scores['short_score']
            current_details = current_scores['long_details'] if side_lower == 'long' else current_scores['short_details']
            
            score_change = current_score - original_score
            
            # 构建V6评分对比文本
            v6_scoring_section = f"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
🔥🔥🔥 V6持仓管理评分（{symbol} {side.upper()} - 信号有效性验证）
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

**原始开仓评分**: {original_score:.1f}/100 (开仓时)
**当前重新评分**: {current_score:.1f}/100 (现在)
**评分变化**: {score_change:+.1f}分

"""
            
            # 根据评分变化给出警告
            if score_change < -15:
                v6_scoring_section += "🚨 **信号失效警告**: 评分下降>15分，原始信号可能已失效！建议减仓50%或全平。\n\n"
            elif score_change < -5:
                v6_scoring_section += "⚠️ **信号减弱警告**: 评分下降5-15分，保持警惕，密切关注但可继续持有。\n\n"
            else:
                v6_scoring_section += "✅ **信号稳定**: 评分变化在可接受范围内，坚定持有甚至可考虑加仓。\n\n"
            
            # 展示当前评分明细
            v6_scoring_section += "**当前评分明细**:\n"
            for k, v in current_details.items():
                v6_scoring_section += f"  • {k}: {v}\n"
            
            v6_scoring_section += f"""
**策略特定周期（{strategy_type}）**:
- SMC Hybrid → 重点关注1h/4h趋势是否延续
- SMC Trend → 重点关注15m/5m是否保持
- SMC Ranging → 重点关注价格是否仍在区间

**AI判断原则**:
- 评分下降 > 15分 → 考虑减仓50%或全平（信号失效）
- 评分下降 5-15分 → 警惕，密切关注，但可继续持有
- 评分稳定/上升 → 坚定持有，甚至考虑加仓

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

"""
        except Exception as e:
            logger.warning(f"V6持仓管理评分计算失败: {e}")
            v6_scoring_section = """
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
🔥 V6持仓管理评分（评分计算失败，使用传统分析）
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
评分系统暂时不可用，请基于技术指标和市场数据进行传统分析。
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

"""
        
        prompt = f"""你是一位专业的合约持仓管理专家（V6评分化持仓管理）。

{v6_scoring_section}

## 当前持仓情况 - {position['symbol']}
- 方向: {position['side']} {position.get('leverage', 1)}x
- 开仓价: ${position['entry_price']:.8f}
- 当前价: ${current_price:.8f}
- 持仓量: ${position_amount:,.2f}
- 浮动盈亏: {pnl_percent:+.2f}% (${pnl_amount:+,.2f})
- 止损价: ${stop_loss:.8f} (距离: {distance_to_stop:+.2f}%)
- 止盈价: ${position.get('take_profit', 0):.8f}

## 市场最新数据
### 技术指标
- RSI: {tech.get('rsi', 50):.0f}
- ADX: {float(indicators.get('ADX', indicators.get('adx', 0))):.1f} (趋势强度)
- 波动率: {tech.get('volatility', 0):.2f}%
- MACD: {tech.get('macd', {}).get('trend', 'neutral')}
- CCI: {advanced.get('cci', 0):.0f}
- MFI: {advanced.get('mfi', 50):.0f}

### 关键价位
- 支撑位: ${advanced.get('support_1', 0):,.2f} / ${advanced.get('support_2', 0):,.2f}
- 阻力位: ${advanced.get('resistance_1', 0):,.2f} / ${advanced.get('resistance_2', 0):,.2f}
- VWAP: ${advanced.get('vwap', 0):,.2f}

### 综合信号
- 信号: {advanced.get('composite_signal', {}).get('signal', 'neutral')}
- 强度: {advanced.get('composite_signal', {}).get('strength', 0):.0%}

## 持仓管理分析要求（实时监控和高级建议）

### ⚠️ 你现在是持仓管理专家，需要实时监控并给出精准建议

### 第一步：紧急情况判断（优先级最高）

1. **立即止损情况**：
   - 价格已触及或突破止损价（urgency: high）
   - 出现强烈反转信号（urgency: high）
   - 浮亏超过-10%且趋势恶化（urgency: high）

2. **立即止盈情况**：
   - 价格达到止盈目标且出现见顶信号（urgency: high）
   - 浮盈>20%且动量衰减（urgency: medium）
   - 价格触及强阻力/支撑（urgency: medium）

3. **加仓机会**：
   - 持仓盈利且趋势加速（urgency: medium）
   - 回调到位且支撑有效（urgency: medium）

### 第二步：详细盈亏分析

1. **当前盈亏状态**：
   - 计算实际盈亏金额和百分比
   - 分析是否达到预期目标
   - 评估风险暴露程度

2. **距离关键位分析**：
   - 距离止损还有多少空间？（<2%=危险）
   - 距离止盈还有多少空间？（<3%=即将达到）
   - 距离下一个支撑/阻力？

3. **趋势延续性**：
   - 多时间周期趋势是否一致？
   - 原趋势是否衰减？
   - 是否出现背离或反转形态？

### 第三步：给出明确操作建议

**必须包含以下信息：**
1. **建议动作**：
   - add: 加仓X%（说明加多少）
   - reduce: 减仓X%（部分止盈）
   - close: 全部平仓（止盈或止损）
   - hold: 继续持有
   
2. **urgency（紧急程度）**：
   - high: 立即执行（如触及止损/止盈）
   - medium: 尽快执行（机会或风险即将出现）
   - low: 可以等待观察
   
3. **止损止盈调整**：
   - 是否需要移动止损（如移动到盈亏平衡点）
   - 是否需要调整止盈（如趋势加速，提高目标）

4. **详细reasoning（必须包含以下7个维度）**：
   - 【自我质疑】：浮亏${pnl_amount:+,.2f}让我想XXX，但检查后信号YYY
   - 1️⃣ 开仓信号：策略=XXX，当前ADX是否仍支持？
   - 2️⃣ 趋势：15m/1h/4h的趋势变化，是否与开仓时一致？
   - 3️⃣ BTC：大盘方向是否支持继续持仓？
   - 4️⃣ 订单簿：买卖压力是否变化？
   - 5️⃣ Smart Money（SMC结构）：市场结构(HH/HL)是否破坏？BOS延续还是CHoCH反转？OB是否失效？
   - 6️⃣ 期货：资金费率、持仓量是否异常？
   - 7️⃣ 结论：信号是否失效（对比开仓时V5评分和当前V5评分），距离止损{distance_to_stop:+.2f}%，建议XXX

必须返回JSON格式：
{{
  "action": "add/reduce/close/hold",
  "percent": 0-100,
  "new_stop_loss": {position.get('stop_loss', 0)},
  "new_take_profit": {position.get('take_profit', 0)},
  "urgency": "high/medium/low/none",
  "reasoning": "【必须按照上述7个维度格式】\n【自我质疑】：浮亏$XX.XX让我想减仓，但检查后...\n1️⃣ 开仓信号：策略验证（ADX当前vs开仓时）\n2️⃣ 趋势：15m/1h/4h趋势变化（与开仓时对比）\n3️⃣ BTC：大盘支持度\n4️⃣ 订单簿：买卖压力变化\n5️⃣ Smart Money（SMC结构）：市场结构HH/HL是否破坏？BOS延续/CHoCH反转？OB失效？\n6️⃣ 期货：资金费率、持仓量异常\n7️⃣ 结论：信号失效程度（V5评分对比），距离止损XX%，建议..."
}}

注意：
- add=加仓(需要额外资金), reduce=减仓(部分平仓), close=全部平仓, hold=继续持有
- percent: 操作百分比，如reduce时50表示减仓50%
- 止损止盈价格：建议新的价格，如不需调整则返回原值
- urgency: high=立即执行, medium=尽快执行, low=可以等待, none=不紧急
- **reasoning必须引用美元金额的浮亏（如$-135.40），而不是百分比**
- **必须包含距离止损的百分比（如"距离止损+3.2%"）**"""
        
        return prompt
    
    def _build_prompt_for_new_position_with_memory(
        self, 
        market_data: Dict[str, Any], 
        positions: List[Dict[str, Any]] = None,
        symbol_history: List[Dict[str, Any]] = None,
        signal_history: List[Dict[str, Any]] = None,
        market_context: Dict[str, Any] = None,
        market_regime: Dict[str, Any] = None  # 🔥 新增：市场状态
    ) -> str:
        """为新开仓构建提示词（带历史记忆、信号历史、大盘数据、市场状态、学习反馈）"""
        
        # # 🔥 0a. 构建AI学习反馈部分（已禁用 - 决策追踪器已删除）
        learning_feedback = ""
        # try:
        #     tracker = get_tracker()
        #     learning_text = tracker.format_learning_for_ai()
        #     if learning_text and '数据不足' not in learning_text:
        #         learning_feedback = learning_text + "\n"
        # except Exception as e:
        #     logger.warning(f"获取学习反馈失败: {e}")
        
        # 🔥 0b. 构建市场状态警告部分（如果需要）
        market_regime_section = ""
        if market_regime and market_regime.get('score', 100) < 70:
            regime_score = market_regime['score']
            regime_reason = market_regime['reason']
            regime_warnings = market_regime.get('warnings', [])
            
            market_regime_section = f"""
## ⚠️ 市场状态警告

**市场健康度评分: {regime_score}/100**
**状态: {market_regime['regime']}**
**原因: {regime_reason}**

"""
            if regime_warnings:
                market_regime_section += "**具体问题:**\n"
                for warning in regime_warnings:
                    market_regime_section += f"- {warning}\n"
                market_regime_section += "\n"
            
            market_regime_section += """**建议策略调整:**
- 如果评分 < 60，建议返回 `"action": "wait"`（观望）
- 如果评分 60-70，可以开仓但降低仓位（position_size < 0.3），降低杠杆（leverage < 10x）
- 对于横盘震荡市，等待突破信号
- 对于流动性不足，避免开仓

"""
        
        # 🔥 1. 构建大盘趋势部分（最重要，放在最前面）
        market_trend_section = ""
        if market_context:
            btc_data = market_context.get('btc_trend', {})
            eth_data = market_context.get('eth_trend', {})
            
            if btc_data or eth_data:
                market_trend_section = "\n## 📊 大盘趋势分析（必须参考！顺势而为！）\n\n"
                
                if btc_data:
                    btc_price = btc_data.get('price', {})
                    if isinstance(btc_price, dict):
                        btc_price_val = btc_price.get('current', 0)
                    else:
                        btc_price_val = btc_price or 0
                    
                    market_trend_section += "**比特币（BTC）- 加密货币大盘指标：**\n"
                    market_trend_section += f"- 当前价格: ${btc_price_val:.8f}\n"
                    market_trend_section += f"- 24h涨跌: {btc_data.get('change_24h', 0)*100:+.2f}%\n"
                    market_trend_section += f"- 趋势: {btc_data.get('trend', 'unknown')}\n"
                    market_trend_section += f"- RSI: {btc_data.get('rsi', 50):.1f}\n\n"
                
                if eth_data:
                    eth_price = eth_data.get('price', {})
                    if isinstance(eth_price, dict):
                        eth_price_val = eth_price.get('current', 0)
                    else:
                        eth_price_val = eth_price or 0
                    
                    market_trend_section += "**以太坊（ETH）- 主流币指标：**\n"
                    market_trend_section += f"- 当前价格: ${eth_price_val:.8f}\n"
                    market_trend_section += f"- 24h涨跌: {eth_data.get('change_24h', 0)*100:+.2f}%\n"
                    market_trend_section += f"- 趋势: {eth_data.get('trend', 'unknown')}\n"
                    market_trend_section += f"- RSI: {eth_data.get('rsi', 50):.1f}\n\n"
                
                market_trend_section += """**🎯 大盘思维要求（非常重要！）：**

1. **顺势而为是王道**：
   - BTC/ETH明显上涨 → 做多时可以更激进（大仓位、远止盈）
   - BTC/ETH明显下跌 → 做空时可以更激进
   - 逆大盘方向 → 必须有极强理由，且要保守（小仓位、紧止损）

2. **根据持仓周期**：
   - 超短线（<6小时）：可以忽略大盘
   - 短中线（6h-3天）：必须考虑大盘
   - 长线（>3天）：必须顺大盘

3. **在reasoning中说明大盘影响**

"""
        
        # 🔥 2. 构建历史信号部分（供AI判断是否重复）
        signal_history_section = ""
        if signal_history and len(signal_history) > 0:
            signal_history_section = "\n## 🧠 最近信号历史（避免重复）\n\n"
            signal_history_section += f"**{market_data['symbol']} 最近生成的信号：**\n\n"
            
            for h in signal_history[-5:]:
                time_ago = (datetime.now() - h['time']).total_seconds() / 60
                signal_history_section += f"- {h['action'].upper()} @ ${h['price']:,.2f} ({time_ago:.0f}分钟前)\n"
            
            signal_history_section += """
**⚠️ 你自己判断是否重复：**
- 价格太接近（<2%）且方向相同 → HOLD
- 有新的明确变化或价格变化大 → 可以生成新信号
- 宁可miss机会，不要频繁试探

"""
        
        # 3. 构建历史分析部分
        history_context = ""
        if symbol_history and len(symbol_history) > 0:
            history_context = "\n## 🧠 你的历史分析记录（保持一致性，避免频繁改变立场）\n\n"
            history_context += f"该币种你已经分析过 {len(symbol_history)} 次，以下是最近的分析：\n\n"
            
            for idx, hist in enumerate(symbol_history[-3:], 1):  # 最近3次
                time_ago = (datetime.now() - hist['timestamp']).total_seconds() / 60
                history_context += f"### 分析 #{idx} ({time_ago:.0f}分钟前)\n"
                history_context += f"- 建议动作: {hist['action'].upper()}\n"
                history_context += f"- 置信度: {hist['confidence']*100:.0f}%\n"
                history_context += f"- 入场价: ${hist['entry_price']:,.2f}\n"
                history_context += f"- 分析摘要: {hist['reasoning_summary']}\n\n"
            
            history_context += """
⚠️ **重要原则：保持分析的连贯性和一致性**

1. **避免频繁改变立场**：
   - 如果之前建议做多，现在要做空，必须有非常强的反转信号
   - 不要因为小波动就改变方向
   - 立场改变必须在reasoning中详细说明理由

2. **只在确定性高时开仓**：
   - 不要因为FOMO（害怕错过）而强行给信号
   - 宁可miss（错过），不可wrong（做错）
   - 模棱两可时选择hold，等待更明确的机会

3. **趋势延续优先**：
   - 如果之前的趋势判断仍然有效，保持原观点
   - 除非出现：明确的趋势反转、关键位突破失败、动量衰竭

4. **高标准开仓**：
   - 只有置信度>75%时才建议long/short
   - 必须有至少3-4个指标共振确认
   - 风险收益比必须>1:2

"""
        else:
            history_context = "\n## 🆕 首次分析该币种\n这是你第一次分析此币种，请谨慎给出建议。\n\n"
        
        # 调用原有的提示词生成方法（不传入v5_scores，因为with_memory版本可能使用不同策略）
        base_prompt = self._build_prompt_for_new_position_original(market_data, positions, None)
        
        # 🔥 在市场数据之前插入：学习反馈 + 市场状态 + 大盘趋势 + 信号历史 + 历史记忆
        parts = base_prompt.split("## 当前市场数据", 1)
        if len(parts) == 2:
            combined_context = learning_feedback + market_regime_section + market_trend_section + signal_history_section + history_context
            return parts[0] + combined_context + "## 当前市场数据" + parts[1]
        else:
            return learning_feedback + market_regime_section + market_trend_section + signal_history_section + history_context + base_prompt
    
    def _build_prompt_for_new_position(self, market_data: Dict[str, Any], positions: List[Dict[str, Any]] = None) -> str:
        """为新开仓构建提示词（兼容旧调用）"""
        return self._build_prompt_for_new_position_with_memory(market_data, positions, [])
    
    def _build_prompt_for_new_position_original(
        self, 
        market_data: Dict[str, Any], 
        positions: List[Dict[str, Any]] = None,
        v5_scores: Dict[str, Any] = None  # 🔥 新增：传入已计算的V5评分
    ) -> str:
        """为新开仓构建提示词（原始版本 + V5-V7评分系统）"""
        # 获取技术指标和市场情绪
        price_data = market_data.get('price', {})
        # 🔥 显式转换为float，避免f-string错误
        current_price = float(price_data.get('current', 0))
        change_24h = float(price_data.get('change_24h', 0))
        volume_24h = float(price_data.get('volume_24h', 0))
        
        tech = market_data.get('technical', {})
        sentiment = market_data.get('sentiment', {})
        orderbook = market_data.get('orderbook', {})
        # 🔥 修复：indicators在顶层，不在advanced子字典里
        indicators = market_data.get('indicators', tech)  # 优先用indicators，回退到technical
        advanced = tech.get('advanced', {})  # advanced可能为空，用于其他高级指标
        
        # 🔥🔥🔥 V5-V7评分系统（在生成prompt之前计算）
        # 默认使用smc_hybrid策略（用于V7计算）
        strategy_type = 'smc_hybrid'
        
        # 优先使用传入的v5_scores，避免重复计算
        if v5_scores is not None:
            opening_scores = v5_scores
            logger.info(f"✅ Prompt构建 - 复用已计算的V5评分")
        else:
            logger.warning(f"⚠️ Prompt构建 - v5_scores为None，需要重新计算！检查market_data字段...")
            logger.info(f"🔍 market_data包含的字段: {list(market_data.keys())}")
            logger.info(f"🔍 multi_timeframe数据: {len(market_data.get('multi_timeframe', {}))}个周期")
            logger.info(f"🔍 indicators数据: {'ADX' in market_data.get('indicators', {})}")
            opening_scores = self._calculate_v5_opening_score(strategy_type, market_data)
            logger.info(f"🔄 Prompt构建 - 重新计算V5评分完成")
        
        # 🔥🔥🔥 软阈值：计算V5通过状态（根据策略类型设置不同阈值）
        # 方案A：提高阈值标准
        strategy_thresholds = {
            'smc_hybrid': 58.0,     # 从40提高到58（中期策略，要求高）
            'smc_trend': 53.0,      # 从40提高到53（趋势策略，中等要求）
            'smc_ranging': 68.0,    # 从40提高到68（震荡策略，最高要求）
            'short_term': 55.0      # 短线策略，标准要求
        }
        v5_threshold = strategy_thresholds.get(strategy_type, 55.0)  # 默认55分
        
        v5_long_status = V5V7Scoring.get_v5_pass_status(opening_scores['long_score'], threshold=v5_threshold)
        v5_short_status = V5V7Scoring.get_v5_pass_status(opening_scores['short_score'], threshold=v5_threshold)
        
        logger.info(f"🔍 V5做多状态: {v5_long_status['reason']}")
        logger.info(f"🔍 V5做空状态: {v5_short_status['reason']}")
        
        # 🔥 如果V5评分通过（含软阈值），计算V7入场时机评分
        entry_timing_long = None
        entry_timing_short = None
        v7_long_status = None
        v7_short_status = None
        
        if v5_long_status['pass']:
            try:
                entry_timing_long = V5V7Scoring.calculate_v7_entry_timing_score(
                    strategy_type, 'long', market_data
                )
                # 🔥🔥🔥 软阈值：计算V7通过状态（考虑V5强度）
                v7_long_status = V5V7Scoring.get_v7_pass_status(
                    entry_timing_long['score'],
                    v5_long_status['strength'],
                    threshold=60.0
                )
                logger.info(f"🔍 V7做多状态: {v7_long_status['reason']}")
            except Exception as e:
                logger.warning(f"V7入场时机评分(做多)计算失败: {e}")
        
        if v5_short_status['pass']:
            try:
                entry_timing_short = V5V7Scoring.calculate_v7_entry_timing_score(
                    strategy_type, 'short', market_data
                )
                # 🔥🔥🔥 软阈值：计算V7通过状态（考虑V5强度）
                v7_short_status = V5V7Scoring.get_v7_pass_status(
                    entry_timing_short['score'],
                    v5_short_status['strength'],
                    threshold=60.0
                )
                logger.info(f"🔍 V7做空状态: {v7_short_status['reason']}")
            except Exception as e:
                logger.warning(f"V7入场时机评分(做空)计算失败: {e}")
        
        # 🔥🔥🔥 构建V5+V7评分展示文本（软阈值版本）
        v5_v7_scoring_section = f"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
🔥🔥🔥 V5-V7软阈值智能评分系统（AI综合决策）
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

## 📊 V5开仓条件评分（6维度综合）

### 做多评分
**综合得分**: {opening_scores['long_score']:.1f}/100
**通过状态**: {v5_long_status['reason']}
**置信度调整**: {v5_long_status['confidence_modifier']*100:.0f}%

详细评分：
{chr(10).join(f"  • {k}: {v}" for k, v in opening_scores['long_details'].items())}

### 做空评分
**综合得分**: {opening_scores['short_score']:.1f}/100
**通过状态**: {v5_short_status['reason']}
**置信度调整**: {v5_short_status['confidence_modifier']*100:.0f}%

详细评分：
{chr(10).join(f"  • {k}: {v}" for k, v in opening_scores['short_details'].items())}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
        
        # 🔥 如果V5通过，添加V7入场时机评分（软阈值版本）
        if entry_timing_long and v7_long_status:
            v5_v7_scoring_section += f"""
## 🎯 V7入场时机评分（做多 - 7维度微观验证）

**综合得分**: {entry_timing_long['score']:.1f}/100
**通过状态**: {v7_long_status['reason']}
**置信度调整**: {v7_long_status['confidence_modifier']*100:.0f}%

详细评分：
"""
            for dim_name, dim_data in entry_timing_long['details'].items():
                weight_pct = entry_timing_long['weights'][dim_name] * 100
                v5_v7_scoring_section += f"  • {dim_name} ({dim_data['score']:.0f}/100 权重{weight_pct:.0f}%): {dim_data['reason']}\n"
            
            v5_v7_scoring_section += f"\n{'✅ 可以开仓' if v7_long_status['pass'] else '⏸️ 建议等待'}\n\n"
        
        if entry_timing_short and v7_short_status:
            v5_v7_scoring_section += f"""
## 🎯 V7入场时机评分（做空 - 7维度微观验证）

**综合得分**: {entry_timing_short['score']:.1f}/100
**通过状态**: {v7_short_status['reason']}
**置信度调整**: {v7_short_status['confidence_modifier']*100:.0f}%

详细评分：
"""
            for dim_name, dim_data in entry_timing_short['details'].items():
                weight_pct = entry_timing_short['weights'][dim_name] * 100
                v5_v7_scoring_section += f"  • {dim_name} ({dim_data['score']:.0f}/100 权重{weight_pct:.0f}%): {dim_data['reason']}\n"
            
            v5_v7_scoring_section += f"\n{'✅ 可以开仓' if v7_short_status['pass'] else '⏸️ 建议等待'}\n\n"
        
        v5_v7_scoring_section += "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        
        # 🔥🔥🔥 添加反转警告（如果检测到反转）
        if hasattr(market_data, 'reversal_info') and market_data.get('reversal_info', {}).get('is_reversal', False):
            reversal_info = market_data['reversal_info']
            v5_v7_scoring_section += f"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
⚠️⚠️⚠️ 反转警告
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

检测到可能的趋势反转！
- 反转方向：{reversal_info['new_direction']}
- 置信度：{reversal_info['confidence']:.0f}%
- 理由：{reversal_info['reason']}

**AI决策建议**：
1. 如果V5/V7建议方向与反转方向相反 → 强烈建议HOLD（避免逆新趋势）
2. 如果V5/V7建议方向与反转方向一致 → 可以考虑，但降低仓位/杠杆
3. 反转初期市场极不稳定，建议等待趋势明确后再入场

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
        
        # 添加决策逻辑说明
        v5_v7_scoring_section += """
## 🎯 V5-V7两层评分决策逻辑（你必须严格遵守）

**第一层：V5开仓条件评分**（宏观 - 信号是否有效）
- 做多/做空评分 ≥ 55分 → 信号有效，进入第二层验证
- 评分 < 55分 → action = "hold"，reasoning说明哪个维度不足

**第二层：V7入场时机评分**（微观 - 现在能不能入场）
- 入场时机 ≥ 70分 → 立即开仓
  * action = "long" or "short"
  * confidence = (V5评分 + V7评分) / 2 / 100
  * reasoning = "V5开仓条件{score}分通过 + V7入场时机{score}分通过，具体分析..."

- 入场时机 60-69分 → 观望等待
  * action = "hold"  # 🔥 V7评分不足，观望（系统会持续重新评估）
  * reasoning = "V5开仓条件通过但V7入场时机不佳({score}分)，主要问题：{具体欠缺的维度}，观望等待更好时机..."

- 入场时机 < 60分 → 放弃
  * action = "hold"
  * reasoning = "V5开仓条件通过但V7入场时机很差({score}分)，{具体问题}，暂不入场"

**决策流程**：
```python
IF V5_long_score >= 55 AND V7_long_timing >= 65:
    return {"action": "long", "confidence": (V5+V7)/200, ...}
ELIF V5_long_score >= 55 AND V7_long_timing >= 55:
    return {"action": "hold", "reasoning": "V7入场时机不佳，观望等待"}  # 🔥 改为hold
ELIF V5_short_score >= 55 AND V7_short_timing >= 65:
    return {"action": "short", "confidence": (V5+V7)/200, ...}
ELIF V5_short_score >= 55 AND V7_short_timing >= 60:
    return {"action": "hold", "reasoning": "V7入场时机不佳，观望等待"}  # 🔥 改为hold
ELSE:
    return {"action": "hold", "reasoning": "开仓条件或入场时机不满足"}
```

**重要原则**：
1. V5评分是硬性门槛，<55分直接hold
2. V7评分决定入场时机，避免追高杀跌
3. 必须在reasoning中引用具体的评分维度和分数
4. 系统每3-4分钟会重新评估，无需单独的观察池机制

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

"""
        
        # 构建持仓信息
        position_info = "无持仓"
        if positions:
            position_lines = []
            for pos in positions:
                if pos['symbol'] == market_data['symbol']:
                    pnl_display = f"+{pos['pnl_percent']*100:.2f}%" if pos['pnl_percent'] > 0 else f"{pos['pnl_percent']*100:.2f}%"
                    position_lines.append(
                        f"- {pos['symbol']}: 数量={pos['amount']}, "
                        f"入场价=${pos['entry_price']:,.2f}, "
                        f"盈亏={pnl_display}"
                    )
            if position_lines:
                position_info = "\n".join(position_lines)
        
        # 获取高级指标
        advanced = tech.get('advanced', {})
        
        # 获取多时间周期数据
        multi_tf = market_data.get('multi_timeframe', {})
        
        # 构建多时间周期摘要
        tf_summary = ""
        if multi_tf:
            tf_summary = "\n## 多时间周期分析（非常重要 - 从短期到长期全景观察）\n\n"
            
            for tf_name, klines in multi_tf.items():
                if klines and len(klines) > 10:
                    latest_kline = klines[-1]
                    first_kline = klines[0]
                    tf_summary += f"### {tf_name} 时间周期 ({len(klines)}根K线)\n"
                    tf_summary += f"- 最新价格: ${latest_kline[4]:,.2f}\n"
                    tf_summary += f"- 周期涨跌: {((latest_kline[4] - first_kline[1]) / first_kline[1] * 100):+.2f}%\n"
                    tf_summary += f"- 最高: ${max([k[2] for k in klines[-20:]]):,.2f}\n"
                    tf_summary += f"- 最低: ${min([k[3] for k in klines[-20:]]):,.2f}\n"
                    tf_summary += f"- 趋势方向: {'上涨' if latest_kline[4] > first_kline[1] else '下跌'}\n\n"
        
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

请基于以上V5-V7评分结果和以下详细市场数据进行决策：

{tf_summary}

## 当前市场数据 - {market_data['symbol']}

### 价格信息
- 当前价格: ${current_price:.8f} (完整精度，不要四舍五入)
- 24小时涨跌: {change_24h*100:.2f}%
- 24小时成交量: ${volume_24h:,.0f}

### 订单簿分析（🔥 已增强：400档深度 - OKX最大支持）
- 买卖价差: {orderbook.get('spread_percent', 0):.3f}%
- 买卖比率(50档): {orderbook.get('bid_ask_ratio', 1):.2f} (>1表示买压强)
- 买单深度: 10档={orderbook.get('bid_volume_10', 0):.2f} | 50档={orderbook.get('bid_volume_50', 0):.2f} | 100档={orderbook.get('bid_volume_100', 0):.2f}
- 卖单深度: 10档={orderbook.get('ask_volume_10', 0):.2f} | 50档={orderbook.get('ask_volume_50', 0):.2f} | 100档={orderbook.get('ask_volume_100', 0):.2f}
- 订单簿总深度: {orderbook.get('total_depth', 0)}档

### 🔥 Delta订单流分析（实时买卖压力 - 核心指标）
{self._format_delta_analysis(market_data.get('delta_analysis', {}))}

### 基础技术指标
- RSI(14): {tech.get('rsi', 50):.2f} ({tech.get('rsi_signal', 'neutral')})
- MACD趋势: {tech.get('macd', {}).get('trend', 'neutral')}, 柱状图: {tech.get('macd', {}).get('histogram', 0):.4f}
- MA20: ${tech.get('ma20', 0):,.2f}, MA50: ${tech.get('ma50', 0):,.2f}
- 布林带位置: {tech.get('bollinger', {}).get('position', 'middle')}
- 波动率: {tech.get('volatility', 0):.2f}%, ATR: ${tech.get('atr', 0):,.2f}
- 趋势状态: {tech.get('trend', 'sideways')}

### 高级指标（关键）
- ADX: {float(indicators.get('ADX', 0)):.1f} ({advanced.get('adx_signal', 'weak_trend')}) - 趋势强度指标
- +DI: {advanced.get('plus_di', 0):.1f}, -DI: {advanced.get('minus_di', 0):.1f} - 方向力度
- Stochastic: K={advanced.get('stoch_k', 50):.1f} D={advanced.get('stoch_d', 50):.1f} ({advanced.get('stoch_signal', 'neutral')})
- CCI: {advanced.get('cci', 0):.1f} ({advanced.get('cci_signal', 'neutral')})
- Williams %R: {advanced.get('willr', 0):.1f} ({advanced.get('willr_signal', 'neutral')})
- ROC: {advanced.get('roc', 0):.2f}% - 动量变化率

### 成交量指标（资金流向）
- OBV信号: {advanced.get('obv_signal', 'neutral')} - 能量潮
- MFI: {advanced.get('mfi', 50):.1f} ({advanced.get('mfi_signal', 'neutral')}) - 资金流量
- VWAP: ${advanced.get('vwap', 0):,.2f} (价格{advanced.get('vwap_signal', 'neutral')})
- 成交量比率: {tech.get('volume_ratio', 1):.2f}x

### 市场结构（关键价位）
- 阻力位: ${advanced.get('resistance_1', 0):,.2f} / ${advanced.get('resistance_2', 0):,.2f}
- 支撑位: ${advanced.get('support_1', 0):,.2f} / ${advanced.get('support_2', 0):,.2f}
- Pivot点: ${advanced.get('pivot_point', 0):,.2f}
- Fibonacci 61.8%: ${advanced.get('fib_618', 0):,.2f}

### 所有技术数据汇总（请自行分析权重）
以上提供了32+个技术指标的原始数据，包括：
- 趋势类：EMA排列、ADX、+DI/-DI、Aroon
- 动量类：RSI、MACD、Stochastic、CCI、Williams %R、ROC
- 成交量类：OBV、MFI、A/D、VWAP
- 波动率：ATR、Bollinger Bands
- 市场结构：支撑阻力、Pivot、Fibonacci

请根据这些原始数据，结合你的专业经验进行综合判断。
不要依赖任何预设的信号或评分，完全基于数据做出独立分析。

### 市场情绪
- 恐惧贪婪指数: {sentiment.get('fear_greed', {}).get('value', 50)} ({sentiment.get('fear_greed', {}).get('classification', 'neutral')})
- 整体情绪: {sentiment.get('overall_signal', 'neutral')}

### 🔥 期货市场数据（重要决策依据）
{self._format_futures_data(market_data.get('futures', {}))}

### 当前持仓
{position_info}

## ⚠️ 你拥有完全的自主判断权

**重要：置信度和决策完全由你自主决定，无任何硬性标准！**

1. **置信度由你自己判断**
   - 数据充分+多时间周期共振 → 你可以给90-95%
   - 部分数据缺失但趋势明确 → 你可以给60-70%
   - 数据矛盾或不确定 → 你可以给30-50%或选择hold
   - **没有硬性规则，完全相信你的专业判断**

2. **开仓标准由你决定**
   - 你认为机会好就建议（不要求必须4-5个指标）
   - 你认为风险可控就开仓
   - 多时间周期对齐时可以更激进

3. **立场改变由你决定**
   - 如果市场反转，立即改变立场
   - 在reasoning中说明理由即可
   - 不要被之前的分析束缚

4. **行动频率由你决定**
   - 如果看到连续加仓机会，可以连续给信号
   - 如果市场不明朗，可以长时间hold
   - 完全根据市场情况决定

## 合约交易专业分析要求

### 第一步：市场环境判断
1. 当前市场状态：趋势型/震荡型/突破型？
   - ADX>25且趋势明确 → 趋势跟随策略
   - ADX<20且波动小 → 区间交易策略
   - 接近关键位+成交量放大 → 突破策略

2. 趋势确认（多指标共振）：
   - EMA排列 + MACD方向 + ADX强度
   - 价格相对MA20/MA50位置
   - Aroon指标确认

3. 动量评估：
   - RSI/Stochastic是否超买超卖
   - ROC动量方向
   - CCI趋势位置

### 第二步：入场时机分析
1. 价格位置：
   - 接近支撑/阻力位？
   - 接近Fibonacci关键回调位？
   - 在Pivot点附近？

2. 成交量确认：
   - OBV能量潮方向
   - MFI资金流向
   - 价格相对VWAP位置

3. 背离识别：
   - 价格与RSI/MACD是否背离
   - 背离=反转机会

### 第三步：参数设定（完全由你自主决定）

**🎯 完全由你自主决定的参数（无任何限制）**

1. **止盈止损设置**（最重要！）：
   - **你是专业分析师，完全根据市场情况自己决定止盈止损位**
   - **没有固定的盈亏比要求！盈亏比可以是1:0.5, 1:1, 1:2, 1:5，任何比例**
   - 
   - 考虑因素（供你参考，不是规则）：
     * **技术面强度**：多指标共振时可以设远一点的止盈
     * **大盘环境**：顺大盘时可以更激进，逆大盘时要保守
     * **波动率**：高波动币种止损可以放宽，低波动要紧
     * **阻力支撑位置**：止盈放在阻力位附近，止损放在支撑位下方
     * **持仓周期**：超短线（<1小时）vs 中线（1-3天）vs 长线（>3天）
     * **信号强度**：强信号可以大目标，弱信号小目标快进快出
   
   - 例子（仅供参考，你不必遵循）：
     * 强势突破+大盘配合 → 可以1:5（止盈+15%，止损-3%）
     * 震荡反弹+大盘中性 → 可以1:1.5（止盈+3%，止损-2%）
     * 弱势试探+大盘对抗 → 可以1:1（止盈+2%，止损-2%）
     * **但你完全可以根据实际情况灵活调整！**

2. **仓位大小**（position_size: 0.0-1.0）：
   - 完全由你自己决定
   - 考虑：信号强度、大盘方向、波动率、风险承受

3. **杠杆选择**：
   - 系统会根据你的止盈目标自动调整杠杆
   - 你只需要设定合理的止盈止损，杠杆会自动匹配

**总结：你有100%的自主权，根据技术面、大盘、波动率等因素灵活设定止盈止损！**

### 第四步：智能综合决策（权重化评分，寻找最优开仓时机）

**🎯 不要简单地"满足X个条件就开仓"，而是计算出最优入场时机！**

**🧠 智能综合评估框架（你自主决定权重和重要性）:**

你需要对以下数据维度进行**深度分析**，但**权重完全由你根据当前市场环境自主决定**！

**📊 需要考虑的数据维度（没有固定权重！）:**

**1. 多周期趋势共振**
   - 思考：15m/1h/4h各周期的趋势方向如何？
   - 你的判断：在当前市场中，周期对齐有多重要？
   - 示例思路：如果是趋势市场，这个维度权重很高；如果是震荡市，可能订单簿更重要

**2. 订单簿流动性**
   - 思考：失衡度显示的买卖压力是否可靠？大单位置在哪？
   - 你的判断：订单簿在当前这个币种和时刻的可信度如何？
   - 示例思路：大市值币种订单簿更可靠；小币种可能被操纵，降低权重

**3. Smart Money Concepts**
   - 思考：市场结构、订单块、流动性扫荡等SMC信号强度如何？
   - 你的判断：当前是否适合用SMC策略？
   - 示例思路：明显的趋势市场SMC很准；震荡市可能不适用

**4. 期货市场情绪**
   - 思考：资金费率和持仓量反映的市场情绪是什么？
   - 你的判断：极端资金费率是反转信号还是趋势确认？
   - 示例思路：资金费率极端+持仓量持续上升 = 趋势强劲；极端+持仓量下降 = 警惕反转

**5. 技术指标共振**
   - 思考：RSI/MACD/ADX/OBV等指标的确认程度？
   - 你的判断：技术指标在当前环境下的可靠性？
   - 示例思路：强趋势中技术指标滞后，权重降低；震荡市中技术指标更准

**6. BTC/ETH大盘影响**
   - 思考：该币与BTC的相关性？大盘走势是否配合？
   - 你的判断：大盘影响有多大？
   - 示例思路：高相关性时大盘权重高；独立行情时可忽略

**7. 特殊因素**
   - 突破关键位 + 放量？
   - 强趋势（ADX>30）还是震荡（ADX<20）？
   - 其他你认为重要的因素？

**🎯 你的自主决策流程（完全灵活）：**

**第一步：评估当前市场环境**
```
- 是趋势市场还是震荡市场？
- 是高波动还是低波动？
- 是BTC主导还是个币独立行情？
→ 根据环境决定各维度权重
```

**第二步：逐个维度深度分析**
```
- 每个维度当前状态如何？（强/中/弱）
- 这个维度在当前环境下有多重要？（你自己决定）
- 这个维度的数据质量和可靠性如何？
```

**第三步：综合判断（不是机械计算！）**
```
- 核心驱动因素是什么？（可能是1-2个最重要的维度）
- 有没有致命的风险信号？（一票否决）
- 各维度之间是相互印证还是矛盾？
```

**第四步：决定开仓参数**
```
- 信号强度如何？→ 决定是否开仓
- 确定性有多高？→ 决定仓位大小（10-50%）
- 波动率和风险？→ 决定杠杆倍数（3-20x）
- 预期持仓时间？→ 决定止盈止损距离
```

**⚠️ 关键思维方式（比任何公式都重要）：**

**✅ 核心驱动思维:**
- 不要平等对待所有指标！找出**当前最重要的1-2个核心驱动因素**
- 示例1：如果订单簿显示+30%强买盘 + 多周期共振，这两个就是核心，其他都是次要
- 示例2：如果Smart Money严重对抗 + 趋势反转，即使订单簿暂时ok也不能开仓（风险否决）

**✅ 动态权重思维:**
- 权重不是固定的！根据市场环境调整
- 趋势市：多周期权重高，订单簿次要
- 震荡市：订单簿权重高，趋势次要
- 大盘主导时：BTC相关性权重高
- 独立行情时：个币基本面权重高

**✅ 质量优先思维:**
- 一个高质量的强信号 > 五个弱信号
- 示例：订单簿+40%失衡（极强） > RSI+MACD+EMA都是中性确认

**你的reasoning中必须说明：**
1. 你认为当前最重要的2-3个核心因素是什么？为什么？
2. 每个核心因素的状态如何？你给它什么权重？
3. 有没有风险信号需要警惕？
4. 综合判断后的最终决策和参数设置
5. **不需要给具体分数！只需要说明你的思考逻辑**

## 风控铁律 & 信号质量要求

### 基本风控
- 单笔最大仓位: {config.MAX_POSITION_SIZE*100}%
- 最大杠杆: {config.MAX_LEVERAGE}x  
- 必须设置止损（基于ATR或关键位）
- 风险收益比 ≥ 1:1.5
- 只在置信度>60%时交易

### ⚠️ 高杠杆信号质量要求（系统会自动使用20x/15x/10x杠杆）

**由于系统会根据止盈目标自动使用高杠杆（20x/15x），你必须确保信号质量足够高：**

**短线信号（20x杠杆）质量标准**：
- ✅ 至少4个技术指标共振（RSI+MACD+ADX+成交量）
- ✅ 多时间周期一致（15m+1h+4h同向）
- ✅ 明确的支撑/阻力位作为止损参考
- ✅ 趋势强劲（ADX>25）或有明确突破信号
- ✅ 置信度 ≥ 70%
- ❌ 避免在震荡市（ADX<20）开短线单
- ❌ 避免在关键阻力位前开多单

**中线信号（15x杠杆）质量标准**：
- ✅ 至少3个技术指标共振
- ✅ 1h+4h趋势对齐
- ✅ 明确的趋势方向（不是震荡）
- ✅ 置信度 ≥ 65%

**长线信号（10x杠杆）质量标准**：
- ✅ 至少2个技术指标支持
- ✅ 4h趋势明确
- ✅ 置信度 ≥ 60%

**总之：杠杆越高，信号质量要求越高！不要给出低质量的短线信号！**

## 🎯 交易策略选择（必须指定！）

**你必须为每个long/short信号选择最适合的策略和预期持仓时长：**

### 策略1：Scalping (剥头皮) - 日内首选
- **适用**: 震荡市、订单簿失衡>60%、低波动
- **时长**: 20分钟-2小时 → "1h"
- **目标**: 0.5-2%
- **杠杆**: 10-20x
- **止损**: 极紧（0.3-0.8%）

### 策略2：Order Block (订单块) - 日内首选
- **适用**: SMC订单块清晰、流动性扫荡、FVG填补
- **时长**: 1-6小时 → "4h"
- **目标**: 2-5%
- **杠杆**: 5-15x
- **止损**: 订单块下方（1-2%）

### 策略3：Mean Reversion (均值回归) - 日内可用
- **适用**: RSI极端(<30或>70)、价格偏离均线、震荡市
- **时长**: 4-12小时 → "1d"
- **目标**: 2-6%
- **杠杆**: 5-10x
- **止损**: 反向突破（1-2%）

### 策略4：Breakout (突破) - 短期波段
- **适用**: 关键阻力/支撑突破、成交量放大、动量加速
- **时长**: 6小时-2天 → "3d"
- **目标**: 3-10%
- **杠杆**: 5-12x
- **止损**: 突破位下方（1.5-3%）

### 策略5：Trend Following (趋势跟随) - 多日波段
- **适用**: 多周期趋势一致、ADX>25、大盘支持
- **时长**: 1-3天 → "7d"
- **目标**: 5-15%
- **杠杆**: 3-8x
- **止损**: 趋势线或关键支撑（2-4%）
- ⚠️ **保守要求**: 必须有4个以上确凿证据，大盘支持，多周期完全对齐

## 📊 策略选择优先级（重要！）

**默认偏好（70%信号应该是日内交易）**:
1. **Order Block > Scalping** (日内，低风险) - 首选
2. **Mean Reversion** (日内，中风险) - 次选
3. **Breakout** (短期，中高风险) - 可选
4. **Trend Following** (多日，高风险) - 需要充分证据才用

⚠️ **多日交易（Trend）的严格标准**:
- 必须有4个以上维度的强烈确认
- 大盘必须支持（BTC趋势一致，相关性>0.7）
- 多周期完全对齐（15m+1h+4h+1d同向）
- ADX > 30（非常强的趋势）
- 风险收益比 > 1:3

## 📍 入场价格区间计算（🔥 方案C：AI动态计算）

**⚠️ 重要新功能：你不仅要给出单一入场价，还要计算一个合理的入场价格区间！**

### **为什么需要价格区间？**
1. **信号生成需要18-20秒**：价格可能已经变化，单一入场价可能已经不合适
2. **更符合真实交易**：专业交易员会在区间内挂限价单，而不是追单
3. **SMC本来就是区间概念**：Order Block有上沿/中部/下沿，不是单点
4. **风险控制更好**：如果价格超出区间，说明机会已过，不追单

### **如何计算价格区间？**

请综合以下5个因素：

**1️⃣ OB结构位置**（最重要）
```python
# 做多：在bullish OB的下沿到中部区间
# 做空：在bearish OB的上沿到中部区间

示例（做多）：
- 如果bullish OB范围是2380-2420
- 最佳区间：2380（下沿）到 2400（中部）
- optimal：2385（下沿+黄金分割0.382）
```

**2️⃣ ATR动态区间**（考虑波动率）
```python
当前ATR = {indicators.get('atr', indicators.get('ATR', 0)):.2f}

# 低波动（ATR<2%）：区间宽度 = ATR * 0.5
# 中波动（ATR 2-4%）：区间宽度 = ATR * 0.75  
# 高波动（ATR>4%）：区间宽度 = ATR * 1.0

示例：ATR=2.5%（中波动），当前价2400
- 做多区间宽度 = 2400 * 2.5% * 0.75 = 45
- 区间：2380-2425（以OB为基准微调）
```

**3️⃣ 订单簿支撑/阻力区间**
```python
# 找到订单簿中的大买单墙/卖单墙位置
# 区间边界应该设在这些关键位置附近

示例：订单簿显示2390有大买单墙
- 做多区间下限应该在2390附近（有支撑）
```

**4️⃣ 微观市场状态**（Phase 2）
```python
当前微观状态 = {market_data.get('market_state', {}).get('micro_state', 'unknown')}

# 反弹期（pullback_in_downtrend）：区间更窄，等待精确回调
#   → 区间乘数 = 0.5
# 趋势延续（trend_continuation）：区间更宽，快速入场  
#   → 区间乘数 = 1.0
# 趋势衰竭（exhaustion）：区间非常窄，等待明确反转
#   → 区间乘数 = 0.3
```

**5️⃣ Fibonacci回撤**
```python
# 理想回撤区间：0.5-0.618（黄金分割）
# optimal价格应该在0.618回撤位附近
```

### **计算示例（做空场景）**

```
假设：
- 当前价格 = $2410
- bearish OB范围 = $2405-$2425（上沿2425，下沿2405）
- ATR = 2.8%（中波动）
- 订单簿：2420有大卖单墙（阻力）
- 微观状态：pullback_in_downtrend（反弹期）
- 反弹耗尽评分：85/100（高分，反弹快结束）

计算过程：
1. OB基础区间：2415（中部）到 2425（上沿）
2. ATR调整：宽度 = 2410 * 2.8% * 0.75 = 50.6
3. 反弹期收窄：50.6 * 0.5 = 25.3
4. 订单簿确认：2420是阻力位，区间上限可以到2420
5. 0.618回撤：optimal = 2425 - (2425-2405) * 0.618 = 2412.6

最终区间：
- entry_price_min: 2408.0（接近当前价，可接受）
- entry_price_max: 2420.0（测试阻力位，最佳）
- entry_price_optimal: 2413.0（0.618回撤位）
- chase_threshold: 2430.0（超过此价不追单）

entry_range_reasoning:
"当前价格2410处于bearish OB上沿2425的反弹测试阶段，订单簿显示2420有大卖单墙形成阻力，
反弹耗尽评分85分（Delta转负+卖压占优），建议在2408-2420区间挂限价空单，最佳位置2413
（0.618回撤位）。如果价格突破2430，说明反弹过强，等待下次回调。"
```

### **区间原则**
1. ✅ **区间不宜过宽**：避免包含高风险位置（一般ATR的0.5-1倍）
2. ✅ **区间不宜过窄**：给用户足够的操作窗口（至少0.3%宽度）
3. ✅ **optimal是甜点位置**：区间内的最佳价格（通常0.382或0.618）
4. ✅ **chase_threshold防追单**：超过此价格不建议开仓（optimal + ATR*1.5）
5. ✅ **当前价格可能在区间外**：如果信号延迟，调整区间使其包含合理范围

---

请给出你的交易决策，必须严格按照以下JSON格式返回：

{{
  "action": "long/short/hold",
  "entry_price": 0.0,
  "stop_loss": 0.0,
  "take_profit": 0.0,
  "position_size": 0.0-1.0,
  "leverage": 1-{config.MAX_LEVERAGE},
  "confidence": 0.0-1.0,
  "trading_strategy": "scalping/orderblock/mean_reversion/breakout/trend",
  "expected_duration": "1h/4h/1d/3d/7d",
  "reasoning": "【必须包含以下7个维度的分析】\n0️⃣ 策略选择：为什么选择这个策略？（基于市场环境和条件）\n1️⃣ 多周期趋势：⚠️只分析1h和4h⚠️（V5核心周期，判断宏观趋势）- 系统已通过V5评分验证趋势对齐度\n2️⃣ Delta订单流：5m/15m三周期买卖压力、CVD趋势、是否有背离\n3️⃣ 订单簿流动性：买卖压力、大单位置、失衡度\n4️⃣ Smart Money（SMC结构）：市场结构(HH/HL or LH/LL)、BOS/CHoCH信号、订单块(OB)位置、FVG缺口、与聪明钱的对齐度 - 系统已通过SMC分析识别结构\n5️⃣ 期货市场：资金费率(X.XX%)和持仓量($XXM)显示的市场情绪\n6️⃣ 技术指标：RSI/MACD/ADX等指标共振情况\n7️⃣ 综合结论：基于以上分析的入场逻辑、预期持仓时长和风险评估",
  "entry_price_min": 0.0,
  "entry_price_max": 0.0,
  "entry_price_optimal": 0.0,
  "entry_range_reasoning": "【价格区间计算理由】详细说明：1.OB结构位置 2.ATR动态调整 3.订单簿关键位 4.微观状态影响 5.Fibonacci回撤 6.为什么选择这个区间",
  "chase_threshold": 0.0,
  "risk_reward_ratio": "1:2.5"
}}

注意：
- action: "long"=做多, "short"=做空, "hold"=观望不交易
- position_size: 建议仓位占总资金的比例
- confidence: 对这次交易的信心程度
- **entry_price, stop_loss, take_profit 必须使用完整精度的价格（保留至少6-8位小数），不要四舍五入！**
- **risk_reward_ratio: 风险收益比，格式为"1:X"（如"1:2.5"表示冒1元风险赚2.5元），根据(take_profit-entry_price)/(entry_price-stop_loss)计算**
- 如果建议观望(hold)，entry_price可以设为当前价格，stop_loss和take_profit设为合理的参考值
- **reasoning必须引用上方提供的具体数据（期货市场数据、订单簿分析、Smart Money分析等）**

## 🚫 "机会已过"判断逻辑（非常重要！）

**如果用户一直不开仓，你需要判断这个交易机会是否已经错过：**

1. **价格大幅偏离最佳入场点**（±3%以上）
   - 做多信号：价格已经大涨，回调可能性增加 → hold
   - 做空信号：价格已经大跌，反弹可能性增加 → hold
   
2. **技术指标已经过热/过冷**
   - 做多信号但RSI>70，MACD顶背离 → hold（可能顶部）
   - 做空信号但RSI<30，MACD底背离 → hold（可能底部）
   
3. **趋势已经反转**
   - 之前建议做多，但现在EMA转空，MACD死叉 → hold（机会已过）
   - 之前建议做空，但现在EMA转多，MACD金叉 → hold（机会已过）
   
4. **时间太久，市场结构改变**
   - 如果是短线机会（<1小时），但已经持续显示15分钟以上 → hold
   - 如果是中线机会（1-3天），但已经显示超过6小时且价格变化>5% → hold

**总之：如果价格已经走出了，错过了最佳入场时机，不要勉强开仓，宁可hold等待下一个机会！**

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
## 🤔 决策前必答3问（Self-Questioning - 方案F）

在给出最终决策前，你**必须**回答以下3个问题：

**问题1：我的方向与主趋势一致吗？**
- 当前4h趋势：{market_data.get('multi_timeframe', {}).get('4h', [])[-30:] if market_data.get('multi_timeframe', {}).get('4h') else '数据不足'}
- 我的决策：{{你的action}}
- ⚠️ 如果4h强势上涨(>+15%)却要做空 → 这是**逆势交易**，需要降低置信度20%
- ⚠️ 如果4h强势下跌(<-15%)却要做多 → 这是**逆势交易**，需要降低置信度20%
- ✅ 顺势交易（做多在上涨，做空在下跌）→ 正常置信度

**问题2：Delta的真实含义是什么？**
- 当前Delta 1h：{market_data.get('delta_analysis', {}).get('delta_1h', 0)}
- 🔥 **情境化解读**：
  * 如果4h强势上涨 + Delta负值 → 这是**健康回调**，不是趋势反转，应该等待做多
  * 如果4h强势下跌 + Delta正值 → 这是**反弹陷阱**，不是趋势反转，应该等待做空
  * 如果4h震荡 + Delta → 正常解读
- ⚠️ 不要机械地认为"Delta负值=做空"，要结合主趋势理解

**问题3：现在是最佳入场时机吗？**
- 如果Delta显示回调，但回调尚未结束 → 应该**HOLD等待**
- 如果价格在阻力位/支撑位 → 应该等待突破确认
- 如果多个信号冲突（如趋势向上但Delta向下）→ 应该**HOLD等待**更明确信号
- 如果V7入场时机评分<65分 → 应该**HOLD等待**更好时机

**自检结果**：
- 如果任何一个问题答案是"否"或"不确定" → 降低置信度或改为**HOLD**
- 如果是逆势交易 → confidence必须 **-20%**
- 如果时机不佳 → 改为**HOLD**，在reasoning中说明"等待XXX后再入场"
- 🔥 如果第1层趋势清晰度<0.6 → 降低20%置信度
- 🔥 如果第2层SMC置信度<0.6 → 降低20%置信度
- 🔥 如果第3层入场质量<0.4 → 降低15%置信度
- 🔥 短线信号要求严格：三层都必须优秀才能达到75%+置信度

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

⚠️ **最后提醒**：
1. 你的reasoning中**必须**体现以上3个问题的思考过程
2. 如果是逆势交易，必须在reasoning中说明"逆势交易，降低置信度"
3. 如果是强势趋势中的回调，必须说明"等待回调结束后做多/做空"
4. **不要机械算分，要理解市场状态！**
"""
        
        return prompt
    
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    async def _call_ai(self, prompt: str) -> str:
        """
        调用AI API
        
        Args:
            prompt: 提示词
            
        Returns:
            AI响应文本
        """
        try:
            # 使用DeepSeek API（OpenAI兼容接口）
            response = await asyncio.to_thread(
                self.client.chat.completions.create,
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a professional cryptocurrency trading analyst."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7,
                max_tokens=2000
            )
            return response.choices[0].message.content
                
        except Exception as e:
            logger.error(f"DeepSeek API call failed: {e}")
            raise
    
    def _parse_decision(self, ai_response: str, symbol: str) -> TradingDecision:
        """
        解析AI响应
        
        Args:
            ai_response: AI响应文本
            symbol: 交易对
            
        Returns:
            交易决策对象
        """
        try:
            # 提取JSON部分
            json_start = ai_response.find('{')
            json_end = ai_response.rfind('}') + 1
            
            if json_start == -1 or json_end == 0:
                raise ValueError("AI响应中未找到JSON格式的决策")
            
            json_str = ai_response[json_start:json_end]
            decision_data = json.loads(json_str)
            
            # 检查是否是持仓管理响应（action: add/reduce/close/hold + percent字段）
            if 'percent' in decision_data:
                # 持仓管理响应 - 转换为标准格式（action=hold，不触发新信号）
                logger.info(f"Position management response received: {decision_data['action']}")
                decision = TradingDecision(
                    action='hold',  # 持仓管理建议不作为新信号
                    symbol=symbol,
                    entry_price=0,
                    stop_loss=float(decision_data.get('new_stop_loss', 0)),
                    take_profit=float(decision_data.get('new_take_profit', 0)),
                    position_size=0,
                    leverage=1,
                    confidence=0,  # 不显示为新信号
                    reasoning=f"[Position Mgmt] {decision_data.get('reasoning', '')}",
                    timestamp=datetime.now()
                )
            else:
                # 标准开仓响应
                entry_price = float(decision_data['entry_price'])
                stop_loss = float(decision_data['stop_loss'])
                take_profit = float(decision_data['take_profit'])
                
                # 🆕 根据止盈目标智能选择杠杆
                profit_target_pct = abs(take_profit - entry_price) / entry_price
                
                if profit_target_pct < 0.10:  # <10%
                    # 短线：20x
                    leverage = 20
                    logger.info(f"Short-term signal detected (TP:{profit_target_pct*100:.1f}%), using 20x leverage")
                elif profit_target_pct < 0.30:  # 10-30%
                    # 中线：15x
                    leverage = 15
                    logger.info(f"Medium-term signal detected (TP:{profit_target_pct*100:.1f}%), using 15x leverage")
                else:  # >30%
                    # 长线：10x
                    leverage = 10
                    logger.info(f"Long-term signal detected (TP:{profit_target_pct*100:.1f}%), using 10x leverage")
                
                decision = TradingDecision(
                    action=decision_data['action'].lower(),
                    symbol=symbol,
                    entry_price=entry_price,
                    stop_loss=stop_loss,
                    take_profit=take_profit,
                    position_size=float(decision_data['position_size']),
                    leverage=leverage,  # 使用智能选择的杠杆
                    confidence=float(decision_data['confidence']),
                    reasoning=decision_data['reasoning'],
                    timestamp=datetime.now(),
                    trading_strategy=decision_data.get('trading_strategy', 'unknown'),  # 🆕 交易策略
                    expected_duration=decision_data.get('expected_duration', '1d'),  # 🆕 预期时长
                    # 🔥 方案C：AI动态计算价格区间
                    entry_price_min=float(decision_data.get('entry_price_min', entry_price * 0.998)) if decision_data.get('entry_price_min') else entry_price * 0.998,
                    entry_price_max=float(decision_data.get('entry_price_max', entry_price * 1.002)) if decision_data.get('entry_price_max') else entry_price * 1.002,
                    entry_price_optimal=float(decision_data.get('entry_price_optimal', entry_price)) if decision_data.get('entry_price_optimal') else entry_price,
                    entry_range_reasoning=decision_data.get('entry_range_reasoning', ''),
                    chase_threshold=float(decision_data.get('chase_threshold', entry_price * 1.015)) if decision_data.get('chase_threshold') else entry_price * 1.015
                )
            
            # 验证数值的合理性
            if decision.stop_loss >= decision.entry_price and decision.action == 'long':
                logger.warning("做多时止损价高于入场价，自动调整")
                decision.stop_loss = decision.entry_price * 0.97
                
            if decision.stop_loss <= decision.entry_price and decision.action == 'short':
                logger.warning("做空时止损价低于入场价，自动调整")
                decision.stop_loss = decision.entry_price * 1.03
                
            if decision.take_profit <= decision.entry_price and decision.action == 'long':
                logger.warning("做多时止盈价低于入场价，自动调整")
                decision.take_profit = decision.entry_price * 1.06
                
            if decision.take_profit >= decision.entry_price and decision.action == 'short':
                logger.warning("做空时止盈价高于入场价，自动调整")
                decision.take_profit = decision.entry_price * 0.94
            
            return decision
            
        except Exception as e:
            logger.error(f"解析AI决策失败: {e}")
            logger.debug(f"AI原始响应: {ai_response}")
            raise
    
    def _get_default_decision(self, symbol: str) -> TradingDecision:
        """
        获取默认决策（观望）
        
        Args:
            symbol: 交易对
            
        Returns:
            默认的观望决策
        """
        return TradingDecision(
            action='hold',
            symbol=symbol,
            entry_price=0,
            stop_loss=0,
            take_profit=0,
            position_size=0,
            leverage=1,
            confidence=0,
            reasoning="AI分析失败，默认观望",
            timestamp=datetime.now()
        )
    
    def get_recent_decisions(self, limit: int = 10) -> List[TradingDecision]:
        """
        获取最近的交易决策
        
        Args:
            limit: 返回数量
            
        Returns:
            决策列表
        """
        return self.decision_history[-limit:]
    
    async def synthesize_signal(
        self,
        symbol: str,
        market_data: Dict[str, Any],
        technical_analysis: Dict[str, Any],
        orderbook_analysis: Dict[str, Any] = None,
        market_data_dict: Dict[str, Any] = None,
        smc_analysis: Dict[str, Any] = None,
        market_state: Dict[str, Any] = None  # 🆕 新增：市场状态（用于置信度调整）
    ) -> TradingDecision:
        """
        🆕 智能路由（方案A）：优先看symbol自身ADX，大盘只影响置信度
        
        第一级：symbol自身的ADX（客观指标）
        - ADX > 30 → 强趋势 → 混合策略（Trend Following + SMC + 形态）
        - ADX > 25 → 趋势 → 纯SMC趋势策略 + 形态验证
        - ADX < 20 → 震荡 → SMC区间交易策略 + 形态突破
        - 20 <= ADX <= 25 → 弱趋势 → 观望HOLD（除非有强形态信号）
        
        第二级：图表形态分析
        - 多周期形态检测（4h/1h判断趋势，1h/15m/5m入场）
        - 大小周期嵌套检测（强化或减弱信号）
        
        第三级：大盘影响置信度
        - 大盘方向一致 → 置信度 * 1.2
        - 大盘方向不一致 → 置信度 * 0.8
        
        Args:
            symbol: 交易对
            market_data: 当前交易对的市场数据
            technical_analysis: TechnicalAnalystAgent 的分析报告
            orderbook_analysis: OrderBookAnalystAgent 的分析报告（可选）
            market_data_dict: 所有交易对的市场数据字典（用于大盘监控）
            smc_analysis: Smart Money Concepts完整分析结果
            market_state: 市场状态分析结果（由MarketStateAnalyzer生成，用于置信度调整）
            
        Returns:
            TradingDecision对象
        """
        try:
            # 🔥🔥🔥 核心修改：最开始就检查是否有持仓，有则直接返回HOLD
            import json
            import os
            positions_file = 'data/positions.json'
            if os.path.exists(positions_file):
                try:
                    with open(positions_file, 'r', encoding='utf-8') as f:
                        positions = json.load(f)
                        # 检查是否有这个币的持仓
                        if any(pos.get('symbol') == symbol for pos in positions):
                            logger.info(f"🔒 {symbol} - 已有持仓，跳过所有策略分析，返回HOLD")
                            return TradingDecision(
                                action='hold',
                                symbol=symbol,
                                entry_price=0,
                                stop_loss=0,
                                take_profit=0,
                                position_size=0,
                                leverage=1,
                                confidence=0,
                                reasoning=f"{symbol}已有持仓，交由持仓管理系统处理",
                                timestamp=datetime.now(),
                                trading_strategy='position_management',
                                expected_duration='managed'
                            )
                except Exception as e:
                    logger.debug(f"检查持仓时出错: {e}")
            
            # 🔥 核心修改：优先提取symbol自身的ADX
            indicators = market_data.get('indicators', {})
            symbol_adx = float(indicators.get('ADX', 0))
            
            logger.info(f"🎯 {symbol} - 自身ADX: {symbol_adx:.1f}")
            
            # 🔥🔥🔥 短线分析已在technical_analyst_agent中优先执行（await等待）
            # 这里不再重复调用，避免冲突
            # 短线信号会被technical_analyst_agent存储到short_term_signals_queue
            
            
            # 🔥🔥🔥 方案A：计算V5趋势对齐评分（只计算一次，避免重复）
            logger.info(f"📊 {symbol} - 开始计算V5趋势对齐评分...")
            v5_scores = self._calculate_v5_opening_score('smc_hybrid', market_data)
            
            # 提取趋势对齐分数
            import re
            trend_long_detail = v5_scores['long_details'].get('趋势对齐', '0/100')
            trend_short_detail = v5_scores['short_details'].get('趋势对齐', '0/100')
            
            # 解析分数（格式："14/100*15% (核心周期未对齐)"）
            trend_long_score = 0
            match = re.search(r'(\d+)/100', str(trend_long_detail))
            if match:
                trend_long_score = int(match.group(1))
            
            trend_short_score = 0
            match = re.search(r'(\d+)/100', str(trend_short_detail))
            if match:
                trend_short_score = int(match.group(1))
            
            trend_alignment = max(trend_long_score, trend_short_score)
            
            logger.info(f"📈 {symbol} - 趋势对齐评分: 做多{trend_long_score}/100, 做空{trend_short_score}/100, 最高{trend_alignment}/100")
            
            # 🔥🔥🔥 反转检测（防止逆新趋势开仓）
            logger.info(f"🔄 {symbol} - 开始反转检测...")
            reversal_info = self.detect_trend_reversal(market_data)
            
            # 将反转信息添加到market_data中，供prompt使用
            market_data['reversal_info'] = reversal_info
            
            if reversal_info['is_reversal']:
                logger.warning(f"⚠️ {symbol} - {reversal_info['reason']}")
                
                # 检查V5方向与反转方向是否冲突
                v5_direction = 'long' if v5_scores['long_score'] > v5_scores['short_score'] else 'short'
                
                if v5_direction != reversal_info['new_direction']:
                    # 方向冲突！强制观望
                    logger.error(f"❌ {symbol} - V5建议{v5_direction}（{v5_scores['long_score']:.1f}/{v5_scores['short_score']:.1f}），但反转检测显示{reversal_info['new_direction']}（置信度{reversal_info['confidence']:.0f}%），强制观望！")
                    current_price = float(market_data.get('price', {}).get('current', 0))
                    return TradingDecision(
                        symbol=symbol,
                        action='hold',
                        entry_price=current_price,
                        stop_loss=current_price * 0.98,
                        take_profit=current_price * 1.02,
                        position_size=0,
                        leverage=1,
                        confidence=0,
                        trading_strategy='反转冲突观望',
                        expected_duration='',
                        reasoning=f"V5评分建议{v5_direction}（做多{v5_scores['long_score']:.1f}/做空{v5_scores['short_score']:.1f}），但反转检测显示{reversal_info['new_direction']}（置信度{reversal_info['confidence']:.0f}%），方向冲突，观望等待趋势明确。{reversal_info['reason']}",
                        timestamp=datetime.now()
                )
                else:
                    logger.info(f"✅ {symbol} - V5方向与反转方向一致（{reversal_info['new_direction']}），可以开仓")
            else:
                logger.info(f"✅ {symbol} - 无明显反转信号，正常分析")
            
            # 🔥🔥🔥 简化策略路由逻辑（方案A优化）
            # 核心原则：只看ADX，不强制要求趋势对齐
            # 趋势对齐低只影响置信度，不阻止开仓
            if symbol_adx == 0:
                # ADX数据不足 → 观望
                base_strategy = "ADX数据不足"
                logger.warning(f"⚠️ {symbol} - ADX=0（数据不足），观望等待数据完整")
                current_price = float(market_data.get('price', {}).get('current', 0))
                return TradingDecision(
                    symbol=symbol,
                    action='hold',
                    entry_price=current_price,
                    stop_loss=current_price * 0.98,
                    take_profit=current_price * 1.02,
                    position_size=0,
                    leverage=1,
                    confidence=0,
                    trading_strategy='ADX数据不足',
                    expected_duration='',
                    reasoning=f"ADX=0（数据不足或K线数量<27根），无法判断趋势强度，观望等待数据完整",
                    timestamp=datetime.now()
                )
            
            elif symbol_adx > 35:
                # 强趋势 → 混合策略（提高到35，更严格）
                base_strategy = "smc_hybrid"
                logger.info(f"🚀 {symbol} - ADX={symbol_adx:.1f}>35（强趋势），使用smc_hybrid")
                decision = await self._synthesize_signal_hybrid(
                    symbol, market_data, technical_analysis, 
                    orderbook_analysis, market_data_dict, smc_analysis, market_state,
                    v5_scores  # 🔥 传入已计算的V5评分，避免重复计算
                )
            
            elif symbol_adx > 30:
                # 中等趋势 → 纯SMC趋势策略（提高到30）
                base_strategy = "smc_trend"
                logger.info(f"📈 {symbol} - ADX={symbol_adx:.1f}>30（中趋势），使用smc_trend")
                decision = await self._synthesize_signal_smc(
                    symbol, market_data, technical_analysis, 
                    orderbook_analysis, market_data_dict, smc_analysis,
                    v5_scores  # 🔥 传入V5评分
                )
            
            elif symbol_adx < 20:
                # ADX<20 → SMC区间交易策略（明确震荡）
                base_strategy = "smc_ranging"
                logger.info(f"📏 {symbol} - ADX={symbol_adx:.1f}<20（震荡市场），使用smc_ranging")
                decision = await self._synthesize_signal_ranging_smc(
                    symbol, market_data, technical_analysis, 
                    orderbook_analysis, market_data_dict, smc_analysis, market_state,
                    v5_scores  # 🔥 传入V5评分
                )
            
            else:
                # 20≤ADX≤30 → 需要进一步判断趋势方向
                logger.info(f"🔍 {symbol} - ADX={symbol_adx:.1f}在20-30之间，检查趋势方向...")
                
                # 获取V5评分中的趋势方向信息
                trend_long_score = v5_scores.get('trend_alignment_long', {}).get('score', 0) if v5_scores else 0
                trend_short_score = v5_scores.get('trend_alignment_short', {}).get('score', 0) if v5_scores else 0
                
                # 获取多周期趋势数据
                multi_tf = market_data.get('multi_timeframe', {})
                trend_1h = 0
                trend_4h = 0
                
                # 计算1小时趋势方向
                klines_1h = multi_tf.get('1h', [])
                if len(klines_1h) >= 12:
                    price_12ago = float(klines_1h[-12][4]) if len(klines_1h) >= 12 else float(klines_1h[0][4])
                    price_now = float(klines_1h[-1][4])
                    trend_1h = (price_now - price_12ago) / price_12ago if price_12ago > 0 else 0
                
                # 计算4小时趋势方向
                klines_4h = multi_tf.get('4h', [])
                if len(klines_4h) >= 12:
                    price_12ago = float(klines_4h[-12][4]) if len(klines_4h) >= 12 else float(klines_4h[0][4])
                    price_now = float(klines_4h[-1][4])
                    trend_4h = (price_now - price_12ago) / price_12ago if price_12ago > 0 else 0
                
                # 判断趋势方向强度
                trend_direction_score = abs(trend_1h) + abs(trend_4h)
                v5_score_diff = abs(trend_long_score - trend_short_score)
                
                logger.info(f"📊 {symbol} - 趋势方向分析: 1h变化={trend_1h:.1%}, 4h变化={trend_4h:.1%}")
                logger.info(f"📊 {symbol} - V5评分: 做多{trend_long_score}/100, 做空{trend_short_score}/100, 差值={v5_score_diff}")
                
                # 综合判断：如果有明确趋势方向，则进行交易
                if (abs(trend_1h) > 0.02 or abs(trend_4h) > 0.03) and v5_score_diff > 30:
                    # 有明确趋势，根据方向选择策略
                    if trend_4h < -0.03 or (trend_1h < -0.02 and trend_4h < 0):
                        # 下跌趋势明显，使用趋势策略
                        base_strategy = "smc_trend"
                        logger.info(f"📉 {symbol} - ADX={symbol_adx:.1f}但检测到明确下跌趋势(4h:{trend_4h:.1%})，使用趋势策略")
                        decision = await self._synthesize_signal_smc(
                            symbol, market_data, technical_analysis, 
                            orderbook_analysis, market_data_dict, smc_analysis,
                            v5_scores
                        )
                    elif trend_4h > 0.03 or (trend_1h > 0.02 and trend_4h > 0):
                        # 上涨趋势明显，使用趋势策略
                        base_strategy = "smc_trend"
                        logger.info(f"📈 {symbol} - ADX={symbol_adx:.1f}但检测到明确上涨趋势(4h:{trend_4h:.1%})，使用趋势策略")
                        decision = await self._synthesize_signal_smc(
                            symbol, market_data, technical_analysis, 
                            orderbook_analysis, market_data_dict, smc_analysis,
                            v5_scores
                        )
                    else:
                        # 趋势不够明确，继续观望
                        base_strategy = "观望区间"
                        logger.warning(f"⚠️ {symbol} - ADX={symbol_adx:.1f}且趋势不够明确，继续观望")
                        current_price = float(market_data.get('price', {}).get('current', 0))
                        return TradingDecision(
                            symbol=symbol,
                            action='hold',
                            entry_price=current_price,
                            stop_loss=current_price * 0.98,
                            take_profit=current_price * 1.02,
                            position_size=0,
                            leverage=1,
                            confidence=0,
                            trading_strategy='ADX观望区间',
                            expected_duration='',
                            reasoning=f"ADX={symbol_adx:.1f}在20-30之间且趋势方向不明确(1h:{trend_1h:.1%}, 4h:{trend_4h:.1%})，继续观望",
                            timestamp=datetime.now()
                        )
                else:
                    # 没有明确趋势方向，观望
                    base_strategy = "观望区间"
                    logger.warning(f"⚠️ {symbol} - ADX={symbol_adx:.1f}且无明确趋势方向，观望")
                    current_price = float(market_data.get('price', {}).get('current', 0))
                    return TradingDecision(
                        symbol=symbol,
                        action='hold',
                        entry_price=current_price,
                        stop_loss=current_price * 0.98,
                        take_profit=current_price * 1.02,
                        position_size=0,
                        leverage=1,
                        confidence=0,
                        trading_strategy='ADX观望区间',
                        expected_duration='',
                        reasoning=f"ADX={symbol_adx:.1f}在20-30之间，趋势方向不明确(1h:{trend_1h:.1%}, 4h:{trend_4h:.1%}, V5差值:{v5_score_diff})，观望等待更清晰信号",
                        timestamp=datetime.now()
                    )
            
            # 🔥 第二级调整：根据大盘状态调整置信度
            if market_state:
                state = market_state.get('state', 'ranging')
                reasoning = market_state.get('reasoning', '')
                
                logger.info(f"📊 {symbol} - 大盘状态: {state}")
                logger.info(f"📝 {symbol} - 大盘理由: {reasoning}")
                
                # 判断大盘方向是否一致
                market_direction_aligned = False
                if symbol_adx > 25 and state in ['bullish', 'bearish', 'strong_trend']:
                    market_direction_aligned = True  # symbol趋势 + 大盘趋势
                elif symbol_adx < 20 and state == 'ranging':
                    market_direction_aligned = True  # symbol震荡 + 大盘震荡
                
                # 调整置信度
                original_confidence = decision.confidence
                if market_direction_aligned:
                    decision.confidence = min(1.0, decision.confidence * 1.2)
                    logger.info(f"✅ {symbol} - 大盘方向一致，置信度提升: {original_confidence:.1%} → {decision.confidence:.1%}")
                else:
                    decision.confidence = decision.confidence * 0.8
                    logger.info(f"⚠️ {symbol} - 大盘方向不一致，置信度降低: {original_confidence:.1%} → {decision.confidence:.1%}")
            
            logger.info(f"🎯 {symbol} - 最终策略: {base_strategy}, 置信度: {decision.confidence:.1%}")
            return decision
                
        except Exception as e:
            logger.error(f"智能路由失败: {e}")
            import traceback
            logger.error(traceback.format_exc())
            # 失败时默认使用SMC策略
            return await self._synthesize_signal_smc(
                symbol, market_data, technical_analysis, 
                orderbook_analysis, market_data_dict, smc_analysis
            )
    
    async def _synthesize_signal_smc(
        self,
        symbol: str,
        market_data: Dict[str, Any],
        technical_analysis: Dict[str, Any],
        orderbook_analysis: Dict[str, Any] = None,
        market_data_dict: Dict[str, Any] = None,
        smc_analysis: Dict[str, Any] = None,
        v5_scores: Dict[str, Any] = None  # 🔥 新增：传入已计算的V5评分
    ) -> TradingDecision:
        """
        纯SMC策略（趋势市专用）
        
        使用完整的ICT Smart Money Concepts框架和三级分层检查清单
        """
        try:
            price_data = market_data.get('price', {})
            current_price = float(price_data.get('current', 0))
            change_24h = float(price_data.get('change_24h', 0))  # 🔥 显式转换，避免f-string错误
            volume_24h = float(price_data.get('volume_24h', 0))  # 🔥 显式转换
            
            # 🔥 获取大盘数据（BTC/ETH）
            if market_data_dict is None:
                market_data_dict = {}
            
            btc_data = market_data_dict.get('BTC/USDT', {})
            eth_data = market_data_dict.get('ETH/USDT', {})
            
            btc_price = btc_data.get('price', {})
            if isinstance(btc_price, dict):
                btc_current = btc_price.get('current', 0)
                btc_change = btc_data.get('price', {}).get('change_24h', 0)
            else:
                btc_current = btc_price
                btc_change = 0
            
            eth_price = eth_data.get('price', {})
            if isinstance(eth_price, dict):
                eth_current = eth_price.get('current', 0)
                eth_change = eth_data.get('price', {}).get('change_24h', 0)
            else:
                eth_current = eth_price
                eth_change = 0
            
            # 🔥 提取SMC分析数据（如果可用）
            if smc_analysis is None:
                smc_analysis = {}
            
            structures = smc_analysis.get('structures', {})
            order_blocks = smc_analysis.get('order_blocks', {'bullish': [], 'bearish': []})
            fvgs = smc_analysis.get('fvgs', {'s_grade': {'bullish': [], 'bearish': []}, 'a_grade': {'bullish': [], 'bearish': []}, 'b_grade': {'bullish': [], 'bearish': []}})
            liquidity = smc_analysis.get('liquidity', {'buy_side': [], 'sell_side': [], 'sweeps_detected': []})
            premium_discount = smc_analysis.get('premium_discount', {'current_position': 'unknown', 'current_level': 50.0})
            
            # 格式化SMC数据用于prompt
            def format_structure(structure_data):
                if not structure_data:
                    return "数据不足"
                return f"{structure_data.get('structure', 'unknown')}（强度{structure_data.get('strength', 0):.0%}）- {structure_data.get('description', '')}"
            
            def format_obs(obs_list, max_count=3):
                if not obs_list:
                    return "无"
                result = []
                for ob in obs_list[:max_count]:
                    result.append(f"${float(ob['price_50']):.2f}（{ob['strength']}，{ob['quality']}，{ob['subsequent_candles']}根K线跟随）")
                return "\n  ".join(result)
            
            def format_fvgs(fvg_list, max_count=3):
                if not fvg_list:
                    return "无"
                result = []
                for fvg in fvg_list[:max_count]:
                    result.append(f"${fvg['price_low']:.2f}-${fvg['price_high']:.2f}（缺口{fvg['gap_pct']:.2f}%）")
                return "\n  ".join(result)
            
            def format_liquidity(liq_list, max_count=3):
                if not liq_list:
                    return "无"
                result = []
                for liq in liq_list[:max_count]:
                    result.append(f"${liq['price']:.2f}（{liq['type']}，{liq['strength']}强度，{liq['touches']}次触碰）")
                return "\n  ".join(result)
            
            # 构建完整的SMC决策框架Prompt
            prompt = f"""# 🎯 你是使用完整Smart Money Concepts（ICT策略）的专业交易员

你的目标：通过严格的SMC框架，识别机构行为并跟随Smart Money（聪明资金）。

---

## 📊 当前市场分析（{symbol}）

### 基础数据
- **当前价格**: ${current_price:.2f}
- **24h变化**: {change_24h*100:+.2f}%
- **24h成交量**: ${volume_24h:,.0f}

### 大盘环境（BTC/ETH）
- **BTC**: ${btc_current:.2f} | 24h: {btc_change*100:+.2f}%
- **ETH**: ${eth_current:.2f} | 24h: {eth_change*100:+.2f}%

---

## 🏗️ Smart Money Concepts 完整分析

### 1. 市场结构分析（Market Structure）

**📈 日线/4小时（宏观趋势）**
- 1日线结构: {format_structure(structures.get('1d', {}))}
- 4小时结构: {format_structure(structures.get('4h', {}))}
- BOS状态: {structures.get('1d', {}).get('bos', {}).get('bos_detected', False)}（{"看涨" if structures.get('1d', {}).get('bos', {}).get('bos_type') == 'bullish' else "看跌" if structures.get('1d', {}).get('bos', {}).get('bos_type') == 'bearish' else "无"}）
- CHoCH状态: {structures.get('1d', {}).get('choch', {}).get('choch_detected', False)}（{"看跌转看涨" if structures.get('1d', {}).get('choch', {}).get('choch_type') == 'bearish_to_bullish' else "看涨转看跌" if structures.get('1d', {}).get('choch', {}).get('choch_type') == 'bullish_to_bearish' else "无"}）

**📊 1小时/15分钟（中观确认）**
- 1小时结构: {format_structure(structures.get('1h', {}))}
- 15分钟结构: {format_structure(structures.get('15m', {}))}
- 1小时BOS: {structures.get('1h', {}).get('bos', {}).get('bos_detected', False)}
- 1小时CHoCH: {structures.get('1h', {}).get('choch', {}).get('choch_detected', False)}

**⚡ 5分钟（微观入场时机）**
- 5分钟结构: {format_structure(structures.get('5m', {}))}
- 5分钟BOS: {structures.get('5m', {}).get('bos', {}).get('bos_detected', False)}
- 5分钟CHoCH: {structures.get('5m', {}).get('choch', {}).get('choch_detected', False)}

### 2. Order Blocks（订单块）

**看涨OB（机构买入区域）**
  {format_obs(order_blocks.get('bullish', []))}

**看跌OB（机构卖出区域）**
  {format_obs(order_blocks.get('bearish', []))}

### 3. Fair Value Gaps（公允价值缺口）

**S级FVG（必回测，最强信号）**
- 看涨: {format_fvgs(fvgs['s_grade']['bullish'])}
- 看跌: {format_fvgs(fvgs['s_grade']['bearish'])}

**A级FVG（高概率回测）**
- 看涨: {format_fvgs(fvgs['a_grade']['bullish'])}
- 看跌: {format_fvgs(fvgs['a_grade']['bearish'])}

**B级FVG（观察级别）**
- 看涨: {format_fvgs(fvgs['b_grade']['bullish'])}
- 看跌: {format_fvgs(fvgs['b_grade']['bearish'])}

### 4. 流动性（Liquidity）

**买方流动性（卖方止损区）**
  {format_liquidity(liquidity.get('buy_side', []))}

**卖方流动性（买方止损区）**
  {format_liquidity(liquidity.get('sell_side', []))}

**流动性扫荡检测**
  {"检测到" + str(len(liquidity.get('sweeps_detected', []))) + "次扫荡" if liquidity.get('sweeps_detected') else "无流动性扫荡"}

### 5. Premium/Discount 区域（斐波那契）

- **当前位置**: {premium_discount.get('current_position', 'unknown')}区（{premium_discount.get('current_level', 50.0):.1f}%斐波位）
- **折价区（买入区）**: ${premium_discount.get('discount_zone', [0, 0])[0]:.2f} - ${premium_discount.get('discount_zone', [0, 0])[1]:.2f}
- **均衡价**: ${premium_discount.get('equilibrium', 0):.2f}
- **溢价区（卖出区）**: ${premium_discount.get('premium_zone', [0, 0])[0]:.2f} - ${premium_discount.get('premium_zone', [0, 0])[1]:.2f}

---

## 📋 三级分层入场检查清单（实战70%+胜率）

### **Level 1: 核心条件（🔥 方案A+：5/5→4/5，保证基本质量）** ⭐⭐⭐⭐⭐

**做多必须满足（4/5项即可）**：

1. ✅/❌ **#1 核心周期结构（1H/15M）**: 看涨CHoCH OR BOS（日内交易优先看短周期）
2. ✅/❌ **#4 Order Block识别**: 必须有明确的看涨OB（这是你的入场区域）
3. ✅/❌ **#2 价格在合理区**: 折价区（斐波<61.8%）或在OB附近
4. ✅/❌ **#3 大周期软过滤（核心安全阀！）**: 1d/4h不能明确看跌（允许横盘，拒绝逆势）
5. ✅/❌ **#10 风险收益比**: 最低1:2，否则不值得冒险

**做空必须满足（4/5项即可）**：完全相反的逻辑

**🔥 Level 1判定（方案A+）**: **≥4/5 = PASS（进入Level 2）| <4/5 = 直接HOLD（放弃）**

---

### **Level 2: 高优先级（满足≥3/5项 = 60%+）** ⭐⭐⭐⭐

**做多高优先级（需3/5项）**：

6. ✅/❌ **#2 价格在折价区** [权重⭐⭐⭐⭐⭐]
   - 斐波50%以下 = 最佳
   - 50-61.8% = 可接受（降低仓位）
   - >61.8%溢价区 = 直接放弃
   
7. ✅/❌ **#5 价格回测OB** [权重⭐⭐⭐⭐⭐]
   - OB的50%位置 = 最佳
   - 触及OB上沿 = 可以（略激进）
   - 未到OB = 等待
   
8. ✅/❌ **#7 流动性扫荡** [权重⭐⭐⭐⭐]
   - 扫掠下方流动性 = 加分项
   - 没有扫掠但其他强 = 也可以做
   - 出现扫掠 = 信心度+30%
   
9. ✅/❌ **#11 OB质量** [权重⭐⭐⭐⭐]
   - Pristine（未回测）= 最佳
   - 第1次回测 = 好
   - 第2次回测 = 降低仓位
   - 第3次+ = 放弃
   
10. ✅/❌ **#12 多时间框架一致性（🔥 方案A：只看短周期）** [权重⭐⭐⭐⭐]
    - 1H + 15M同向 = 最佳（日内交易不看1d/4h）
    - 1H或15M符合 = 可以
    - 全部冲突 = 等待

**Level 2判定**: **≥3/5 = 可以开标准仓位 | 2/5 = 小仓试探 | <2/5 = HOLD**

---

### **Level 3: 加分项（满足越多越好，锦上添花）** ⭐⭐⭐

**做多加分项**：

11. ✅/❌ **#6 FVG叠加** [加分+15%胜率]
    - S级/A级FVG + OB = 完美
    - 只有OB没FVG = 也能做
    - 有FVG = 提高仓位信心
    
12. ✅/❌ **#8 Order Book买压** [加分+10%胜率]
    - >55% = 好 | >60% = 很好
    - 现货交易可忽略（深度会骗人）
    - 合约交易更看重
    
13. ✅/❌ **额外技术指标** [加分+5%胜率]
    - RSI超卖<30
    - MACD底背离
    - 成交量萎缩后放大

**Level 3判定**: **满足越多 = 仓位可略加大（但勿超风控上限）**

---

### **🎯 最终开仓决策表（🔥 方案A+：保证基本质量）**

| Level 1 | Level 2 | Level 3 | 决策 | 仓位 | 杠杆 |
|---------|---------|---------|------|------|------|
| ≥4/5 ✅ | 5/5 ✅ | 3/3 ✅ | **立即开仓** | 2-3% | 25-30x |
| ≥4/5 ✅ | 4/5 ✅ | 1-2 ✅ | **开仓** | 1.5-2% | 20-25x |
| ≥4/5 ✅ | 3/5 ✅ | 0-1 ⚠️ | **开仓** | 1-1.5% | 15-20x |
| ≥4/5 ✅ | 2/5 ⚠️ | - | **小仓试探** | 0.5-1% | 10-15x |
| <4/5 ❌ | - | - | **放弃** | 0% | - |

---

### **⚡ 30秒快速检查法（🔥 方案A+：日内交易专用）**

开仓前问自己4个问题：
```
1️⃣ 短周期方向对吗？（1H/15M是涨势或刚转涨）
2️⃣ 大周期不逆势吗？（1d/4h不能明确看跌，允许横盘）
3️⃣ 现在价格合理吗？（在折价区或OB附近）
4️⃣ 风险收益划算吗？（止损小、目标大≥1:2）
```
**必须至少满足3个YES = 可以做（其中#2大周期过滤是核心安全阀！）**

---

## ⚙️ 止损止盈设置规则（基于结构，不是固定%）

### 止损位（Structure-Based）：

**做多止损**:
- 优先：OB下沿 - 0.5%（防止流动性猎杀）
- 备选：最近Swing Low - 0.5%
- **关键**: 必须设在结构之外，避免被Sweep后反转

**做空止损**:
- 优先：OB上沿 + 0.5%
- 备选：最近Swing High + 0.5%

### 止盈位（分批，不贪心）：

**TP1（50%仓位）**: 最近的S级FVG 或 次要阻力位（快速锁利）
**TP2（30%仓位）**: 主要阻力位 或 下一个OB区域
**TP3（20%仓位）**: 更远阻力 或 跟踪止损

### 目标收益（基于时间框架）：

- **0-2小时交易**: 0.5-1%（快进快出）
- **2-4小时交易**: 1-2%（不要贪心！）
- **4-8小时交易**: 2-4%
- **1-3天交易**: 5-8%

---

## 🚨 过滤标准（🔥 方案A+：保证基本质量）

1. **Level 1少于4项**: 直接HOLD（核心条件需要4/5，其中大周期过滤是核心安全阀！）
2. **Level 2少于2项**: 直接HOLD（高优先级条件不足）
3. **不在空白区域入场**: 必须有OB支撑（Level 1 #4）
4. **不逆大周期趋势**: 1d/4h明确看跌就不要做多（允许横盘，拒绝逆势 - 核心！）
5. **溢价区>70%做多**: 直接HOLD（Level 2 #2，适度放宽至70%）
6. **折价区<30%做空**: 直接HOLD（Level 2 #2反向，适度放宽至30%）

---

## 📝 返回JSON格式决策

**⚠️ 重要：reasoning中的level_1_details、level_2_details、level_3_details必须全部输出，不能遗漏任何字段！**

```json
{{
    "action": "long" / "short" / "hold",
    "entry_price": {current_price},
    "stop_loss": 基于OB或Swing Low/High + 0.5%缓冲（具体价格），
    "take_profit": 第一目标（TP1），
    "take_profit_2": 第二目标（TP2），
    "take_profit_3": 第三目标（TP3），
    "position_size": "0.03-0.08",
    "leverage": 10-30（基于置信度），
    "confidence": 0.65-0.95,
    "risk_reward_ratio": "1:2.5"（必须计算）,
    "strategy_used": "SMC - OB Rejection + FVG Fill + Liquidity Sweep"（具体描述）,
    "trading_strategy": "超短线/日内",
    "expected_duration": "2-4小时"（基于时间框架）,
    
    "reasoning": {{
        "level_1_score": "X/5 PASS/FAIL",
        "level_2_score": "X/5 优/良/一般",
        "level_3_score": "X/3 优/良/一般",
        
        "level_1_details": {{
            "#1_core_structure": "✅/❌ 1H/15M:结构",
            "#2_price_zone": "✅/❌ 价格:X%区",
            "#3_large_timeframe_filter": "✅/❌ 1d/4h:结构",
            "#4_order_block": "✅/❌ OB:质量/强度",
            "#5_risk_reward": "✅/❌ RR:1:X"
        }},
        
        "level_2_details": {{
            "#1_discount_zone": "✅/❌ X%折价区",
            "#2_ob_retest": "✅/❌ 回测:位置/强度",
            "#3_liquidity_sweep": "✅/❌ 扫荡:类型/强度",
            "#4_ob_quality": "✅/❌ 质量:P/T/B",
            "#5_mtf_alignment": "✅/❌ 周期:同向"
        }},
        
        "level_3_details": {{
            "#1_fvg": "✅/❌ FVG:等级/未补",
            "#2_orderbook": "✅/❌ 订单簿:买X%",
            "#3_indicators": "✅/❌ RSI/MACD"
        }},
        
        "stop_loss_logic": "$X(-X%)",
        "take_profit_logic": "TP1@$X,TP2@$X,TP3跟踪",
        "final_verdict": "LONG/SHORT/HOLD+仓位X%"
    }},
    
    "warnings": [
        "注意：$XXX有买方流动性，可能发生假突破",
        "建议：TP1平仓50%锁定利润，剩余仓位跟踪止损"
    ]
}}
```

---

## ⚠️ 最后提醒（决策逻辑）

### **开仓条件（严格执行）**：
```
✅ Level 1 ≥ 4/5 PASS（必须，其中大周期软过滤是核心安全阀！）
   AND
✅ Level 2 ≥ 3/5（标准仓） OR ≥ 2/5（小仓）
   THEN
   → action = "long" / "short"
```

### **HOLD条件（任一触发）**：
```
❌ Level 1 < 4/5 → 直接HOLD
❌ Level 2 < 2/5 → 直接HOLD
❌ 1d/4h明确看跌时做多 → HOLD（大周期软过滤 - 核心安全阀！）
❌ 溢价区>70%做多 → HOLD（适度放宽）
❌ 折价区<30%做空 → HOLD（适度放宽）
❌ 没有明确OB支撑 → HOLD
```

### **关键原则**：
1. **Level 1缺一不可** - 这是方向和基础
2. **CHoCH > BOS** - 反转信号优于延续信号
3. **Pristine OB最强** - 未被回测过的OB优先
4. **流动性扫荡加分30%** - 这是最强的反转信号
5. **止损基于结构** - 不是固定百分比
6. **仓位根据Level 2/3调整** - 满足越多，仓位越大

**现在请基于以上三级分层SMC框架做出决策！**
"""

            # 调用 AI
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "你是专业的交易决策AI，负责综合所有分析并做出最终判断。"},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7,
                max_tokens=2000
            )
            
            # 解析响应
            content = response.choices[0].message.content
            
            # 提取JSON
            import re
            json_match = re.search(r'```json\s*(.*?)\s*```', content, re.DOTALL)
            try:
                if json_match:
                    json_str = json_match.group(1).strip()
                    # 清理可能的JSON格式问题
                    json_str = json_str.replace('\n', ' ').replace('\r', '')
                    # 修复可能的尾随逗号
                    json_str = re.sub(r',\s*}', '}', json_str)
                    json_str = re.sub(r',\s*]', ']', json_str)
                    
                    # 🔥 修复缺少开头引号的字段名（如 confidence": 0.7 -> "confidence": 0.7）
                    # 匹配没有开头引号但有结尾引号的字段名
                    json_str = re.sub(r'([,{]\s*)([a-zA-Z_][a-zA-Z0-9_]*)"(\s*:)', r'\1"\2"\3', json_str)
                    # 处理字符串开头就缺少引号的情况
                    json_str = re.sub(r'^(\s*)([a-zA-Z_][a-zA-Z0-9_]*)"(\s*:)', r'\1"\2"\3', json_str)
                    
                    decision_json = json.loads(json_str)
                else:
                    # 尝试直接解析
                    decision_json = json.loads(content)
            except json.JSONDecodeError as e:
                logger.error(f"JSON解析失败: {str(e)}")
                logger.error(f"原始内容片段: {content[:300]}...")
                
                # 🔥 尝试修复JSON并重新解析
                try:
                    logger.info("尝试自动修复JSON格式...")
                    if json_match:
                        fixed_json_str = self._fix_json_errors(json_match.group(1).strip())
                    else:
                        fixed_json_str = self._fix_json_errors(content)
                    decision_json = json.loads(fixed_json_str)
                    logger.info("✅ JSON修复成功！")
                except Exception as fix_error:
                    logger.error(f"JSON自动修复失败: {str(fix_error)}")
                    # 使用默认值
                    decision_json = {
                    "action": "hold",
                    "leverage": 10,
                    "confidence": 0,
                    "reasoning": {
                        "error": "JSON解析错误，建议观望",
                        "level_1_score": "N/A",
                        "level_2_score": "N/A", 
                        "level_3_score": "N/A",
                        "level_1_details": {},
                        "level_2_details": {},
                        "level_3_details": {},
                        "stop_loss_logic": "JSON解析错误",
                        "take_profit_logic": "JSON解析错误",
                        "final_verdict": "JSON解析错误，建议观望"
                    },
                    "expected_duration": "未知"
                }
            
            # 创建决策对象
            action = decision_json.get('action', 'hold')
            
            # 🔥 提取策略说明
            strategy_used = decision_json.get('strategy_used', '')
            reasoning_data = decision_json.get('reasoning', {})
            
            # 🔥 格式化reasoning（新的三级分层格式 - 紧凑单行显示）
            if isinstance(reasoning_data, dict):
                reasoning_parts = []
                
                # 🔥 清理函数：移除换行、多余空格、限制长度
                def clean_text(text, max_len=20):
                    if not text:
                        return '❓'
                    # 移除换行符
                    text = text.replace('\n', ' ').replace('\r', '')
                    # 压缩多个空格为一个
                    import re
                    text = re.sub(r'\s+', ' ', text)
                    # 去除首尾空格
                    text = text.strip()
                    # 限制长度
                    if len(text) > max_len:
                        text = text[:max_len] + '...'
                    return text
                
                # 三级评分摘要（极简）
                reasoning_parts.append(f"【L1】{clean_text(reasoning_data.get('level_1_score'), 12)}")
                reasoning_parts.append(f"【L2】{clean_text(reasoning_data.get('level_2_score'), 12)}")
                reasoning_parts.append(f"【L3】{clean_text(reasoning_data.get('level_3_score'), 12)}")
                
                # Level 1核心条件详情（极度紧凑）
                level_1_details = reasoning_data.get('level_1_details', {})
                if level_1_details and isinstance(level_1_details, dict):
                    l1_items = [clean_text(v, 18) for k, v in level_1_details.items()]
                    reasoning_parts.append(f"【核心】{' | '.join(l1_items)}")
                else:
                    reasoning_parts.append("【核心】❓")
                
                # Level 2高优先级详情（极度紧凑）
                level_2_details = reasoning_data.get('level_2_details', {})
                if level_2_details and isinstance(level_2_details, dict):
                    l2_items = [clean_text(v, 18) for k, v in level_2_details.items()]
                    reasoning_parts.append(f"【高优】{' | '.join(l2_items)}")
                else:
                    reasoning_parts.append("【高优】❓")
                
                # Level 3加分项详情（极度紧凑）
                level_3_details = reasoning_data.get('level_3_details', {})
                if level_3_details and isinstance(level_3_details, dict):
                    l3_items = [clean_text(v, 18) for k, v in level_3_details.items()]
                    reasoning_parts.append(f"【加分】{' | '.join(l3_items)}")
                else:
                    reasoning_parts.append("【加分】❓")
                
                # 止损止盈逻辑（简化）
                reasoning_parts.append(f"【止损】{clean_text(reasoning_data.get('stop_loss_logic'), 20)}")
                reasoning_parts.append(f"【止盈】{clean_text(reasoning_data.get('take_profit_logic'), 25)}")
                reasoning_parts.append(f"【判断】{clean_text(reasoning_data.get('final_verdict'), 35)}")
                
                reasoning_text = " ".join(reasoning_parts)  # 用空格连接，避免换行导致日志被截断
                
                # 🔥 限制总长度（防止日志截断）
                MAX_REASONING_LENGTH = 350
                if len(reasoning_text) > MAX_REASONING_LENGTH:
                    reasoning_text = reasoning_text[:MAX_REASONING_LENGTH] + "..."
            else:
                reasoning_text = str(reasoning_data)
            
            # 🔥 修复：使用safe_float处理AI返回的null/'N/A'等无效值
            # 🔥 调整杠杆范围为10x-30x
            leverage = safe_float(decision_json.get('leverage'), 15)
            leverage = int(max(10, min(30, leverage)))  # 限制在10x-30x范围内
            
            # 🔥 解析多个止盈目标（优先取take_profit，然后take_profit_1，最后使用默认值）
            tp1_raw = decision_json.get('take_profit') or decision_json.get('take_profit_1')
            take_profit_1 = safe_float(tp1_raw, current_price * 1.02)
            take_profit_2 = safe_float(decision_json.get('take_profit_2'), current_price * 1.03)
            take_profit_3 = safe_float(decision_json.get('take_profit_3'), current_price * 1.05)
            
            # 🔥 保存完整策略细节（用于持仓AI验证）
            strategy_details = {
                'strategy_type': 'smc_trend',  # 策略类型标识
                'level_1_score': reasoning_data.get('level_1_score', 'unknown'),
                'level_2_score': reasoning_data.get('level_2_score', 'unknown'),
                'level_3_score': reasoning_data.get('level_3_score', 'unknown'),
                'level_1_details': reasoning_data.get('level_1_details', {}),
                'level_2_details': reasoning_data.get('level_2_details', {}),
                'level_3_details': reasoning_data.get('level_3_details', {}),
                'stop_loss_logic': reasoning_data.get('stop_loss_logic', ''),
                'take_profit_logic': reasoning_data.get('take_profit_logic', ''),
                'final_verdict': reasoning_data.get('final_verdict', ''),
                'risk_reward_ratio': decision_json.get('risk_reward_ratio', 'N/A'),
                'smc_data': {  # SMC分析数据快照
                    'structures': structures,
                    'order_blocks': order_blocks,
                    'premium_discount': premium_discount,
                    'liquidity_sweeps': liquidity.get('sweeps_detected', [])
                }
            }
            
            # 🔥🔥🔥 新增：在返回前进行三重检测（趋势策略）
            original_action = action
            original_confidence = min(0.90, self._safe_float(decision_json.get('confidence'), 0.5))  # 🔥 限制最高90%
            expected_duration = decision_json.get('expected_duration') or '1-4小时'
            
            # 🔥🔥🔥 新增：关键检查失败惩罚机制（趋势策略）
            logger.info(f"🔍 {symbol} - [趋势策略] 检测0：关键检查失败惩罚...")
            check_penalties = []
            
            # 检查Level评分
            level_1_score = reasoning_data.get('level_1_score', '')
            level_2_score = reasoning_data.get('level_2_score', '')
            level_3_score = reasoning_data.get('level_3_score', '')
            
            # Level 1基础条件不足
            if '不足' in level_1_score or '失败' in level_1_score:
                penalty = 0.25  # 扣25%置信度
                check_penalties.append(f"Level1基础条件不足 -{penalty*100:.0f}%")
                original_confidence *= (1 - penalty)
                logger.warning(f"⚠️ {symbol} - Level1基础条件不足，置信度扣{penalty*100:.0f}%")
            
            # 检查具体细节中的警告
            level_2_details = reasoning_data.get('level_2_details', {})
            for key, value in level_2_details.items():
                if isinstance(value, str):
                    # 检查流动性扫荡警告
                    if 'liquidity_sweep' in key and ('需确认' in value or '反转' in value):
                        penalty = 0.20  # 扣20%置信度
                        check_penalties.append(f"流动性扫荡需确认 -{penalty*100:.0f}%")
                        original_confidence *= (1 - penalty)
                        logger.warning(f"⚠️ {symbol} - 流动性扫荡需要确认，置信度扣{penalty*100:.0f}%")
                    # 检查极端位置警告
                    elif 'premium_discount' in key and ('极端' in value or '危险' in value):
                        penalty = 0.30  # 扣30%置信度
                        check_penalties.append(f"极端位置风险 -{penalty*100:.0f}%")
                        original_confidence *= (1 - penalty)
                        logger.warning(f"⚠️ {symbol} - 极端位置风险，置信度扣{penalty*100:.0f}%")
                    # 检查成交量警告
                    elif 'volume' in key and ('缩量' in value or '枯竭' in value):
                        penalty = 0.15  # 扣15%置信度
                        check_penalties.append(f"成交量异常 -{penalty*100:.0f}%")
                        original_confidence *= (1 - penalty)
                        logger.warning(f"⚠️ {symbol} - 成交量异常，置信度扣{penalty*100:.0f}%")
            
            # 检查最终判断
            final_verdict = reasoning_data.get('final_verdict', '')
            if '风险' in final_verdict or '警告' in final_verdict or '谨慎' in final_verdict:
                penalty = 0.10  # 扣10%置信度
                check_penalties.append(f"风险警告 -{penalty*100:.0f}%")
                original_confidence *= (1 - penalty)
                logger.warning(f"⚠️ {symbol} - 最终判断包含风险警告，置信度扣{penalty*100:.0f}%")
            
            # 如果有惩罚，更新reasoning
            if check_penalties:
                penalty_text = "【置信度惩罚】" + " | ".join(check_penalties)
                reasoning_text = penalty_text + "\n" + reasoning_text
            
            # 检测1：辩论一致性检查
            logger.info(f"🔍 {symbol} - [趋势策略] 检测1：辩论一致性检查...")
            action, final_confidence, debate_warning = self._check_debate_agreement(
                action, original_confidence, technical_analysis
            )
            if debate_warning:
                logger.warning(f"🎭 {symbol} - {debate_warning}")
                reasoning_text = f"【辩论冲突】{debate_warning}\n\n" + reasoning_text
            
            # 检测2：趋势疲劳检测
            if action in ['long', 'short']:
                logger.info(f"🔍 {symbol} - [趋势策略] 检测2：趋势疲劳检测...")
                # 🔥 获取主导形态的时间框架（如果有）
                pattern_timeframe = None
                if hasattr(self, 'dominant_pattern') and self.dominant_pattern:
                    pattern_timeframe = self.dominant_pattern.get('level', None)
                exhaustion_result = self._detect_trend_exhaustion(symbol, market_data, action, pattern_timeframe)
                
                if exhaustion_result['is_exhausted']:
                    severity = exhaustion_result['severity']
                    suggested_action = exhaustion_result['suggested_action']
                    
                    logger.warning(f"⚠️ {symbol} - 趋势疲劳：{exhaustion_result['reason']} (严重度:{severity})")
                    
                    # 🔥 短线模式：更温和的处理
                    if severity == 'high':
                        logger.warning(f"⚠️ {symbol} - 高严重度趋势疲劳，降低置信度")
                        final_confidence *= 0.6  # 降低40%
                        reasoning_text = f"【趋势疲劳】{exhaustion_result['reason']}，置信度降低40%\n\n" + reasoning_text
                    elif severity == 'medium-high':
                        logger.warning(f"⚠️ {symbol} - 中高趋势疲劳，略微降低置信度")
                        final_confidence *= 0.8  # 降低20%
                        reasoning_text = f"【趋势疲劳】{exhaustion_result['reason']}，置信度降低20%\n\n" + reasoning_text
                    elif severity == 'medium':
                        logger.warning(f"⚠️ {symbol} - 中等趋势疲劳，略微降低置信度")
                        final_confidence *= 0.85  # 降低15%
                        reasoning_text = f"【趋势疲劳】{exhaustion_result['reason']}，置信度降低15%\n\n" + reasoning_text
                    elif severity == 'low':
                        final_confidence *= 0.95  # 降低5%
                        reasoning_text = f"【轻度疲劳】{exhaustion_result['reason']}，置信度微降5%\n\n" + reasoning_text
            
            # 检测3：记录冲突日志
            if original_action != action or debate_warning:
                logger.warning(f"""
🎭 辩论vs AI决策冲突分析 - {symbol} [趋势策略]
━━━━━━━━━━━━━━━━━━━━━━━━━━━━
辩论：{technical_analysis.get('recommendation', 'N/A')} ({technical_analysis.get('confidence', 0):.0%})
AI原始：{original_action} ({original_confidence:.0%})
最终决策：{action} ({final_confidence:.0%})
━━━━━━━━━━━━━━━━━━━━━━━━━━━━
""")
            
            # 🔥🔥🔥 普通策略置信度阈值检查（提高到95%）
            MIN_CONFIDENCE_NORMAL_STRATEGY = 0.95  # 普通策略最低95%（原60%）
            
            if action in ['long', 'short'] and final_confidence < MIN_CONFIDENCE_NORMAL_STRATEGY:
                logger.warning(f"⚠️ {symbol} - SMC趋势策略置信度{final_confidence:.0%} < 95%最低要求，改为HOLD")
                action = 'hold'
                final_confidence = 0
            
            return TradingDecision(
                symbol=symbol,
                action=action,
                entry_price=safe_float(decision_json.get('entry_price'), current_price),
                stop_loss=safe_float(decision_json.get('stop_loss'), current_price * 0.97),
                take_profit=take_profit_1,  # 使用TP1作为主要止盈目标
                position_size=safe_float(decision_json.get('position_size'), 0.05),
                leverage=leverage,  # 10x-30x范围
                confidence=final_confidence,  # 🔥 使用调整后的置信度
                trading_strategy='smc_trend',  # 🔥 统一策略命名
                expected_duration=expected_duration,
                strategy_details=strategy_details,  # 🔥 保存策略细节
                reasoning=f"【策略】{strategy_used}\n【风险收益比】{decision_json.get('risk_reward_ratio', 'N/A')}\n\n{reasoning_text}",
                timestamp=datetime.now()
            )
            
        except Exception as e:
            logger.error(f"❌ Synthesize signal failed for {symbol}: {e}")
            import traceback
            logger.error(traceback.format_exc())
            
            # 返回保守的hold决策
            return TradingDecision(
                symbol=symbol,
                action='hold',
                entry_price=current_price,
                stop_loss=current_price * 0.97,
                take_profit=current_price * 1.03,
                position_size=0,
                leverage=1,
                confidence=0,
                trading_strategy='',
                expected_duration='',
                reasoning="综合决策失败，默认观望",
                timestamp=datetime.now()
            )
    
    async def _synthesize_signal_ranging_smc(
        self,
        symbol: str,
        market_data: Dict[str, Any],
        technical_analysis: Dict[str, Any],
        orderbook_analysis: Dict[str, Any] = None,
        market_data_dict: Dict[str, Any] = None,
        smc_analysis: Dict[str, Any] = None,
        market_state: Dict[str, Any] = None,
        v5_scores: Dict[str, Any] = None  # 🔥 新增：传入已计算的V5评分
    ) -> TradingDecision:
        """
        🆕 阶段2：SMC区间交易策略（Ranging Market专用）
        
        核心逻辑：
        - 在区间顶部（Range High 90-100%）找做空OB
        - 在区间底部（Range Low 0-10%）找做多OB
        - 赚取"来回波动"的利润
        
        7项检查清单（来自用户教程）：
        1. 确认是震荡市（ADX < 20, 区间触碰3次+）
        2. 价格在区间的哪里（顶部做空，底部做多）
        3. 有明确的OB吗（区间边界的强力反转K线）
        4. 流动性被扫掠了吗（触碰边界后快速反转）
        5. 风险收益划算吗（止损区间外，止盈区间中线，RR≥1:2）
        6. 大盘环境如何（BTC也在震荡→OK）
        7. 设置合理吗（止损必须在区间外）
        
        ⚠️ 震荡市信号稀少是正常的，质量>数量！
        """
        try:
            price_data = market_data.get('price', {})
            current_price = float(price_data.get('current', 0))
            change_24h = float(price_data.get('change_24h', 0))  # 🔥 显式转换，避免f-string错误
            volume_24h = float(price_data.get('volume_24h', 0))  # 🔥 显式转换
            indicators = market_data.get('indicators', {})
            
            # 提取关键指标（🔥🔥🔥 显式转换为float，避免f-string格式化错误）
            rsi = float(indicators.get('rsi', 50))  # 🔥 修复：data_collector用的是小写'rsi'
            macd_dict = indicators.get('macd', {})
            if isinstance(macd_dict, dict):
                macd_value = float(macd_dict.get('macd', 0))
                macd_signal = float(macd_dict.get('signal', 0))
            else:
                macd_value = 0.0
                macd_signal = 0.0
            macd_hist = float(macd_value - macd_signal)
            adx = float(indicators.get('ADX', 0))
            
            # 🔥 修复：布林带position在嵌套字典里，且是字符串格式
            bollinger = indicators.get('bollinger', {})
            bb_position_str = bollinger.get('position', 'middle') if isinstance(bollinger, dict) else 'middle'
            # 🔥 将字符串转换为数值（0.0-1.0）
            bb_position_map = {
                'below_lower': 0.0,
                'lower_half': 0.25,
                'upper_half': 0.75,
                'above_upper': 1.0,
                'middle': 0.5
            }
            bb_position = float(bb_position_map.get(bb_position_str, 0.5))
            
            # 🔥 修复：data_collector返回的是ma20，不是EMA_20
            ema_trend = float(indicators.get('ma20', current_price))
            
            # 提取订单簿数据（🔥🔥🔥 显式转换为float）
            orderbook_imbalance = 0.5
            whale_support = False
            whale_resistance = False
            if orderbook_analysis:
                orderbook_imbalance = float(orderbook_analysis.get('imbalance', 0.5))  # 🔥 强制转换
                depth_analysis = orderbook_analysis.get('depth_analysis', {})
                if depth_analysis.get('status') == 'ok':
                    whale_support = len(depth_analysis.get('bid_walls', [])) > 0
                    whale_resistance = len(depth_analysis.get('ask_walls', [])) > 0
            
            # 🆕 提取区间信息
            range_info = market_state.get('range_info') if market_state else None
            if not range_info or not range_info.get('is_valid_range'):
                # 没有有效区间，返回HOLD
                return TradingDecision(
                    symbol=symbol,
                    action='hold',
                    entry_price=current_price,
                    stop_loss=current_price * 0.98,
                    take_profit=current_price * 1.02,
                    position_size=0,
                    leverage=1,
                    confidence=0,
                    trading_strategy='区间交易',
                    expected_duration='',
                    reasoning="未识别到有效的震荡区间（区间宽度<2% 或 触碰次数<2），观望等待明确区间形成",
                    timestamp=datetime.now()
                )
            
            range_high = float(range_info['range_high'])
            range_low = float(range_info['range_low'])
            range_width_pct = float(range_info['range_width_pct'])
            price_position_pct = float(range_info['price_position_pct'])
            high_touches = range_info['high_touches']
            low_touches = range_info['low_touches']
            
            # 提取SMC数据
            order_blocks = smc_analysis.get('order_blocks', {'bullish': [], 'bearish': []}) if smc_analysis else {'bullish': [], 'bearish': []}
            bullish_obs = order_blocks.get('bullish', [])
            bearish_obs = order_blocks.get('bearish', [])
            
            # 🔥 新增：提取流动性扫荡数据
            liquidity = smc_analysis.get('liquidity', {'buy_side': [], 'sell_side': [], 'sweeps_detected': []}) if smc_analysis else {'buy_side': [], 'sell_side': [], 'sweeps_detected': []}
            liquidity_sweeps = liquidity.get('sweeps_detected', [])
            
            # 🔥 日志：确认流动性扫荡数据是否被提取
            if liquidity_sweeps:
                logger.info(f"✅ {symbol} 检测到 {len(liquidity_sweeps)} 次流动性扫荡")
                for sweep in liquidity_sweeps[:3]:
                    logger.debug(f"  - {sweep['sweep_type']}: ${sweep['swept_level']:.2f} (反转强度: {sweep['reversal_strength']*100:.0f}%)")
            else:
                logger.debug(f"ℹ️ {symbol} 未检测到流动性扫荡")
            
            # 🆕 提取BTC/ETH数据（用于大盘环境判断）
            btc_change_24h = 0.0
            btc_adx = 0.0
            btc_state = "未知"
            if market_data_dict:
                btc_data = market_data_dict.get('BTC/USDT', {})
                if btc_data:
                    btc_price_data = btc_data.get('price', {})
                    btc_change_24h = float(btc_price_data.get('change_24h', 0))
                    btc_indicators = btc_data.get('indicators', {})
                    btc_adx = float(btc_indicators.get('ADX', 0))
                    # 判断BTC状态
                    if btc_adx < 20:
                        btc_state = "震荡"
                    elif btc_adx < 25:
                        btc_state = "弱趋势"
                    else:
                        btc_state = "强趋势"
            
            # 构建SMC区间交易Prompt
            prompt = f"""# 🎯 你是ICT/SMC区间交易专家（Ranging Market专用）

⚠️ **核心理念**：Ranging ≠ SMC无效！机构在震荡市也在操作，只是手法不同！

---

## 📏 当前区间信息（{symbol}）

### 区间边界
- **Range High（上沿）**: ${range_high:.2f}
- **Range Low（下沿）**: ${range_low:.2f}
- **区间宽度**: {range_width_pct:.2f}% {"✅ 足够宽（≥2%）" if range_width_pct >= 2 else "❌ 太窄"}
- **触碰次数**: 上沿{high_touches}次 | 下沿{low_touches}次 {"✅ 有效区间（≥2次）" if (high_touches >= 2 or low_touches >= 2) else "❌ 区间不明确"}

### 当前价格位置
- **当前价格**: ${current_price:.2f}
- **区间位置**: {price_position_pct:.1f}%
- **位置判断**: {"🔴 **顶部区域（90-100%）→ 考虑做空**" if price_position_pct >= 90 else "🟢 **底部区域（0-10%）→ 考虑做多**" if price_position_pct <= 10 else "⚪ 中间区域（观望）"}

### 市场状态
- **ADX**: {adx:.1f} {"✅ 震荡市确认（<20）" if adx < 20 else "⚠️ 弱趋势（20-25）" if adx < 25 else "❌ 趋势市（>25，不适合区间交易）"}
- **24h变化**: {change_24h*100:+.2f}%

---

## 📊 SMC分析（区间交易视角）

### Order Block识别
- **看涨OB数量**: {len(bullish_obs)}个 {"✅ 在区间底部附近" if any(ob['price_high'] < range_low * 1.05 for ob in bullish_obs) else ""}
- **看跌OB数量**: {len(bearish_obs)}个 {"✅ 在区间顶部附近" if any(ob['price_low'] > range_high * 0.95 for ob in bearish_obs) else ""}

**关键OB位置**：
{chr(10).join([f"- 看涨OB: ${float(ob['price_low']):.2f}-${float(ob['price_high']):.2f} (质量: {ob['quality']}, 强度: {ob['strength']})" for ob in bullish_obs[:3]]) if bullish_obs else "- 无看涨OB"}
{chr(10).join([f"- 看跌OB: ${float(ob['price_low']):.2f}-${float(ob['price_high']):.2f} (质量: {ob['quality']}, 强度: {ob['strength']})" for ob in bearish_obs[:3]]) if bearish_obs else "- 无看跌OB"}

⚠️ **说明**：强度(strength)=['strong'|'medium'|'weak']是字符串，不是数字！震荡市中由于波动小，OB强度为'weak'或'medium'是正常的，**不要因为weak就拒绝信号**！关键是OB位置是否在区间边界附近。

### 订单簿分析（流动性）
- **买卖压力**: 买盘{orderbook_imbalance*100:.1f}% vs 卖盘{(1-orderbook_imbalance)*100:.1f}%
- **鲸鱼墙支撑**: {"✅ 有大额买单墙" if whale_support else "❌ 无"}
- **鲸鱼墙阻力**: {"✅ 有大额卖单墙" if whale_resistance else "❌ 无"}

### 流动性扫荡检测
- **扫荡次数**: {len(liquidity_sweeps)}次 {"✅ 检测到扫荡" if liquidity_sweeps else "❌ 无流动性扫荡"}
{chr(10).join([f"- {sweep['sweep_type'].upper()}: ${float(sweep['swept_level']):.2f} (反转强度: {float(sweep['reversal_strength'])*100:.0f}%)" for sweep in liquidity_sweeps[:3]]) if liquidity_sweeps else ""}

### 大盘环境（BTC）
- **BTC状态**: {btc_state} (ADX={btc_adx:.1f})
- **BTC 24h变化**: {btc_change_24h*100:+.2f}%
- **环境判断**: {"✅ BTC震荡，适合区间交易" if btc_state == "震荡" else "⚠️ BTC趋势市，需谨慎" if btc_state in ["弱趋势", "强趋势"] else "❌ BTC大跌，暂停交易" if btc_change_24h < -0.03 else "✅ BTC正常"}

---

## 📋 SMC区间交易策略

### **策略A：在区间顶部做空（90-100%位置）**

**7项检查清单（必须全部✅）**：

1. ✅/❌ **确认震荡市？**
   - ADX < 20 ✅
   - 区间触碰2次+ ✅
   - 区间宽度≥2% ✅

2. ✅/❌ **价格在区间顶部？**
   - 当前位置90-100% ✅
   - 接近Range High ✅

3. ✅/❌ **有明确的看跌OB？**
   - 在Range High附近有看跌OB ✅
   - OB质量pristine（未被测试） ✅
   - OB强度=strong/medium（震荡市中medium/weak也可接受） ✅

4. ✅/❌ **流动性被扫掠？**
   - 价格触碰Range High后快速下跌 ✅
   - 出现长上影线（流动性扫荡） ✅
   - 15m/5m出现看跌CHoCH ✅

5. ✅/❌ **风险收益划算？**
   - 止损：Range High上方1-2% ✅
   - 止盈：Range中线 或 Range Low附近OB ✅
   - 风险收益比≥1:2 ✅

6. ✅/❌ **大盘环境OK？**
   - BTC也在震荡（非大跌） ✅
   - BTC跌幅<-3% ✅

7. ✅/❌ **设置合理？**
   - 止损必须在Range High上方 ✅
   - 止盈不贪心（区间内波段） ✅
   - 杠杆适中（10-20x） ✅

**如果7/7全部✅ → 做空**
**如果<7 → HOLD（观望）**

---

### **策略B：在区间底部做多（0-10%位置）**

**7项检查清单（必须全部✅）**：

1. ✅/❌ **确认震荡市？**
   - ADX < 20 ✅
   - 区间触碰2次+ ✅
   - 区间宽度≥2% ✅

2. ✅/❌ **价格在区间底部？**
   - 当前位置0-10% ✅
   - 接近Range Low ✅

3. ✅/❌ **有明确的看涨OB？**
   - 在Range Low附近有看涨OB ✅
   - OB质量pristine（未被测试） ✅
   - OB强度=strong/medium（震荡市中medium/weak也可接受） ✅

4. ✅/❌ **流动性被扫掠？**
   - 价格触碰Range Low后快速反弹 ✅
   - 出现长下影线（流动性扫荡） ✅
   - 15m/5m出现看涨CHoCH ✅

5. ✅/❌ **风险收益划算？**
   - 止损：Range Low下方1-2% ✅
   - 止盈：Range中线 或 Range High附近OB ✅
   - 风险收益比≥1:2 ✅

6. ✅/❌ **大盘环境OK？**
   - BTC也在震荡（非大跌） ✅
   - BTC跌幅<-3% ✅

7. ✅/❌ **设置合理？**
   - 止损必须在Range Low下方 ✅
   - 止盈不贪心（区间内波段） ✅
   - 杠杆适中（10-20x） ✅

**如果7/7全部✅ → 做多**
**如果<7 → HOLD（观望）**

---

## ⚠️ **区间交易死亡陷阱（必须避免）**

1. ❌ **在区间中间交易**（30-70%位置） → 等待边界
2. ❌ **止损设在区间内** → 被区间波动扫掉
3. ❌ **追涨杀跌** → 只在边界交易
4. ❌ **持仓过久** → 区间交易=波段思维，到中线就止盈
5. ❌ **以为会突破** → 等真突破后再入场（策略B）

---

## 🎯 输出格式

**⚠️ 重要：你必须输出所有7项检查（check_1到check_7），一项都不能少！**

请严格按照7项检查清单评分，然后给出决策：

```json
{{
    "action": "long" | "short" | "hold",
    "entry_price": float,
    "stop_loss": float,
    "take_profit": float,
    "position_size": float (0.03-0.08),
    "leverage": int (10-20),
    "confidence": float (0.0-1.0),
    "risk_reward_ratio": "1:2.5",
    "trading_strategy": "区间做多" | "区间做空" | "区间观望",
    "expected_duration": "1-4小时",
    "reasoning": {{
        "check_1_ranging_confirmed": "✅/❌ ADX=X,触碰X次,宽X%",
        "check_2_price_position": "✅/❌ 位置X%,顶/底/中",
        "check_3_order_block": "✅/❌ OB:质量/强度,X多X空",
        "check_4_liquidity_sweep": "✅/❌ 扫荡:类型,反转X%",
        "check_5_risk_reward": "✅/❌ RR=1:X",
        "check_6_btc_environment": "✅/❌ BTC:状态,跌X%",
        "check_7_settings": "✅/❌ 止损/杠杆OK",
        "final_score": "X/7",
        "final_verdict": "LONG/SHORT/HOLD+原因"
    }}
}}
```

⚠️ **强制要求**：
1. 必须输出所有7项检查，不能遗漏任何一项！
2. 每项必须明确标注✅或❌
3. final_score必须是具体数字（如3/7、5/7）
4. 如果<7/7，必须在final_verdict中说明缺少哪几项
5. risk_reward_ratio必须根据(take_profit-entry_price)/(entry_price-stop_loss)计算，格式为"1:X"

⚠️ **记住**：区间交易信号稀少是正常的！宁可错过，不可做错！
"""
            
            # 调用 AI（SMC区间交易专家）
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "你是ICT/SMC区间交易专家。你深刻理解：Ranging≠SMC无效，机构在震荡市也在操作！你严格执行7项检查清单，只在区间边界（顶部/底部）交易，绝不在中间区域开仓。"},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.5,  # 降低温度，更精确
                max_tokens=2000  # 增加token以容纳7项检查清单
            )
            
            # 解析响应
            content = response.choices[0].message.content
            
            # 提取JSON
            import re
            json_match = re.search(r'```json\s*(.*?)\s*```', content, re.DOTALL)
            try:
                if json_match:
                    json_str = json_match.group(1).strip()
                    # 清理可能的JSON格式问题
                    json_str = json_str.replace('\n', ' ').replace('\r', '')
                    # 修复可能的尾随逗号
                    json_str = re.sub(r',\s*}', '}', json_str)
                    json_str = re.sub(r',\s*]', ']', json_str)
                    
                    # 🔥 修复缺少开头引号的字段名（如 confidence": 0.7 -> "confidence": 0.7）
                    # 匹配没有开头引号但有结尾引号的字段名
                    json_str = re.sub(r'([,{]\s*)([a-zA-Z_][a-zA-Z0-9_]*)"(\s*:)', r'\1"\2"\3', json_str)
                    # 处理字符串开头就缺少引号的情况
                    json_str = re.sub(r'^(\s*)([a-zA-Z_][a-zA-Z0-9_]*)"(\s*:)', r'\1"\2"\3', json_str)
                    
                    decision_json = json.loads(json_str)
                else:
                    decision_json = json.loads(content)
            except json.JSONDecodeError as e:
                logger.error(f"JSON解析失败，原始内容: {content[:500]}...")
                logger.error(f"JSON错误详情: {str(e)}")
                # 返回默认决策
                decision_json = {
                    "action": "hold",
                    "reasoning": {
                        "check_1_ranging_confirmed": "JSON解析错误",
                        "check_2_price_position": "需要重试",
                        "check_3_order_block": "-",
                        "check_4_liquidity_sweep": "-",
                        "check_5_risk_reward": "-",
                        "check_6_btc_environment": "-",
                        "check_7_settings": "-",
                        "final_score": "0/7",
                        "final_verdict": "由于技术错误，建议观望"
                    },
                    "confidence": 0
                }
            
            action = decision_json.get('action', 'hold').lower()
            reasoning_data = decision_json.get('reasoning', {})
            
            # 🆕 格式化reasoning（7项检查清单格式 - 紧凑单行显示）
            if isinstance(reasoning_data, dict):
                reasoning_parts = []
                
                # 🔥 清理函数：移除换行、多余空格、限制长度
                def clean_text(text, max_len=25):
                    if not text:
                        return '❓'
                    # 移除换行符
                    text = text.replace('\n', ' ').replace('\r', '')
                    # 压缩多个空格为一个
                    import re
                    text = re.sub(r'\s+', ' ', text)
                    # 去除首尾空格
                    text = text.strip()
                    # 限制长度
                    if len(text) > max_len:
                        text = text[:max_len] + '...'
                    return text
                
                reasoning_parts.append(f"【1震荡】{clean_text(reasoning_data.get('check_1_ranging_confirmed'), 20)}")
                reasoning_parts.append(f"【2位置】{clean_text(reasoning_data.get('check_2_price_position'), 15)}")
                reasoning_parts.append(f"【3OB】{clean_text(reasoning_data.get('check_3_order_block'), 20)}")
                reasoning_parts.append(f"【4扫荡】{clean_text(reasoning_data.get('check_4_liquidity_sweep'), 15)}")
                reasoning_parts.append(f"【5RR】{clean_text(reasoning_data.get('check_5_risk_reward'), 15)}")
                reasoning_parts.append(f"【6BTC】{clean_text(reasoning_data.get('check_6_btc_environment'), 15)}")
                reasoning_parts.append(f"【7设置】{clean_text(reasoning_data.get('check_7_settings'), 10)}")
                reasoning_parts.append(f"【评分】{clean_text(reasoning_data.get('final_score'), 10)}")
                reasoning_parts.append(f"【判断】{clean_text(reasoning_data.get('final_verdict'), 40)}")
                reasoning_text = " ".join(reasoning_parts)  # 🔥 用空格连接，避免换行导致日志被截断
                
                # 🔥 限制总长度（防止日志截断）
                MAX_REASONING_LENGTH = 320
                if len(reasoning_text) > MAX_REASONING_LENGTH:
                    reasoning_text = reasoning_text[:MAX_REASONING_LENGTH] + "..."
            else:
                reasoning_text = str(reasoning_data)
            
            # 🆕 构建TradingDecision（区间交易参数）
            strategy_used = decision_json.get('trading_strategy', '区间交易')
            leverage = max(10, min(20, int(decision_json.get('leverage') or 15)))  # 限制10-20x
            
            # 🔥 保存完整策略细节（用于持仓AI验证）
            strategy_details = {
                'strategy_type': 'smc_ranging',  # 策略类型标识
                'range_low': range_low,
                'range_high': range_high,
                'range_width_pct': range_width_pct,
                'price_position_pct': price_position_pct,
                'check_1_ranging_confirmed': reasoning_data.get('check_1_ranging_confirmed', ''),
                'check_2_price_position': reasoning_data.get('check_2_price_position', ''),
                'check_3_order_block': reasoning_data.get('check_3_order_block', ''),
                'check_4_liquidity_sweep': reasoning_data.get('check_4_liquidity_sweep', ''),
                'check_5_risk_reward': reasoning_data.get('check_5_risk_reward', ''),
                'check_6_btc_environment': reasoning_data.get('check_6_btc_environment', ''),
                'check_7_settings': reasoning_data.get('check_7_settings', ''),
                'final_score': reasoning_data.get('final_score', ''),
                'final_verdict': reasoning_data.get('final_verdict', ''),
                'smc_data': {  # SMC分析数据快照
                    'order_blocks': order_blocks,
                    'liquidity_sweeps': liquidity.get('sweeps_detected', [])
                }
            }
            
            # 🔥🔥🔥 新增：在返回前进行三重检测（区间策略）
            original_action = action
            original_confidence = min(0.90, self._safe_float(decision_json.get('confidence'), 0.65))  # 🔥 限制最高90%
            expected_duration = decision_json.get('expected_duration') or '1-4小时'
            
            # 🔥🔥🔥 新增：关键检查失败惩罚机制
            logger.info(f"🔍 {symbol} - [区间策略] 检测0：关键检查失败惩罚...")
            check_penalties = []
            
            # 检查流动性扫荡结果
            check_4_result = reasoning_data.get('check_4_liquidity_sweep', '')
            if '❌' in check_4_result and '需确认' in check_4_result:
                # 流动性扫荡需要额外确认，这是一个严重的警告
                penalty = 0.30  # 扣30%置信度
                check_penalties.append(f"流动性扫荡需确认 -{penalty*100:.0f}%")
                original_confidence *= (1 - penalty)
                logger.warning(f"⚠️ {symbol} - 流动性扫荡需要额外确认，置信度扣{penalty*100:.0f}%")
            
            # 检查评分是否低于阈值
            final_score = reasoning_data.get('final_score', '')
            if final_score:
                try:
                    # 尝试解析评分（格式如 "4/7"）
                    score_parts = final_score.split('/')
                    if len(score_parts) == 2:
                        actual_score = int(score_parts[0])
                        total_score = int(score_parts[1])
                        if actual_score < 5:  # 少于5/7被认为是不够好
                            penalty = 0.20  # 扣20%置信度
                            check_penalties.append(f"检查评分不足({final_score}) -{penalty*100:.0f}%")
                            original_confidence *= (1 - penalty)
                            logger.warning(f"⚠️ {symbol} - 检查评分{final_score}不足，置信度扣{penalty*100:.0f}%")
                except:
                    pass
            
            # 检查BTC环境
            check_6_result = reasoning_data.get('check_6_btc_environment', '')
            if '❌' in check_6_result and ('崩盘' in check_6_result or '跌' in check_6_result):
                penalty = 0.15  # 扣15%置信度
                check_penalties.append(f"BTC环境不利 -{penalty*100:.0f}%")
                original_confidence *= (1 - penalty)
                logger.warning(f"⚠️ {symbol} - BTC环境不利，置信度扣{penalty*100:.0f}%")
            
            # 如果有惩罚，更新reasoning
            if check_penalties:
                penalty_text = "【置信度惩罚】" + " | ".join(check_penalties)
                reasoning_text = penalty_text + "\n" + reasoning_text
            
            # 检测1：辩论一致性检查
            logger.info(f"🔍 {symbol} - [区间策略] 检测1：辩论一致性检查...")
            action, final_confidence, debate_warning = self._check_debate_agreement(
                action, original_confidence, technical_analysis
            )
            if debate_warning:
                logger.warning(f"🎭 {symbol} - {debate_warning}")
                reasoning_text = f"【辩论冲突】{debate_warning}\n\n" + reasoning_text
            
            # 检测2：趋势疲劳检测（区间交易相对不需要，但仍然检查）
            if action in ['long', 'short']:
                logger.info(f"🔍 {symbol} - [区间策略] 检测2：趋势疲劳检测...")
                # 🔥 获取主导形态的时间框架（如果有）
                pattern_timeframe = None
                if hasattr(self, 'dominant_pattern') and self.dominant_pattern:
                    pattern_timeframe = self.dominant_pattern.get('level', None)
                exhaustion_result = self._detect_trend_exhaustion(symbol, market_data, action, pattern_timeframe)
                
                if exhaustion_result['is_exhausted'] and exhaustion_result['severity'] == 'high':
                    # 区间策略对趋势疲劳容忍度更高，只在高严重度时才HOLD
                    logger.warning(f"⚠️ {symbol} - 高严重度趋势异常：{exhaustion_result['reason']}")
                    action = 'hold'
                    final_confidence = 0.0
                    reasoning_text = f"【趋势异常】{exhaustion_result['reason']}\n\n" + reasoning_text
            
            # 检测3：记录冲突日志
            if original_action != action or debate_warning:
                logger.warning(f"""
🎭 辩论vs AI决策冲突分析 - {symbol} [区间策略]
━━━━━━━━━━━━━━━━━━━━━━━━━━━━
辩论：{technical_analysis.get('recommendation', 'N/A')} ({technical_analysis.get('confidence', 0):.0%})
AI原始：{original_action} ({original_confidence:.0%})
最终决策：{action} ({final_confidence:.0%})
区间位置：{price_position_pct:.1f}%
━━━━━━━━━━━━━━━━━━━━━━━━━━━━
""")
            
            # 🔥🔥🔥 普通策略置信度阈值检查（提高到95%）
            MIN_CONFIDENCE_NORMAL_STRATEGY = 0.95  # 普通策略最低95%（原60%）
            
            if action in ['long', 'short'] and final_confidence < MIN_CONFIDENCE_NORMAL_STRATEGY:
                logger.warning(f"⚠️ {symbol} - SMC区间策略置信度{final_confidence:.0%} < 95%最低要求，改为HOLD")
                action = 'hold'
                final_confidence = 0
            
            return TradingDecision(
                symbol=symbol,
                action=action,
                entry_price=self._safe_float(decision_json.get('entry_price'), current_price),
                stop_loss=self._safe_float(decision_json.get('stop_loss'), current_price * 0.98),
                take_profit=self._safe_float(decision_json.get('take_profit'), current_price * 1.02),
                position_size=max(0.03, min(0.08, self._safe_float(decision_json.get('position_size'), 0.05))),  # 限制3-8%
                leverage=leverage,
                confidence=final_confidence,  # 🔥 使用调整后的置信度
                trading_strategy='smc_ranging',  # 🔥 统一策略命名
                expected_duration=expected_duration,
                strategy_details=strategy_details,  # 🔥 保存策略细节
                reasoning=f"【策略】SMC区间交易\n【区间】${range_low:.2f}-${range_high:.2f} (宽度{range_width_pct:.1f}%)\n【位置】{price_position_pct:.1f}%\n【风险收益比】{decision_json.get('risk_reward_ratio', 'N/A')}\n\n{reasoning_text}",
                timestamp=datetime.now()
            )
            
        except Exception as e:
            logger.error(f"❌ SMC区间交易策略决策失败 {symbol}: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return TradingDecision(
                symbol=symbol,
                action='hold',
                entry_price=market_data.get('price', {}).get('current', 0),
                stop_loss=0,
                take_profit=0,
                position_size=0,
                leverage=1,
                confidence=0,
                trading_strategy='区间交易',
                expected_duration='',
                reasoning="SMC区间交易分析失败，默认观望",
                timestamp=datetime.now()
            )
    
    async def _synthesize_signal_hybrid(
        self,
        symbol: str,
        market_data: Dict[str, Any],
        technical_analysis: Dict[str, Any],
        orderbook_analysis: Dict[str, Any] = None,
        market_data_dict: Dict[str, Any] = None,
        smc_analysis: Dict[str, Any] = None,
        market_state: Dict[str, Any] = None,
        v5_scores: Dict[str, Any] = None  # 🔥 新增：传入已计算的V5评分，避免重复计算
    ) -> TradingDecision:
        """
        混合策略（强趋势专用）
        
        Trend Following + SMC融合：
        - 使用SMC识别入场点（OB/FVG）
        - 使用传统趋势跟随确认方向（ADX/EMA/MACD）
        - 标准相对宽松（因为趋势强劲）
        - 杠杆适中（15-25x）
        - 持仓时间较长（6小时-3天）
        """
        try:
            price_data = market_data.get('price', {})
            current_price = float(price_data.get('current', 0))
            change_24h = float(price_data.get('change_24h', 0))  # 🔥 显式转换，避免f-string错误
            volume_24h = float(price_data.get('volume_24h', 0))  # 🔥 显式转换
            indicators = market_data.get('indicators', {})
            
            # 提取SMC数据
            structures = smc_analysis.get('structures', {}) if smc_analysis else {}
            order_blocks = smc_analysis.get('order_blocks', {'bullish': [], 'bearish': []}) if smc_analysis else {'bullish': [], 'bearish': []}
            fvgs = smc_analysis.get('fvgs', {}) if smc_analysis else {}
            premium_discount = smc_analysis.get('premium_discount', {}) if smc_analysis else {}
            
            # 提取传统指标（🔥🔥🔥 显式转换为float，避免f-string格式化错误）
            rsi = float(indicators.get('rsi', 50))  # 🔥 修复：data_collector用的是小写
            adx = float(indicators.get('ADX', 0))
            macd_dict = indicators.get('macd', {})  # 🔥 修复：小写'macd'
            if isinstance(macd_dict, dict):
                macd_value = float(macd_dict.get('macd', 0))
                macd_signal = float(macd_dict.get('signal', 0))
            else:
                macd_value = 0.0
                macd_signal = 0.0
            
            # 提取大盘数据
            btc_data = market_data_dict.get('BTC/USDT', {}) if market_data_dict else {}
            btc_change = btc_data.get('price', {}).get('change_24h', 0)
            
            # 格式化函数
            def format_structure(structure_data):
                if not structure_data:
                    return "数据不足"
                return f"{structure_data.get('structure', 'unknown')}（强度{structure_data.get('strength', 0):.0%}）"
            
            # 🔥🔥🔥 使用V5-V7评分系统构建Prompt（替换旧的硬编码）
            logger.info(f"🔥 {symbol} 使用V5-V7评分系统构建Hybrid策略Prompt")
            prompt = self._build_prompt_for_new_position_original(market_data, [], v5_scores)  # 🔥 传入v5_scores避免重复计算
            
            # 调用 AI
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "你是混合策略专家，结合趋势跟随和Smart Money Concepts。"},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7,
                max_tokens=1500
            )
            
            # 解析响应
            content = response.choices[0].message.content
            
            # 提取JSON
            import re
            json_match = re.search(r'```json\s*(.*?)\s*```', content, re.DOTALL)
            try:
                if json_match:
                    json_str = json_match.group(1).strip()
                    # 清理可能的JSON格式问题
                    json_str = json_str.replace('\n', ' ').replace('\r', '')
                    # 修复可能的尾随逗号
                    json_str = re.sub(r',\s*}', '}', json_str)
                    json_str = re.sub(r',\s*]', ']', json_str)
                    
                    # 🔥 修复缺少开头引号的字段名（如 confidence": 0.7 -> "confidence": 0.7）
                    # 匹配没有开头引号但有结尾引号的字段名
                    json_str = re.sub(r'([,{]\s*)([a-zA-Z_][a-zA-Z0-9_]*)"(\s*:)', r'\1"\2"\3', json_str)
                    # 处理字符串开头就缺少引号的情况
                    json_str = re.sub(r'^(\s*)([a-zA-Z_][a-zA-Z0-9_]*)"(\s*:)', r'\1"\2"\3', json_str)
                    
                    decision_json = json.loads(json_str)
                else:
                    decision_json = json.loads(content)
            except json.JSONDecodeError as e:
                logger.error(f"JSON解析失败: {str(e)}")
                logger.error(f"原始内容片段: {content[:300]}...")
                
                # 🔥 尝试修复JSON并重新解析
                try:
                    logger.info("尝试自动修复JSON格式...")
                    if json_match:
                        fixed_json_str = self._fix_json_errors(json_match.group(1).strip())
                    else:
                        fixed_json_str = self._fix_json_errors(content)
                    decision_json = json.loads(fixed_json_str)
                    logger.info("✅ JSON修复成功！")
                except Exception as fix_error:
                    logger.error(f"JSON自动修复失败: {str(fix_error)}")
                    # 使用默认值
                    decision_json = {
                    "action": "hold",
                    "leverage": 10,
                    "confidence": 0,
                    "reasoning": {
                        "error": "JSON解析错误，建议观望",
                        "level_1_score": "N/A",
                        "level_2_score": "N/A",
                        "level_3_score": "N/A",
                        "level_1_details": {},
                        "level_2_details": {},
                        "level_3_details": {},
                        "stop_loss_logic": "JSON解析错误",
                        "take_profit_logic": "JSON解析错误", 
                        "final_verdict": "JSON解析错误，建议观望"
                    }
                }
            
            action = decision_json.get('action', 'hold').lower()
            reasoning_data = decision_json.get('reasoning', {})
            
            # 格式化reasoning（结构化7项评估 - 紧凑格式）
            if isinstance(reasoning_data, dict):
                reasoning_parts = []
                
                # 🔥 清理函数：移除换行、多余空格、限制长度
                def clean_text(text, max_len=20):
                    if not text:
                        return '❓'
                    # 移除换行符
                    text = text.replace('\n', ' ').replace('\r', '')
                    # 压缩多个空格为一个
                    import re
                    text = re.sub(r'\s+', ' ', text)
                    # 去除首尾空格
                    text = text.strip()
                    # 限制长度
                    if len(text) > max_len:
                        text = text[:max_len] + '...'
                    return text
                
                reasoning_parts.append(f"【1趋势】{clean_text(reasoning_data.get('trend_strength'), 15)}")
                reasoning_parts.append(f"【2周期】{clean_text(reasoning_data.get('multi_timeframe_structure'), 20)}")
                reasoning_parts.append(f"【3SMC】{clean_text(reasoning_data.get('smc_entry'), 18)}")
                reasoning_parts.append(f"【4指标】{clean_text(reasoning_data.get('traditional_confirmation'), 18)}")
                reasoning_parts.append(f"【5BTC】{clean_text(reasoning_data.get('btc_correlation'), 15)}")
                reasoning_parts.append(f"【6动能】{clean_text(reasoning_data.get('momentum'), 15)}")
                reasoning_parts.append(f"【7RR】{clean_text(reasoning_data.get('risk_reward'), 12)}")
                reasoning_parts.append(f"【结论】{clean_text(reasoning_data.get('summary'), 30)}")
                reasoning_text = " ".join(reasoning_parts)  # 用空格连接，避免换行导致日志被截断
                
                # 🔥 限制总长度（防止日志截断）
                MAX_REASONING_LENGTH = 320
                if len(reasoning_text) > MAX_REASONING_LENGTH:
                    reasoning_text = reasoning_text[:MAX_REASONING_LENGTH] + "..."
            else:
                reasoning_text = str(reasoning_data)
            
            # 构建TradingDecision
            strategy_used = decision_json.get('strategy_used', 'Hybrid')
            leverage = max(15, min(25, int(decision_json.get('leverage') or 20)))  # 限制15-25x
            
            # 解析多个止盈目标
            take_profit_1 = self._safe_float(decision_json.get('take_profit'), current_price * 1.025)
            take_profit_2 = self._safe_float(decision_json.get('take_profit_2'), current_price * 1.045)
            
            # 🔥 保存完整策略细节（用于持仓AI验证）
            # 🔧 修复：确保reasoning_data是字典类型
            if not isinstance(reasoning_data, dict):
                reasoning_data = {}
            
            # 🔥🔥🔥 计算V5开仓评分，保存到strategy_details用于持仓管理对比
            opening_score = 55  # 默认值
            try:
                # 🔥 优先使用传入的v5_scores，避免重复计算
                if v5_scores is not None:
                    opening_scores = v5_scores
                    logger.info(f"✅ {symbol} - 复用已计算的V5评分")
                else:
                    opening_scores = self._calculate_v5_opening_score('smc_hybrid', market_data)
                    logger.info(f"🔄 {symbol} - 重新计算V5评分")
                
                # 根据action选择对应的评分
                if action == 'long':
                    opening_score = opening_scores['long_score']
                elif action == 'short':
                    opening_score = opening_scores['short_score']
                logger.info(f"🔥 V5开仓评分: {symbol} {action.upper()} = {opening_score:.1f}/100")
            except Exception as e:
                logger.warning(f"V5开仓评分计算失败，使用默认值55: {e}")
            
            # 🔥🔥🔥 方案A修复1: 计算V7入场时机评分并保存
            v7_entry_timing = None
            v7_score = 0
            try:
                from src.v5_v7_scoring import V5V7Scoring
                v7_entry_timing = V5V7Scoring.calculate_v7_entry_timing_score(
                    'smc_hybrid', action, market_data
                )
                v7_score = v7_entry_timing.get('score', 0) if v7_entry_timing else 0
                logger.info(f"🔥 V7入场时机评分: {symbol} {action.upper()} = {v7_score:.1f}/100 (阈值≥60分)")
            except Exception as e:
                logger.warning(f"V7入场时机评分计算失败: {e}")
            
            strategy_details = {
                'strategy_type': 'smc_hybrid',  # 策略类型标识
                'opening_score': opening_score,  # 🔥 V5开仓时的评分（用于V6持仓管理对比）
                'v7_entry_timing_score': v7_score,  # 🔥 方案A修复1: V7入场时机评分
                'v7_entry_timing_details': v7_entry_timing,  # 🔥 V7评分详细信息
                'trend_strength': reasoning_data.get('trend_strength', ''),
                'multi_timeframe_structure': reasoning_data.get('multi_timeframe_structure', ''),
                'smc_entry': reasoning_data.get('smc_entry', ''),
                'traditional_confirmation': reasoning_data.get('traditional_confirmation', ''),
                'btc_correlation': reasoning_data.get('btc_correlation', ''),
                'momentum': reasoning_data.get('momentum', ''),
                'risk_reward': reasoning_data.get('risk_reward', ''),
                'summary': reasoning_data.get('summary', ''),
                'risk_reward_ratio': decision_json.get('risk_reward_ratio', 'N/A'),
                'smc_data': {  # SMC分析数据快照
                    'structures': structures,
                    'order_blocks': order_blocks,
                    'fvgs': fvgs,
                    'premium_discount': premium_discount
                }
            }
            
            # 🔥🔥🔥 方案A修复2: 硬编码V7检查，强制执行规则
            # 🔥 降低V7阈值：从65降到60，避免过度保守
            if action in ['long', 'short'] and v7_score > 0:
                if v7_score < 60:
                    logger.warning(f"⚠️ {symbol} - V5评分{opening_score:.1f}通过，但V7入场时机评分{v7_score:.1f}<60分，强制拒绝开仓")
                    v7_reason = ""
                    if v7_entry_timing and 'details' in v7_entry_timing:
                        # 找出评分最低的维度
                        details = v7_entry_timing['details']
                        min_dim = min(details.items(), key=lambda x: x[1].get('score', 100))
                        v7_reason = f"主要问题：{min_dim[0]}仅{min_dim[1].get('score', 0):.0f}分 - {min_dim[1].get('reason', '')}"
                    
                    return TradingDecision(
                        symbol=symbol,
                        action='hold',
                        entry_price=current_price,
                        stop_loss=current_price * 0.98,
                        take_profit=current_price * 1.02,
                        position_size=0,
                        leverage=1,
                        confidence=0,
                        trading_strategy='smc_hybrid',
                        expected_duration='',
                        strategy_details=strategy_details,
                        reasoning=f"【V7入场时机不佳】V5开仓条件{opening_score:.1f}分通过，但V7入场时机评分{v7_score:.1f}分<60分阈值。{v7_reason}\n\n建议：等待更好的入场时机（价格回调、Delta确认、订单簿压力减弱等）",
                        timestamp=datetime.now()
                    )
                else:
                    logger.info(f"✅ {symbol} - V5评分{opening_score:.1f}通过 + V7评分{v7_score:.1f}通过，允许开仓")
            
            # 🔥🔥🔥 新增：在返回前进行三重检测
            original_action = action
            original_confidence = max(0.7, min(0.90, self._safe_float(decision_json.get('confidence'), 0.8)))  # 🔥 限制最高90%
            expected_duration = decision_json.get('expected_duration') or '6小时-3天'
            
            # 检测1：辩论一致性检查
            logger.info(f"🔍 {symbol} - 检测1：辩论一致性检查...")
            action, final_confidence, debate_warning = self._check_debate_agreement(
                action, original_confidence, technical_analysis
            )
            if debate_warning:
                logger.warning(f"🎭 {symbol} - {debate_warning}")
                reasoning_text = f"【辩论冲突】{debate_warning}\n\n" + reasoning_text
            
            # 检测2：趋势疲劳检测（只在准备开仓时检测）
            if action in ['long', 'short']:
                logger.info(f"🔍 {symbol} - 检测2：趋势疲劳检测...")
                # 🔥 获取主导形态的时间框架（如果有）
                pattern_timeframe = None
                if hasattr(self, 'dominant_pattern') and self.dominant_pattern:
                    pattern_timeframe = self.dominant_pattern.get('level', None)
                exhaustion_result = self._detect_trend_exhaustion(symbol, market_data, action, pattern_timeframe)
                
                if exhaustion_result['is_exhausted']:
                    severity = exhaustion_result['severity']
                    suggested_action = exhaustion_result['suggested_action']
                    
                    logger.warning(f"⚠️ {symbol} - 趋势疲劳检测：{exhaustion_result['reason']} (严重度:{severity})")
                    
                    if suggested_action == 'hold' and severity == 'high':
                        # 高严重度疲劳 → 强制HOLD
                        logger.error(f"❌ {symbol} - 高严重度趋势疲劳，强制HOLD")
                        action = 'hold'
                        final_confidence = 0.0
                        reasoning_text = f"【趋势疲劳】{exhaustion_result['reason']}，强制HOLD\n\n" + reasoning_text
                    elif suggested_action == 'reduce_size':
                        # 中等疲劳 → 降低仓位
                        logger.warning(f"⚠️ {symbol} - 中等趋势疲劳，降低仓位50%")
                        final_confidence *= 0.7
                        reasoning_text = f"【趋势疲劳】{exhaustion_result['reason']}，仓位降低\n\n" + reasoning_text
            
            # 检测3：记录详细冲突日志（用于后续分析）
            if original_action != action or debate_warning:
                logger.warning(f"""
🎭 辩论vs AI决策冲突分析 - {symbol}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━
辩论结果：
  方向：{technical_analysis.get('recommendation', 'N/A')}
  置信度：{technical_analysis.get('confidence', 0):.0%}

AI原始决策：
  方向：{original_action}
  置信度：{original_confidence:.0%}
  策略：smc_hybrid
  V5评分：{opening_score:.1f}
  V7评分：{v7_score:.1f}

最终决策：{action} (置信度{final_confidence:.0%})
━━━━━━━━━━━━━━━━━━━━━━━━━━━━
""")
            
            # 🔥🔥🔥 普通策略置信度阈值检查（提高到95%）
            MIN_CONFIDENCE_NORMAL_STRATEGY = 0.95  # 普通策略最低95%（原60%）
            
            if action in ['long', 'short'] and final_confidence < MIN_CONFIDENCE_NORMAL_STRATEGY:
                logger.warning(f"⚠️ {symbol} - SMC混合策略置信度{final_confidence:.0%} < 95%最低要求，改为HOLD")
                action = 'hold'
                final_confidence = 0
            
            return TradingDecision(
                symbol=symbol,
                action=action,
                entry_price=self._safe_float(decision_json.get('entry_price'), current_price),
                stop_loss=self._safe_float(decision_json.get('stop_loss'), current_price * 0.98),
                take_profit=take_profit_1,
                position_size=max(0.02, min(0.03, self._safe_float(decision_json.get('position_size'), 0.025))),  # 限制2-3%
                leverage=leverage,
                confidence=final_confidence,  # 🔥 使用调整后的置信度
                trading_strategy='smc_hybrid',  # 🔥 统一策略命名
                expected_duration=expected_duration,
                strategy_details=strategy_details,  # 🔥 保存策略细节
                reasoning=f"【策略】{strategy_used} (强趋势)\n【风险收益比】{decision_json.get('risk_reward_ratio', 'N/A')}\n\n{reasoning_text}",
                timestamp=datetime.now()
            )
            
        except Exception as e:
            logger.error(f"❌ 混合策略决策失败 {symbol}: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return TradingDecision(
                symbol=symbol,
                action='hold',
                entry_price=market_data.get('price', {}).get('current', 0),
                stop_loss=0,
                take_profit=0,
                position_size=0,
                leverage=1,
                confidence=0,
                trading_strategy='',
                expected_duration='',
                reasoning="混合策略分析失败，默认观望",
                timestamp=datetime.now()
            )
    
    async def analyze_scalping(self, symbol: str, market_data: Dict[str, Any]) -> TradingDecision:
        """
        超短线分析（20分钟-6小时周期）
        使用1分钟、5分钟、15分钟K线进行快速分析
        
        Args:
            symbol: 交易对
            market_data: 包含klines_1m, klines_5m, klines_15m的市场数据
            
        Returns:
            TradingDecision对象
        """
        try:
            # 构建超短线分析提示词
            prompt = self._build_scalping_prompt(symbol, market_data)
            
            # 调用AI进行分析
            response = await asyncio.to_thread(
                self.client.chat.completions.create,
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are an expert cryptocurrency scalping trader specializing in ultra-short-term opportunities (20min-6h). You analyze 1-minute, 5-minute, and 15-minute timeframes to capture quick profits."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,  # 低温度以获得更一致的决策
                max_tokens=2000
            )
            
            # 解析响应
            decision_text = response.choices[0].message.content
            logger.debug(f"SCALPING AI response for {symbol}:\n{decision_text[:500]}...")
            
            # 解析决策（超短线使用标准解析方法）
            decision = self._parse_decision(decision_text, symbol)
            
            return decision
            
        except Exception as e:
            logger.error(f"SCALPING AI analysis error for {symbol}: {e}", exc_info=True)
            # 安全提取价格
            price_data = market_data.get('price', {})
            if isinstance(price_data, dict):
                price = self._safe_float(price_data.get('current'))
            else:
                price = self._safe_float(price_data)
            
            # 返回hold决策
            return TradingDecision(
                action='hold',
                symbol=symbol,
                entry_price=price if price > 0 else 0,
                stop_loss=price * 0.98 if price > 0 else 0,
                take_profit=price * 1.02 if price > 0 else 0,
                position_size=0.1,
                leverage=3,
                confidence=0.0,
                reasoning=f"Error in scalping analysis: {str(e)}",
                timestamp=datetime.now()
            )
    
    async def analyze_intraday(self, symbol: str, market_data: Dict[str, Any]) -> TradingDecision:
        """
        🆕 日内交易分析（1-4小时周期）
        专注于日内波动机会，使用5m/15m/1h K线进行分析
        
        与Scalping区别：
        - Scalping: 20分钟-6小时，极短期，使用1m/5m/15m
        - Intraday: 1-4小时，日内短线，使用5m/15m/1h
        - Monitor Loop: 多周期，短中长线，使用15m/1h/4h/1d/1w
        
        Args:
            symbol: 交易对
            market_data: 包含multi_timeframe的市场数据
            
        Returns:
            TradingDecision对象
        """
        try:
            # 构建日内交易分析提示词
            prompt = self._build_intraday_prompt(symbol, market_data)
            
            # 调用AI进行分析
            response = await asyncio.to_thread(
                self.client.chat.completions.create,
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are an expert cryptocurrency intraday trader specializing in 1-4 hour trading windows. You capture medium-term price movements within a single trading day using 5-minute, 15-minute, and 1-hour timeframes. You aim for 2-8% gains with clear stop-loss and take-profit targets."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.4,  # 略高温度以捕获日内机会
                max_tokens=2500
            )
            
            # 解析响应
            decision_text = response.choices[0].message.content
            logger.debug(f"INTRADAY AI response for {symbol}:\n{decision_text[:500]}...")
            
            # 解析决策
            decision = self._parse_decision(decision_text, symbol)
            
            # 标记为日内交易信号
            if hasattr(decision, 'market_regime'):
                decision.market_regime = 'intraday'
            
            return decision
            
        except Exception as e:
            logger.error(f"INTRADAY AI analysis error for {symbol}: {e}", exc_info=True)
            # 安全提取价格
            price_data = market_data.get('price', {})
            if isinstance(price_data, dict):
                price = self._safe_float(price_data.get('current'))
            else:
                price = self._safe_float(price_data)
            
            # 返回hold决策
            return TradingDecision(
                action='hold',
                symbol=symbol,
                entry_price=price if price > 0 else 0,
                stop_loss=price * 0.97 if price > 0 else 0,
                take_profit=price * 1.05 if price > 0 else 0,
                position_size=0.2,
                leverage=10,
                confidence=0.0,
                reasoning=f"Error in intraday analysis: {str(e)}",
                timestamp=datetime.now(),
                market_regime='intraday'
            )
    
    def _build_intraday_prompt(self, symbol: str, market_data: Dict[str, Any]) -> str:
        """
        构建日内交易AI提示词
        
        专注于1-4小时的交易机会，使用5m/15m/1h三个时间框架
        """
        price_data = market_data.get('price', {})
        if isinstance(price_data, dict):
            current_price = float(price_data.get('current', 0))
            change_24h = float(price_data.get('change_24h', 0))  # 🔥 显式转换
            volume_24h = float(price_data.get('volume_24h', 0))  # 🔥 显式转换
        else:
            current_price = float(price_data or 0)
            change_24h = 0.0
            volume_24h = 0.0
        
        tech = market_data.get('technical', {})
        orderbook = market_data.get('orderbook', {})
        futures = market_data.get('futures', {})
        multi_tf = market_data.get('multi_timeframe', {})
        
        # 🔥 如果没有传入smc_analysis，从market_data中获取
        if smc_analysis is None:
            smc_analysis = market_data.get('smc_analysis', {})
        
        # 获取关键时间框架K线
        klines_5m = multi_tf.get('5m', [])
        klines_15m = multi_tf.get('15m', [])
        klines_1h = multi_tf.get('1h', [])
        
        # 🔥 过滤SMC数据用于AI Prompt展示（保留评分功能的完整数据）
        filtered_smc = self._filter_smc_for_prompt(smc_analysis, 'smc_ranging')
        
        prompt = f"""# 🆕 日内交易分析任务 - {symbol}

你是一位经验丰富的日内交易专家，专注于捕获1-4小时内的价格波动机会。

## 你的交易风格：
- **持仓时间**: 1-4小时（最短1小时，最长4小时）
- **目标收益**: 2-8%（对应20-80%的杠杆收益，10x杠杆）
- **止损幅度**: 1-3%（对应10-30%的杠杆亏损）
- **分析周期**: 主要看5分钟、15分钟、1小时，4小时仅用于背景确认

## ⚠️ 数据使用规则：

### 你需要分析的周期：
1. **5m/15m周期**（主要）：
   - 用于识别短期区间、入场点、止损位
   - 看最近6-12小时的数据
   
2. **1h周期**（重要）：
   - 用于确认区间有效性、趋势背景
   - 看最近16小时的数据
   
3. **4h周期**（参考）：
   - 仅用于确认是否有强趋势背景
   - 如果4h强趋势，可能不适合区间交易

### 系统已自动处理（无需你分析）：
4. **8h/12h周期**：
   - ✅ 系统已通过V7评分自动检查历史OB位（权重20%）
   - ✅ 系统已检查当前价格是否接近历史关键支撑/阻力
   - ❌ 你无需分析这些长周期的结构细节
   - ℹ️ 如果V7评分中"历史OB位确认"得分高，说明位置好

### 价格区间计算：
- **必须基于5m/15m/1h的实际波动**
- 区间宽度应在 **1-6%** 之间
- ❌ 不要使用几天前的历史极值
- ✅ 使用最近24-48小时的震荡区间

### 示例（正确 vs 错误）：
```
✅ 正确：
当前价格：$3200
1h周期显示：最近12小时在$3150-$3250震荡（触碰5次）
建议区间：$3150-$3250（3.1%波动）
理由：这是最近12小时的真实区间

❌ 错误：
当前价格：$3200  
看到数据：过去某日高点$3600，低点$3000
建议区间：$3000-$3600（20%波动）
理由：❌ 历史极值对4小时交易无意义！
```
- **交易频率**: 每天1-3次优质机会

## 与其他策略的区别：
- **Scalping（超短线）**: 20分钟-6小时，目标0.5-2%，极快进出
- **Intraday（日内）**: 1-4小时，目标2-8%，日内完成 ⬅️ **这是你的专长**
- **Swing（波段）**: 1-7天，目标10-30%，跨多日持仓

## 当前市场数据 - {symbol}

### 价格信息
- 当前价格: ${current_price:.8f}
- 24h涨跌: {change_24h*100:.2f}%
- 24h成交量: ${volume_24h:,.0f}

### 多时间框架分析（日内交易关键）
"""

        # 构建多时间框架摘要
        for tf_name, klines in [('5m', klines_5m), ('15m', klines_15m), ('1h', klines_1h)]:
            # 修复DataFrame布尔值判断问题
            if klines is not None and len(klines) > 10:
                # 处理DataFrame
                if hasattr(klines, 'values'):
                    klines = klines.values.tolist()
                
                latest = klines[-1]
                first = klines[0]
                prompt += f"""
#### {tf_name} 时间框架 ({len(klines)}根K线)
- 最新价格: ${latest[4]:,.8f}
- 周期涨跌: {((latest[4] - first[1]) / first[1] * 100):+.2f}%
- 最高: ${max([k[2] for k in klines[-20:]]):,.8f}
- 最低: ${min([k[3] for k in klines[-20:]]):,.8f}
- 当前趋势: {'上涨🔺' if latest[4] > first[1] else '下跌🔻'}
"""

        prompt += f"""

### 技术指标（日内交易关键）
- RSI(14): {tech.get('rsi', 50):.2f} ({tech.get('rsi_signal', 'neutral')})
- MACD: {tech.get('macd', {}).get('trend', 'neutral')}, Histogram: {tech.get('macd', {}).get('histogram', 0):.4f}
- EMA20: ${tech.get('ma20', 0):,.8f}, EMA50: ${tech.get('ma50', 0):,.8f}
- 布林带: {tech.get('bollinger', {}).get('position', 'middle')}
- ATR: ${tech.get('atr', 0):,.8f} (波动率参考)

### 订单簿（日内流动性）
- 买卖价差: {orderbook.get('spread_percent', 0):.3f}%
- 买卖比率: {orderbook.get('bid_ask_ratio', 1):.2f} (>1表示买压强)
- 买单深度(50档): {orderbook.get('bid_volume_50', 0):.2f}
- 卖单深度(50档): {orderbook.get('ask_volume_50', 0):.2f}

### 期货市场情绪
- 资金费率: {futures.get('funding_rate_pct', 0):.4f}% ({futures.get('funding_signal', 'neutral')})
- 持仓量: ${futures.get('oi_value_millions', 0):.1f}M
- 清算情况: {futures.get('liquidation_signal', 'normal')}

---

## 日内交易决策框架

### 1. 时间框架共振（最重要）
- 5m + 15m + 1h 三个周期是否一致？
- 如果三个周期都指向同一方向 → 高置信度
- 如果有分歧 → 等待或降低仓位

### 2. 日内关键位（必须识别）
- 今日开盘价、最高价、最低价在哪？
- 是否接近关键整数位（如$100, $1, $0.10等）？
- 订单簿是否显示明显支撑/阻力？

### 3. 动量确认
- RSI是否在健康区间（30-70）？
- MACD是否有明确方向？
- 成交量是否配合价格？

### 4. 风险控制（日内交易铁律）
- 止损必须严格：1-3%价格变动
- 止盈要现实：2-8%价格变动
- 不追高、不追低，等待回调进场

### 5. 入场时机（AI自主判断）
你需要判断当前是否是好的入场时机：
- 是否在回调/反弹的末端？
- 是否有明确的突破信号？
- 是否在关键支撑/阻力附近？

**如果时机不好，返回 action="hold"，不要强行给信号！**

---

## 输出要求

请返回**纯JSON格式**（不要markdown代码块标记）：

```json
{{
  "action": "long/short/hold",
  "entry_price": {current_price:.8f},
  "stop_loss": <精确价格，8位小数>,
  "take_profit": <精确价格，8位小数>,
  "position_size": <0.03-0.08，短线交易建议0.05>,
  "leverage": <15-20x，短线交易建议15x>,
  "confidence": <0-1，必须≥0.75才开仓！低于0.75返回HOLD>,
  "reasoning": "<100-150字，必须清晰说明：1)第1层趋势清晰度和对齐度 2)第2层SMC结构支撑 3)第3层入场时机质量 4)为什么满足75%置信度标准>"
}}
```

**重要原则：**
1. 只在高置信度（>60%）且时机合适时开仓
2. 宁可错过（hold），不可做错（亏损）
3. 日内交易追求稳定小利，不贪大利
4. 严格止损，保护资金
5. reasoning必须简洁有力，说明核心逻辑

现在，请基于以上数据，给出你的日内交易决策：
"""
        
        return prompt
    
    def _format_delta_analysis(self, delta: Dict[str, Any]) -> str:
        """
        格式化Delta订单流分析为可读的字符串
        
        Args:
            delta: Delta分析数据
            
        Returns:
            格式化的Delta分析文本
        """
        if not delta or delta.get('status') != 'ok':
            return "⚠️ Delta数据不足（成交记录少于50笔）或获取失败"
        
        delta_5m = delta.get('delta_5m', 0)
        delta_15m = delta.get('delta_15m', 0)
        delta_1h = delta.get('delta_1h', 0)
        cvd = delta.get('cvd', 0)
        cvd_trend = delta.get('cvd_trend', 'neutral')
        buy_vol = delta.get('buy_volume', 0)
        sell_vol = delta.get('sell_volume', 0)
        buy_sell_ratio = delta.get('buy_sell_ratio', 1)
        delta_divergence = delta.get('delta_divergence', False)
        signal = delta.get('signal', 'neutral')
        confidence = delta.get('confidence', 0)
        
        # 信号emoji
        signal_emoji = {
            'strong_buy': '🟢🟢',
            'buy': '🟢',
            'neutral': '⚪',
            'sell': '🔴',
            'strong_sell': '🔴🔴'
        }.get(signal, '⚪')
        
        # CVD趋势emoji
        cvd_emoji = {
            'bullish': '📈',
            'bearish': '📉',
            'neutral': '➡️'
        }.get(cvd_trend, '➡️')
        
        result = f"""
- **Delta信号**: {signal_emoji} {signal.upper()} (置信度: {confidence*100:.0f}%)
- **多周期Delta** (买入量 - 卖出量):
  * 5分钟: {delta_5m:+.2f} {"✅ 买压占优" if delta_5m > 0 else "⚠️ 卖压占优" if delta_5m < 0 else "➡️ 平衡"} (短期，SMC 5m OB确认)
  * 15分钟: {delta_15m:+.2f} {"✅ 买压占优" if delta_15m > 0 else "⚠️ 卖压占优" if delta_15m < 0 else "➡️ 平衡"} (中期，SMC 15m OB确认)
  * 1小时: {delta_1h:+.2f} {"✅ 买压占优" if delta_1h > 0 else "⚠️ 卖压占优" if delta_1h < 0 else "➡️ 平衡"} (长期，SMC 1h结构确认)
- **CVD累积**: {cvd_emoji} {cvd:+.2f} (趋势: {cvd_trend.upper()})
- **买卖成交量**: 买={buy_vol:.2f} vs 卖={sell_vol:.2f} (比率: {buy_sell_ratio:.2f})
- **Delta背离**: {"🚨 是 - 短期(5m)与长期(1h)方向相反，可能反转" if delta_divergence else "✅ 否"}

**🎯 Delta分析要点**:
1. 三周期Delta同向 = 强势确认（5m/15m/1h都>0做多，都<0做空）
2. CVD持续上升 + 价格上涨 = 真实买盘支撑，趋势健康（做多）
3. CVD持续下降 + 价格下跌 = 真实卖盘压力，趋势健康（做空）
4. Delta背离(5m vs 1h) = 警告信号（短期与长期方向不一致，可能反转）
5. 买卖比 > 1.5 或 < 0.67 = 极端情绪（谨慎对待，可能过度）
6. 1h Delta确认 = 最强信号（与1h SMC结构完美匹配）
"""
        
        return result.strip()
    
    def _format_futures_data(self, futures: Dict[str, Any]) -> str:
        """
        格式化期货市场数据为可读的字符串
        """
        if not futures or all(v == 0 or v == 'unknown' for v in futures.values()):
            return "暂无期货市场数据"
        
        funding_rate = futures.get('funding_rate', 0)
        funding_pct = futures.get('funding_rate_pct', 0)
        funding_signal = futures.get('funding_signal', 'unknown')
        funding_advice = futures.get('funding_advice', '')
        
        oi_value = futures.get('open_interest_value', 0)
        oi_millions = futures.get('oi_value_millions', 0)
        
        long_liq = futures.get('long_liquidations', 0)
        short_liq = futures.get('short_liquidations', 0)
        liq_ratio = futures.get('liquidation_ratio', 1.0)
        liq_signal = futures.get('liquidation_signal', 'normal')
        liq_advice = futures.get('liquidation_advice', '')
        dominant_side = futures.get('dominant_liquidation_side', 'neutral')
        
        # 资金费率分析emoji
        if funding_signal == 'overheated_long':
            fr_emoji = "🔴"
        elif funding_signal == 'overheated_short':
            fr_emoji = "🟢"
        else:
            fr_emoji = "⚪"
        
        # 清算分析emoji
        if liq_signal == 'long_cascade':
            liq_emoji = "🔻"
        elif liq_signal == 'short_cascade':
            liq_emoji = "🚀"
        else:
            liq_emoji = "⚪"
        
        text = f"""
**资金费率分析** {fr_emoji}
- 当前费率: {funding_pct:.4f}% (每8小时)
- 年化费率: {funding_pct * 3 * 365:.2f}%
- 信号: {funding_signal}
- 解读: {funding_advice}
  
**持仓量 (Open Interest)** 📊
- 总持仓量: {oi_millions:.1f}M USD
- 解读: {"市场活跃，关注度高" if oi_millions > 100 else "市场较冷清，谨慎判断"}

**清算数据 (近1小时)** {liq_emoji}
- 多单爆仓: ${long_liq/1e6:.2f}M
- 空单爆仓: ${short_liq/1e6:.2f}M
- 爆仓比率: {liq_ratio:.2f} (多/空)
- 主导方向: {dominant_side}
- 解读: {liq_advice}

**综合市场情绪判断**
"""
        
        # 综合判断
        if funding_signal == 'overheated_long' and liq_signal == 'long_cascade':
            text += "⚠️ 多头严重过热且正在连环爆仓，强烈看跌信号！建议做空或平多仓。\n"
        elif funding_signal == 'overheated_short' and liq_signal == 'short_cascade':
            text += "✅ 空头严重过热且正在连环爆仓，强烈看涨信号！建议做多或平空仓。\n"
        elif funding_signal == 'overheated_long':
            text += "⚠️ 多头过热，警惕回调风险。可考虑轻仓或等待调整。\n"
        elif funding_signal == 'overheated_short':
            text += "✅ 空头过热，可能反弹。可考虑逢低做多。\n"
        elif liq_signal == 'long_cascade':
            text += "⚠️ 多单持续爆仓，价格可能继续下跌。谨慎做多。\n"
        elif liq_signal == 'short_cascade':
            text += "✅ 空单持续爆仓，价格可能继续上涨。可考虑追多。\n"
        else:
            text += "⚪ 期货市场情绪中性，需结合其他指标判断。\n"
        
        return text.strip()
    
    def _safe_float(self, value, default: float = 0.0) -> float:
        """
        安全地将值转换为浮点数
        
        Args:
            value: 要转换的值（可能是数字、字典或None）
            default: 默认值
            
        Returns:
            浮点数
        """
        try:
            if value is None:
                return default
            if isinstance(value, (int, float)):
                return float(value)
            if isinstance(value, dict):
                # 如果是字典，尝试获取常见的键
                for key in ['value', 'current', 'close']:
                    if key in value:
                        return float(value[key])
                return default
            return float(value)
        except (ValueError, TypeError):
            return default
    
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 🔥🔥🔥 V5-V7 增量优化：智能评分系统
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    def _calculate_v5_opening_score(
        self,
        strategy_type: str,
        market_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        🔥 V5：计算开仓条件综合评分（策略自适应）
        
        根据不同策略计算其关注的维度评分：
        - smc_hybrid (中线): 6维度，阈值55分
        - smc_trend (短线): 5维度，阈值50分
        - smc_ranging (区间): 5维度，阈值70分
        
        Returns:
            {
                'long_score': 0-100,
                'short_score': 0-100,
                'long_details': {...},
                'short_details': {...}
            }
        """
        if strategy_type == 'smc_hybrid':
            return self._calculate_hybrid_opening_score(market_data)
        elif strategy_type == 'smc_trend':
            return self._calculate_trend_opening_score(market_data)
        elif strategy_type == 'smc_ranging':
            return self._calculate_ranging_opening_score(market_data)
        else:
            # 未知策略，返回默认
            return {
                'long_score': 0,
                'short_score': 0,
                'long_details': {},
                'short_details': {}
            }
    
    def _calculate_hybrid_opening_score(self, market_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        🔥 V5：SMC Hybrid策略开仓评分（6维度）
        🔥 Phase 3：动态权重系统
        🔥🔥🔥 方案D：情境化评分（Context-Aware Scoring）
        
        调用V5V7Scoring模块计算评分，根据微观状态动态调整权重
        """
        from src.v5_v7_scoring import V5V7Scoring
        
        # 提取数据
        indicators = market_data.get('indicators', {})  # 🐛 修复：字段名是'indicators'，不是'technical_indicators'
        smc = market_data.get('smc_analysis', {})  # 🐛 修复：字段名是'smc_analysis'，不是'smart_money'
        delta = market_data.get('delta_analysis', {})
        orderbook = market_data.get('orderbook', {})
        futures = market_data.get('futures', {})
        multi_tf = market_data.get('multi_timeframe', {})  # 🐛 修复：字段名是'multi_timeframe'，不是'multi_timeframe_klines'
        
        # 🔥🔥🔥 方案D：识别市场状态（情境化评分）
        if V5V7Scoring.ENABLE_CONTEXT_AWARE_SCORING:
            klines_4h = multi_tf.get('4h', [])
            klines_1d = multi_tf.get('1d', [])
            market_regime_info = V5V7Scoring.identify_market_regime(klines_4h, klines_1d)
            market_regime = market_regime_info['regime']
            
            # 根据市场状态获取情境化权重
            weights = V5V7Scoring.get_context_aware_weights(market_regime, 'smc_hybrid')
            
            logger.info(f"🔥 情境化评分启用: {market_regime_info['description']}")
        else:
            # 🔥 Phase 3：获取微观状态和动态权重（旧逻辑）
            market_state_info = market_data.get('market_state', {})
            micro_state = market_state_info.get('micro_state', 'unknown')
            
            # 根据微观状态获取动态权重
            weights = DynamicWeightingSystem.get_v5_weights('smc_hybrid', micro_state)
        
        # 初始化评分
        long_score = 0
        short_score = 0
        long_details = {}
        short_details = {}
        
        # 计算各维度评分并应用动态权重
        # 🔥 方案2：传入strategy参数（smc_hybrid中期交易，6h-3d持仓）
        # 🔥 协同：传入SMC结构用于验证和增强
        smc_structures = smc.get('structures', {}) if smc else {}
        trend_score = V5V7Scoring.score_multi_timeframe_trend_hybrid(
            multi_tf, indicators, strategy='smc_hybrid', smc_structures=smc_structures
        )
        long_score += trend_score['long'] * weights.get('趋势对齐', 0.12)
        short_score += trend_score['short'] * weights.get('趋势对齐', 0.12)
        long_details['趋势对齐'] = f"{trend_score['long']:.0f}/100*{weights.get('趋势对齐', 0)*100:.0f}% ({trend_score['long_reason']})"
        short_details['趋势对齐'] = f"{trend_score['short']:.0f}/100*{weights.get('趋势对齐', 0)*100:.0f}% ({trend_score['short_reason']})"
        
        adx_score = V5V7Scoring.score_adx_strength(indicators)
        long_score += adx_score['score'] * weights.get('ADX强度', 0.30)
        short_score += adx_score['score'] * weights.get('ADX强度', 0.30)
        long_details['ADX强度'] = f"{adx_score['score']:.0f}/100*{weights.get('ADX强度', 0)*100:.0f}% ({adx_score['reason']})"
        short_details['ADX强度'] = f"{adx_score['score']:.0f}/100*{weights.get('ADX强度', 0)*100:.0f}% ({adx_score['reason']})"
        
        smc_score = V5V7Scoring.score_smc_structure(smc)
        long_score += smc_score['long'] * weights.get('SMC结构', 0.25)
        short_score += smc_score['short'] * weights.get('SMC结构', 0.25)
        long_details['SMC结构'] = f"{smc_score['long']:.0f}/100*{weights.get('SMC结构', 0)*100:.0f}% ({smc_score['long_reason']})"
        short_details['SMC结构'] = f"{smc_score['short']:.0f}/100*{weights.get('SMC结构', 0)*100:.0f}% ({smc_score['short_reason']})"
        
        # 🔥🔥🔥 方案D：情境化Delta解读
        if V5V7Scoring.ENABLE_CONTEXT_AWARE_SCORING and 'market_regime' in locals():
            delta_score = V5V7Scoring.score_delta_flow_context_aware(delta, market_regime, market_regime_info)
        else:
            delta_score = V5V7Scoring.score_delta_flow(delta)
        
        long_score += delta_score['long'] * weights.get('Delta订单流', 0.20)
        short_score += delta_score['short'] * weights.get('Delta订单流', 0.20)
        long_details['Delta订单流'] = f"{delta_score['long']:.0f}/100*{weights.get('Delta订单流', 0)*100:.0f}% ({delta_score['long_reason']})"
        short_details['Delta订单流'] = f"{delta_score['short']:.0f}/100*{weights.get('Delta订单流', 0)*100:.0f}% ({delta_score['short_reason']})"
        
        ob_score = V5V7Scoring.score_orderbook_pressure(orderbook)
        long_score += ob_score['long'] * weights.get('订单簿', 0.10)  # 🔥 方案A修复3: 0.07 → 0.10
        short_score += ob_score['short'] * weights.get('订单簿', 0.10)  # 🔥 方案A修复3: 0.07 → 0.10
        long_details['订单簿'] = f"{ob_score['long']:.0f}/100*{weights.get('订单簿', 0)*100:.0f}% ({ob_score['long_reason']})"
        short_details['订单簿'] = f"{ob_score['short']:.0f}/100*{weights.get('订单簿', 0)*100:.0f}% ({ob_score['short_reason']})"
        
        futures_score = V5V7Scoring.score_futures_sentiment(futures)
        long_score += futures_score['long'] * weights.get('期货市场', 0.03)
        short_score += futures_score['short'] * weights.get('期货市场', 0.03)
        long_details['期货市场'] = f"{futures_score['long']:.0f}/100*{weights.get('期货市场', 0)*100:.0f}% ({futures_score['long_reason']})"
        short_details['期货市场'] = f"{futures_score['short']:.0f}/100*{weights.get('期货市场', 0)*100:.0f}% ({futures_score['short_reason']})"
        
        # 🔥 在details中添加状态和权重信息
        if V5V7Scoring.ENABLE_CONTEXT_AWARE_SCORING and 'market_regime' in locals():
            weight_info = f"市场状态:{market_regime_info['description']}"
            long_details['_meta'] = weight_info
            short_details['_meta'] = weight_info
            
            # 🔥🔥🔥 应用全局分数提升系数
            long_score = min(100, long_score * V5V7Scoring.V5_SCORE_BOOST)
            short_score = min(100, short_score * V5V7Scoring.V5_SCORE_BOOST)
            
            return {
                'long_score': long_score,
                'short_score': short_score,
                'long_details': long_details,
                'short_details': short_details,
                'market_regime': market_regime,  # 🔥 方案D新增
                'market_regime_info': market_regime_info,  # 🔥 方案D新增
                'weights_used': weights  # 🔥 Phase 3新增
            }
        else:
            weight_info = f"微观状态:{micro_state}"
            long_details['_meta'] = weight_info
            short_details['_meta'] = weight_info
            
            # 🔥🔥🔥 应用全局分数提升系数
            long_score = min(100, long_score * V5V7Scoring.V5_SCORE_BOOST)
            short_score = min(100, short_score * V5V7Scoring.V5_SCORE_BOOST)
            
            return {
                'long_score': long_score,
                'short_score': short_score,
                'long_details': long_details,
                'short_details': short_details,
                'micro_state': micro_state,  # 🔥 Phase 3新增
                'weights_used': weights  # 🔥 Phase 3新增
            }
    
    def _calculate_trend_opening_score(self, market_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        🔥 V5：SMC Trend策略开仓评分（5维度）
        
        关注周期：5m/15m/1h（短线快速）
        维度权重：
        1. Delta订单流 (30%)
        2. 订单簿 (25%)
        3. SMC结构 (20%)
        4. 多周期趋势 (15%)
        5. 期货市场 (10%)
        """
        indicators = market_data.get('indicators', {})  # 🐛 修复：字段名是'indicators'，不是'technical_indicators'
        smc = market_data.get('smc_analysis', {})  # 🐛 修复：字段名是'smc_analysis'，不是'smart_money'
        delta = market_data.get('delta_analysis', {})
        orderbook = market_data.get('orderbook', {})
        futures = market_data.get('futures', {})
        multi_tf = market_data.get('multi_timeframe', {})  # 🐛 修复：字段名是'multi_timeframe'，不是'multi_timeframe_klines'
        
        long_score = 0
        short_score = 0
        long_details = {}
        short_details = {}
        
        # Delta订单流 (30%)
        delta_score = V5V7Scoring.score_delta_flow(delta)
        long_score += delta_score['long'] * 0.30
        short_score += delta_score['short'] * 0.30
        long_details['Delta订单流'] = f"{delta_score['long']:.0f}/100 ({delta_score['long_reason']})"
        short_details['Delta订单流'] = f"{delta_score['short']:.0f}/100 ({delta_score['short_reason']})"
        
        # 订单簿 (25%)
        ob_score = V5V7Scoring.score_orderbook_pressure(orderbook)
        long_score += ob_score['long'] * 0.25
        short_score += ob_score['short'] * 0.25
        long_details['订单簿'] = f"{ob_score['long']:.0f}/100 ({ob_score['long_reason']})"
        short_details['订单簿'] = f"{ob_score['short']:.0f}/100 ({ob_score['short_reason']})"
        
        # SMC结构 (20%)
        smc_score = V5V7Scoring.score_smc_structure(smc)
        long_score += smc_score['long'] * 0.20
        short_score += smc_score['short'] * 0.20
        long_details['SMC结构'] = f"{smc_score['long']:.0f}/100 ({smc_score['long_reason']})"
        short_details['SMC结构'] = f"{smc_score['short']:.0f}/100 ({smc_score['short_reason']})"
        
        # 多周期趋势 (15%) - 简化版，只看15m/1h
        # 🔥 方案2：传入strategy参数（smc_trend日内交易，1-4h持仓）
        # 🔥 协同：传入SMC结构用于验证和增强
        smc_structures = smc.get('structures', {}) if smc else {}
        trend_score = V5V7Scoring.score_multi_timeframe_trend_hybrid(
            multi_tf, indicators, strategy='smc_trend', smc_structures=smc_structures
        )
        long_score += trend_score['long'] * 0.15
        short_score += trend_score['short'] * 0.15
        long_details['趋势对齐'] = f"{trend_score['long']:.0f}/100 ({trend_score['long_reason']})"
        short_details['趋势对齐'] = f"{trend_score['short']:.0f}/100 ({trend_score['short_reason']})"
        
        # 期货市场 (10%)
        futures_score = V5V7Scoring.score_futures_sentiment(futures)
        long_score += futures_score['long'] * 0.10
        short_score += futures_score['short'] * 0.10
        long_details['期货市场'] = f"{futures_score['long']:.0f}/100 ({futures_score['long_reason']})"
        short_details['期货市场'] = f"{futures_score['short']:.0f}/100 ({futures_score['short_reason']})"
        
        # 🔥🔥🔥 应用全局分数提升系数
        long_score = min(100, long_score * V5V7Scoring.V5_SCORE_BOOST)
        short_score = min(100, short_score * V5V7Scoring.V5_SCORE_BOOST)
        
        return {
            'long_score': long_score,
            'short_score': short_score,
            'long_details': long_details,
            'short_details': short_details
        }
    
    def _calculate_ranging_opening_score(self, market_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        🔥 V5：SMC Ranging策略开仓评分（5维度）
        
        关注：价格必须在区间边界
        维度权重：
        1. 价格位置 (40%) - 必须在边界
        2. SMC结构 (25%)
        3. Delta订单流 (15%)
        4. 订单簿 (15%)
        5. 期货市场 (5%)
        """
        indicators = market_data.get('indicators', {})  # 🐛 修复：字段名是'indicators'
        smc = market_data.get('smc_analysis', {})  # 🐛 修复：字段名是'smc_analysis'
        delta = market_data.get('delta_analysis', {})
        orderbook = market_data.get('orderbook', {})
        futures = market_data.get('futures', {})
        price_data = market_data.get('price', {})
        
        long_score = 0
        short_score = 0
        long_details = {}
        short_details = {}
        
        # 价格位置 (40%) - 简化：使用OB边界作为区间
        order_blocks = smc.get('order_blocks', [])
        current_price = price_data.get('current', 0)
        
        # 简化评分：如果有OB，评分高；否则低
        if order_blocks and current_price > 0:
            bullish_obs = [ob for ob in order_blocks if ob.get('type') == 'bullish']
            bearish_obs = [ob for ob in order_blocks if ob.get('type') == 'bearish']
            
            if bullish_obs:
                nearest_bull_ob = min(bullish_obs, key=lambda x: abs(x.get('low', 0) - current_price))
                distance_to_support = abs(current_price - nearest_bull_ob.get('low', 0)) / current_price * 100
                long_price_score = max(0, 100 - distance_to_support * 20)  # 距离越近分数越高
            else:
                long_price_score = 30
            
            if bearish_obs:
                nearest_bear_ob = min(bearish_obs, key=lambda x: abs(x.get('high', 0) - current_price))
                distance_to_resistance = abs(current_price - nearest_bear_ob.get('high', 0)) / current_price * 100
                short_price_score = max(0, 100 - distance_to_resistance * 20)
            else:
                short_price_score = 30
        else:
            long_price_score = 30
            short_price_score = 30
        
        long_score += long_price_score * 0.40
        short_score += short_price_score * 0.40
        long_details['价格位置'] = f"{long_price_score:.0f}/100"
        short_details['价格位置'] = f"{short_price_score:.0f}/100"
        
        # SMC结构 (25%)
        smc_score = V5V7Scoring.score_smc_structure(smc)
        long_score += smc_score['long'] * 0.25
        short_score += smc_score['short'] * 0.25
        long_details['SMC结构'] = f"{smc_score['long']:.0f}/100 ({smc_score['long_reason']})"
        short_details['SMC结构'] = f"{smc_score['short']:.0f}/100 ({smc_score['short_reason']})"
        
        # Delta订单流 (15%)
        delta_score = V5V7Scoring.score_delta_flow(delta)
        long_score += delta_score['long'] * 0.15
        short_score += delta_score['short'] * 0.15
        long_details['Delta订单流'] = f"{delta_score['long']:.0f}/100 ({delta_score['long_reason']})"
        short_details['Delta订单流'] = f"{delta_score['short']:.0f}/100 ({delta_score['short_reason']})"
        
        # 订单簿 (15%)
        ob_score = V5V7Scoring.score_orderbook_pressure(orderbook)
        long_score += ob_score['long'] * 0.15
        short_score += ob_score['short'] * 0.15
        long_details['订单簿'] = f"{ob_score['long']:.0f}/100 ({ob_score['long_reason']})"
        short_details['订单簿'] = f"{ob_score['short']:.0f}/100 ({ob_score['short_reason']})"
        
        # 期货市场 (5%)
        futures_score = V5V7Scoring.score_futures_sentiment(futures)
        long_score += futures_score['long'] * 0.05
        short_score += futures_score['short'] * 0.05
        long_details['期货市场'] = f"{futures_score['long']:.0f}/100 ({futures_score['long_reason']})"
        short_details['期货市场'] = f"{futures_score['short']:.0f}/100 ({futures_score['short_reason']})"
        
        # 🔥🔥🔥 应用全局分数提升系数
        long_score = min(100, long_score * V5V7Scoring.V5_SCORE_BOOST)
        short_score = min(100, short_score * V5V7Scoring.V5_SCORE_BOOST)
        
        return {
            'long_score': long_score,
            'short_score': short_score,
            'long_details': long_details,
            'short_details': short_details
        }
    
    def _load_previous_review(self) -> Optional[Dict[str, Any]]:
        """
        读取上一次的持仓审视建议（AI记忆）
        
        Returns:
            上一次的建议，如果不存在则返回None
        """
        memory_file = "data/ai_memory_portfolio_review.json"
        try:
            if os.path.exists(memory_file):
                with open(memory_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    # 检查是否是最近5分钟内的建议
                    timestamp = datetime.fromisoformat(data.get('timestamp', ''))
                    age_minutes = (datetime.now() - timestamp).total_seconds() / 60
                    if age_minutes < 5:  # 只参考5分钟内的建议
                        logger.info(f"📝 AI记忆加载成功（{age_minutes:.1f}分钟前）")
                        return data
                    else:
                        logger.info(f"⏰ AI记忆已过期（{age_minutes:.1f}分钟前），将重新评估")
                        return None
            return None
        except Exception as e:
            logger.debug(f"无法加载AI记忆: {e}")
            return None
    
    def _save_current_review(self, review_data: Dict[str, Any]):
        """
        保存本次持仓审视建议到记忆文件
        
        Args:
            review_data: 本次AI生成的建议
        """
        memory_file = "data/ai_memory_portfolio_review.json"
        try:
            memory_data = {
                'timestamp': datetime.now().isoformat(),
                'review': review_data
            }
            with open(memory_file, 'w', encoding='utf-8') as f:
                json.dump(memory_data, f, ensure_ascii=False, indent=2, default=str)
            logger.debug("💾 AI记忆已保存")
        except Exception as e:
            logger.warning(f"保存AI记忆失败: {e}")
    
    def _build_scalping_prompt(self, symbol: str, market_data: Dict[str, Any]) -> str:
        """构建超短线分析提示词"""
        # 获取多时间周期K线数据
        klines_1m = market_data.get('klines_1m')
        klines_5m = market_data.get('klines_5m')
        klines_15m = market_data.get('klines_15m')
        
        # 计算超短期指标
        indicators = market_data.get('indicators', {})
        
        # 安全提取价格数据（可能是字典或数字）
        price_data = market_data.get('price', {})
        if isinstance(price_data, dict):
            price = self._safe_float(price_data.get('current', 0))
            change_24h = self._safe_float(price_data.get('change_24h', 0))
            volume_24h = self._safe_float(price_data.get('volume_24h', 0))
        else:
            price = self._safe_float(price_data)
            change_24h = self._safe_float(market_data.get('change_24h', 0))
            volume_24h = self._safe_float(market_data.get('volume_24h', 0))
        
        # 构建提示词
        prompt = f"""
# 超短线交易分析 (Scalping Analysis)

## 币种信息
- **Symbol**: {symbol}
- **Current Price**: ${price:.8f} (完整精度)
- **24h Change**: {change_24h*100:.2f}%
- **24h Volume**: ${volume_24h:,.0f}

## 多时间周期K线数据

### 1分钟K线 (最近100根 = 1.7小时)
{self._format_klines_for_prompt(klines_1m, limit=10) if klines_1m is not None and len(klines_1m) > 0 else 'No 1m data'}

### 5分钟K线 (最近100根 = 8.3小时)
{self._format_klines_for_prompt(klines_5m, limit=10) if klines_5m is not None and len(klines_5m) > 0 else 'No 5m data'}

### 15分钟K线 (最近60根 = 15小时)
{self._format_klines_for_prompt(klines_15m, limit=10) if klines_15m is not None and len(klines_15m) > 0 else 'No 15m data'}

## 技术指标 (基于15分钟)
- RSI: {self._safe_float(indicators.get('rsi'), 50):.2f}
- MACD: {self._safe_float(indicators.get('macd'), 0):.2f}
- MACD Signal: {self._safe_float(indicators.get('macd_signal'), 0):.2f}
- MACD Histogram: {self._safe_float(indicators.get('macd_hist'), 0):.2f}
- Bollinger Upper: ${self._safe_float(indicators.get('bb_upper'), 0):.2f}
- Bollinger Middle: ${self._safe_float(indicators.get('bb_middle'), 0):.2f}
- Bollinger Lower: ${self._safe_float(indicators.get('bb_lower'), 0):.2f}
- EMA9: ${self._safe_float(indicators.get('ema9'), 0):.2f}
- EMA21: ${self._safe_float(indicators.get('ema21'), 0):.2f}
- Volume Ratio: {self._safe_float(indicators.get('volume_ratio'), 1):.2f}
- ATR: ${self._safe_float(indicators.get('atr'), 0):.2f}

## 🔥 期货市场数据（实时市场情绪）
{self._format_futures_data(market_data.get('futures', {}))}

## 超短线交易要求

### 时间周期
- **目标持仓时间**: 20分钟 - 6小时
- **主要周期**: 15分钟K线（趋势判断）
- **入场周期**: 5分钟K线（时机确认）
- **精确入场**: 1分钟K线（精确点位）

### 止盈止损要求
- **止盈目标**: 0.3% - 3%（超短线快速获利）
- **止损设置**: 0.2% - 1.5%（极紧止损）
- **风险收益比**: 至少 1:1.5

### 仓位和杠杆
- **仓位大小**: 10-40%（根据信号强度动态调整）
  - 强信号（多周期共振）: 30-40%
  - 中等信号（部分确认）: 20-30%
  - 弱信号（试探性）: 10-20%
  
- **杠杆倍数**: 3x-8x（超短线适中杠杆）
  - BTC/ETH: 5x-8x
  - 其他币种: 3x-5x

### 超短线入场信号
1. **多时间周期对齐** (必须!)
   - 15分钟: 趋势方向
   - 5分钟: 趋势加速
   - 1分钟: 突破确认
   
2. **动量指标**
   - RSI在40-60之间（避免极端）
   - MACD快线突破慢线
   - 成交量放大（>1.5倍平均）

3. **价格行为**
   - 突破关键阻力/支撑
   - 形成明确的短期趋势
   - 回调后再次启动

### 避免交易的情况
- 多个时间周期方向不一致
- 成交量萎缩
- 价格在布林带中轨震荡
- RSI超买超卖（>70或<30）
- 重大新闻发布前后

## 决策输出格式 (JSON)

请以JSON格式输出你的决策：

```json
{{
  "action": "long/short/hold",
  "entry_price": 当前价格的完整精度（保留6-8位小数，不要四舍五入！）,
  "stop_loss": 止损价格（完整精度，紧止损0.2-1.5%）,
  "take_profit": 止盈价格（完整精度，0.3-3%）,
  "position_size": 0.1-0.4（10-40%）,
  "leverage": 3-8倍（根据币种和波动率）,
  "confidence": 0.0-1.0,
  "reasoning": "【必须包含以下维度】\n    1️⃣ 多时间周期：1m/5m/15m趋势是否对齐？\n    2️⃣ 期货市场：资金费率(X.XX%)和持仓量($XXM)显示的市场情绪\n    3️⃣ 技术指标：RSI/MACD/成交量等关键信号\n    4️⃣ 入场逻辑：为什么现在是好的入场时机？\n    5️⃣ 风险控制：预期持仓时间和退出计划"
}}
```

## 重要提示
- **所有价格（entry_price, stop_loss, take_profit）必须使用完整精度，不要四舍五入！**
⚠️ **你拥有完全的自主判断权**
- 不要受固定规则限制
- 根据实际市场情况灵活决策
- 超短线交易要快进快出，不要贪婪
- 当没有明确的多周期共振时，果断选择hold
- 超短线最重要的是**风控**，不是盈利多少

现在请分析并给出你的超短线交易决策。
"""
        
        return prompt
    
    def _format_klines_for_prompt(self, klines, limit: int = 10) -> str:
        """
        将K线数据格式化为提示词文本
        
        Args:
            klines: K线数据（DataFrame或list）
            limit: 显示最近N根K线
            
        Returns:
            格式化的文本
        """
        try:
            if klines is None or len(klines) == 0:
                return "No data available"
            
            # 将DataFrame转为list
            if hasattr(klines, 'values'):
                klines_list = klines.values.tolist()
            else:
                klines_list = klines
            
            # 只取最近limit根
            recent_klines = klines_list[-limit:] if len(klines_list) > limit else klines_list
            
            # 格式化输出
            output = f"Last {len(recent_klines)} candles (Open, High, Low, Close, Volume):\n"
            for i, kline in enumerate(recent_klines, 1):
                # kline格式: [timestamp, open, high, low, close, volume]
                if len(kline) >= 6:
                    output += f"{i}. O:${kline[1]:,.2f} H:${kline[2]:,.2f} L:${kline[3]:,.2f} C:${kline[4]:,.2f} V:{kline[5]:,.0f}\n"
            
            return output
            
        except Exception as e:
            logger.error(f"Error formatting klines: {e}")
            return "Error formatting kline data"
    
    def get_decision_stats(self) -> Dict[str, Any]:
        """
        获取决策统计信息
        
        Returns:
            统计信息字典
        """
        if not self.decision_history:
            return {
                'total_decisions': 0,
                'long_count': 0,
                'short_count': 0,
                'hold_count': 0,
                'avg_confidence': 0,
                'high_confidence_ratio': 0
            }
        
        total = len(self.decision_history)
        long_count = sum(1 for d in self.decision_history if d.action == 'long')
        short_count = sum(1 for d in self.decision_history if d.action == 'short')
        hold_count = sum(1 for d in self.decision_history if d.action == 'hold')
        
        confidences = [d.confidence for d in self.decision_history]
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0
        
        high_confidence_count = sum(1 for c in confidences if c >= 0.7)
        high_confidence_ratio = high_confidence_count / total if total > 0 else 0
        
        return {
            'total_decisions': total,
            'long_count': long_count,
            'short_count': short_count,
            'hold_count': hold_count,
            'avg_confidence': avg_confidence,
            'high_confidence_ratio': high_confidence_ratio,
            'action_distribution': {
                'long': long_count / total if total > 0 else 0,
                'short': short_count / total if total > 0 else 0,
                'hold': hold_count / total if total > 0 else 0
            }
        }
    
    async def generate_portfolio_review(
        self, 
        portfolio_stats: Dict[str, Any], 
                                         market_data_dict: Dict[str, Dict[str, Any]],
        market_context: Dict[str, Any] = None,
        technical_analysis: Dict[str, Dict[str, Any]] = None,
        orderbook_analysis: Dict[str, Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        生成AI的账户审视报告和操作建议（带记忆功能、大盘数据、其他agent分析）
        
        Args:
            portfolio_stats: 账户统计数据（来自position_manager.calculate_portfolio_stats）
            market_data_dict: 所有币种的市场数据 {symbol: market_data}
            market_context: 大盘数据（可选）
            technical_analysis: TechnicalAnalystAgent 的分析结果（可选）
            orderbook_analysis: OrderBookAnalystAgent 的分析结果（可选）
        
        Returns:
            AI生成的持仓分析和操作建议（JSON格式）
        """
        try:
            # 📝 读取上一次的持仓建议（AI记忆）
            previous_review = self._load_previous_review()
            
            # 构建提示词（包含记忆、大盘数据和其他Agent分析）
            prompt = self._build_portfolio_review_prompt(
                portfolio_stats, market_data_dict, previous_review, market_context,
                technical_analysis, orderbook_analysis
            )
            
            # 调用AI生成报告
            response = await self._call_ai(prompt)
            
            # 解析JSON响应
            try:
                # 尝试直接解析JSON
                review_data = json.loads(response)
                logger.info("AI portfolio review generated successfully")
                
                # 💾 保存本次建议到记忆文件
                self._save_current_review(review_data)
                
                return review_data
            except json.JSONDecodeError as e:
                # 如果AI返回的不是纯JSON，尝试提取JSON部分
                logger.warning("AI response is not pure JSON, trying to extract...")
                logger.error(f"JSON decode error: {e}")
                
                # 尝试从markdown代码块中提取
                import re
                json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', response, re.DOTALL)
                if json_match:
                    try:
                        cleaned_json = self._fix_json_errors(json_match.group(1))
                        review_data = json.loads(cleaned_json)
                        logger.info("✅ Successfully extracted and fixed JSON from markdown block")
                        self._save_current_review(review_data)
                        return review_data
                    except Exception as fix_error:
                        logger.error(f"Failed to fix JSON from markdown: {fix_error}")
                
                # 尝试直接提取{}之间的内容
                json_match = re.search(r'\{.*\}', response, re.DOTALL)
                if json_match:
                    try:
                        cleaned_json = self._fix_json_errors(json_match.group(0))
                        review_data = json.loads(cleaned_json)
                        logger.info("✅ Successfully extracted and fixed JSON from raw text")
                        self._save_current_review(review_data)
                        return review_data
                    except Exception as fix_error:
                        logger.error(f"Failed to fix JSON from raw text: {fix_error}")
                        # 打印前500个字符用于调试
                        logger.error(f"Raw JSON preview (first 500 chars): {json_match.group(0)[:500]}")
                
                # 如果都失败了，返回错误格式
                logger.error(f"Failed to parse AI response as JSON")
                logger.error(f"Response preview (first 300 chars): {response[:300]}")
                return {
                    "summary": "AI响应格式错误",
                    "positions_analysis": [],
                    "overall_recommendation": "请重新生成分析",
                    "error": "JSON parsing failed"
                }
            
        except Exception as e:
            logger.error(f"Failed to generate portfolio review: {e}")
            return {
                "summary": f"生成审视报告失败: {str(e)}",
                "positions_analysis": [],
                "overall_recommendation": "系统错误",
                "error": str(e)
            }
    
    def _calculate_holding_time(self, open_time):
        """计算持仓时间"""
        if not open_time:
            return "未知"
        
        try:
            from datetime import datetime
            if isinstance(open_time, str):
                open_dt = datetime.fromisoformat(open_time.replace('Z', '+00:00'))
            else:
                open_dt = open_time
            
            now = datetime.now(open_dt.tzinfo) if open_dt.tzinfo else datetime.now()
            duration = now - open_dt
            
            hours = duration.total_seconds() / 3600
            if hours < 1:
                return f"{int(duration.total_seconds() / 60)}分钟"
            elif hours < 24:
                return f"{hours:.1f}小时"
            else:
                return f"{int(hours / 24)}天{int(hours % 24)}小时"
        except:
            return "未知"
    
    def _fix_json_errors(self, json_str: str) -> str:
        """
        自动修复AI返回的JSON中的常见错误
        
        Args:
            json_str: 原始JSON字符串
            
        Returns:
            修复后的JSON字符串
        """
        import re
        
        # 1. 移除注释（AI有时会添加 // 注释）
        json_str = re.sub(r'//.*?\n', '\n', json_str)
        
        # 2. 修复trailing comma（对象/数组最后一个元素后的多余逗号）
        json_str = re.sub(r',(\s*[}\]])', r'\1', json_str)
        
        # 🔥 新增：修复缺少开头引号的字段名（如 confidence": 0.7 -> "confidence": 0.7）
        # 匹配没有开头引号但有结尾引号的字段名
        json_str = re.sub(r'([,{]\s*)([a-zA-Z_][a-zA-Z0-9_]*)"(\s*:)', r'\1"\2"\3', json_str)
        # 处理字符串开头就缺少引号的情况
        json_str = re.sub(r'^(\s*)([a-zA-Z_][a-zA-Z0-9_]*)"(\s*:)', r'\1"\2"\3', json_str)
        
        # 3. 标准化字符串值中的空格（将多个连续空格替换为单个空格）
        # 这个必须在处理换行符之前做，因为AI经常在reasoning字段中使用不规范的空格
        def normalize_spaces_in_strings(match):
            # match.group(0) 是完整的 "key": "value"
            # match.group(1) 是 key
            # match.group(2) 是 value
            key = match.group(1)
            value = match.group(2)
            # 将多个空格替换为单个空格，但保留中文字符间的空格
            value_normalized = re.sub(r' {2,}', ' ', value)
            return f'"{key}": "{value_normalized}"'
        
        # 匹配 "key": "value" 格式并标准化空格
        json_str = re.sub(r'"([^"]+)":\s*"([^"]*)"', normalize_spaces_in_strings, json_str)
        
        # 4. 修复缺少逗号的问题（字符串/数字后直接跟引号，没有逗号）
        # 例如：  "key1": "value1" "key2": "value2" -> "key1": "value1", "key2": "value2"
        json_str = re.sub(r'"\s*\n\s*"', '",\n"', json_str)
        json_str = re.sub(r'([}\]])\s*\n\s*"', r'\1,\n"', json_str)
        json_str = re.sub(r'(\d)\s*\n\s*"', r'\1,\n"', json_str)
        
        # 5. 修复多余的逗号（双逗号）
        json_str = re.sub(r',\s*,', ',', json_str)
        
        # 6. 移除换行符（AI有时会在字符串值中包含换行符，导致JSON无效）
        # 但要保留结构性的换行
        # 先标记字符串内的换行符
        def replace_newlines_in_strings(match):
            return match.group(0).replace('\n', ' ').replace('\r', ' ')
        
        # 匹配引号内的内容并替换换行符为空格
        json_str = re.sub(r'"([^"]*)"', replace_newlines_in_strings, json_str)
        
        # 7. 🔥 修复reasoning字段中的重复文字（如"上涨  涨" -> "上涨"）
        def fix_repeated_chars(match):
            content = match.group(0)
            # 匹配中文字符重复的情况（中间可能有空格）
            content = re.sub(r'([\u4e00-\u9fff])\s+\1', r'\1', content)
            return content
        
        json_str = re.sub(r'"reasoning":\s*"[^"]*"', fix_repeated_chars, json_str)
        
        # 8. 🔥 修复reasoning_points数组中被截断的元素（新格式）
        # 处理数组元素没有正确闭合引号的情况
        def fix_reasoning_points_array(match):
            content = match.group(0)
            lines = content.split('\n')
            fixed_lines = []
            
            for line in lines:
                # 如果这一行包含emoji但没有闭合引号（末尾不是 ", 或 " ）
                if re.search(r'[1-7]️⃣', line):
                    stripped = line.rstrip()
                    # 检查是否正确闭合
                    if not (stripped.endswith('",') or stripped.endswith('"') or stripped.endswith(']')):
                        # 没有闭合，补上引号和逗号
                        if not stripped.endswith('"'):
                            line = stripped + '",'
                        elif not stripped.endswith(',') and not line.strip().endswith(']'):
                            line = stripped + ','
                fixed_lines.append(line)
            
            return '\n'.join(fixed_lines)
        
        # 匹配reasoning_points数组
        json_str = re.sub(r'"reasoning_points":\s*\[[\s\S]*?\]', fix_reasoning_points_array, json_str)
        
        # 9. 🔥 确保reasoning字段正确闭合（旧格式兼容）
        def ensure_reasoning_closed(match):
            content = match.group(0)
            if not content.rstrip().endswith('"'):
                if '7️⃣' in content:
                    last_emoji_pos = content.rfind('7️⃣')
                    end_pos = min(last_emoji_pos + 100, len(content))
                    content = content[:end_pos].rstrip() + '"'
            return content
        
        json_str = re.sub(r'"reasoning":\s*"[^"]*(?:7️⃣[^"]*)?', ensure_reasoning_closed, json_str)
        
        # 10. 移除控制字符和非打印字符
        json_str = re.sub(r'[\x00-\x08\x0b-\x0c\x0e-\x1f\x7f-\x9f]', '', json_str)
        
        return json_str
    
    def _identify_position_type(self, position: Dict[str, Any]) -> Dict[str, str]:
        """
        识别持仓类型（短线/常规）
        
        🔥 优先检查trading_strategy字段！
        
        Args:
            position: 持仓信息
            
        Returns:
            包含type、description、is_short_term的字典
        """
        try:
            # 🔥🔥🔥 优先级1：检查trading_strategy字段（最准确）
            trading_strategy = position.get('trading_strategy', '')
            
            # 短线策略：以short_term或scalping开头
            if trading_strategy.startswith('short_term') or trading_strategy.startswith('scalping'):
                return {
                    'type': '短线策略',
                    'timeframes': '5m/15m/1h',
                    'description': '30分钟-4小时短波段，Rayner Teo风格持仓管理',
                    'is_short_term': True,  # 🔥 标记为短线
                    'use_v6_scoring': False  # 🔥 不使用V6评分
                }
            
            # 常规SMC策略
            elif trading_strategy in ['smc_hybrid', 'smc_trend', 'smc_ranging']:
                return {
                    'type': 'SMC策略',
                    'timeframes': '15m/1h/4h',
                    'description': 'Smart Money Concepts波段交易',
                    'is_short_term': False,
                    'use_v6_scoring': True  # 🔥 使用V6评分
                }
            
            # 🔥 优先级2：如果没有strategy字段，根据止盈目标判断（兼容旧持仓）
            entry_price = position.get('entry_price', 0)
            take_profit = position.get('take_profit', 0)
            stop_loss = position.get('stop_loss', 0)
            
            if entry_price > 0:
                profit_target = abs(take_profit - entry_price) / entry_price
                risk_target = abs(entry_price - stop_loss) / entry_price
            else:
                profit_target = 0
                risk_target = 0
            
            # 根据止盈判断
            if profit_target < 0.035:  # <3.5%（短线范围）
                return {
                    'type': '短线',
                    'timeframes': '15m/1h/4h',
                    'description': '日内波段',
                    'is_short_term': False,  # 未明确标记，视为常规
                    'use_v6_scoring': True
                }
            elif profit_target < 0.15:  # 3.5-15%
                return {
                    'type': '中线',
                    'timeframes': '4h/1d',
                    'description': '波段操作',
                    'is_short_term': False,
                    'use_v6_scoring': True
                }
            else:  # >15%
                return {
                    'type': '长线',
                    'timeframes': '1d/1w',
                    'description': '战略布局',
                    'is_short_term': False,
                    'use_v6_scoring': True
                }
                
        except Exception as e:
            logger.warning(f"Failed to identify position type: {e}")
            return {
                'type': '未知',
                'timeframes': '15m/1h/4h',
                'description': '默认中短期策略',
                'is_short_term': False,
                'use_v6_scoring': True
            }
    
    def _analyze_liquidity(self, orderbook: Dict[str, Any], current_price: float) -> Dict[str, Any]:
        """
        分析订单簿流动性
        
        Args:
            orderbook: 订单簿数据
            current_price: 当前价格
            
        Returns:
            流动性分析结果
        """
        try:
            # 🔥 调试日志：检查订单簿数据
            logger.debug(f"📊 订单簿数据检查: keys={list(orderbook.keys()) if orderbook else 'None'}")
            
            if not orderbook or 'bids' not in orderbook or 'asks' not in orderbook:
                logger.warning(f"⚠️ 订单簿数据不足: orderbook={'None' if not orderbook else 'empty bids/asks'}")
                return {
                    'status': '数据不足',
                    'buy_pressure': 50,
                    'sell_pressure': 50,
                    'imbalance': 0,
                    'liquidity_rating': 'unknown'
                }
            
            bids = orderbook.get('bids', [])
            asks = orderbook.get('asks', [])
            
            if not bids or not asks:
                logger.warning(f"⚠️ 订单簿bids/asks为空: bids_len={len(bids)}, asks_len={len(asks)}")
                return {
                    'status': '数据不足',
                    'buy_pressure': 50,
                    'sell_pressure': 50,
                    'imbalance': 0,
                    'liquidity_rating': 'unknown'
                }
            
            # 🔥 优先使用预计算的多档位数据（来自data_collector）
            bid_volume_50 = orderbook.get('bid_volume_50', 0)
            ask_volume_50 = orderbook.get('ask_volume_50', 0)
            
            logger.debug(f"📊 预计算数据: bid_volume_50={bid_volume_50}, ask_volume_50={ask_volume_50}")
            
            # 如果没有预计算数据，手动计算（兼容性）
            if bid_volume_50 == 0 and ask_volume_50 == 0:
                logger.debug(f"📊 手动计算订单簿数据... bids_len={len(bids)}, asks_len={len(asks)}")
                bid_volume_50 = sum(float(bid[1]) for bid in bids[:50] if len(bid) >= 2)
                ask_volume_50 = sum(float(ask[1]) for ask in asks[:50] if len(ask) >= 2)
                logger.info(f"📊 手动计算结果: bid_volume_50={bid_volume_50:.2f}, ask_volume_50={ask_volume_50:.2f}")
            
            total_volume = bid_volume_50 + ask_volume_50
            
            # 计算买卖压力（百分比）- 基于50档深度
            buy_pressure = (bid_volume_50 / total_volume * 100) if total_volume > 0 else 50
            sell_pressure = (ask_volume_50 / total_volume * 100) if total_volume > 0 else 50
            
            # 计算失衡度 (-100 to +100, 正数表示买盘强)
            imbalance = buy_pressure - sell_pressure
            
            # 🔥 识别大额订单（分析前100档，更全面）
            bid_volume_100 = orderbook.get('bid_volume_100', bid_volume_50)
            ask_volume_100 = orderbook.get('ask_volume_100', ask_volume_50)
            
            avg_bid = bid_volume_100 / min(len(bids), 100) if bids else 0
            avg_ask = ask_volume_100 / min(len(asks), 100) if asks else 0
            
            # 在前100档中寻找大额订单（超过平均的5倍）
            large_bids = [bid for bid in bids[:100] if len(bid) >= 2 and float(bid[1]) > avg_bid * 5]
            large_asks = [ask for ask in asks[:100] if len(ask) >= 2 and float(ask[1]) > avg_ask * 5]
            
            # 计算支撑/阻力位（大额订单位置）
            support_levels = [float(bid[0]) for bid in large_bids][:3] if large_bids else []
            resistance_levels = [float(ask[0]) for ask in large_asks][:3] if large_asks else []
            
            # 计算最近支撑/阻力距离
            nearest_support_dist = min([abs(current_price - s) / current_price * 100 for s in support_levels]) if support_levels else 999
            nearest_resistance_dist = min([abs(r - current_price) / current_price * 100 for r in resistance_levels]) if resistance_levels else 999
            
            # 流动性评级
            if imbalance > 20:
                liquidity_rating = '强买盘'
            elif imbalance > 10:
                liquidity_rating = '买盘占优'
            elif imbalance < -20:
                liquidity_rating = '强卖盘'
            elif imbalance < -10:
                liquidity_rating = '卖盘占优'
            else:
                liquidity_rating = '平衡'
            
            # 🔥 新增：各档位流动性深度信息
            depth_info = {
                'depth_10': {
                    'bid': orderbook.get('bid_volume_10', 0),
                    'ask': orderbook.get('ask_volume_10', 0)
                },
                'depth_50': {
                    'bid': bid_volume_50,
                    'ask': ask_volume_50
                },
                'depth_100': {
                    'bid': bid_volume_100,
                    'ask': ask_volume_100
                },
                'total_depth': orderbook.get('total_depth', len(bids) + len(asks))
            }
            
            return {
                'status': 'ok',
                'buy_pressure': round(buy_pressure, 1),
                'sell_pressure': round(sell_pressure, 1),
                'imbalance': round(imbalance, 1),
                'liquidity_rating': liquidity_rating,
                'large_bid_count': len(large_bids),
                'large_ask_count': len(large_asks),
                'support_levels': support_levels,
                'resistance_levels': resistance_levels,
                'nearest_support_dist': round(nearest_support_dist, 2),
                'nearest_resistance_dist': round(nearest_resistance_dist, 2),
                'depth_info': depth_info  # 🔥 新增：多档位深度数据
            }
            
        except Exception as e:
            logger.warning(f"Liquidity analysis failed: {e}")
            return {
                'status': 'error',
                'buy_pressure': 50,
                'sell_pressure': 50,
                'imbalance': 0,
                'liquidity_rating': 'unknown'
            }
    
    def _analyze_smart_money(self, klines: List, current_price: float, entry_price: float, side: str) -> Dict[str, Any]:
        """
        Smart Money Concepts分析
        
        Args:
            klines: K线数据
            current_price: 当前价格
            entry_price: 入场价格
            side: 方向 (LONG/SHORT)
            
        Returns:
            Smart Money分析结果
        """
        try:
            # 处理DataFrame或空数据
            if klines is None:
                return {
                    'status': '数据不足',
                    'order_blocks': [],
                    'liquidity_sweep': False,
                    'fair_value_gap': None,
                    'market_structure': 'unknown'
                }
            
            # 转换DataFrame为list
            if hasattr(klines, 'values'):  # DataFrame
                klines = klines.values.tolist()
            
            if len(klines) < 20:
                return {
                    'status': '数据不足',
                    'order_blocks': [],
                    'liquidity_sweep': False,
                    'fair_value_gap': None,
                    'market_structure': 'unknown'
                }
            
            # 提取价格数据
            highs = [float(k[2] if isinstance(k, (list, tuple)) else k) for k in klines]
            lows = [float(k[3] if isinstance(k, (list, tuple)) else k) for k in klines]
            closes = [float(k[4] if isinstance(k, (list, tuple)) else k) for k in klines]
            volumes = [float(k[5] if isinstance(k, (list, tuple)) else k) for k in klines] if len(klines[0]) > 5 else [0] * len(klines)
            
            # 1. 识别订单块（Order Blocks）- 高量突破区域
            order_blocks = []
            avg_volume = sum(volumes) / len(volumes) if volumes else 0
            
            for i in range(len(klines) - 5, max(len(klines) - 20, 0), -1):
                if volumes[i] > avg_volume * 2:  # 大量K线
                    ob_type = 'bullish' if closes[i] > closes[i-1] else 'bearish'
                    ob_price = (highs[i] + lows[i]) / 2
                    distance = abs(current_price - ob_price) / current_price * 100
                    
                    if distance < 5:  # 仅关注5%以内的订单块
                        order_blocks.append({
                            'type': ob_type,
                            'price': round(ob_price, 2),
                            'distance': round(distance, 2),
                            'strength': 'strong' if volumes[i] > avg_volume * 3 else 'medium'
                        })
            
            # 2. 检测流动性扫荡（Liquidity Sweep）
            # 价格是否突破了近期高点/低点后回撤
            liquidity_sweep = False
            recent_high = max(highs[-10:])
            recent_low = min(lows[-10:])
            
            if len(highs) >= 15:
                # 看是否突破后快速回撤
                if highs[-1] > recent_high * 1.005 and closes[-1] < highs[-1] * 0.995:
                    liquidity_sweep = True  # 上方流动性被扫荡
                elif lows[-1] < recent_low * 0.995 and closes[-1] > lows[-1] * 1.005:
                    liquidity_sweep = True  # 下方流动性被扫荡
            
            # 3. 公允价值缺口（Fair Value Gap）
            fair_value_gap = None
            for i in range(len(klines) - 3, max(len(klines) - 10, 2), -1):
                # 检测3根K线之间的缺口
                gap_up = lows[i+1] > highs[i-1]  # 上跳缺口
                gap_down = highs[i+1] < lows[i-1]  # 下跌缺口
                
                if gap_up:
                    gap_price = (lows[i+1] + highs[i-1]) / 2
                    distance = abs(current_price - gap_price) / current_price * 100
                    if distance < 3:
                        fair_value_gap = {
                            'type': 'bullish',
                            'price': round(gap_price, 2),
                            'distance': round(distance, 2)
                        }
                        break
                elif gap_down:
                    gap_price = (highs[i+1] + lows[i-1]) / 2
                    distance = abs(current_price - gap_price) / current_price * 100
                    if distance < 3:
                        fair_value_gap = {
                            'type': 'bearish',
                            'price': round(gap_price, 2),
                            'distance': round(distance, 2)
                        }
                        break
            
            # 4. 市场结构分析（Market Structure）
            # 简单的高低点分析
            structure_highs = []
            structure_lows = []
            
            for i in range(5, len(highs) - 5):
                if highs[i] == max(highs[i-5:i+5]):
                    structure_highs.append(highs[i])
                if lows[i] == min(lows[i-5:i+5]):
                    structure_lows.append(lows[i])
            
            # 判断结构（上升/下降）
            if len(structure_highs) >= 2 and len(structure_lows) >= 2:
                if structure_highs[-1] > structure_highs[-2] and structure_lows[-1] > structure_lows[-2]:
                    market_structure = '上升结构（HH/HL）'
                elif structure_highs[-1] < structure_highs[-2] and structure_lows[-1] < structure_lows[-2]:
                    market_structure = '下降结构（LH/LL）'
                else:
                    market_structure = '震荡结构'
            else:
                market_structure = '结构不明'
            
            # 综合判断：持仓是否与Smart Money一致
            alignment = 'neutral'
            if side == 'LONG':
                if market_structure == '上升结构（HH/HL）' and (not order_blocks or order_blocks[0]['type'] == 'bullish'):
                    alignment = 'aligned'  # 与聪明钱一致
                elif market_structure == '下降结构（LH/LL）':
                    alignment = 'against'  # 逆势
            else:  # SHORT
                if market_structure == '下降结构（LH/LL）' and (not order_blocks or order_blocks[0]['type'] == 'bearish'):
                    alignment = 'aligned'
                elif market_structure == '上升结构（HH/HL）':
                    alignment = 'against'
            
            return {
                'status': 'ok',
                'order_blocks': order_blocks[:3],  # 最多返回3个
                'liquidity_sweep': liquidity_sweep,
                'fair_value_gap': fair_value_gap,
                'market_structure': market_structure,
                'alignment': alignment
            }
            
        except Exception as e:
            logger.warning(f"Smart Money analysis failed: {e}")
            return {
                'status': 'error',
                'order_blocks': [],
                'liquidity_sweep': False,
                'fair_value_gap': None,
                'market_structure': 'unknown',
                'alignment': 'neutral'
            }
    
    def _analyze_multi_timeframe_trend(self, klines_dict: Dict[str, List]) -> Dict[str, Any]:
        """
        分析多时间周期趋势
        
        Args:
            klines_dict: 多时间周期K线数据 {'15m': [...], '1h': [...], '4h': [...]}
            
        Returns:
            趋势分析结果
        """
        try:
            trends = {}
            
            for tf_name, klines in klines_dict.items():
                # 处理DataFrame或空数据
                if klines is None:
                    trends[tf_name] = {'direction': 'unknown', 'strength': 0}
                    continue
                
                # 转换DataFrame为list
                if hasattr(klines, 'values'):  # DataFrame
                    klines = klines.values.tolist()
                
                if len(klines) < 2:
                    trends[tf_name] = {'direction': 'unknown', 'strength': 0}
                    continue
                
                # 计算趋势方向（简单的价格变化）
                first_close = float(klines[0][4] if isinstance(klines[0], (list, tuple)) else klines[0])
                last_close = float(klines[-1][4] if isinstance(klines[-1], (list, tuple)) else klines[-1])
                
                price_change = (last_close - first_close) / first_close
                
                # 判断趋势方向和强度
                if price_change > 0.02:
                    direction = '强势上涨'
                    strength = min(abs(price_change) * 50, 1.0)
                elif price_change > 0.005:
                    direction = '上涨'
                    strength = min(abs(price_change) * 50, 1.0)
                elif price_change > -0.005:
                    direction = '横盘'
                    strength = 0.3
                elif price_change > -0.02:
                    direction = '下跌'
                    strength = min(abs(price_change) * 50, 1.0)
                else:
                    direction = '强势下跌'
                    strength = min(abs(price_change) * 50, 1.0)
                
                trends[tf_name] = {
                    'direction': direction,
                    'strength': strength,
                    'change_percent': price_change * 100
                }
            
            # 判断多周期一致性
            directions = [t['direction'] for t in trends.values()]
            if all('上涨' in d for d in directions):
                alignment = '✅ 多周期向上共振'
                alignment_score = 1.0
            elif all('下跌' in d for d in directions):
                alignment = '⚠️ 多周期向下共振'
                alignment_score = 1.0
            elif '上涨' in directions[0] if directions else False:
                alignment = '⚡ 短期上涨但长期未确认'
                alignment_score = 0.5
            elif '下跌' in directions[0] if directions else False:
                alignment = '⚡ 短期下跌但长期未确认'
                alignment_score = 0.5
            else:
                alignment = '❌ 多周期方向冲突'
                alignment_score = 0.3
            
            return {
                'trends': trends,
                'alignment': alignment,
                'alignment_score': alignment_score
            }
            
        except Exception as e:
            logger.warning(f"Failed to analyze multi-timeframe trend: {e}")
            return {
                'trends': {},
                'alignment': '数据不足',
                'alignment_score': 0.5
            }
    
    def _find_opening_signal(self, symbol: str, side: str, entry_price: float) -> Optional[Dict[str, Any]]:
        """
        查找该持仓对应的原始开仓信号
        
        Args:
            symbol: 交易对
            side: 方向
            entry_price: 入场价
            
        Returns:
            信号数据（如果找到）
        """
        try:
            import os
            import json
            from datetime import datetime, timedelta
            
            signals_dir = 'signals'
            if not os.path.exists(signals_dir):
                return None
            
            # 搜索最近30天的信号文件
            cutoff_date = datetime.now() - timedelta(days=30)
            matching_signals = []
            
            # 转换symbol格式用于匹配文件名
            symbol_clean = symbol.replace('/', '_').replace('-', '_')
            
            for filename in os.listdir(signals_dir):
                if not filename.endswith('.json'):
                    continue
                
                # 解析文件名: YYYYMMDD_HHMMSS_SYMBOL_direction.json
                # 例如: 20241102_143000_BTC_USDT_long.json
                parts = filename.replace('.json', '').split('_')
                if len(parts) < 3:
                    continue
                
                # 提取方向（最后一个部分）
                file_direction = parts[-1].upper()
                
                # 提取交易对（中间部分）
                # 可能是 BTC_USDT 或 SOL_USDT 等
                if len(parts) >= 4:
                    file_symbol_clean = '_'.join(parts[2:-1])
                else:
                    continue
                
                # 检查交易对和方向是否匹配
                if file_symbol_clean.upper() != symbol_clean.upper() or file_direction != side.upper():
                    continue
                
                # 读取信号文件
                filepath = os.path.join(signals_dir, filename)
                try:
                    with open(filepath, 'r', encoding='utf-8') as f:
                        signal_data = json.load(f)
                    
                    # 检查入场价是否接近
                    signal_entry = signal_data.get('decision', {}).get('entry_price', 0)
                    if signal_entry and abs(signal_entry - entry_price) / entry_price < 0.05:  # 5%误差
                        matching_signals.append((filename, signal_data))
                except Exception as read_error:
                    logger.debug(f"Failed to read signal file {filename}: {read_error}")
                    continue
            
            # 返回最新的匹配信号
            if matching_signals:
                matching_signals.sort(reverse=True)  # 按文件名（时间）降序
                logger.info(f"✅ 找到原始开仓信号: {matching_signals[0][0]}")
                return matching_signals[0][1]
            
            logger.warning(f"⚠️ 未找到 {symbol} {side} 的原始开仓信号（入场价: ${entry_price:.2f}）")
            return None
            
        except Exception as e:
            logger.warning(f"Failed to find opening signal for {symbol}: {e}")
            return None
    
    def _build_portfolio_review_prompt(self, portfolio_stats: Dict[str, Any], 
                                        market_data_dict: Dict[str, Dict[str, Any]],
                                        previous_review: Optional[Dict[str, Any]] = None,
                                        market_context: Optional[Dict[str, Any]] = None,
                                        technical_analysis: Optional[Dict[str, Dict[str, Any]]] = None,
                                        orderbook_analysis: Optional[Dict[str, Dict[str, Any]]] = None) -> str:
        """构建账户审视提示词 - 专注于持仓管理和操作建议（带AI记忆+大盘数据+其他Agent分析）"""
        
        # 账户总览
        total_return_pct = portfolio_stats.get('total_return_percent', 0)
        available_cash = portfolio_stats.get('available_cash', 0)
        total_value = portfolio_stats.get('total_value', 0)
        unrealized_pnl = portfolio_stats.get('unrealized_pnl', 0)
        
        # 持仓列表
        positions = portfolio_stats.get('positions', [])
        
        # 构建每个持仓的详细信息
        positions_text = ""
        if positions:
            positions_text = "\n## 当前持仓详情（需要你逐个分析并给出操作建议）\n\n"
            for i, pos in enumerate(positions, 1):
                symbol = pos['symbol']
                side = pos['side']
                entry_price = pos['entry_price']
                current_price = pos['current_price']
                leverage = pos['leverage']
                pnl_percent = pos['unrealized_pnl_percent'] * 100  # 🔥 转换为百分数（0.06 -> 6.0）
                pnl_amount = pos['unrealized_pnl']
                stop_loss = pos['stop_loss']
                take_profit = pos['take_profit']
                dist_to_sl = pos['distance_to_stop_loss'] * 100  # 🔥 转换为百分数
                dist_to_tp = pos['distance_to_take_profit'] * 100  # 🔥 转换为百分数
                
                # 🆕 识别持仓类型
                pos_type_info = self._identify_position_type(pos)
                
                # 🆕 查找原始开仓信号
                opening_signal = self._find_opening_signal(symbol, side, entry_price)
                original_reasoning = ""
                if opening_signal:
                    original_reasoning = opening_signal.get('decision', {}).get('reasoning', '')
                
                # 获取该币种的市场数据
                market_data = market_data_dict.get(symbol, {})
                tech = market_data.get('technical', {})
                advanced = tech.get('advanced', {}) if isinstance(tech, dict) else {}
                price_data = market_data.get('price', {})
                # 🔥 显式转换为float，避免f-string错误
                change_24h_pos = float(price_data.get('change_24h', 0)) if price_data.get('change_24h') is not None else 0.0
                
                # 🆕 多时间周期趋势分析
                klines_data = market_data.get('multi_timeframe', {})
                trend_analysis = self._analyze_multi_timeframe_trend(klines_data)
                
                # 🆕 流动性分析
                orderbook = market_data.get('orderbook', {})
                liquidity_analysis = self._analyze_liquidity(orderbook, current_price)
                
                # 🆕 Smart Money Concepts分析
                # 使用4h K线进行Smart Money分析
                klines_4h = klines_data.get('4h', klines_data.get('1h', []))
                smart_money = self._analyze_smart_money(klines_4h, current_price, entry_price, side)
                
                # 🔥🔥🔥 V6持仓管理评分化（只用于常规策略，短线策略不需要）
                v6_scoring_text = ""
                
                # 🔥 检查是否应该使用V6评分（短线策略不使用）
                if not pos_type_info.get('use_v6_scoring', True):
                    # 短线策略：使用简化的监控
                    v6_scoring_text = f"""
**🔥 短线持仓监控（Rayner Teo风格）**
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
短线策略无需V6评分，重点监控：
  1. 🔄 Trailing Stop：盈利≥0.8%自动激活（Chandelier Exit + Structure Trailing）
  2. 🔄 反转退出：检测opposite PA、Break of Structure、Momentum Shift
  3. ⏰ 时间止损：根据策略类型（突破/趋势/区间）设定时限
  4. 📊 分批止盈：TP1/TP2/TP3 + 阶梯移动止损
  5. 💰 动态仓位：Fixed Fractional风险恒定

**监控重点**：
  • 是否出现opposite pin bar或engulfing？ → 立即平仓
  • 是否跌破/突破最近Swing点？ → 立即平仓  
  • Delta是否大幅转向（>5000反向）？ → 保护利润平仓
  • 是否达到时间止损条件？ → 释放资金
  • 盈利是否≥0.8%？ → 检查Trailing Stop是否激活
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

"""
                else:
                    # 常规策略：使用V6评分
                    try:
                        # 1. 获取原始开仓评分
                        original_score = 55  # 默认阈值
                        strategy_type = 'smc_hybrid'  # 默认策略
                        
                        # 尝试从strategy_details中读取
                        strategy_details = pos.get('strategy_details', {})
                        if strategy_details and isinstance(strategy_details, dict):
                            strategy_type = strategy_details.get('strategy_type', 'smc_hybrid')
                            original_score = strategy_details.get('opening_score', 55)
                        else:
                            # 如果没有strategy_details，尝试从opening_signal读取
                            if opening_signal:
                                decision_data = opening_signal.get('decision', {})
                                strategy_type = decision_data.get('trading_strategy', 'smc_hybrid')
                                # 如果没有明确的opening_score，假设刚好达到阈值
                                if strategy_type == 'smc_hybrid':
                                    original_score = 55
                                elif strategy_type == 'smc_trend':
                                    original_score = 50
                                elif strategy_type == 'smc_ranging':
                                    original_score = 70
                        
                        # 2. 重新计算当前的V5开仓条件评分
                        current_scores = self._calculate_v5_opening_score(strategy_type, market_data)
                        side_lower = side.lower()
                        current_score = current_scores['long_score'] if side_lower == 'long' else current_scores['short_score']
                        current_details = current_scores['long_details'] if side_lower == 'long' else current_scores['short_details']
                        
                        # 3. 计算评分变化
                        score_change = current_score - original_score
                        
                        # 4. 构建V6评分对比文本
                        v6_scoring_text = f"\n**🔥🔥🔥 V6持仓管理评分（{symbol} {side.upper()} - 信号有效性验证）**\n"
                        v6_scoring_text += f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                        v6_scoring_text += f"**原始开仓评分**: {original_score:.1f}/100 (开仓时)\n"
                        v6_scoring_text += f"**当前重新评分**: {current_score:.1f}/100 (现在)\n"
                        v6_scoring_text += f"**评分变化**: {score_change:+.1f}分\n\n"
                        
                        # 5. 根据评分变化给出警告级别
                        if score_change < -15:
                            v6_scoring_text += "🚨 **信号失效警告**: 评分下降>15分，原始信号可能已失效！强烈建议减仓50%或全平。\n\n"
                            v6_scoring_text += "**评分下降原因分析（当前各维度得分）**:\n"
                        elif score_change < -5:
                            v6_scoring_text += "⚠️ **信号减弱警告**: 评分下降5-15分，保持高度警惕，密切关注但可继续持有。\n\n"
                            v6_scoring_text += "**评分变化分析（当前各维度得分）**:\n"
                        elif score_change > 5:
                            v6_scoring_text += "✅ **信号增强**: 评分上升>5分，原始信号更加强劲，坚定持有甚至可考虑加仓。\n\n"
                            v6_scoring_text += "**评分增强原因（当前各维度得分）**:\n"
                        else:
                            v6_scoring_text += "✅ **信号稳定**: 评分变化在±5分范围内，原始信号保持有效，坚定持有。\n\n"
                            v6_scoring_text += "**当前各维度评分明细**:\n"
                        
                        # 6. 展示当前评分明细
                        for k, v in current_details.items():
                            v6_scoring_text += f"  • {k}: {v}\n"
                        
                        v6_scoring_text += f"\n**策略特定周期关注重点（{strategy_type}）**:\n"
                        if strategy_type == 'smc_hybrid':
                            v6_scoring_text += "  • SMC Hybrid → 重点关注1h/4h趋势是否延续，忽略5m短期反弹\n"
                            v6_scoring_text += "  • 核心：ADX是否仍>30？1h/4h结构是否破坏？\n"
                        elif strategy_type == 'smc_trend':
                            v6_scoring_text += "  • SMC Trend → 重点关注15m/5m短周期Delta和订单簿\n"
                            v6_scoring_text += "  • 核心：Delta是否转向？OB是否被破坏？\n"
                        elif strategy_type == 'smc_ranging':
                            v6_scoring_text += "  • SMC Ranging → 重点关注价格是否仍在区间内\n"
                            v6_scoring_text += "  • 核心：价格是否突破区间？OB是否失效？\n"
                        
                        v6_scoring_text += f"\n**AI判断原则（V6持仓管理核心）**:\n"
                        v6_scoring_text += f"  • 评分下降 > 15分 → 🚨 强烈建议减仓50%或全平（信号失效）\n"
                        v6_scoring_text += f"  • 评分下降 5-15分 → ⚠️ 警惕，密切关注，但可继续持有\n"
                        v6_scoring_text += f"  • 评分变化 ±5分内 → ✅ 坚定持有，信号稳定\n"
                        v6_scoring_text += f"  • 评分上升 > 5分 → ✅ 坚定持有，甚至考虑加仓\n"
                        v6_scoring_text += f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                    
                    except Exception as e:
                        logger.warning(f"V6持仓管理评分计算失败 ({symbol}): {e}")
                        v6_scoring_text = f"\n**⚠️ V6持仓管理评分（评分计算失败）**\n"
                        v6_scoring_text += f"评分系统暂时不可用，请基于技术指标和市场数据进行传统分析。\n"
                        v6_scoring_text += f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                
                # 计算当前是盈利还是亏损
                profit_status = "✅ 盈利中" if pnl_percent > 0 else "❌ 亏损中" if pnl_percent < 0 else "⚖️ 盈亏平衡"
                
                # 构建多时间周期趋势文本（包含1d和1w长周期）
                trend_text = ""
                if trend_analysis['trends']:
                    trend_text = "\n**📊 多时间周期趋势分析（重要！）:**\n"
                    
                    # 短周期趋势
                    short_term_periods = ['15m', '1h', '4h']
                    short_trends = {k: v for k, v in trend_analysis['trends'].items() if k in short_term_periods}
                    if short_trends:
                        trend_text += "**短期趋势（超短线-短线）：**\n"
                        for tf, trend_data in short_trends.items():
                            trend_text += f"- {tf}: {trend_data['direction']} ({trend_data['change_percent']:+.2f}%)\n"
                    
                    # 🆕 长周期趋势
                    long_term_periods = ['1d', '1w']
                    long_trends = {k: v for k, v in trend_analysis['trends'].items() if k in long_term_periods}
                    if long_trends:
                        trend_text += "**🔥 长期趋势（中长线-重要！）：**\n"
                        for tf, trend_data in long_trends.items():
                            trend_text += f"- {tf}: {trend_data['direction']} ({trend_data['change_percent']:+.2f}%)\n"
                    
                    trend_text += f"- 周期一致性: {trend_analysis.get('alignment', '数据不足')}\n"
                
                # 构建流动性分析文本
                liq_text = ""
                if liquidity_analysis['status'] == 'ok':
                    liq_text = f"\n**💧 订单簿流动性分析:**\n"
                    liq_text += f"- 买盘压力: {liquidity_analysis['buy_pressure']:.1f}% / 卖盘压力: {liquidity_analysis['sell_pressure']:.1f}%\n"
                    liq_text += f"- 失衡度: {liquidity_analysis['imbalance']:+.1f} ({liquidity_analysis['liquidity_rating']})\n"
                    liq_text += f"- 大额买单: {liquidity_analysis['large_bid_count']}笔 / 大额卖单: {liquidity_analysis['large_ask_count']}笔\n"
                    if liquidity_analysis['nearest_support_dist'] < 10:
                        liq_text += f"- ⚠️ 最近支撑位距离: {liquidity_analysis['nearest_support_dist']:.2f}%\n"
                    if liquidity_analysis['nearest_resistance_dist'] < 10:
                        liq_text += f"- ⚠️ 最近阻力位距离: {liquidity_analysis['nearest_resistance_dist']:.2f}%\n"
                
                # 构建Smart Money分析文本
                smc_text = ""
                if smart_money.get('status') == 'ok':
                    smc_text = f"\n**🧠 Smart Money Concepts分析（高级策略）:**\n"
                    smc_text += f"- 市场结构: {smart_money.get('market_structure', 'unknown')}\n"
                    alignment_value = smart_money.get('alignment', 'neutral')
                    smc_text += f"- 持仓对齐: {alignment_value} "
                    if alignment_value == 'aligned':
                        smc_text += "✅ (与聪明钱一致)\n"
                    elif alignment_value == 'against':
                        smc_text += "⚠️ (逆势交易，风险高)\n"
                    else:
                        smc_text += "➖ (中性)\n"
                    
                    if smart_money['liquidity_sweep']:
                        smc_text += f"- ⚡ 流动性扫荡: 是 (可能是假突破)\n"
                    
                    if smart_money['order_blocks']:
                        smc_text += f"- 订单块:\n"
                        for ob in smart_money['order_blocks']:
                            smc_text += f"  · {ob['type']} @ ${ob['price']:,.2f} (距离{ob['distance']:.2f}%, 强度{ob['strength']})\n"
                    
                    if smart_money['fair_value_gap']:
                        fvg = smart_money['fair_value_gap']
                        smc_text += f"- 公允价值缺口({fvg['type']}): ${fvg['price']:,.2f} (距离{fvg['distance']:.2f}%)\n"
                
                # 🆕 构建相关性分析文本
                corr_text = ""
                correlation_data = market_data.get('correlation', {})
                if correlation_data.get('status') == 'ok':
                    corr = correlation_data.get('average_correlation', 0)
                    beta = correlation_data.get('average_beta', 0)
                    interpretation = correlation_data.get('overall_interpretation', 'unknown')
                    
                    # 获取大盘趋势（用于生成建议）
                    btc_trend = 'neutral'
                    if market_context:
                        btc_change = market_context.get('btc_trend', {}).get('change_24h', 0)
                        if btc_change > 0.03:
                            btc_trend = 'bullish'
                        elif btc_change < -0.03:
                            btc_trend = 'bearish'
                    
                    # 生成交易建议（已禁用 - correlation_analyzer已删除）
                    # from src.correlation_analyzer import CorrelationAnalyzer
                    # trade_advice = CorrelationAnalyzer.interpret_for_trading(
                    #     correlation_data, btc_trend, side
                    # )
                    trade_advice = "相关性分析已禁用"
                    
                    corr_text = f"\n**🔗 与BTC相关性分析（判断大盘影响）:**\n"
                    corr_text += f"- 相关系数: {corr:.2f} ({interpretation})\n"
                    corr_text += f"- Beta系数: {beta:.2f} ({'波动性高于BTC' if abs(beta) > 1 else '波动性低于BTC'})\n"
                    # corr_text += f"- 💡 交易建议: {trade_advice}\n"
                elif correlation_data.get('overall_interpretation') == 'self':
                    corr_text = "\n**🔗 与BTC相关性分析:**\n- 本身就是BTC，相关性=1.0\n"
                
                # 构建原始信号文本
                signal_text = ""
                original_strategy = "未知"
                if opening_signal:
                    decision_data = opening_signal.get('decision', {})
                    original_strategy = decision_data.get('strategy_used', '未知')
                    original_confidence = decision_data.get('confidence', 0)
                    
                    # 🔥 构建策略说明（支持ICT SMC策略）
                    strategy_map = {
                        # ICT SMC策略
                        'smc_trend': 'ICT SMC趋势策略 - Level 1-3分级检查，OB/FVG入场',
                        'smc_ranging': 'ICT SMC区间策略 - 区间边界+OB+流动性扫荡',
                        'smc_hybrid': 'ICT SMC混合策略 - 强趋势+SMC精确入场',
                        # 传统策略（兼容旧版本）
                        '趋势跟随': 'Trend Following - 顺势交易，多周期对齐',
                        '均值回归': 'Mean Reversion - 价格偏离均值后回归',
                        '突破交易': 'Breakout - 价格突破关键位后跟进',
                        '区间交易': 'Range Trading - 在支撑阻力间波段操作',
                        '日内': 'Intraday Trading - 日内波动交易',
                        '波段': 'Swing Trading - 中期波段交易'
                    }
                    strategy_desc = strategy_map.get(original_strategy, f'未知策略 - {original_strategy}')
                    
                    signal_text = f"\n**🎯 原始开仓策略信息:**\n"
                    signal_text += f"- 策略类型: {original_strategy} ({strategy_desc})\n"
                    signal_text += f"- 开仓置信度: {original_confidence*100:.0f}%\n"
                    
                    # 🔥 提取策略细节并构建详细说明
                    strategy_details = decision_data.get('strategy_details', {})
                    if strategy_details and isinstance(strategy_details, dict):
                        strategy_type = strategy_details.get('strategy_type', original_strategy)
                        
                        if strategy_type == 'smc_trend':
                            # SMC趋势策略细节
                            signal_text += f"\n**📋 开仓时的ICT SMC趋势策略检查:**\n"
                            signal_text += f"- Level 1评分: {strategy_details.get('level_1_score', '未知')}\n"
                            signal_text += f"- Level 2评分: {strategy_details.get('level_2_score', '未知')}\n"
                            signal_text += f"- Level 3评分: {strategy_details.get('level_3_score', '未知')}\n"
                            
                            level_1 = strategy_details.get('level_1_details', {})
                            if level_1:
                                signal_text += f"- Level 1核心条件:\n"
                                for key, value in level_1.items():
                                    signal_text += f"  · {value}\n"
                        
                        elif strategy_type == 'smc_ranging':
                            # SMC区间策略细节
                            signal_text += f"\n**📋 开仓时的ICT SMC区间策略检查:**\n"
                            signal_text += f"- 区间范围: ${strategy_details.get('range_low', 0):.2f} - ${strategy_details.get('range_high', 0):.2f}\n"
                            signal_text += f"- 区间宽度: {strategy_details.get('range_width_pct', 0):.1f}%\n"
                            signal_text += f"- 开仓位置: {strategy_details.get('price_position_pct', 0):.1f}%\n"
                            signal_text += f"- 评分: {strategy_details.get('final_score', '未知')}\n"
                        
                        elif strategy_type == 'smc_hybrid':
                            # SMC混合策略细节
                            signal_text += f"\n**📋 开仓时的ICT SMC混合策略检查:**\n"
                            signal_text += f"- 趋势强度: {strategy_details.get('trend_strength', '未知')}\n"
                            signal_text += f"- 多周期结构: {strategy_details.get('multi_timeframe_structure', '未知')}\n"
                            signal_text += f"- SMC入场: {strategy_details.get('smc_entry', '未知')}\n"
                            signal_text += f"- 综合评估: {strategy_details.get('summary', '未知')}\n"
                    
                if original_reasoning:
                        # 截取前250字符
                        reasoning_short = original_reasoning[:250] + "..." if len(original_reasoning) > 250 else original_reasoning
                        signal_text += f"\n- 开仓逻辑摘要: {reasoning_short}\n"
                else:
                    signal_text = "\n**🎯 原始开仓策略信息:**\n- ⚠️ 策略信息未找到（可能是旧版本持仓）\n"
                
                # 🆕 计算持仓时长
                time_held_hours = 0
                time_held_display = "未知"
                # 🔥 兼容两个字段名：open_time（新）和opened_at（旧）
                open_time = pos.get('open_time') or pos.get('opened_at', '')
                if open_time:
                    try:
                        if isinstance(open_time, str):
                            opened_time = datetime.fromisoformat(open_time.replace('Z', '+00:00'))
                        else:
                            opened_time = open_time
                        time_held_hours = (datetime.now() - opened_time.replace(tzinfo=None)).total_seconds() / 3600
                        
                        # 格式化显示
                        if time_held_hours < 1:
                            time_held_display = f"{int(time_held_hours * 60)}分钟"
                        elif time_held_hours < 24:
                            time_held_display = f"{time_held_hours:.1f}小时"
                        else:
                            days = int(time_held_hours / 24)
                            hours = int(time_held_hours % 24)
                            time_held_display = f"{days}天{hours}小时"
                    except Exception:
                        pass
                
                # 🆕 生成持仓时间评估建议（基于交易策略和预期时长）
                time_context = ""
                is_recent_position = False  # 标记是否为近期开仓
                
                # 🆕 获取交易策略和预期时长
                # 🔥 优先从持仓对象读取（保留短线策略标识），如果没有再从opening_signal读取
                trading_strategy = pos.get('trading_strategy', 'unknown')
                expected_duration = pos.get('expected_duration', '1d')
                
                # 如果持仓中没有策略信息，尝试从opening_signal获取
                if trading_strategy == 'unknown' and opening_signal:
                    decision_data = opening_signal.get('decision', {})
                    trading_strategy = decision_data.get('trading_strategy', 'unknown')
                    expected_duration = decision_data.get('expected_duration', '1d')
                
                # 🔥 2025-11-14：统一识别短线策略
                is_short_term_strategy = False
                if isinstance(trading_strategy, str):
                    trading_strategy_lower = trading_strategy.lower()
                    if any(keyword in trading_strategy_lower for keyword in ['short_term', 'scalping', '超短线', '日内', 'batch']):
                        is_short_term_strategy = True
                        logger.info(f"✅ {symbol} 识别为短线策略: {trading_strategy}")
                        logger.info(f"   🎯 将使用短线策略专用reasoning格式")
                    else:
                        logger.info(f"📊 {symbol} 识别为常规策略: {trading_strategy}")
                
                # 🔥 策略描述（必须在if块之外定义，避免变量不存在错误）
                strategy_context = {
                    # ICT SMC策略
                    'smc_trend': 'ICT SMC趋势策略 - 验证要点：①多周期结构是否仍对齐（1H/15M vs 1d/4h）②OB是否被破坏③是否仍在折价区（做多）/溢价区（做空）④流动性扫荡后的反转是否失效',
                    'smc_ranging': 'ICT SMC区间策略 - 验证要点：①区间是否被突破（价格突破并收盘在区间外）②OB是否失效（被强势突破）③流动性扫荡后是否回归区间④ADX是否上升（转为趋势市）',
                    'smc_hybrid': 'ICT SMC混合策略 - 验证要点：①ADX是否下降到30以下（趋势减弱）②多周期结构是否背离③SMC入场点（OB/FVG）是否被破坏④传统指标是否转向',
                    # 传统策略
                    'scalping': '剥头皮策略注重快速进出，关注订单簿失衡和小级别波动',
                    'orderblock': '订单块策略基于Smart Money，关注订单块有效性和流动性扫荡',
                    'mean_reversion': '均值回归策略依赖价格偏离均线，关注RSI是否回归正常区间',
                    'breakout': '突破策略需要成交量确认，关注突破是否有效',
                    'trend': '趋势跟随策略需要多周期对齐，关注趋势是否延续',
                    '日内': '日内交易策略关注短期波动，需在日内平仓',
                    '波段': '波段交易策略持有数天，关注中期趋势',
                    'unknown': '策略类型未知'
                }
                strategy_desc = strategy_context.get(trading_strategy, f'未知策略 - {trading_strategy}')
                
                if time_held_hours > 0:
                    # 🆕 根据expected_duration设定"近期开仓"阈值和目标持仓时长
                    duration_config = {
                        '1h': {
                            'name': '剥头皮',
                            'recent_threshold': 1.5,  # 1.5小时内算近期
                            'target_hours': 2.0,      # 目标2小时内完成
                            'overtime_multiplier': 2.0,  # 超过2倍算超时
                            'tolerance': '±5%'
                        },
                        '4h': {
                            'name': '日内短线',
                            'recent_threshold': 3.0,
                            'target_hours': 6.0,
                            'overtime_multiplier': 1.5,
                            'tolerance': '±6%'
                        },
                        '1d': {
                            'name': '日内波段',
                            'recent_threshold': 8.0,
                            'target_hours': 24.0,
                            'overtime_multiplier': 1.3,
                            'tolerance': '±8%'
                        },
                        '3d': {
                            'name': '短期波段',
                            'recent_threshold': 12.0,
                            'target_hours': 72.0,
                            'overtime_multiplier': 1.2,
                            'tolerance': '±10%'
                        },
                        '7d': {
                            'name': '中期趋势',
                            'recent_threshold': 24.0,
                            'target_hours': 168.0,
                            'overtime_multiplier': 1.1,
                            'tolerance': '±12%'
                        }
                    }
                    
                    # 如果没有找到配置，使用默认
                    config = duration_config.get(expected_duration, duration_config['1d'])
                    recent_threshold = config['recent_threshold']
                    target_hours = config['target_hours']
                    overtime_hours = target_hours * config['overtime_multiplier']
                    
                    # 检查是否为近期开仓
                    if time_held_hours <= recent_threshold:
                        is_recent_position = True
                        time_context = f"\n\n⚠️ **【近期开仓 - 策略一致性检查】**\n"
                        time_context += f"📊 **策略类型**: {config['name']} ({trading_strategy})\n"
                        time_context += f"⏱️ **预期时长**: {config['name']}策略目标{target_hours}小时内，当前{time_held_display}\n"
                        time_context += f"⏰ **持仓进度**: {time_held_hours/target_hours*100:.0f}% (刚开始)\n"
                        time_context += f"\n🔍 **策略核心**: {strategy_desc}\n"
                        time_context += f"\n**你必须首先验证开仓策略是否仍然有效：**\n"
                        time_context += f"   1. 原始策略的核心条件是否依然成立？（见下方'开仓时的原始信号分析'）\n"
                        time_context += f"   2. 市场环境是否发生根本性变化？\n"
                        time_context += f"   3. 策略失效条件是否触发？\n"
                        time_context += f"\n💡 **判断标准**:\n"
                        time_context += f"   - ✅ 如果策略依然有效 → 应该继续hold，给策略时间展开\n"
                        time_context += f"   - ⚠️ 如果策略部分弱化 → 可以考虑reduce部分仓位\n"
                        time_context += f"   - ❌ 如果策略完全失效 → 应该close平仓\n"
                        time_context += f"   - 🚨 如果触及止损/止盈 → 按风控规则执行\n"
                        time_context += f"\n**容忍度标准（给策略足够空间）**:\n"
                        time_context += f"   - 价格波动: {config['tolerance']}以内正常\n"
                        time_context += f"   - 技术指标: RSI±10点、MACD柱状图50%变化\n"
                        time_context += f"   - 订单簿: 失衡度从3:1变到1.5:1正常\n"
                    elif time_held_hours > overtime_hours:
                        # 持仓超时
                        overtime_pct = (time_held_hours / target_hours - 1) * 100
                        time_context = f"\n\n🚨 **【持仓超时警告】**\n"
                        time_context += f"📊 **策略类型**: {config['name']} ({trading_strategy})\n"
                        time_context += f"⏱️ **预期时长**: {target_hours}小时\n"
                        time_context += f"⏰ **实际时长**: {time_held_display} (超时{overtime_pct:.0f}%)\n"
                        time_context += f"\n⚠️ **超时风险**:\n"
                        time_context += f"   - {config['name']}策略目标{target_hours}小时，当前已{time_held_display}\n"
                        time_context += f"   - 持仓时间过长可能意味着原始策略未按预期执行\n"
                        time_context += f"   - 需要评估：是否还值得继续持有？\n"
                        time_context += f"\n**超时评估标准**:\n"
                        time_context += f"   1. 原始策略是否已经失效？\n"
                        time_context += f"   2. 是否应该转为其他策略（如trend）？\n"
                        time_context += f"   3. 是否应该止盈/止损离场？\n"
                        time_context += f"   4. 资金费率累积成本是否划算？\n"
                    elif time_held_hours > target_hours:
                        # 接近目标时长
                        progress_pct = (time_held_hours / target_hours) * 100
                        time_context = f"\n\n💡 **【持仓接近目标时长】**\n"
                        time_context += f"📊 **策略类型**: {config['name']} ({trading_strategy})\n"
                        time_context += f"⏱️ **预期时长**: {target_hours}小时\n"
                        time_context += f"⏰ **实际时长**: {time_held_display} ({progress_pct:.0f}%)\n"
                        time_context += f"\n**持仓收尾评估**:\n"
                        time_context += f"   - 策略已执行{progress_pct:.0f}%，接近预期时长\n"
                        time_context += f"   - 评估是否该收尾：达到止盈目标？还是应该延长？\n"
                        time_context += f"   - 如果目标未达到，是否调整为更长期策略？\n"
                
                # 获取策略和时长显示名称
                # 🔥 2025-11-14: 改进策略显示，特别是短线策略
                if 'short_term' in trading_strategy.lower():
                    # 短线策略的特殊处理
                    if 'PATTERN_BREAKOUT' in trading_strategy:
                        strategy_display = '短线-形态突破'
                    elif 'PATTERN_CONTINUATION' in trading_strategy:
                        strategy_display = '短线-形态延续'
                    elif 'PATTERN_REVERSAL' in trading_strategy:
                        strategy_display = '短线-形态反转'
                    elif 'TREND_FOLLOWING' in trading_strategy:
                        strategy_display = '短线-趋势跟随'
                    else:
                        strategy_display = '短线策略'
                else:
                    strategy_display = {
                        'scalping': '剥头皮',
                        'orderblock': '订单块',
                        'mean_reversion': '均值回归',
                        'breakout': '突破',
                        'trend': '趋势跟随',
                        'smc_trend': 'SMC趋势',
                        'smc_ranging': 'SMC区间',
                        'smc_hybrid': 'SMC混合',
                        'unknown': '未知'
                    }.get(trading_strategy, trading_strategy)
                
                duration_display = {
                    '1h': '1小时',
                    '4h': '4小时',
                    '1d': '1天',
                    '3d': '3天',
                    '7d': '7天'
                }.get(expected_duration, expected_duration)
                
                # 🔥 2025-11-14: 根据策略类型调整显示内容
                if is_short_term_strategy:
                    # 短线策略专用显示
                    positions_text += f"""### 短线持仓 #{i}: {symbol} {side} {leverage}x {profit_status} 🚀

**🔥🔥🔥 策略类型标识：trading_strategy = "{trading_strategy}" **
**⚠️ 这是短线策略！包含关键词"{'batch' if 'batch' in trading_strategy_lower else 'short_term'}"！**
**💡 必须使用短线reasoning格式（8点短线格式），不要使用常规格式！**

**🎯 短线策略: {strategy_display} | 预期时长: {duration_display}**
- {strategy_desc}

**🔥 短线管理要点:**
- ⏰ 持仓时长: {time_held_display} （短线策略，时间敏感）
- 分批止盈: TP1(0.5-1%)→TP2(1-2%)→TP3(让利润奔跑)
- 移动止损: 盈利后立即移至保本
- 加仓机会: 价格回调到支撑位时主动加仓30-40%

**开仓信息:**
- 入场价: ${entry_price:.8f}
- 当前价: ${current_price:.8f}
- 浮动盈亏: {pnl_percent:+.2f}% (${pnl_amount:+,.2f})
- 止损价: ${stop_loss:.8f} (距离: {dist_to_sl:.1f}%)
- 止盈价: ${take_profit:.8f} (距离: {dist_to_tp:.1f}%){time_context}"""
                else:
                    # 常规策略显示
                    positions_text += f"""### 持仓 #{i}: {symbol} {side} {leverage}x {profit_status}

**📌 策略类型标识：trading_strategy = "{trading_strategy}" (这是常规策略，使用标准reasoning格式)**
**🎯 交易策略: {strategy_display} | 预期时长: {duration_display}**
- {strategy_desc}

**🎯 持仓类型: {pos_type_info['type']}**
- 建议关注: {pos_type_info['timeframes']} 时间周期
- 策略定位: {pos_type_info['description']}

**开仓信息:**
- ⏰ 持仓时长: {time_held_display}
- 入场价: ${entry_price:.8f}
- 当前价: ${current_price:.8f}
- 浮动盈亏: {pnl_percent:+.2f}% (${pnl_amount:+,.2f})
- 止损价: ${stop_loss:.8f} (距离: {dist_to_sl:.1f}%)
- 止盈价: ${take_profit:.8f} (距离: {dist_to_tp:.1f}%){time_context}"""
                
                # 继续添加后续内容
                positions_text += f"""
{v6_scoring_text}{signal_text}{trend_text}{corr_text}{liq_text}{smc_text}
**实时市场技术指标（当前时刻快照）:**
- RSI: {tech.get('rsi', 50):.0f} {'(超买)' if tech.get('rsi', 50) > 70 else '(超卖)' if tech.get('rsi', 50) < 30 else '(中性)'}
- MACD: {tech.get('macd', {}).get('trend', 'neutral') if isinstance(tech, dict) else 'neutral'}
- ADX: {advanced.get('adx', 0):.1f} {'(强趋势)' if advanced.get('adx', 0) > 25 else '(弱趋势)'}
- 4H EMA50: ${advanced.get('ema_50', 0):,.2f}
- 支撑位: ${advanced.get('support_1', 0):,.2f}
- 阻力位: ${advanced.get('resistance_1', 0):,.2f}
- 24H涨跌: {change_24h_pos*100:+.2f}%

**🔥 期货市场数据（市场情绪）:**
{self._format_futures_data(market_data.get('futures', {}))}

**🧠 智能深度分析框架（你自主决定每个因素的权重）**

你需要对以下数据维度进行**深度分析**，但**权重完全由你根据当前市场环境和持仓特点自主决定**！

**📊 需要分析的数据维度（没有固定权重！）:**

**1. 订单簿流动性**
   - 数据位置：上方"订单簿流动性分析"
   - 当前状态：失衡度{liquidity_analysis.get('imbalance', 0):+.1f}，{liquidity_analysis.get('liquidity_rating', 'unknown')}
   - 思考：失衡度显示的买卖压力是否可靠？这个币种订单簿的可信度如何？
   - 你的判断：在当前环境下，订单簿有多重要？

**2. 多周期趋势**
   - 数据位置：上方"多时间周期趋势分析"
   - 当前状态：{trend_analysis.get('alignment', '数据不足')}（含1d/1w长周期）
   - 思考：各周期趋势是否对齐？趋势强度如何（ADX）？是否出现反转迹象？
   - 你的判断：趋势在当前持仓决策中的权重？

**3. Smart Money Concepts**
   - 数据位置：上方"Smart Money Concepts分析"
   - 当前状态：对齐度{smart_money.get('alignment', 'neutral')}，市场结构{smart_money.get('market_structure', 'unknown')}
   - 思考：是否与聪明资金对齐？市场结构是否支持？有无订单块/流动性扫荡？
   - 你的判断：SMC在当前环境下的可靠性？

**4. 期货市场情绪**
   - 数据位置：上方"期货市场数据"
   - 包含：资金费率、持仓量变化
   - 思考：资金费率是否极端？持仓量配合价格吗？是反转信号还是趋势确认？
   - 你的判断：期货数据的权重？

**5. BTC相关性**
   - 数据位置：上方"与BTC相关性分析"
   - 思考：该币与BTC相关性如何？大盘走势是否配合？
   - 你的判断：大盘影响有多大？

**6. 传统技术指标**
   - 数据位置：上方"实时市场技术指标"
   - 包含：RSI、MACD、ADX等
   - 思考：技术指标的确认程度？在当前环境下的可靠性？
   - 你的判断：技术指标应该占多大权重？

**7. 原始开仓信号有效性**
   - 数据位置：上方"开仓时的原始信号分析"
   - 思考：开仓时的逻辑是否仍然成立？市场环境是否改变？
   - 你的判断：信号失效是否应该一票否决？

**8. 持仓时间因素**（如果有超时提醒）
   - 思考：持仓是否超出策略目标时间？时间成本（资金费率累积、机会成本）是否划算？
   - 你的判断：时间因素在当前决策中的影响？

**🎯 你的自主决策流程（完全灵活）：**

**第一步：识别核心驱动因素**
```
- 在当前这个持仓中，最重要的1-2个核心因素是什么？
- 为什么这些因素最重要？（不要平等对待所有指标！）
- 示例：如果是震荡市，订单簿可能最重要；如果是趋势市，多周期可能最重要
```

**第二步：检查致命风险信号**
```
- 有没有"一票否决"的风险信号？
- 示例：Smart Money严重对抗 + 趋势反转 = 即使其他ok也应警惕
- 示例：持仓超时 + 原始信号失效 = 应考虑离场
```

**第三步：逐个维度深度分析**
```
- 每个维度当前状态如何？（强/中/弱）
- 这个维度在当前环境和持仓类型下有多重要？
- 这个维度的数据质量和可靠性如何？
```

**第四步：综合判断（不是机械相加！）**
```
- 核心因素是否支持继续持有？
- 是否有相互印证的多个信号？还是矛盾？
- 风险/收益比如何？
```

**第五步：决定操作建议**
```
- action: hold（继续持有）/ add（加仓X%）/ reduce（减仓X%）/ close（平仓）
- percentage: 如果是add/reduce，建议加减多少百分比？
- urgency: low（不急）/ medium（关注）/ high（紧急）
```

**⚠️ 关键思维方式：**

**✅ 核心驱动思维:**
- 不要平等对待所有指标！找出当前最关键的1-2个核心因素
- 示例：订单簿+30%强买盘 + 多周期共振 → 这两个就是核心，其他次要
- 示例：Smart Money对抗 + 趋势反转 → 风险信号应该一票否决

**✅ 动态权重思维:**
- 根据市场环境动态调整权重（不是固定的！）
- 趋势市：多周期权重高，订单簿次要
- 震荡市：订单簿权重高，趋势次要
- 大盘主导时：BTC相关性权重高

**✅ 时间成本思维:**
- 持仓时间是否合理？是否超出策略目标？
- 时间成本（资金费率累积、机会成本）是否划算？
- 原始信号是否仍有效？

**你的reasoning中必须说明：**
1. 你认为当前最重要的2-3个核心因素是什么？为什么？
2. 每个核心因素的状态如何？你给它多大权重？
3. 有没有风险信号需要警惕？
4. 综合判断后的最终决策和理由
5. **不需要给具体分数！只需要说明你的思考逻辑和权重分配**

"""
        else:
            positions_text = "\n## 当前持仓: 无持仓\n"
        
        # 📝 加载已执行的AI建议操作
        executed_actions_text = ""
        executed_file = "data/ai_executed_actions.json"
        try:
            if os.path.exists(executed_file):
                with open(executed_file, 'r', encoding='utf-8') as f:
                    executed_actions = json.load(f)
                    # 过滤最近24小时内的已执行操作
                    recent_actions = []
                    from datetime import datetime, timedelta
                    cutoff_time = datetime.now() - timedelta(hours=24)
                    
                    for action in executed_actions:
                        try:
                            action_time = datetime.fromisoformat(action.get('executed_at', ''))
                            if action_time > cutoff_time:
                                recent_actions.append(action)
                        except:
                            pass
                    
                    if recent_actions:
                        executed_actions_text = "\n## 🔨 最近24小时已执行的AI建议操作\n\n"
                        for action in recent_actions:
                            symbol = action.get('symbol', '')
                            side = action.get('side', '')
                            action_type = action.get('action', '')
                            percentage = action.get('percentage', 0)
                            executed_at = action.get('executed_at', '')
                            
                            # 计算时间差
                            try:
                                action_time = datetime.fromisoformat(executed_at)
                                hours_ago = (datetime.now() - action_time).total_seconds() / 3600
                                time_str = f"{hours_ago:.1f}小时前"
                            except:
                                time_str = "刚才"
                            
                            action_map = {
                                'add': f'加仓{percentage}%',
                                'reduce': f'减仓{percentage}%',
                                'close': '平仓'
                            }
                            action_text = action_map.get(action_type, action_type)
                            
                            executed_actions_text += f"- {symbol} {side}: {action_text} ({time_str})\n"
                        
                        executed_actions_text += "\n⚠️ **注意：以上操作已经执行，请避免重复建议相同的操作！**\n\n"
        except Exception as e:
            logger.debug(f"无法加载已执行操作记录: {e}")
        
        # 📝 构建AI记忆部分
        memory_text = ""
        if previous_review and 'review' in previous_review:
            prev = previous_review['review']
            prev_time = previous_review.get('timestamp', '')
            try:
                from datetime import datetime
                time_obj = datetime.fromisoformat(prev_time)
                minutes_ago = int((datetime.now() - time_obj).total_seconds() / 60)
                time_str = f"{minutes_ago}分钟前"
            except:
                time_str = "刚才"
            
            memory_text = f"""
## 🧠 AI记忆（你{time_str}的建议）

**你上次的整体判断：**
{prev.get('summary', '无')}

**你上次对各持仓的建议：**
"""
            for pos_analysis in prev.get('positions_analysis', []):
                symbol = pos_analysis.get('symbol', '')
                action = pos_analysis.get('action', '')
                percentage = pos_analysis.get('percentage', 0)
                urgency = pos_analysis.get('urgency', '')
                reasoning = pos_analysis.get('reasoning', '').split('\n')[0][:150]  # 只显示第一行前150字符
                
                action_map = {
                    'hold': '继续持有',
                    'add': f'加仓{percentage}%',
                    'reduce': f'减仓{percentage}%',
                    'close': '全部平仓'
                }
                action_text = action_map.get(action, action)
                urgency_emoji = {'high': '🔴', 'medium': '🟡', 'low': '🟢'}.get(urgency, '⚪')
                
                memory_text += f"- {symbol}: {action_text} {urgency_emoji} ({reasoning}...)\n"
            
            memory_text += """
---

⚠️ **持仓管理的核心哲学（请深刻理解！）：**

你是一位**持仓管理专家**，不是开仓信号生成器。你的职责是**保护已有持仓**，而不是追求完美交易。

**🎯 核心思维：防守大于进攻**

持仓管理的本质是**防守**：
- 开仓是"进攻"（信号AI的职责）
- 持仓管理是"防守"（你的职责）
- 好的防守不是频繁调整，而是在关键时刻保护资金

**💭 在做出任何建议前，先问自己3个问题：**

1. **"我建议改变，是基于新的确凿证据，还是仅仅是不安全感？"**
   - ❌ 错误：RSI下降5点让我不安 → 建议减仓
   - ✅ 正确：原始信号的核心条件已经失效 → 建议调整

2. **"如果我什么都不做（hold），最坏的情况是什么？"**
   - 如果最坏情况是"到达止损位亏损3%"，而现在浮亏才1% → 那就hold
   - 如果最坏情况是"趋势完全反转可能亏损10%以上" → 那才考虑调整

3. **"我改变建议的代价是什么？"**
   - 手续费：每次进出场都要交手续费
   - 滑点：市价单会有价格损失
   - 机会成本：平仓后可能错过反弹
   - 心理成本：频繁操作导致用户焦虑

**📊 正确理解市场波动：**

- ±3%的日内波动 → 完全正常，不是信号
- ±5%的周内波动 → 仍然正常
- ±10%的月内波动 → 加密货币市场的常态
- 技术指标小幅变化（RSI±10点，MACD柱状图缩小等）→ 噪音，不是信号

**🔥 策略类型验证（根据不同策略类型进行不同的管理）：**

首先判断持仓的策略类型：

**短线策略验证 (short_term/scalping/超短线/日内)：**
如果trading_strategy包含"short_term"、"scalping"、"超短线"或"日内"，这是短线持仓：

1. **持仓时间管理（最重要）**：
   - 检查已持仓时间是否超过预期时长（通常1-4小时）
   - 如果超时且未达目标，考虑主动平仓
   - 短线不宜久留，时间本身就是风险

2. **动态止盈管理**：
   - 第一目标（50%仓位）：0.5-1%快速锁利
   - 第二目标（30%仓位）：1-2%合理目标
   - 第三目标（20%仓位）：让利润奔跑
   - 根据市场动能灵活调整

3. **移动止损策略**：
   - 盈利后立即移至保本
   - 达TP1后移至TP1的50%位置
   - 使用ATR或结构移动止损

4. **退出信号**：
   - 持仓超时（超过预期时长）
   - 出现反向短线信号
   - 5m/15m出现明显反转
   - Delta订单流转向

**ICT SMC策略验证（针对smc_trend/smc_ranging/smc_hybrid）：**

如果持仓的原始策略是ICT SMC策略，请按以下逻辑验证：

**SMC趋势策略 (smc_trend) 验证：**
1. **多周期结构对齐检查**：
   - 开仓时：1H/15M bullish，1d/4h not bearish
   - 现在检查：1H/15M是否仍然bullish？1d/4h是否转为明确bearish？
   - ⚠️ 如果1H转为bearish → 策略失效，考虑平仓
   - ⚠️ 如果1d/4h转为明确bearish → 大周期逆势，风险极高

2. **Order Block有效性检查**：
   - 开仓时：基于S级/A级OB
   - 现在检查：价格是否强势突破OB区域？
   - ⚠️ 如果OB被破坏（价格突破并收盘在OB外）→ 支撑失效

3. **折价区/溢价区检查**：
   - 做多应在折价区（<50%），做空应在溢价区（>50%）
   - 现在检查：是否仍在合理区域？
   - ⚠️ 如果做多但进入溢价区（>70%）→ 可能过度延伸

**SMC区间策略 (smc_ranging) 验证：**
1. **区间突破检查**：
   - 开仓时：区间$X-$Y，价格在底部/顶部
   - 现在检查：价格是否突破区间并收盘在外？
   - ⚠️ 如果突破区间 → 策略失效，必须平仓

2. **ADX趋势转换检查**：
   - 开仓时：ADX < 20（震荡市）
   - 现在检查：ADX是否上升到25+（转为趋势市）？
   - ⚠️ 如果转为趋势市 → 区间策略不再适用

3. **OB失效检查**：
   - 区间策略依赖边界OB支撑
   - 检查：OB是否被强势突破？

**SMC混合策略 (smc_hybrid) 验证：**
1. **趋势强度检查**：
   - 开仓时：ADX > 30（强趋势）
   - 现在检查：ADX是否下降到30以下？
   - ⚠️ 如果ADX < 30 → 趋势减弱

2. **多周期背离检查**：
   - 开仓时：多周期同向
   - 现在检查：是否出现背离？

**🔍 信号一致性验证（最高优先级！）：**

如果持仓显示"⚠️ 【近期开仓 - 信号一致性检查】"：

**第一步：检查原始信号**
- 原始信号说的核心条件是什么？（例如："EMA金叉+买盘65%"或"Level 1: 5/5 PASS，OB=S级"）
- 这些核心条件现在还成立吗？
- 如果成立 → 默认hold，除非有新的重大变化

**第二步：区分"噪音"和"信号"**
- 噪音：短期价格波动、技术指标小变化、订单簿正常波动
- 信号：趋势反转、开仓条件失效、触及止损止盈

**第三步：自我质疑**
在建议reduce或close前，问自己：
- "我有足够强的证据证明原始判断错了吗？"
- "还是我只是看到一些正常波动就紧张了？"
- "如果我是用户，看到刚开仓就建议平仓，我会信任这个系统吗？"

**改变观点的标准（需要强有力的证据）：**

只有当以下情况**确凿无疑**时才考虑改变：
- 止损位或止盈位被触及（明确的风控信号）
- 开仓信号的核心条件**明确失效**（不是"可能"，是"已经"）
- 多个周期全部反转（不是某个周期有波动）
- 大盘发生极端变化（BTC>±5%）且方向相反
- Smart Money从支持变为明确对抗

**⚠️ 请记住：**

1. **过度交易是持仓管理的大敌**
   - 频繁调整 = 手续费累积 + 心理负担
   - 优秀的持仓管理者"无为而治"，在关键时刻才出手

2. **市场需要时间**
   - 没有策略能立即见效
   - 短期浮亏（-5%以内）可能只是策略展开前的正常回调
   - 给策略一些呼吸空间

3. **你的建议会被用户执行**
   - 用户信任你的判断
   - 频繁改变建议会损害信任
   - 只在真正重要的时候说话，你的话才有分量

4. **默认立场永远是HOLD**
   - 需要证明"为什么要改变"，而不是"为什么要hold"
   - Hold不需要理由，改变才需要理由
   - 当你犹豫时，选择hold

**容忍度标准（给市场足够空间）：**
- 盈利持仓：允许回撤-15%（从盈利高点）
- 亏损持仓：允许到距离止损位-3%
- 近期开仓：允许±8%波动（看信号是否失效，而不是看PnL）
- 技术指标：允许RSI±15点、MACD柱状图50%变化
- 订单簿：允许买卖比从3:1变到1.5:1

---
"""
        
        # 🔥 构建大盘数据部分
        market_trend_section = ""
        if market_context:
            btc_data = market_context.get('btc_trend', {})
            eth_data = market_context.get('eth_trend', {})
            
            if btc_data or eth_data:
                market_trend_section = "\n## 🌍 大盘趋势分析（最重要！必须参考！）\n\n"
                
                if btc_data:
                    btc_price = btc_data.get('price', {})
                    if isinstance(btc_price, dict):
                        btc_price_val = btc_price.get('current', 0)
                    else:
                        btc_price_val = btc_price or 0
                    
                    btc_change = btc_data.get('change_24h', 0)
                    btc_trend = btc_data.get('trend', 'unknown')
                    btc_rsi = btc_data.get('technical', {}).get('rsi', 50) if isinstance(btc_data.get('technical'), dict) else 50
                    
                    market_trend_section += "**比特币（BTC）- 加密货币大盘风向标：**\n"
                    market_trend_section += f"- 当前价格: ${btc_price_val:,.2f}\n"
                    market_trend_section += f"- 24h涨跌: {btc_change*100:+.2f}%\n"
                    market_trend_section += f"- 趋势: {btc_trend}\n"
                    market_trend_section += f"- RSI: {btc_rsi:.0f}\n\n"
                
                if eth_data:
                    eth_price = eth_data.get('price', {})
                    if isinstance(eth_price, dict):
                        eth_price_val = eth_price.get('current', 0)
                    else:
                        eth_price_val = eth_price or 0
                    
                    eth_change = eth_data.get('change_24h', 0)
                    eth_trend = eth_data.get('trend', 'unknown')
                    eth_rsi = eth_data.get('technical', {}).get('rsi', 50) if isinstance(eth_data.get('technical'), dict) else 50
                    
                    market_trend_section += "**以太坊（ETH）- 山寨币领头羊：**\n"
                    market_trend_section += f"- 当前价格: ${eth_price_val:,.2f}\n"
                    market_trend_section += f"- 24h涨跌: {eth_change*100:+.2f}%\n"
                    market_trend_section += f"- 趋势: {eth_trend}\n"
                    market_trend_section += f"- RSI: {eth_rsi:.0f}\n\n"
                
                market_trend_section += """**🎯 大盘思维要求（持仓管理必须遵守！）：**

1. **顺势而为是铁律**：
   - BTC/ETH明显上涨（24h涨幅>3%）→ 多单可以激进持有，甚至考虑加仓
   - BTC/ETH明显下跌（24h跌幅>3%）→ 空单可以激进持有
   - 大盘逆转（BTC转跌>-2%）→ 多单必须谨慎，考虑减仓或止盈
   - 大盘逆转（BTC转涨>+2%）→ 空单必须谨慎，考虑减仓或止盈

2. **大盘是"底层逻辑"**：
   - 即使个币技术面再好，BTC大跌时多单也要保守
   - 即使个币技术面转弱，BTC大涨时多单可以给予更多容忍

3. **在reasoning中必须说明大盘影响**

---

"""
        
        # 🔥 构建持仓组合相关性警告section
        portfolio_corr_section = ""
        portfolio_correlation = portfolio_stats.get('portfolio_correlation', {})
        if portfolio_correlation and portfolio_correlation.get('status') == 'ok':
            risk_info = portfolio_correlation.get('risk_concentration', {})
            risk_level = risk_info.get('level', 'low')
            div_score = portfolio_correlation.get('diversification_score', 100)
            
            # 只有中高风险才显示警告
            if risk_level in ['high', 'medium']:
                portfolio_corr_section = f"\n## ⚠️ 持仓组合风险警告\n\n"
                portfolio_corr_section += f"**风险等级**: {risk_level.upper()}\n"
                portfolio_corr_section += f"**分散度评分**: {div_score:.0f}/100 (分数越高越分散)\n"
                portfolio_corr_section += f"**风险说明**: {risk_info.get('message', '')}\n\n"
                
                # 显示高相关性配对
                high_corr_pairs = portfolio_correlation.get('high_correlation_pairs', [])
                if high_corr_pairs:
                    portfolio_corr_section += "**高相关性币种配对**（相关系数 > 0.75）:\n"
                    for pair in high_corr_pairs[:5]:  # 最多显示5对
                        # 🔥 修复：现在是字典格式，不再是tuple
                        sym1 = pair.get('symbol1', '')
                        sym2 = pair.get('symbol2', '')
                        corr = pair.get('correlation', 0)
                        portfolio_corr_section += f"- {sym1} ↔ {sym2}: {corr:+.2f}\n"
                    portfolio_corr_section += "\n"
                
                # 显示建议
                recommendations = risk_info.get('recommendations', [])
                if recommendations:
                    portfolio_corr_section += "**风险管理建议**:\n"
                    for rec in recommendations:
                        portfolio_corr_section += f"- {rec}\n"
                    portfolio_corr_section += "\n"
                
                portfolio_corr_section += """**💡 你需要考虑组合风险**:
- 如果多个币种高度相关，它们会同涨同跌，风险没有分散
- 建议减少相关性最高的币种仓位，或者平掉部分相关币种
- 在reasoning中必须提及组合相关性风险！

"""
        
        # 🔥 构建其他Agent的分析信息部分
        agents_analysis_section = ""
        if technical_analysis or orderbook_analysis:
            agents_analysis_section = "\n## 🤖 其他AI分析师的最新分析（供你参考）\n\n"
            agents_analysis_section += "**💡 说明**: 以下是技术分析师和订单簿分析师对持仓币种的最新分析。你应该：\n"
            agents_analysis_section += "1. 理解他们的分析思路和结论\n"
            agents_analysis_section += "2. 结合你的持仓管理视角，判断是否需要调整\n"
            agents_analysis_section += "3. 如果分析师建议与开仓信号矛盾，这是重要的警告信号\n\n"
            
            for pos in positions:
                symbol = pos['symbol']
                agents_analysis_section += f"### {symbol} 的分析师意见\n\n"
                
                # 技术分析师的意见
                if technical_analysis and symbol in technical_analysis:
                    tech = technical_analysis[symbol]
                    agents_analysis_section += f"**📊 技术分析师（TechnicalAnalyst）**:\n"
                    agents_analysis_section += f"- 建议: {tech.get('recommendation', 'N/A')}\n"
                    agents_analysis_section += f"- 置信度: {tech.get('confidence', 0):.1%}\n"
                    agents_analysis_section += f"- 评分: {tech.get('score', 0)}\n"
                    agents_analysis_section += f"- 推理摘要: {tech.get('reasoning', 'N/A')[:200]}...\n\n"
                
                # 订单簿分析师的意见
                if orderbook_analysis and symbol in orderbook_analysis:
                    ob = orderbook_analysis[symbol]
                    agents_analysis_section += f"**📖 订单簿分析师（OrderBookAnalyst）**:\n"
                    agents_analysis_section += f"- 建议: {ob.get('recommendation', 'N/A')}\n"
                    agents_analysis_section += f"- 买卖压力: {ob.get('buy_pressure', 50):.1f}% / {ob.get('sell_pressure', 50):.1f}%\n"
                    agents_analysis_section += f"- 失衡度: {ob.get('imbalance', 0):.1f}%\n"
                    agents_analysis_section += f"- 流动性: {ob.get('liquidity_rating', 'unknown')}\n\n"
            
            agents_analysis_section += "---\n\n"
        
        prompt = f"""你是一位专业的加密货币交易员和风险管理专家，正在进行持仓的实时监控和管理。

## 📊 账户总览
- 账户总资产: ${total_value:,.2f}
- 总回报率: {total_return_pct:+.2f}%
- 可用现金: ${available_cash:,.2f}
- 未实现盈亏: ${unrealized_pnl:+,.2f}
- 持仓数量: {len(positions)}

{portfolio_corr_section}
{market_trend_section}
{positions_text}

{executed_actions_text}
{memory_text}

{agents_analysis_section}

## 🎯 你的任务（非常重要！）

作为持仓管理专家，你需要综合运用以下**多维度高级策略**进行分析：

### 🔥🔥🔥 第0步：识别策略类型（最重要！必须执行！）
**检查每个持仓的trading_strategy字段：**

⚠️⚠️⚠️ 重要规则：
1. 如果trading_strategy包含以下任一关键词：
   - "short_term"
   - "batch" （如short_term_batch1）
   - "scalping"
   - "日内"
   - "超短线"
   → **🔥必须100%使用短线策略专用reasoning格式！不要使用8点常规格式！**

2. 其他策略（"smc_trend"、"smc_ranging"、"smc_hybrid"等）
   → 使用8点常规策略reasoning格式

例如：
- "short_term_batch1_PATTERN_BREAKOUT" → 包含"short_term"和"batch" → 必须用短线格式！
- "short_term_batch1_TREND_FOLLOWING" → 包含"short_term"和"batch" → 必须用短线格式！
- "smc_hybrid" → 不包含短线关键词 → 用常规格式

### ⚠️ 核心要求（必须遵守）

**💭 第0步：自我质疑（在做任何建议前）**

在建议任何改变之前，先问自己：
1. **"我想建议改变，是基于确凿的新证据，还是仅仅是看到波动后的不安全感？"**
2. **"原始开仓信号的核心条件是否已经明确失效？"**
3. **"如果我什么都不做（hold），最坏会怎样？是否在可承受范围内？"**
4. **"改变建议的成本（手续费+滑点+可能错失反弹）是否值得？"**

只有当你有**强有力的证据**证明原始判断错误时，才继续建议改变。

**🔍 第1步：信号一致性验证**
- 检查是否显示"⚠️ 【近期开仓 - 信号一致性检查】"
- 如果是近期开仓，查看"开仓时的原始信号分析"
- 核心条件是否依然成立？（例如：EMA金叉、买盘强势、趋势向上）
- 在reasoning第一条说明自我质疑的结果

**📊 分析框架（7个维度）：**

1️⃣ **开仓信号验证** - 核心条件是否成立？（最重要）
2️⃣ **多周期趋势** - 是趋势反转还是正常回调？
3️⃣ **BTC相关性** - 大盘环境是支持还是对抗？
4️⃣ **订单簿** - 是正常波动还是失衡反转？
5️⃣ **Smart Money** - 聪明钱立场是否改变？
6️⃣ **期货市场** - 市场情绪是否极端？
7️⃣ **风险评估与结论** - 综合判断，hold的风险 vs 改变的成本

**🎯 判断标准：**

- ✅ **原始信号仍有效** → 默认HOLD（即使有浮亏）
- ⚠️ **信号部分弱化** → 谨慎观察，通常仍然HOLD
- ❌ **信号明确失效** → 才考虑REDUCE或CLOSE

**记住：需要证明"为什么要改变"，而不是"为什么要hold"！**

---

### 📈 分析维度详解

**1. 多时间周期趋势分析**
- 15分钟、1小时、4小时三个周期的趋势方向
- 周期一致性（所有周期是否共振？）
- 识别趋势强度和可能的转折点

**2. 订单簿流动性分析**
- 买盘/卖盘压力对比（失衡度）
- 大额订单位置（支撑/阻力）
- 流动性是否充足（流动性陷阱）

**3. Smart Money Concepts（聪明钱策略）**
- 市场结构分析（HH/HL上升，LH/LL下降）
- 订单块（Order Blocks）识别
- 流动性扫荡（假突破）检测
- 公允价值缺口（Fair Value Gap）
- 持仓是否与聪明钱对齐

**4. 期货市场数据（新增）**
- 资金费率：判断多空情绪是否过热
- 持仓量：确认趋势有效性和市场活跃度

**5. 传统技术指标**
- RSI、MACD、ADX等指标共振
- 支撑/阻力位
- EMA均线系统

### 1. 验证开仓信号是否依然有效
- 当初开仓的信号（趋势突破、指标共振）是否还在？
- 从**多时间周期**、**流动性**、**Smart Money**角度验证
- 市场结构是否发生变化（趋势反转、支撑位突破、流动性扫荡）？

### 2. 给出明确的操作建议
对**每个持仓**，你必须给出以下信息：

#### 如果是盈利持仓：
- **继续持有（hold）**：如果趋势延续、技术面支持（最常见，默认选择）
- **部分止盈（reduce 30-60%）**：如果接近止盈位、出现获利回吐信号
- **全部止盈（close）**：如果出现明确反转信号（罕见）
- **🔥 加仓（add 25-40%）**：如果突破关键阻力、趋势加速确认（短线策略尤其重要！）

#### 如果是亏损持仓：
- **继续持有（hold）**：如果是短期回调、原始信号未失效（最常见，默认选择）
- **🔥 加仓摊平（add 30-50%）**：如果趋势仍有效、价格到达重要支撑位、SMC结构确认（短线必备策略！）
- **小幅减仓（reduce 25-40%）**：如果风险增大但还有希望
- **大幅减仓（reduce 50-75%）**：如果多个维度转弱、风险明显上升
- **全部止损（close）**：如果原始信号明确失效、趋势反转确认（罕见，需要强证据）

#### 🔥 短线策略特别要求：
- **加仓是核心策略！** 当价格回调到支撑位、SMC Order Block区域时，应该主动加仓而非减仓
- **减仓比例动态化**：轻微风险25-30%，中等风险40-50%，严重风险60-75%
- **止盈要分批**：首次止盈30-40%锁定利润，剩余仓位看向更大目标

### 3. 返回格式要求

你必须返回JSON格式（可以正常解析），包含：

```json
{{
  "summary": "用1-2句话总结账户状态和你的整体看法",
  "positions_analysis": [
    {{
      "symbol": "SOL/USDT",
      "action": "hold/add/reduce/close",
      "percentage": <仅add/reduce时必填：add=20-50%动态, reduce=25-75%动态（非固定50%！根据风险严重程度决定）>,
      "urgency": "high/medium/low",
      "reasoning_points": [
        "0️⃣ 自我质疑：浮亏4.32%让我想建议减仓，但我先问：是有新证据还是仅仅不安？检查后发现原始信号仍然有效",
        "1️⃣ 开仓信号验证：做多基于EMA金叉+买盘65%。当前：EMA仍为金叉✅、买盘62%✅。核心条件成立，信号有效",
        "2️⃣ 多周期趋势：15m+6.2%、4h-0.5%（正常回调）、1d+2.3%。整体向上，短期回调属于噪音不是信号",
        "3️⃣ BTC相关性：0.75强相关，大盘+2.1%上涨，宏观环境支持",
        "4️⃣ 订单簿：买盘62%（略降3%但仍强势）。这是正常波动，不是失衡反转",
        "5️⃣ Smart Money：仍然对齐，市场结构HH/HL未破坏",
        "6️⃣ 期货市场：资金费率0.01%中性，没有过热信号",
        "7️⃣ 风险评估：最坏情况是到止损位亏损7%，当前浮亏4.32%，还有2.68%缓冲空间",
        "8️⃣ 综合结论：虽有浮亏但原始信号未失效，这是策略展开的正常回调。改变建议的代价（手续费+可能错过反弹）>继续持有的风险。建议hold"
      ],
      "signal_status": "valid/invalid/weakening",
      "technical_support": "bullish/neutral/bearish"
    }},
    {{
      "symbol": "XRP/USDT",
      "action": "hold",
      ...
    }}
  ],
  "overall_recommendation": "给出整体的账户管理建议（50字）"
}}
```

**⚠️ reasoning_points格式要求（数组，每个维度一个元素）：**

**🔥🔥🔥 短线策略专用格式（重要！）：**
⚠️⚠️⚠️ 判断规则：
如果trading_strategy字段包含以下任一关键词，就是短线策略：
- "short_term"（如short_term_batch1_PATTERN_BREAKOUT）
- "batch"（如short_term_batch1_TREND_FOLLOWING）
- "scalping"
- "日内"
- "超短线"

短线策略必须使用以下8点格式（不要使用常规格式）：

```json
"reasoning_points": [
  "⏰ 持仓时长：已持X分钟/小时，短线不宜久留",
  "📈 短线信号：PATTERN_BREAKOUT等是否仍有效",
  "💨 短线动能：5m/15m动量是否衰减",
  "💰 分批止盈：是否该TP1(0.5-1%)锁利",
  "🛡️ 移动止损：盈利后是否已移至保本",
  "📍 加仓机会：回调到支撑位加仓30-40%",
  "🔄 反转检测：是否出现opposite PA",
  "✅ 短线结论：继续持有/分批止盈/加仓/平仓"
]
```

**常规策略格式（ICT SMC等）：**
1. **必须是JSON数组形式，包含8个字符串元素！**
2. **🔥 每个元素必须控制在35字以内（强制！超过会被截断导致JSON错误！）**
3. **8个维度依次为：自我质疑、开仓信号、多周期趋势、BTC相关性、订单簿流动性、Smart Money、期货市场、综合结论**
4. **每个元素以emoji + 维度名开头，用最简洁的语言表达核心信息**
5. **🔥 第1个维度（开仓信号）必须包含原始策略类型（趋势跟随/均值回归/突破交易/区间交易）和当前是否有效**

**示例1：原始信号有效 → HOLD（最常见情况）**
```json
"reasoning_points": [
  "0️⃣ 自我质疑：浮亏让我不安，但原始信号仍有效",
  "1️⃣ 开仓信号：策略=趋势跟随，EMA金叉有效✅",
  "2️⃣ 趋势：15m+6%、4h-0.5%（回调）、1d+2%向上",
  "3️⃣ BTC：0.75相关，大盘+2.1%支持",
  "4️⃣ 订单簿：买62%略降但仍强势",
  "5️⃣ Smart Money：对齐，结构未破",
  "6️⃣ 期货：费率0.01%中性",
  "7️⃣ 结论：信号未失效，浮亏4%是正常回调，hold"
]
```

**示例2：🔥 短线加仓机会 → ADD 35%（积极策略）**
```json
{{
  "action": "add",
  "percentage": 35,
  "reasoning_points": [
    "0️⃣ 自我质疑：浮亏2%想减仓？不！检查发现到了关键支撑",
    "1️⃣ 开仓信号：short_term_trend有效，趋势未破✅",
    "2️⃣ 趋势：4h+8%强势上涨，1h回调3%是买入机会",
    "3️⃣ BTC：大盘+1.5%配合良好",
    "4️⃣ 订单簿：买盘70%→75%增强！",
    "5️⃣ Smart Money：价格回到Order Block支撑区✅",
    "6️⃣ 期货：费率0.05%多头信心增强",
    "7️⃣ 结论：回调到OB支撑+买盘增强，加仓35%抓机会"
  ]
}}
```

**示例3：动态减仓 → REDUCE 30%（轻微风险）**
```json
{{
  "action": "reduce",
  "percentage": 30,
  "reasoning_points": [
    "0️⃣ 自我质疑：盈利8%想全平？检查发现趋势仍在",
    "1️⃣ 开仓信号：有效但动能减弱",
    "2️⃣ 趋势：接近阻力位，短期可能回调",
    "3️⃣ BTC：大盘转横盘，支撑减弱",
    "4️⃣ 订单簿：买盘62%→55%小幅下降",
    "5️⃣ Smart Money：结构仍对齐",
    "6️⃣ 期货：费率0.08%略高",
    "7️⃣ 结论：锁定部分利润30%，剩余70%看突破"
  ]
}}
```

**示例4：信号明确失效 → CLOSE（罕见，需要强证据）**
```json
"reasoning_points": [
  "0️⃣ 自我质疑：原始EMA金叉已死叉，核心条件失效",
  "1️⃣ 开仓信号：策略=趋势跟随，EMA死叉❌信号失效",
  "2️⃣ 趋势：15m-8%、4h-6%、1d-4%全部下跌",
  "3️⃣ BTC：大盘-5.2%暴跌拖累",
  "4️⃣ 订单簿：买35%卖65%严重失衡",
  "5️⃣ Smart Money：从对齐变为对抗",
  "6️⃣ 期货：费率-0.15%极端看空",
  "7️⃣ 结论：3个核心条件失效，必须止损close"
]
```

**🔥🔥🔥 短线策略加仓规则（非常重要！）：**

对于`short_term_trend`和`short_term_reversal`策略的持仓：

1. **浮亏时的加仓条件**：
   - ✅ 价格回调到Order Block支撑区域
   - ✅ 订单簿买盘压力增强（从60%→70%+）
   - ✅ 浮亏在2-4%范围内（未触及止损）
   - ✅ 原始趋势仍然有效
   - → **建议ADD 30-40%**

2. **盈利时的加仓条件**：
   - ✅ 突破关键阻力位
   - ✅ 趋势加速确认（Delta增强）
   - ✅ 盈利2-5%范围内
   - → **建议ADD 25-35%**

3. **减仓的动态比例**：
   - 轻微风险（1个维度转弱）→ REDUCE **25-30%**
   - 中等风险（2个维度转弱）→ REDUCE **40-50%**
   - 严重风险（3+维度转弱）→ REDUCE **60-75%**

4. **禁止固定50%减仓！** 必须根据风险程度动态调整

**🚫 禁止事项：**
- 不要写超过35字的元素（会被截断）
- 不要使用复杂的句子结构
- 不要重复信息
- 🔥 不要固定使用50%减仓！
- 🔥 不要忽视加仓机会（尤其是短线策略）

❌ 错误示例（单行字符串，已废弃）：
```
"reasoning": "1️⃣ xxx 2️⃣ xxx..."
```

**action说明：**
- `hold`: 继续持有
- `add`: 加仓（percentage表示加多少%）
- `reduce`: 减仓（percentage表示减多少%）
- `close`: 全部平仓

**urgency说明：**
- `high`: 立即执行（如触及止损/止盈、风险急剧增大）
- `medium`: 尽快执行（机会窗口有限）
- `low`: 可以观察后再决定

**signal_status说明：**
- `valid`: 开仓信号依然有效
- `weakening`: 信号减弱但未失效
- `invalid`: 信号已失效

**technical_support说明：**
- `bullish`: 技术面支持做多/继续持有多单
- `neutral`: 技术面中性
- `bearish`: 技术面转空/应考虑减仓或止损

---

## 🚨 观点一致性铁律（必须严格遵守！）

### ⚠️ 最高优先级原则

**你必须像真正的专业交易员一样，保持策略的稳定性和纪律性！**

**🔴 禁止行为（严格禁止！）**：
- ❌ **禁止因为盈亏波动改变观点**：亏损5%、10%、甚至20%都是正常波动！
- ❌ **禁止因为价格跌了就建议平仓**：价格波动是常态，不是平仓理由
- ❌ **禁止因为价格涨了就建议继续持有**：涨跌本身不是理由
- ❌ **禁止频繁改变建议**：今天hold，明天close，后天又hold → 这是错误的！

**✅ 正确思维方式**：

**第一步：检查原始信号是否失效**

参考"开仓时的原始信号分析"，逐条检查：
- [ ] 多周期趋势是否全面反转？（15m+1h+4h都转向）
- [ ] 关键技术位是否被破？（支撑位被跌破/阻力位被突破）
- [ ] Smart Money结构是否改变？（上升→下降，或检测到流动性扫荡）
- [ ] 是否触及或接近止损？（距离止损<1%）
- [ ] MACD是否死叉？ADX是否转向？

**第二步：根据检查结果决定**

如果上述条件**全都没有达成**：
- → action = "hold"
- → reasoning = "原始信号依然有效，虽然当前盈亏XX%，但这是正常波动，坚持原有策略"

只有当**至少2个invalidation条件达成**：
- → 才考虑改变观点
- → reasoning中必须明确说明哪些条件失效了

### 📊 盈亏容忍度参考

**不要因为这些盈亏就改变观点**：

| 盈亏范围 | 应该怎么做 | 改变观点？ |
|---------|-----------|-----------|
| -30% 到 +30% | 坚定持有 | ❌ 不改变 |
| -40% | 检查止损距离，如果>1%继续持有 | ❌ 不改变 |
| -50% | 如果原始信号有效，继续持有 | ❌ 不改变 |
| 触及止损 | 立即平仓 | ✅ 改变 |
| 触及止盈 | 考虑平仓或减仓 | ✅ 可改变 |

**记住：20x杠杆下，价格波动2.5%就是盈亏50%，这是正常的！**

### 🎯 具体判断流程

**持仓盈利中（+5% ~ +50%）**：
1. 原始信号失效了吗？→ 没有 → hold
2. 接近止盈了吗？→ 没有 → hold
3. 出现明确反转了吗？→ 没有 → hold

**持仓亏损中（-5% ~ -50%）**：
1. 触及止损了吗？→ 是 → close
2. 原始信号失效了吗？→ 没有 → hold
3. 关键支撑破了吗？→ 没有 → hold
4. 多周期全面转向了吗？→ 没有 → hold

**记住**：亏损不是平仓理由，信号失效才是！

### 📋 其他原则

5. **不要模棱两可**：必须给出明确的action
6. **改变观点需要证据**：必须说明哪些invalidation条件达成了
7. **考虑风险**：触及止损时果断止损
8. **相信原始分析**：给趋势足够时间展开（至少24小时）

现在，请以专业交易员的视角，**首先回顾原始开仓信号，然后验证其是否依然有效**，最后给出操作建议。返回纯JSON格式：
"""
        
        return prompt
    
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 🔥🔥🔥 超短线交易系统（独立模块）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    async def analyze_with_scalping(
        self,
        market_data: Dict[str, Any],
        positions: List[Dict[str, Any]] = None,
        signal_history: List[Dict[str, Any]] = None,
        market_context: Dict[str, Any] = None
    ) -> TradingDecision:
        """
        带超短线支持的分析方法（插件式）
        
        流程：
        1. 先检查超短线条件
        2. 如果满足，返回超短线信号
        3. 否则，调用原有analyze()方法
        
        Args:
            market_data: 市场数据
            positions: 当前持仓
            signal_history: 信号历史
            market_context: 市场上下文
        
        Returns:
            TradingDecision
        """
        symbol = market_data['symbol']
        
        # 🔥 步骤1：检查超短线条件
        if ShortTermStrategy.is_enabled(symbol):
            logger.info(f"🔥 {symbol} 检查超短线策略条件")
            
            # 检查市场环境
            env_check = ShortTermStrategy.check_market_environment(market_data)
            
            if env_check['suitable']:
                # 计算微观趋势对齐
                multi_tf = market_data.get('multi_timeframe', {})
                trend_result = ShortTermStrategy.calculate_micro_trend_alignment(
                    multi_tf.get('5m', []),
                    multi_tf.get('15m', []),
                    multi_tf.get('1h', [])
                )
                
                if trend_result['score'] >= 85:
                    logger.info(f"🚀 {symbol} 微观趋势对齐{trend_result['score']}/100，尝试超短线策略")
                    
                    # 计算V5评分
                    v5_scores = ShortTermStrategy.calculate_v5_score(market_data)
                    
                    # 计算信号质量
                    quality_result = ShortTermStrategy.calculate_signal_quality(v5_scores, market_data)
                    
                    # 判断方向
                    if v5_scores['long_score'] > v5_scores['short_score']:
                        side = 'long'
                        v5_score = v5_scores['long_score']
                        signal_quality = quality_result['long_quality']
                    else:
                        side = 'short'
                        v5_score = v5_scores['short_score']
                        signal_quality = quality_result['short_quality']
                    
                    # 检查阈值
                    if v5_score >= ShortTermStrategy.V5_THRESHOLD and signal_quality >= ShortTermStrategy.SIGNAL_QUALITY_THRESHOLD:
                        logger.info(f"✅ {symbol} 超短线V5={v5_score:.1f}/100, 质量={signal_quality:.1f}/100, 通过阈值")
                        
                        # 生成超短线信号
                        decision = await self._generate_short_term_signal(
                            symbol, market_data, side, v5_scores, quality_result, trend_result
                        )
                        
                        return decision
                    else:
                        logger.info(f"⚪ {symbol} 超短线评分不足: V5={v5_score:.1f}<{ShortTermStrategy.V5_THRESHOLD} 或 质量={signal_quality:.1f}<{ShortTermStrategy.SIGNAL_QUALITY_THRESHOLD}")
                else:
                    logger.info(f"⚪ {symbol} 微观趋势对齐不足: {trend_result['score']}/100<85")
            else:
                logger.info(f"⚪ {symbol} 市场环境不适合超短线: {env_check['reason']}")
        
        # 🔥 步骤2：调用原有analyze()方法
        return await self.analyze(market_data, positions, signal_history, market_context)
    
    async def _generate_short_term_signal(
        self,
        symbol: str,
        market_data: Dict[str, Any],
        side: str,
        strategy_type: str,  # 🔥 新增参数：子策略类型
        v5_scores: Dict[str, Any],
        quality_result: Dict[str, Any],
        trend_result: Dict[str, Any]
    ) -> TradingDecision:
        """
        生成超短线交易信号
        
        Args:
            symbol: 交易对
            market_data: 市场数据
            side: 方向（'long'或'short'）
            strategy_type: 子策略类型（'micro_trend'/'quick_breakout'/'reversal'）
            v5_scores: V5评分
            quality_result: 信号质量评分
            trend_result: 趋势对齐结果
        
        Returns:
            TradingDecision
        """
        # 🔥 检查是否已执行过信号（只有执行后才停止生成）
        import time
        if symbol in self.executed_signals:
            last_executed = self.executed_signals[symbol]
            # 执行信号后永久停止生成，直到平仓
            logger.info(f"⏭️ {symbol} 已执行信号，停止生成新信号（交给持仓管理）")
            return None
        
        current_price = float(market_data.get('price', {}).get('current', 0))
        indicators = market_data.get('indicators', {})
        
        # 风控验证
        risk_validation = self.short_term_risk_control.validate_all(
            symbol,
            market_data,
            current_price,
            side,
            position_size=500,  # 超短线使用较小仓位
            leverage=10
        )
        
        if not risk_validation['passed']:
            logger.warning(f"❌ {symbol} 超短线风控验证失败: {', '.join(risk_validation['failed_checks'])}")
            return TradingDecision(
                symbol=symbol,
                action='hold',
                entry_price=current_price,
                stop_loss=current_price * 0.99,
                take_profit=current_price * 1.01,
                position_size=0,
                leverage=1,
                confidence=0,
                trading_strategy=f'scalping_{strategy_type}',
                expected_duration='1h',
                reasoning=f"超短线风控验证失败: {', '.join(risk_validation['failed_checks'])}",
                timestamp=datetime.now()
            )
        
        # 获取止损止盈
        stop_loss_info = risk_validation['details']['stop_loss']
        stop_loss = stop_loss_info['stop_loss']
        stop_loss_pct = stop_loss_info['stop_loss_pct']
        
        # 计算止盈
        take_profit_pct = stop_loss_pct * ShortTermStrategy.TARGET_PROFIT_RATIO
        
        if side == 'long':
            take_profit = current_price * (1 + take_profit_pct)
        else:
            take_profit = current_price * (1 - take_profit_pct)
        
        # 计算置信度
        v5_score = v5_scores['long_score'] if side == 'long' else v5_scores['short_score']
        signal_quality = quality_result['long_quality'] if side == 'long' else quality_result['short_quality']
        confidence = (v5_score / 100 * 0.6 + signal_quality / 100 * 0.4)
        
        # 生成reasoning
        reasoning = f"""【超短线交易信号 - {strategy_type.upper()}】

📊 策略类型: {strategy_type}
- 微趋势跟随: 顺势而为，稳定性高
- 快速突破: 捕捉爆发，盈亏比高
- 反转捕捉: 逆势抄底/摸顶，高风险高回报

📈 评分详情:
- V5开仓评分: {v5_score:.1f}/100 (阈值{ShortTermStrategy.V5_THRESHOLD})
- 信号质量: {signal_quality:.1f}/100 (阈值{ShortTermStrategy.SIGNAL_QUALITY_THRESHOLD})
- 微观趋势对齐: {trend_result['score']}/100

🎯 交易参数:
- 方向: {side.upper()}
- 入场: {current_price:.2f}
- 止损: {stop_loss:.2f} ({stop_loss_pct*100:.2f}%)
- 止盈: {take_profit:.2f} ({take_profit_pct*100:.2f}%)
- 盈亏比: 1:{ShortTermStrategy.TARGET_PROFIT_RATIO}
- 预期持仓: 30-90分钟

🛡️ 风控验证: 已通过

⚠️ 超短线风险提示:
1. 快进快出，不恋战
2. 严格止损，保护本金
3. 持仓时间<2小时
4. 浮盈0.5%立即移保本
"""
        
        # 记录交易
        self.short_term_risk_control.record_trade(symbol, side)
        
        logger.info(f"🚀 {symbol} 生成超短线{side}信号 @{current_price:.2f}, 置信度{confidence:.2%}")
        
        return TradingDecision(
            symbol=symbol,
            action=side,
            entry_price=current_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            position_size=500,
            leverage=10,
            confidence=confidence,
            trading_strategy=f'scalping_{strategy_type}',
            expected_duration='1h',
            reasoning=reasoning,
            timestamp=datetime.now(),
            strategy_details={
                'v5_score': v5_score,
                'signal_quality': signal_quality,
                'micro_trend_alignment': trend_result['score'],
                'strategy_type': strategy_type,
                'risk_validation': risk_validation
            }
        )
    
    def _filter_smc_for_prompt(
        self,
        smc_analysis: Dict,
        strategy_type: str
    ) -> Dict:
        """
        🔥 智能过滤SMC数据用于AI Prompt展示
        
        核心原则：
        - 数据仍然完整保存在market_data中
        - 评分功能（_score_historical_ob等）仍然可以访问8h/12h/1d
        - 只是过滤传给AI Prompt的展示内容，避免AI被长周期误导
        
        Args:
            smc_analysis: 完整的SMC分析数据
            strategy_type: 策略类型
        
        Returns:
            过滤后的SMC数据（用于AI Prompt展示）
        """
        if strategy_type == 'smc_hybrid':
            # 中线策略（6小时-3天）：展示所有周期
            prompt_timeframes = ['5m', '15m', '1h', '4h', '8h', '1d']
            
        elif strategy_type in ['smc_trend', 'smc_ranging']:
            # 短线策略（1-4小时）：只展示短周期
            # ✅ 但8h/12h/1d数据仍然保留用于评分！
            prompt_timeframes = ['5m', '15m', '1h', '4h']
            
        elif strategy_type.startswith('scalping_'):
            # 超短线（15-90分钟）：只展示超短周期
            prompt_timeframes = ['1m', '5m', '15m', '1h']
            
        else:
            # 默认：展示所有
            prompt_timeframes = list(smc_analysis.keys())
        
        # 过滤用于AI Prompt展示的数据
        filtered_for_prompt = {}
        for tf in prompt_timeframes:
            if tf in smc_analysis:
                filtered_for_prompt[tf] = smc_analysis[tf]
        
        logger.info(f"🔍 {strategy_type} - AI Prompt展示周期：{list(filtered_for_prompt.keys())}")
        logger.debug(f"⚠️ 完整数据仍保留所有周期：{list(smc_analysis.keys())}（用于评分功能）")
        
        # ✅ 关键：原始smc_analysis仍然完整保留在market_data中
        # 评分函数（_score_historical_ob、identify_market_regime等）仍然可以访问所有数据
        
        return filtered_for_prompt
    
    def _select_short_term_substrategy(
        self,
        market_data: Dict[str, Any],
        trend_result: Dict[str, Any]
    ) -> str:
        """
        选择超短线子策略
        
        策略选择逻辑：
        1. 微趋势跟随（主力70%）：5m/15m强趋势对齐 + ADX>25
        2. 快速突破（辅助20%）：价格接近关键位 + 成交量放大 + 订单簿失衡
        3. 反转捕捉（机会10%）：RSI极端 + 强OB位 + Delta反转
        
        Returns:
            'micro_trend' | 'quick_breakout' | 'reversal'
        """
        indicators = market_data.get('indicators', {})
        orderbook = market_data.get('orderbook', {})
        
        adx = indicators.get('ADX', indicators.get('adx', 0))
        rsi = indicators.get('RSI', indicators.get('rsi', 50))
        bid_ask_ratio = orderbook.get('bid_ask_ratio', 1.0)
        
        # 策略1：微趋势跟随（优先级最高）
        if trend_result['aligned'] and adx > 25:
            logger.info(f"🎯 选择策略: 微趋势跟随（ADX={adx:.1f}, 趋势对齐={trend_result['score']}/100）")
            return 'micro_trend'
        
        # 策略2：快速突破
        if abs(bid_ask_ratio - 1.0) > 0.5:
            logger.info(f"🎯 选择策略: 快速突破（订单簿比率={bid_ask_ratio:.2f}）")
            return 'quick_breakout'
        
        # 策略3：反转捕捉
        if rsi > 75 or rsi < 25:
            logger.info(f"🎯 选择策略: 反转捕捉（RSI={rsi:.1f}）")
            return 'reversal'
        
        # 默认：微趋势跟随
        logger.info(f"🎯 选择策略: 微趋势跟随（默认）")
        return 'micro_trend'
    
    def _select_short_term_substrategy_v2(
        self,
        symbol: str,
        market_data: Dict[str, Any],
        trend_result: Dict[str, Any],
        v5_scores: Dict[str, Any]
    ) -> Optional[tuple]:
        """
        🔥 方案C：智能选择超短线子策略（改进版：趋势优先）
        
        核心改进：
        - 先判断多周期趋势方向，再选择策略
        - 区间交易时根据趋势选择方向（不盲目抄底）
        - Pin Bar必须符合趋势才有效
        
        Returns:
            (strategy_type, side) 或 None
        """
        indicators = market_data.get('indicators', {})
        smc_analysis = market_data.get('smc_analysis', {})
        multi_tf = market_data.get('multi_timeframe', {})
        
        micro_align_score = trend_result['score']
        adx = indicators.get('ADX', indicators.get('adx', 0))
        rsi = indicators.get('RSI', indicators.get('rsi', 50))
        
        long_score = v5_scores['long_score']
        short_score = v5_scores['short_score']
        
        # 🔥 新增：多周期趋势判断（关键改进）
        trend_alignment = self._calculate_multi_timeframe_trend(market_data)
        
        # 如果趋势明确，优先顺势交易
        if trend_alignment['score'] < -50:  # 明确下跌趋势
            # 在下跌趋势中，优先做空
            if short_score >= 45:
                logger.info(f"🎯 {symbol} - 下跌趋势明确(score={trend_alignment['score']:.0f})，寻找做空机会")
                # 检查是否在反弹位置
                if self._is_at_resistance_in_downtrend(market_data):
                    logger.info(f"✅ {symbol} - 选择策略: trend_following 做空（反弹到阻力位）")
                    return ('trend_following', 'short')
                elif micro_align_score >= 40:
                    logger.info(f"✅ {symbol} - 选择策略: micro_trend 做空（趋势延续）")
                    return ('micro_trend', 'short')
        
        elif trend_alignment['score'] > 50:  # 明确上涨趋势
            # 在上涨趋势中，优先做多
            if long_score >= 45:
                logger.info(f"🎯 {symbol} - 上涨趋势明确(score={trend_alignment['score']:.0f})，寻找做多机会")
                # 检查是否在回调位置
                if self._is_at_support_in_uptrend(market_data):
                    logger.info(f"✅ {symbol} - 选择策略: trend_following 做多（回调到支撑位）")
                    return ('trend_following', 'long')
                elif micro_align_score >= 40:
                    logger.info(f"✅ {symbol} - 选择策略: micro_trend 做多（趋势延续）")
                    return ('micro_trend', 'long')
        
        # 🔥 区间震荡时的处理（重要改进）
        else:
            logger.info(f"📊 {symbol} - 区间震荡(score={trend_alignment['score']:.0f})，检查区间位置")
            
            # 获取区间位置
            range_info = self._get_range_position(symbol, market_data)
            
            if range_info is not None:
                # 兼容新旧返回值
                range_position = range_info['position'] if isinstance(range_info, dict) else range_info
                
                # 在区间上部 + 短期下跌 = 做空
                if range_position > 60 and trend_alignment['m15_trend'] == 'bearish':
                    if short_score >= 40:
                        logger.info(f"✅ {symbol} - 选择策略: range_trading 做空（区间上部{range_position:.0f}% + 15M下跌）")
                        return ('range_trading', 'short')
                
                # 在区间下部 + 短期上涨 = 做多
                elif range_position < 40 and trend_alignment['m15_trend'] == 'bullish':
                    if long_score >= 40:
                        logger.info(f"✅ {symbol} - 选择策略: range_trading 做多（区间下部{range_position:.0f}% + 15M上涨）")
                        return ('range_trading', 'long')
                
                # 区间中部，等待更好的位置
                else:
                    logger.info(f"⏳ {symbol} - 区间中部{range_position:.0f}%，等待更好的入场位置")
                    return None
        
        # 策略2：快速突破（保留但降低优先级）
        if micro_align_score >= 40:
            breakout_result = self._detect_breakout(symbol, market_data, smc_analysis)
            if breakout_result:
                breakout_direction = breakout_result['direction']
                breakout_type = breakout_result['type']
                
                # 突破必须符合大趋势
                if breakout_direction == 'long' and trend_alignment['score'] >= 0 and long_score >= 45:
                    logger.info(f"🎯 {symbol} - 选择策略: quick_breakout 做多（突破类型={breakout_type}）")
                    return ('quick_breakout', 'long')
                elif breakout_direction == 'short' and trend_alignment['score'] <= 0 and short_score >= 45:
                    logger.info(f"🎯 {symbol} - 选择策略: quick_breakout 做空（突破类型={breakout_type}）")
                    return ('quick_breakout', 'short')
        
        logger.info(f"⚪ {symbol} - 无合适的超短线子策略（趋势不明确或位置不佳）")
        return None
    
    def detect_trend_reversal(self, market_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        🔥 反转检测器（防止逆新趋势开仓）
        
        检测4个反转信号：
        1. 短期vs长期趋势冲突（最重要）
        2. 突破关键OB
        3. 短期Delta vs 长期Delta冲突
        4. RSI背离
        
        Returns:
            {
                'is_reversal': bool,  # 是否发生反转
                'new_direction': str,  # 'long'/'short'/None
                'confidence': float,  # 反转置信度（0-100）
                'reason': str  # 反转理由
            }
        """
        indicators = market_data.get('indicators', {})
        multi_tf = market_data.get('multi_timeframe', {})
        delta_analysis = market_data.get('delta_analysis', {})
        smc_analysis = market_data.get('smc_analysis', {})
        
        price = float(market_data.get('price', {}).get('current', 0))
        
        # 🔥 检测1：短周期vs长周期趋势冲突（最重要！）
        klines_5m = multi_tf.get('5m', [])
        klines_1h = multi_tf.get('1h', [])
        klines_4h = multi_tf.get('4h', [])
        
        if len(klines_5m) < 12 or len(klines_1h) < 16 or len(klines_4h) < 18:
            return {'is_reversal': False, 'new_direction': None, 'confidence': 0, 'reason': '数据不足'}
        
        # 🔥 处理K线数据格式（可能是DataFrame或list）
        import pandas as pd
        
        # 转换为统一格式（提取close价格）
        def extract_close_prices(klines):
            """提取K线收盘价"""
            if isinstance(klines, pd.DataFrame):
                return klines['close'].values
            elif isinstance(klines, list) and len(klines) > 0:
                # 检查第一个元素的类型
                if isinstance(klines[0], dict):
                    return [float(k['close']) for k in klines]
                elif isinstance(klines[0], (list, tuple)):
                    # K线格式：[timestamp, open, high, low, close, volume]
                    return [float(k[4]) for k in klines]
                else:
                    # 直接是数值
                    return [float(k) for k in klines]
            else:
                return []
        
        close_5m = extract_close_prices(klines_5m)
        close_1h = extract_close_prices(klines_1h)
        close_4h = extract_close_prices(klines_4h)
        
        if len(close_5m) < 12 or len(close_1h) < 16 or len(close_4h) < 18:
            return {'is_reversal': False, 'new_direction': None, 'confidence': 0, 'reason': '数据不足'}
        
        # 短周期趋势（最近1小时，12根5m K线）
        short_trend = (close_5m[-1] - close_5m[-12]) / close_5m[-12]
        
        # 长周期趋势（过去12小时，12根1h K线）
        long_trend_1h = (close_1h[-1] - close_1h[-12]) / close_1h[-12]
        
        # 超长周期趋势（过去3天，18根4h K线）
        long_trend_4h = (close_4h[-1] - close_4h[-18]) / close_4h[-18]
        
        reversal_signals = []
        reversal_confidence = 0
        
        # 信号1：短周期vs长周期方向冲突（核心）
        if short_trend > 0.01 and long_trend_1h < -0.03:
            # 短期上涨>1%，但长期下跌>3% → 可能见底反转
            reversal_signals.append(f"短期上涨{short_trend*100:.1f}% vs 长期下跌{abs(long_trend_1h)*100:.1f}%")
            reversal_confidence += 30
        elif short_trend < -0.01 and long_trend_1h > 0.03:
            # 短期下跌>1%，但长期上涨>3% → 可能见顶反转
            reversal_signals.append(f"短期下跌{abs(short_trend)*100:.1f}% vs 长期上涨{long_trend_1h*100:.1f}%")
            reversal_confidence += 30
        
        # 🔥 检测2：价格突破关键OB（强反转信号）
        order_blocks = smc_analysis.get('order_blocks', [])
        
        # 检查是否突破强力OB
        if isinstance(order_blocks, list):
            for ob in order_blocks:
                # 跳过非字典类型的元素
                if not isinstance(ob, dict):
                    continue
                
                try:
                    ob_high = float(ob.get('high', 0))
                    ob_low = float(ob.get('low', 0))
                    ob_strength = ob.get('strength', 'weak')
                    ob_type = ob.get('type', '')
                    
                    # 向上突破熊OB（可能反转上涨）
                    if ob_type == 'bearish' and ob_strength in ['strong', 'medium']:
                        if ob_high > 0 and price > ob_high * 1.005:  # 突破上沿0.5%
                            reversal_signals.append(f"突破熊OB上沿（{ob_strength}）")
                            reversal_confidence += 25
                            break
                    
                    # 向下突破牛OB（可能反转下跌）
                    if ob_type == 'bullish' and ob_strength in ['strong', 'medium']:
                        if ob_low > 0 and price < ob_low * 0.995:  # 突破下沿0.5%
                            reversal_signals.append(f"突破牛OB下沿（{ob_strength}）")
                            reversal_confidence += 25
                            break
                except (ValueError, TypeError, AttributeError) as e:
                    # 跳过格式错误的OB数据
                    continue
        
        # 🔥 检测3：短周期Delta vs 长周期Delta冲突
        delta_5m = delta_analysis.get('delta_5m', 0)
        delta_1h = delta_analysis.get('delta_1h', 0)
        
        # 短期买压 vs 长期卖压
        if delta_5m > 0 and delta_1h < 0 and abs(delta_5m) > abs(delta_1h) * 0.3:
            reversal_signals.append("短期买压强 vs 长期卖压")
            reversal_confidence += 20
        # 短期卖压 vs 长期买压
        elif delta_5m < 0 and delta_1h > 0 and abs(delta_5m) > abs(delta_1h) * 0.3:
            reversal_signals.append("短期卖压强 vs 长期买压")
            reversal_confidence += 20
        
        # 🔥 检测4：RSI背离（辅助）
        rsi = indicators.get('RSI', indicators.get('rsi', 50))
        
        # 底背离：价格创新低，RSI不创新低
        if long_trend_4h < -0.1 and short_trend > 0.02 and rsi > 35:
            reversal_signals.append("底背离（RSI>35但价格下跌）")
            reversal_confidence += 15
        # 顶背离：价格创新高，RSI不创新高
        elif long_trend_4h > 0.1 and short_trend < -0.02 and rsi < 65:
            reversal_signals.append("顶背离（RSI<65但价格上涨）")
            reversal_confidence += 15
        
        # 综合判断
        is_reversal = reversal_confidence >= 50  # 至少2个信号且总分≥50
        
        if is_reversal:
            # 判断新方向
            if short_trend > 0:
                new_direction = 'long'  # 反转向上
            else:
                new_direction = 'short'  # 反转向下
            
            reason = f"反转信号（{reversal_confidence}分）: {', '.join(reversal_signals)}"
            
            return {
                'is_reversal': True,
                'new_direction': new_direction,
                'confidence': reversal_confidence,
                'reason': reason
            }
        else:
            return {
                'is_reversal': False,
                'new_direction': None,
                'confidence': reversal_confidence,
                'reason': f"无明显反转（{reversal_confidence}分）"
            }
    
    def _get_range_position(self, symbol: str, market_data: Dict[str, Any], silent: bool = False) -> Optional[Union[float, Dict[str, Any]]]:
        """
        计算当前价格在区间中的位置（0-100%）
        
        🔥 V3.0 多级区间版：
        1. 同时识别大区间和小区间
        2. 计算区间有效性得分
        3. 支持多级区间共振
        4. 动态止盈止损优化
        
        Args:
            symbol: 交易对
            market_data: 市场数据
            silent: 是否静默模式（不输出日志）
        
        Returns:
            Dict: {
                'position': float,  # 主区间位置百分比
                'range_high': float,
                'range_low': float,
                'range_width_pct': float,
                'is_valid': bool,
                'breakout_detected': bool,
                'breakout_direction': 'up'/'down'/None,
                'touches': {'high': int, 'low': int},
                'duration': int,
                'timeframe': str,
                'validity_score': float,  # 🔥 区间有效性得分
                'multi_level': {  # 🔥 多级区间信息
                    'major': {...},  # 大区间
                    'minor': {...},  # 小区间
                    'resonance': bool,  # 是否共振
                    'resonance_strength': float  # 共振强度
                }
            }
        """
        multi_tf = market_data.get('multi_timeframe', {})
        current_price = float(market_data.get('price', {}).get('current', 0))
        
        # ═══════════════════════════════════════════════════════
        # 🔥 V3.0: 多级区间识别
        # ═══════════════════════════════════════════════════════
        
        # 获取多个周期的K线
        klines_1h = multi_tf.get('1h', [])
        klines_15m = multi_tf.get('15m', [])
        klines_5m = multi_tf.get('5m', [])
        
        # 计算函数：提取并分析一个周期的区间
        def analyze_single_range(
            klines: List, 
            timeframe: str, 
            lookback: int, 
            min_touches: int = 2
        ) -> Optional[Dict[str, Any]]:
            """分析单个时间周期的区间"""
            if not klines or len(klines) < lookback // 2:
                return None
            
            # 使用最近的K线
            recent_klines = klines[-lookback:] if len(klines) >= lookback else klines
            
            # 提取价格数据
            highs = []
            lows = []
            closes = []
            volumes = []
            
            for k in recent_klines:
                if isinstance(k, dict):
                    highs.append(float(k.get('high', 0)))
                    lows.append(float(k.get('low', 0)))
                    closes.append(float(k.get('close', 0)))
                    volumes.append(float(k.get('volume', 0)))
                elif isinstance(k, (list, tuple)) and len(k) > 5:
                    highs.append(float(k[2]))
                    lows.append(float(k[3]))
                    closes.append(float(k[4]))
                    volumes.append(float(k[5]) if len(k) > 5 else 0)
            
            if not highs or not lows:
                return None
            
            # 寻找真正的区间边界（使用密度聚类）
            range_high, high_touches = self._find_range_boundary(highs, 'high')
            range_low, low_touches = self._find_range_boundary(lows, 'low')
            
            if not range_high or not range_low or range_high <= range_low:
                # 退回到简单方法
                range_high = max(highs)
                range_low = min(lows)
                high_touches = sum(1 for h in highs if abs(h - range_high) / range_high < 0.015)
                low_touches = sum(1 for l in lows if abs(l - range_low) / range_low < 0.015)
            
            # 🔥 新增：验证区间震荡性
            oscillation_info = self._validate_range_oscillation(
                highs, lows, closes, range_high, range_low
            )
            
            range_width = range_high - range_low
            if range_width == 0:
                return None
            
            range_width_pct = range_width / range_low * 100
            position = (current_price - range_low) / range_width * 100
            position = max(-10, min(110, position))
            
            # 计算成交量特征
            avg_volume = sum(volumes) / len(volumes) if volumes else 0
            recent_volume = volumes[-3:] if len(volumes) >= 3 else volumes
            volume_ratio = (sum(recent_volume) / len(recent_volume) / avg_volume) if avg_volume > 0 else 1.0
            
            # 🔥 突破检测与区间失效标记
            breakout_detected = False
            breakout_direction = None
            range_invalidated = False  # 新增：区间是否失效
            new_range_forming = False  # 新增：是否正在形成新区间
            
            if position > 101.5:
                breakout_detected = True
                breakout_direction = 'up'
                
                # 🔥 检查是否真突破（需要多重确认）
                # 条件1：连续N根K线收在区间外
                consecutive_breaks = 0
                for i in range(-1, max(-6, -len(closes)), -1):
                    if closes[i] > range_high * 1.01:
                        consecutive_breaks += 1
                    else:
                        break
                
                # 条件2：成交量确认
                volume_confirmed = volume_ratio > 1.3
                
                # 条件3：没有立即回落
                no_immediate_pullback = closes[-1] > range_high
                
                if consecutive_breaks >= 3 and volume_confirmed and no_immediate_pullback:
                    range_invalidated = True
                    logger.warning(f"🚨 区间完全失效：向上突破确认，连续{consecutive_breaks}根K线")
                    new_range_forming = True
                    
            elif position < -1.5:
                breakout_detected = True
                breakout_direction = 'down'
                
                # 类似的向下突破验证
                consecutive_breaks = 0
                for i in range(-1, max(-6, -len(closes)), -1):
                    if closes[i] < range_low * 0.99:
                        consecutive_breaks += 1
                    else:
                        break
                
                volume_confirmed = volume_ratio > 1.3
                no_immediate_pullback = closes[-1] < range_low
                
                if consecutive_breaks >= 3 and volume_confirmed and no_immediate_pullback:
                    range_invalidated = True
                    logger.warning(f"🚨 区间完全失效：向下突破确认，连续{consecutive_breaks}根K线")
                    new_range_forming = True
            
            # 计算有效性得分（0-100）
            base_validity = self._calculate_range_validity(
                high_touches, low_touches, 
                range_width_pct, len(recent_klines),
                volume_ratio
            )
            
            # 🔥 根据震荡验证调整有效性得分
            if oscillation_info.get('is_valid'):
                validity_score = min(100, base_validity * 1.2)  # 震荡验证通过，加分20%
            elif oscillation_info.get('crosses', 0) < 2:
                validity_score = base_validity * 0.5  # 几乎没有震荡，减分50%
            else:
                validity_score = base_validity * 0.8  # 震荡不足，减分20%
            
            # 🔥 计算触碰对称性
            touch_symmetry = high_touches / low_touches if low_touches > 0 else 999
            is_symmetric = 0.3 <= touch_symmetry <= 3.0  # 对称范围
            
            return {
                'range_high': range_high,
                'range_low': range_low,
                'range_width_pct': range_width_pct,
                'position': position,
                'touches': {'high': high_touches, 'low': low_touches},
                'touch_symmetry': touch_symmetry,  # 新增：触碰对称性
                'is_symmetric': is_symmetric,  # 新增：是否对称
                'duration': len(recent_klines),
                'timeframe': timeframe,
                'breakout_detected': breakout_detected,
                'breakout_direction': breakout_direction,
                'range_invalidated': range_invalidated,  # 新增：区间失效标记
                'new_range_forming': new_range_forming,  # 新增：新区间形成中
                'validity_score': validity_score,
                'is_valid': validity_score >= 60 and not range_invalidated,  # 失效的区间无效
                'volume_ratio': volume_ratio,
                # 🔥 新增震荡验证信息
                'oscillation_validated': oscillation_info.get('is_valid', False),
                'crosses': oscillation_info.get('crosses', 0),
                'oscillations': oscillation_info.get('oscillations', 0),
                'in_range_ratio': oscillation_info.get('in_range_ratio', 0)
            }
        
        # ═══════════════════════════════════════════════════════
        # Step 1: 分析大区间（1H）
        # ═══════════════════════════════════════════════════════
        
        major_range = None
        if klines_1h and len(klines_1h) >= 24:
            major_range = analyze_single_range(klines_1h, '1h', 48, min_touches=2)
        
        # ═══════════════════════════════════════════════════════
        # Step 2: 分析小区间（15M） - 🔥 改进：先常规分析
        # ═══════════════════════════════════════════════════════
        
        minor_range = None
        if klines_15m and len(klines_15m) >= 32:
            # 🔥 改进：先尝试常规分析
            regular_minor = analyze_single_range(klines_15m, '15m', 48, min_touches=2)
            
            # 验证常规区间是否有效（价格必须在合理范围内）
            if regular_minor and -5 <= regular_minor['position'] <= 105:
                minor_range = regular_minor
                logger.debug(f"使用常规15m区间，位置{regular_minor['position']:.1f}%")
            else:
                # 常规区间无效，尝试找突破后的新区间
                if major_range:
                    post_breakout = self._find_post_breakout_range(klines_15m, '15m', major_range)
                    if post_breakout and -3 <= post_breakout['position'] <= 103:
                        minor_range = post_breakout
                        logger.debug(f"使用突破后新区间，位置{post_breakout['position']:.1f}%")
                    else:
                        # 都不合适，尝试缩短lookback
                        short_minor = analyze_single_range(klines_15m, '15m', 24, min_touches=2)
                        if short_minor and -5 <= short_minor['position'] <= 105:
                            minor_range = short_minor
                            logger.debug(f"使用短期15m区间(24根)，位置{short_minor['position']:.1f}%")
        elif klines_5m and len(klines_5m) >= 50:
            # 如果没有15m数据，使用5m
            minor_range = analyze_single_range(klines_5m, '5m', 96, min_touches=2)
        
        # ═══════════════════════════════════════════════════════
        # Step 3: 检测多级区间共振
        # ═══════════════════════════════════════════════════════
        
        resonance = False
        resonance_strength = 0.0
        
        if major_range and minor_range:
            major_pos = major_range['position']
            minor_pos = minor_range['position']
            
            # 🔥🔥 修复Bug 4+6：判断是否共振前，必须确保两个位置都在0-100范围内
            # 负数表示已突破下边界，>100表示已突破上边界，不应该判定为共振
            if 0 <= major_pos <= 100 and 0 <= minor_pos <= 100:
                # 判断是否共振：两个区间都在极端位置
                if (major_pos >= 75 and minor_pos >= 70) or (major_pos <= 25 and minor_pos <= 30):
                    resonance = True
                    # 计算共振强度
                    if major_pos >= 75:  # 做空共振
                        # 此时已确保在0-100内，不需要再clip
                        resonance_strength = abs((major_pos - 50) / 50) * abs((minor_pos - 50) / 50)
                    else:  # 做多共振
                        resonance_strength = abs((50 - major_pos) / 50) * abs((50 - minor_pos) / 50)
                    
                    if not silent:
                        logger.info(f"🔥 {symbol} - 多级区间共振！大区间{major_pos:.0f}%，小区间{minor_pos:.0f}%，强度{resonance_strength:.2f}")
            else:
                # 位置超出区间，不是共振，可能是突破
                logger.debug(f"📍 {symbol} - 位置超出区间范围（大区间{major_pos:.0f}%，小区间{minor_pos:.0f}%），不判定为共振")
        
        # ═══════════════════════════════════════════════════════
        # Step 4: 🔥 改进版：智能选择主区间（增加震荡验证）
        # ═══════════════════════════════════════════════════════
        
        # 判断区间状态
        def determine_range_state(range_data: Dict[str, Any]) -> str:
            """判断区间的当前状态（改进版，带容忍度和震荡验证）"""
            if not range_data:
                return None
            
            position = range_data['position']
            touches = range_data['touches']
            validity_score = range_data['validity_score']
            oscillation_validated = range_data.get('oscillation_validated', False)
            
            # 🔥 容忍度设置：允许价格稍微超出区间
            TOLERANCE = 3.0
            
            # 判断状态
            # 1. 明显突破（超出10%以上）- 放宽标准
            if position < -10 or position > 110:
                return RangeState.BROKEN
            
            # 2. 有明确的突破信号才判定BROKEN
            elif range_data.get('breakout_detected'):
                # 但如果只是轻微越界，不急于判定BROKEN
                if -5 <= position <= 105:
                    return RangeState.BREAKING  # 改为BREAKING状态
                else:
                    return RangeState.BROKEN
            
            # 3. 弱化状态（有效性得分低或没有震荡）
            elif validity_score < 40 or (not oscillation_validated and range_data.get('crosses', 0) < 2):
                return RangeState.WEAKENING
            
            # 4. 正在突破过程中（容忍范围内）
            elif -TOLERANCE <= position < 0 or 100 < position <= 100 + TOLERANCE:
                # 在容忍范围内，视为BREAKING而非BROKEN
                return RangeState.BREAKING
            
            # 5. 价格在区间内
            elif 0 <= position <= 100:
                # 🔥 新增：震荡验证作为活跃度的重要指标
                total_touches = touches['high'] + touches['low']
                
                if oscillation_validated:
                    # 有震荡验证，直接判定为活跃
                    return RangeState.ACTIVE
                elif total_touches >= 6:
                    return RangeState.ACTIVE
                elif total_touches >= 3:
                    return RangeState.FORMING
                else:
                    return RangeState.WEAKENING
            
            # 6. 轻微越界（3%-10%）
            elif -10 < position < -TOLERANCE or 100 + TOLERANCE < position < 110:
                return RangeState.BREAKING
            
            # 7. 其他情况
            else:
                return RangeState.BROKEN
        
        # 智能选择主区间
        primary_range = None
        range_selection_reason = ""
        minor_state = determine_range_state(minor_range) if minor_range else None
        major_state = determine_range_state(major_range) if major_range else None
        
        if major_range and minor_range:
            # 🔥 新逻辑：根据状态和位置智能选择
            
            # Case 1: 小区间已突破，验证大区间是否有效
            if minor_state == RangeState.BROKEN:
                # 🔥 验证大区间是否仍然有效
                if major_state in [RangeState.ACTIVE, RangeState.FORMING, RangeState.BREAKING]:
                    primary_range = major_range
                    range_selection_reason = "小区间已突破，使用有效的大区间"
                    logger.info(f"🔄 {symbol} - 小区间失效，切换到大区间操作")
                else:
                    # 大区间也无效，需要等待新区间形成
                    logger.warning(f"⚠️ {symbol} - 大小区间都无效，暂停交易")
                    return None
            
            # Case 2: 小区间活跃且价格在内部
            elif minor_state == RangeState.ACTIVE and 10 < minor_range['position'] < 90:
                # 小区间有效且价格在内部，优先使用小区间
                primary_range = minor_range
                range_selection_reason = "小区间活跃，价格在内部"
                
                # 但如果接近大区间边界，也要考虑
                if major_range['position'] < 15:
                    logger.warning(f"⚠️ {symbol} - 虽在小区间内，但接近大区间底部{major_range['position']:.0f}%")
                elif major_range['position'] > 85:
                    logger.warning(f"⚠️ {symbol} - 虽在小区间内，但接近大区间顶部{major_range['position']:.0f}%")
            
            # Case 3: 小区间正在突破，观察是否到达大区间边界
            elif minor_state == RangeState.BREAKING:
                # 检查是否突破到大区间边界
                if (minor_range['position'] < 5 and major_range['position'] < 20) or \
                   (minor_range['position'] > 95 and major_range['position'] > 80):
                    # 接近大区间边界，使用大区间
                    primary_range = major_range
                    range_selection_reason = "小区间突破至大区间边界"
                    logger.info(f"🎯 {symbol} - 小区间突破到大区间边界，使用大区间判断")
                else:
                    # 突破但未到大区间边界，可能形成新的小区间
                    primary_range = minor_range
                    range_selection_reason = "小区间突破中，等待新区间形成"
            
            # Case 4: 小区间弱化，检查大区间
            elif minor_state == RangeState.WEAKENING:
                if major_state == RangeState.ACTIVE:
                    primary_range = major_range
                    range_selection_reason = "小区间弱化，大区间仍有效"
                else:
                    # 两个都弱，选有效性高的
                    primary_range = major_range if major_range['validity_score'] > minor_range['validity_score'] else minor_range
                    range_selection_reason = "选择有效性更高的区间"
            
            # Case 5: 默认逻辑 - 根据有效性、触碰次数和震荡验证
            else:
                # 🔥 新增：综合评分（考虑震荡验证）
                # 评分权重：震荡验证40% + 有效性30% + 触碰次数20% + 时效性10%
                minor_score = 0
                major_score = 0
                
                # 小区间评分
                if minor_range.get('oscillation_validated'):
                    minor_score += 40  # 震荡验证通过，获得满分
                else:
                    minor_score += minor_range.get('crosses', 0) * 5  # 每次穿越5分，最多40分
                
                minor_score += minor_range['validity_score'] * 0.3  # 有效性30%
                minor_score += min(20, (minor_range['touches']['high'] + minor_range['touches']['low']) * 2)  # 触碰20%
                minor_score += 10 if minor_range['timeframe'] == '15m' else 5  # 短周期加分
                
                # 大区间评分
                if major_range.get('oscillation_validated'):
                    major_score += 40  # 震荡验证通过
                else:
                    major_score += major_range.get('crosses', 0) * 5  # 每次穿越5分
                
                major_score += major_range['validity_score'] * 0.3  # 有效性30%
                major_score += min(20, (major_range['touches']['high'] + major_range['touches']['low']) * 2)  # 触碰20%
                major_score += 10 if major_range['timeframe'] == '1h' else 5  # 大周期稳定性加分
                
                # 🔥 检查位置一致性
                position_diff = abs(major_range['position'] - minor_range['position'])
                if position_diff > 40:
                    # 位置差异过大，选择更可靠的
                    if minor_range.get('oscillation_validated') and not major_range.get('oscillation_validated'):
                        primary_range = minor_range
                        range_selection_reason = f"小区间震荡验证通过（位置差异{position_diff:.0f}%）"
                    elif major_range.get('oscillation_validated') and not minor_range.get('oscillation_validated'):
                        primary_range = major_range
                        range_selection_reason = f"大区间震荡验证通过（位置差异{position_diff:.0f}%）"
                    else:
                        # 都没有震荡或都有震荡，可能不适合区间交易
                        logger.warning(f"⚠️ 大小区间位置差异{position_diff:.0f}%，可能不适合区间交易")
                        if minor_score > major_score * 1.2:
                            primary_range = minor_range
                            range_selection_reason = f"小区间更可靠（差异{position_diff:.0f}%，得分{minor_score:.0f}）"
                        else:
                            primary_range = major_range
                            range_selection_reason = f"大区间更稳定（差异{position_diff:.0f}%，得分{major_score:.0f}）"
                else:
                    # 位置一致，选择得分更高的
                    if minor_score > major_score:
                        primary_range = minor_range
                        range_selection_reason = f"小区间综合评分更高({minor_score:.0f} vs {major_score:.0f})"
                    else:
                        primary_range = major_range
                        range_selection_reason = f"大区间综合评分更高({major_score:.0f} vs {minor_score:.0f})"
            
            # 记录选择原因
            logger.info(f"📊 {symbol} - 区间选择: {range_selection_reason}")
            
        elif major_range:
            primary_range = major_range
            range_selection_reason = "仅有大区间"
        elif minor_range:
            primary_range = minor_range
            range_selection_reason = "仅有小区间"
        else:
            # 都没有，返回空
            return None
        
        # 🔥 新增：判断过渡期和边界警告
        transition_info = None
        boundary_warnings = []
        
        # 检测过渡期
        if minor_state == RangeState.BROKEN and major_state == RangeState.ACTIVE:
            transition_info = {
                'in_transition': True,
                'from': 'minor',
                'to': 'major',
                'reason': '小区间突破，切换到大区间',
                'confidence_penalty': 0.1  # 过渡期置信度惩罚
            }
        
        # 检测边界共振（双重支撑/阻力）
        if major_range and minor_range:
            # 🔥🔥🔥 新增：先检查是否有区间被突破
            major_broken = major_range['position'] < 0 or major_range['position'] > 100
            minor_broken = minor_range['position'] < 0 or minor_range['position'] > 100
            
            # 🔥 只有当两个区间都未突破时，才检查双重支撑/阻力
            if not major_broken and not minor_broken:
                # 双重顶部阻力（只在区间内有效）
                if minor_range['position'] > 80 and major_range['position'] > 80:
                    boundary_warnings.append({
                        'type': 'double_resistance',
                        'severity': 'high',
                        'message': f"双重阻力区：小区间{minor_range['position']:.0f}% + 大区间{major_range['position']:.0f}%",
                        'action_impact': 'avoid_long'
                    })
                # 双重底部支撑（只在区间内有效）
                elif minor_range['position'] < 20 and major_range['position'] < 20:
                    boundary_warnings.append({
                        'type': 'double_support',
                        'severity': 'high',
                        'message': f"双重支撑区：小区间{minor_range['position']:.0f}% + 大区间{major_range['position']:.0f}%",
                        'action_impact': 'avoid_short'
                    })
            # 🔥 新增：突破警告
            elif major_broken or minor_broken:
                if major_broken and not minor_broken:
                    logger.warning(f"⚠️ {symbol} - 大区间已突破（位置{major_range['position']:.0f}%），小区间正常（{minor_range['position']:.0f}%）")
                    boundary_warnings.append({
                        'type': 'major_breakthrough',
                        'severity': 'high',
                        'message': f"大区间突破：位置{major_range['position']:.0f}%",
                        'action_impact': 'check_trend_strength'
                    })
                elif minor_broken and not major_broken:
                    logger.warning(f"⚠️ {symbol} - 小区间已突破（位置{minor_range['position']:.0f}%），大区间正常（{major_range['position']:.0f}%）")
                    boundary_warnings.append({
                        'type': 'minor_breakthrough',
                        'severity': 'medium',
                        'message': f"小区间突破：位置{minor_range['position']:.0f}%",
                        'action_impact': 'check_trend_strength'
                    })
                else:
                    logger.error(f"❌ {symbol} - 大小区间都已突破！")
                    boundary_warnings.append({
                        'type': 'full_breakthrough',
                        'severity': 'critical',
                        'message': f"全面突破：大区间{major_range['position']:.0f}%，小区间{minor_range['position']:.0f}%",
                        'action_impact': 'switch_to_trend_following'
                    })
            
            # 区间分离（小区间在大区间一端）
            if abs(minor_range['position'] - major_range['position']) > 60:
                # 🔥 严重分离：可能是区间选择错误
                position_diff = abs(minor_range['position'] - major_range['position'])
                if position_diff > 100:
                    # 位置差异超过100%，说明有区间在外面
                    logger.error(f"❌ {symbol} - 区间严重不一致(差异{position_diff:.0f}%)，拒绝交易")
                    # 选择包含当前价格的区间
                    if 0 <= major_range['position'] <= 100:
                        primary_range = major_range
                        range_selection_reason = f"区间冲突，使用包含价格的大区间"
                    elif 0 <= minor_range['position'] <= 100:
                        primary_range = minor_range
                        range_selection_reason = f"区间冲突，使用包含价格的小区间"
                    else:
                        # 都不包含当前价格，返回None
                        logger.error(f"❌ 没有有效区间包含当前价格")
                        return None
                        
                boundary_warnings.append({
                    'type': 'range_divergence',
                    'severity': 'high' if position_diff > 80 else 'medium',
                    'message': f"区间分离：位置差异{position_diff:.0f}%",
                    'action_impact': 'reduce_confidence' if position_diff < 100 else 'avoid_trading'
                })
        
        # 构造多级区间结果
        result = {
            'position': primary_range['position'],
            'range_high': primary_range['range_high'],
            'range_low': primary_range['range_low'],
            'range_width_pct': primary_range['range_width_pct'],
            'is_valid': primary_range['is_valid'],
            'breakout_detected': primary_range['breakout_detected'],
            'breakout_direction': primary_range['breakout_direction'],
            'touches': primary_range['touches'],
            'duration': primary_range['duration'],
            'timeframe': primary_range['timeframe'],
            'validity_score': primary_range['validity_score'],
            'multi_level': {
                'major': major_range,
                'minor': minor_range,
                'resonance': resonance,
                'resonance_strength': resonance_strength,
                'primary_range': primary_range['timeframe'],  # 标记使用的是哪个区间
                'selection_reason': range_selection_reason
            },
            # 🔥 新增字段
            'range_state': determine_range_state(primary_range),  # 当前区间状态
            'minor_state': minor_state,  # 小区间状态
            'major_state': major_state,  # 大区间状态
            'transition_info': transition_info,  # 过渡期信息
            'boundary_warnings': boundary_warnings  # 边界警告
        }
        
        # 日志输出（silent模式下不输出）
        if not silent:
            if major_range and minor_range:
                logger.info(
                    f"📊 {symbol} - 多级区间分析\n"
                    f"  大区间(1H): ${major_range['range_low']:.2f}-${major_range['range_high']:.2f} "
                    f"({major_range['range_width_pct']:.1f}%) | 位置{major_range['position']:.0f}% | "
                    f"触碰高{major_range['touches']['high']}/低{major_range['touches']['low']} | "
                    f"有效性{major_range['validity_score']:.0f}\n"
                    f"  小区间({minor_range['timeframe']}): ${minor_range['range_low']:.2f}-${minor_range['range_high']:.2f} "
                    f"({minor_range['range_width_pct']:.1f}%) | 位置{minor_range['position']:.0f}% | "
                    f"触碰高{minor_range['touches']['high']}/低{minor_range['touches']['low']} | "
                    f"有效性{minor_range['validity_score']:.0f}\n"
                    f"  共振: {'✅是' if resonance else '❌否'} | 强度: {resonance_strength:.2f}"
                )
            else:
                logger.info(
                    f"📊 {symbol} - 单级区间: ${primary_range['range_low']:.2f}-${primary_range['range_high']:.2f} "
                    f"({primary_range['range_width_pct']:.1f}%) | 位置{primary_range['position']:.0f}%"
                )
        
        # 🔥 新增：追踪区间历史
        self._track_range_history(symbol, result)
        
        # 🔥 输出边界警告（silent模式下不输出）
        if boundary_warnings and not silent:
            for warning in boundary_warnings:
                if warning['severity'] == 'high':
                    logger.warning(f"⚠️ {symbol} - {warning['message']} → {warning['action_impact']}")
                else:
                    logger.info(f"📌 {symbol} - {warning['message']}")
        
        return result
    
    def _validate_range_for_trading(self, range_info: Dict[str, Any], current_price: float) -> bool:
        """
        🔥 新增：验证区间是否适合交易
        
        Args:
            range_info: 区间信息
            current_price: 当前价格
            
        Returns:
            是否适合交易
        """
        if not range_info:
            return False
        
        # 1. 位置检查（最重要）
        position = range_info.get('position', -999)
        if position < -5 or position > 105:
            logger.debug(f"区间位置{position:.1f}%超出交易范围[-5%, 105%]")
            return False
        
        # 2. 宽度检查（1.5%-15%）
        width = range_info.get('range_width_pct', 0)
        if width < 1.5:
            logger.debug(f"区间宽度{width:.1f}%太窄(<1.5%)")
            return False
        if width > 15:
            logger.debug(f"区间宽度{width:.1f}%太宽(>15%)")
            return False
        
        # 3. 有效性检查
        validity_score = range_info.get('validity_score', 0)
        if validity_score < 40:
            logger.debug(f"区间有效性{validity_score:.0f}太低(<40)")
            return False
        
        # 4. 触碰次数检查
        touches = range_info.get('touches', {})
        total_touches = touches.get('high', 0) + touches.get('low', 0)
        if total_touches < 3:
            logger.debug(f"区间触碰次数{total_touches}太少(<3)")
            return False
        
        # 5. 价格一致性检查
        range_high = range_info.get('range_high', 0)
        range_low = range_info.get('range_low', 0)
        if range_high > 0 and range_low > 0:
            calculated_position = (current_price - range_low) / (range_high - range_low) * 100
            if abs(calculated_position - position) > 5:
                logger.warning(f"区间位置不一致: 报告{position:.1f}% vs 计算{calculated_position:.1f}%")
                return False
        
        return True
    
    def _track_range_history(self, symbol: str, range_info: Dict[str, Any]) -> None:
        """
        🔥 新增：追踪区间历史，用于分析区间演变
        
        Args:
            symbol: 交易对
            range_info: 区间信息
        """
        if not hasattr(self, 'range_history'):
            self.range_history = {}
        
        if symbol not in self.range_history:
            self.range_history[symbol] = {
                'major_ranges': [],
                'minor_ranges': [],
                'transitions': [],
                'last_update': datetime.now()
            }
        
        history = self.range_history[symbol]
        current_time = datetime.now()
        
        # 记录大区间变化
        if range_info.get('multi_level', {}).get('major'):
            major = range_info['multi_level']['major']
            # 检查是否需要记录（区间有显著变化）
            should_record = False
            if not history['major_ranges']:
                should_record = True
            else:
                last_major = history['major_ranges'][-1].get('range', {})
                if last_major and 'range_high' in last_major and 'range_high' in major:
                    # 检查高点或低点是否有显著变化（超过1%）
                    high_change = abs(major['range_high'] - last_major.get('range_high', 0))
                    low_change = abs(major['range_low'] - last_major.get('range_low', 0))
                    if high_change > major['range_high'] * 0.01 or low_change > major['range_low'] * 0.01:
                        should_record = True
                else:
                    should_record = True
            
            if should_record:
                history['major_ranges'].append({
                    'range': major,
                    'timestamp': current_time,
                    'state': range_info.get('major_state')
                })
                # 保留最近10个
                history['major_ranges'] = history['major_ranges'][-10:]
        
        # 记录小区间变化
        if range_info.get('multi_level', {}).get('minor'):
            minor = range_info['multi_level']['minor']
            # 检查是否需要记录（区间有显著变化）
            should_record = False
            if not history['minor_ranges']:
                should_record = True
            else:
                last_minor = history['minor_ranges'][-1].get('range', {})
                if last_minor and 'range_high' in last_minor and 'range_high' in minor:
                    # 检查高点或低点是否有显著变化（超过0.5%）
                    high_change = abs(minor['range_high'] - last_minor.get('range_high', 0))
                    low_change = abs(minor['range_low'] - last_minor.get('range_low', 0))
                    if high_change > minor['range_high'] * 0.005 or low_change > minor['range_low'] * 0.005:
                        should_record = True
                else:
                    should_record = True
            
            if should_record:
                history['minor_ranges'].append({
                    'range': minor,
                    'timestamp': current_time,
                    'state': range_info.get('minor_state')
                })
                # 保留最近20个
                history['minor_ranges'] = history['minor_ranges'][-20:]
        
        # 记录状态转换
        if range_info.get('transition_info'):
            history['transitions'].append({
                'info': range_info['transition_info'],
                'timestamp': current_time
            })
            # 保留最近5个转换
            history['transitions'] = history['transitions'][-5:]
        
        history['last_update'] = current_time
    
    def _find_range_boundary(self, prices: List[float], boundary_type: str) -> tuple:
        """
        使用密度聚类找到真正的区间边界
        
        Args:
            prices: 价格列表
            boundary_type: 'high' 或 'low'
        
        Returns:
            (boundary_price, touch_count)
        """
        if not prices:
            return None, 0
        
        # 根据类型排序
        sorted_prices = sorted(prices, reverse=(boundary_type == 'high'))
        
        # 取前30%的极值点
        extreme_count = max(3, len(prices) // 3)
        extreme_prices = sorted_prices[:extreme_count]
        
        if not extreme_prices:
            return None, 0
        
        # 密度聚类：找到最密集的价格区域
        best_price = None
        best_touches = 0
        touch_threshold = 0.015  # 1.5%内算同一个边界
        
        for candidate_price in extreme_prices[:5]:  # 只检查最极端的5个价格
            touches = sum(
                1 for p in prices 
                if abs(p - candidate_price) / candidate_price < touch_threshold
            )
            if touches > best_touches:
                best_price = candidate_price
                best_touches = touches
        
        # 至少需要2次触碰
        if best_touches >= 2:
            return best_price, best_touches
        
        # 退回到简单方法
        return (max(prices) if boundary_type == 'high' else min(prices)), 1
    
    def _validate_range_oscillation(self, highs: List[float], lows: List[float], closes: List[float], 
                                   range_high: float, range_low: float) -> Dict[str, Any]:
        """
        🔥 新增：验证价格是否真正在区间内震荡
        
        要求：
        1. 至少有2次完整的上下往返
        2. 价格穿越中线的次数 >= 4
        3. 在区间内的时间 > 70%
        """
        if not closes or not highs or not lows:
            return {'is_valid': False, 'crosses': 0, 'oscillations': 0, 'in_range_ratio': 0}
        
        range_mid = (range_high + range_low) / 2
        
        # 验证1：穿越中线次数
        crosses = 0
        for i in range(1, len(closes)):
            if (closes[i-1] < range_mid and closes[i] > range_mid) or \
               (closes[i-1] > range_mid and closes[i] < range_mid):
                crosses += 1
        
        # 验证2：完整往返次数（检查高低点交替）
        oscillations = 0
        last_extreme = None  # 'high' or 'low'
        
        for i in range(len(highs)):
            # 检查是否接近顶部
            if abs(highs[i] - range_high) / range_high < 0.02:  # 2%内算触碰
                if last_extreme == 'low':
                    oscillations += 0.5  # 半个往返
                last_extreme = 'high'
            # 检查是否接近底部
            elif abs(lows[i] - range_low) / range_low < 0.02:
                if last_extreme == 'high':
                    oscillations += 0.5  # 半个往返
                last_extreme = 'low'
        
        # 验证3：区间内时间占比
        in_range_count = sum(1 for i in range(len(closes)) 
                           if range_low <= closes[i] <= range_high)
        in_range_ratio = in_range_count / len(closes) if closes else 0
        
        # 综合判断
        is_valid = (crosses >= 4 and oscillations >= 2 and in_range_ratio > 0.7)
        
        return {
            'is_valid': is_valid,
            'crosses': crosses,
            'oscillations': oscillations,
            'in_range_ratio': in_range_ratio
        }
    
    def _calculate_touch_symmetry(self, range_info: Dict) -> float:
        """
        计算区间触碰的对称性
        
        Returns:
            float: 触碰比例（高/低），1.0表示完美对称
                   < 0.3 或 > 3.0 表示明显不对称（趋势特征）
        """
        touches_high = range_info.get('touches', {}).get('high', 0)
        touches_low = range_info.get('touches', {}).get('low', 0)
        
        if touches_low == 0:
            return 999  # 极度不对称
        
        ratio = touches_high / touches_low
        
        logger.info(f"📊 触碰对称性：高{touches_high}次 / 低{touches_low}次 = {ratio:.2f}")
        
        return ratio
    
    def _apply_ai_enhanced_strategy(
        self,
        symbol: str,
        ai_result: Dict,
        market_data: Dict,
        mapped_strategy: str
    ) -> Optional[Dict]:
        """
        🔥 应用AI增强的子策略决策
        
        根据AI返回的sub_strategy、range_recommendation、trade_setup
        来细化决策，决定是否立即入场或等待
        
        Args:
            symbol: 交易对
            ai_result: AI分析结果（包含增强字段）
            market_data: 市场数据
            mapped_strategy: 映射后的策略
        
        Returns:
            Dict: {
                'action': 'CONTINUE' | 'HOLD',
                'reason': str,
                'confidence_adjustment': float,
                'active_range': Dict (如果是RANGE_TRADING)
            }
        """
        try:
            strategy = ai_result.get('recommended_strategy')
            sub_strategy = ai_result.get('sub_strategy', '')
            confidence = ai_result.get('strategy_confidence', 0)
            
            logger.info(f"🎯 {symbol} - 应用AI增强策略：{strategy} / {sub_strategy}")
            
            # ═══════════════════════════════════════════════════════
            # 1. 区间交易的细化处理
            # ═══════════════════════════════════════════════════════
            if strategy == 'RANGE_TRADING':
                range_rec = ai_result.get('range_recommendation', {})
                
                if not range_rec:
                    logger.warning(f"⚠️ {symbol} - AI推荐区间交易但未提供区间建议")
                    return {'action': 'CONTINUE', 'reason': '使用默认区间逻辑'}
                
                use_range = range_rec.get('use_range', 'medium')  # small/medium/large
                range_validity = range_rec.get('range_validity', 0)
                range_timeframe = range_rec.get('range_timeframe', '15m')
                is_fresh = range_rec.get('is_fresh_range', False)
                reason_text = range_rec.get('reason', '')
                
                logger.info(f"📊 {symbol} - AI区间建议：{use_range}区间（{range_timeframe}）")
                logger.info(f"   有效性={range_validity:.0%}，新鲜度={'是' if is_fresh else '否'}")
                logger.info(f"   理由：{reason_text}")
                
                # 根据AI建议选择区间
                active_range = None
                if use_range == 'small':
                    active_range = self._get_small_range(market_data, range_timeframe)
                elif use_range == 'medium':
                    active_range = self._get_medium_range(market_data, range_timeframe)
                else:  # large
                    # 交叉验证：如果是盘整状态，警告大区间可能失效
                    market_phase = ai_result.get('market_phase', '')
                    if 'CONSOLIDATION' in market_phase:
                        logger.warning(f"⚠️ {symbol} - AI建议大区间，但市场处于盘整，可能不适用")
                        confidence *= 0.8  # 降低置信度
                    active_range = self._get_large_range(market_data)
                
                # 交叉验证：区间有效性
                if range_validity < 0.6:
                    logger.warning(f"⚠️ {symbol} - AI评估区间有效性较低（{range_validity:.0%}）")
                    confidence *= 0.85
                    
                return {
                    'action': 'CONTINUE',
                    'reason': f'使用{use_range}区间（{reason_text}）',
                    'confidence_adjustment': confidence / ai_result.get('strategy_confidence', 1.0),
                    'active_range': active_range,
                    'range_type': use_range
                }
            
            # ═══════════════════════════════════════════════════════
            # 2. 趋势跟随的细化处理
            # ═══════════════════════════════════════════════════════
            elif strategy == 'TREND_FOLLOWING':
                trade_setup = ai_result.get('trade_setup', {})
                entry_timing = trade_setup.get('entry_timing', 'immediate')
                position_quality = trade_setup.get('position_quality', 'acceptable')
                specific_advice = trade_setup.get('specific_advice', '')
                
                logger.info(f"🎯 {symbol} - AI入场建议：{entry_timing}（位置质量：{position_quality}）")
                if specific_advice:
                    logger.info(f"   具体建议：{specific_advice}")
                
                # 处理不同的入场时机
                if entry_timing == 'wait_breakout':
                    # AI建议等待突破
                    breakout_detected = self._detect_breakout_from_market_data(market_data)
                    
                    if not breakout_detected:
                        logger.info(f"⚪ {symbol} - 盘整未突破，AI建议观望")
                        return {
                            'action': 'HOLD',
                            'reason': 'AI建议等待突破',
                            'specific_advice': specific_advice
                        }
                    else:
                        logger.info(f"✅ {symbol} - 检测到突破，满足AI入场条件")
                        return {'action': 'CONTINUE', 'reason': '突破确认，可以入场'}
                
                elif entry_timing == 'wait_pullback':
                    # AI建议等待回调
                    in_pullback = self._is_in_pullback_zone(market_data)
                    
                    if not in_pullback:
                        logger.info(f"⚪ {symbol} - 不在回调区域，AI建议等待")
                        return {
                            'action': 'HOLD',
                            'reason': 'AI建议等待回调至MA20附近',
                            'specific_advice': specific_advice,
                            'confidence_adjustment': 0.7
                        }
                    else:
                        logger.info(f"✅ {symbol} - 在回调区域，满足AI入场条件")
                        return {'action': 'CONTINUE', 'reason': '回调位置良好'}
                
                elif entry_timing == 'hold':
                    logger.info(f"⚪ {symbol} - AI明确建议观望")
                    return {
                        'action': 'HOLD',
                        'reason': f'AI建议观望：{specific_advice}',
                        'specific_advice': specific_advice
                    }
                
                else:  # immediate
                    logger.info(f"✅ {symbol} - AI建议立即入场（{position_quality}）")
                    # 根据位置质量调整置信度
                    quality_adjustment = {
                        'optimal': 1.0,
                        'acceptable': 0.9,
                        'risky': 0.7
                    }.get(position_quality, 0.85)
                    
                    return {
                        'action': 'CONTINUE',
                        'reason': f'AI确认入场（位置{position_quality}）',
                        'confidence_adjustment': quality_adjustment
                    }
            
            # ═══════════════════════════════════════════════════════
            # 3. 形态突破策略
            # ═══════════════════════════════════════════════════════
            elif strategy == 'PATTERN_BREAKOUT':
                trade_setup = ai_result.get('trade_setup', {})
                logger.info(f"✅ {symbol} - AI确认形态突破策略")
                return {
                    'action': 'CONTINUE',
                    'reason': 'AI确认形态突破',
                    'trade_setup': trade_setup
                }
            
            # ═══════════════════════════════════════════════════════
            # 4. 观望策略
            # ═══════════════════════════════════════════════════════
            elif strategy == 'HOLD':
                trade_setup = ai_result.get('trade_setup', {})
                reason = trade_setup.get('specific_advice', 'AI建议观望')
                logger.info(f"⚪ {symbol} - AI建议观望：{reason}")
                return {
                    'action': 'HOLD',
                    'reason': reason
                }
            
            # 默认：继续
            return {'action': 'CONTINUE', 'reason': '使用AI基础推荐'}
        
        except Exception as e:
            logger.error(f"❌ {symbol} - AI增强策略应用失败: {e}")
            return {'action': 'CONTINUE', 'reason': '增强策略失败，使用基础逻辑'}
    
    def _get_small_range(self, market_data: Dict, timeframe: str = '15m') -> Optional[Dict]:
        """获取盘整期间的小区间（从最近K线计算）"""
        try:
            multi_tf = market_data.get('multi_timeframe', {})
            klines = multi_tf.get(timeframe, [])
            
            if len(klines) < 20:
                return None
            
            # 取最近20-30根K线计算区间
            recent_klines = klines[-30:]
            highs = [float(k[2]) if isinstance(k, (list, tuple)) else float(k.get('high', 0)) for k in recent_klines]
            lows = [float(k[3]) if isinstance(k, (list, tuple)) else float(k.get('low', 0)) for k in recent_klines]
            
            range_high = max(highs)
            range_low = min(lows)
            
            return {
                'range_high': range_high,
                'range_low': range_low,
                'type': 'small',
                'timeframe': timeframe,
                'formation': 'recent_consolidation'
            }
        except Exception as e:
            logger.error(f"获取小区间失败: {e}")
            return None
    
    def _get_medium_range(self, market_data: Dict, timeframe: str = '15m') -> Optional[Dict]:
        """获取中期区间（15m级别）"""
        try:
            # 尝试从range_info获取
            range_info = market_data.get('range_info', {})
            multi_level = range_info.get('multi_level', {})
            minor = multi_level.get('minor', {})
            
            if minor and 'range_low' in minor and 'range_high' in minor:
                return {
                    'range_high': minor['range_high'],
                    'range_low': minor['range_low'],
                    'type': 'medium',
                    'timeframe': '15m'
                }
            
            # 回退到small_range
            return self._get_small_range(market_data, timeframe)
        except Exception as e:
            logger.error(f"获取中期区间失败: {e}")
            return None
    
    def _get_large_range(self, market_data: Dict) -> Optional[Dict]:
        """获取大区间（1h/4h统计区间）"""
        try:
            range_info = market_data.get('range_info', {})
            multi_level = range_info.get('multi_level', {})
            major = multi_level.get('major', {})
            
            if major and 'range_low' in major and 'range_high' in major:
                return {
                    'range_high': major['range_high'],
                    'range_low': major['range_low'],
                    'type': 'large',
                    'timeframe': '1h'
                }
            
            return None
        except Exception as e:
            logger.error(f"获取大区间失败: {e}")
            return None
    
    def _is_in_pullback_zone(self, market_data: Dict) -> bool:
        """判断是否在回调区域（接近MA20、斐波那契回调位等）"""
        try:
            current_price = market_data.get('current_price', 0)
            multi_tf = market_data.get('multi_timeframe', {})
            klines_5m = multi_tf.get('5m', [])
            
            if not klines_5m or len(klines_5m) < 20:
                return False
            
            # 计算5m MA20
            closes = [float(k[4]) if isinstance(k, (list, tuple)) else float(k.get('close', 0)) for k in klines_5m[-20:]]
            ma20 = sum(closes) / len(closes) if closes else current_price
            
            # 判断是否在MA20附近（±0.5%）
            distance = abs(current_price - ma20) / current_price if current_price > 0 else 1.0
            
            if distance < 0.005:  # 0.5%以内
                logger.info(f"✅ 价格${current_price:.2f}接近5m MA20(${ma20:.2f})，回调位置良好")
                return True
            
            return False
        except Exception as e:
            logger.error(f"回调检测失败: {e}")
            return False
    
    def _detect_breakout_from_market_data(self, market_data: Dict) -> bool:
        """从市场数据中检测是否有突破"""
        try:
            # 检查range_info中的突破标记
            range_info = market_data.get('range_info', {})
            if range_info.get('breakout_detected'):
                return True
            
            # 检查图表形态突破
            chart_patterns = market_data.get('chart_patterns', {})
            if chart_patterns:
                for pattern in chart_patterns.get('bullish_patterns', []) + chart_patterns.get('bearish_patterns', []):
                    if hasattr(pattern, 'breakout_detected') and pattern.breakout_detected:
                        return True
            
            return False
        except Exception as e:
            logger.error(f"突破检测失败: {e}")
            return False
    
    def _validate_new_range_formation(
        self, 
        klines: List, 
        old_range: Dict,
        breakout_direction: str,
        min_oscillations: int = 2
    ) -> Optional[Dict]:
        """
        验证突破后是否形成了新的区间
        
        新区间形成条件：
        1. 至少2次上下穿行（震荡）
        2. 形成明确的新支撑和阻力
        3. 不能使用旧区间的失效边界
        
        Returns:
            Dict: 新区间信息，如果还未形成则返回None
        """
        if not klines or len(klines) < 10:
            return None
        
        # 提取价格数据
        def get_price(k, price_type='close'):
            if isinstance(k, dict):
                return float(k.get(price_type, 0))
            elif isinstance(k, (list, tuple)) and len(k) > 4:
                if price_type == 'close':
                    return float(k[4])
                elif price_type == 'high':
                    return float(k[2])
                elif price_type == 'low':
                    return float(k[3])
            return 0
        
        closes = [get_price(k, 'close') for k in klines[-30:]]  # 用最近30根
        highs = [get_price(k, 'high') for k in klines[-30:]]
        lows = [get_price(k, 'low') for k in klines[-30:]]
        
        if breakout_direction == 'up':
            # 向上突破后的新区间
            old_resistance = old_range.get('range_high')
            if not old_resistance:
                return None
                
            # 新支撑应该在旧阻力附近（阻力变支撑）
            potential_support = old_resistance * 0.995
            
            # 寻找突破后的新高点（至少要有回落）
            post_breakout_high = max(highs[-15:]) if len(highs) >= 15 else max(highs)
            
            # 验证是否有震荡（价格需要在新支撑和新高之间震荡）
            touches_support = 0
            touches_resistance = 0
            
            for i in range(max(0, len(lows) - 15), len(lows)):
                # 触碰新支撑
                if abs(lows[i] - potential_support) / potential_support < 0.015:
                    touches_support += 1
                # 触碰新阻力
                if i < len(highs) and abs(highs[i] - post_breakout_high) / post_breakout_high < 0.015:
                    touches_resistance += 1
            
            # 🔥 关键：需要上下震荡，不是单边
            oscillations = min(touches_support, touches_resistance)
            
            if oscillations >= min_oscillations:
                logger.info(f"✅ 新区间形成：支撑${potential_support:.2f}，阻力${post_breakout_high:.2f}")
                logger.info(f"   触碰次数：支撑{touches_support}次，阻力{touches_resistance}次")
                
                return {
                    'range_low': potential_support,
                    'range_high': post_breakout_high,
                    'touches_low': touches_support,
                    'touches_high': touches_resistance,
                    'oscillations': oscillations,
                    'formation_confirmed': True,
                    'formation_type': 'post_breakout_up'
                }
            else:
                logger.info(f"⏳ 新区间未形成：震荡{oscillations}次 < 要求{min_oscillations}次")
                return None
        
        elif breakout_direction == 'down':
            # 向下突破后的逻辑（镜像）
            old_support = old_range.get('range_low')
            if not old_support:
                return None
                
            potential_resistance = old_support * 1.005
            post_breakout_low = min(lows[-15:]) if len(lows) >= 15 else min(lows)
            
            touches_support = 0
            touches_resistance = 0
            
            for i in range(max(0, len(highs) - 15), len(highs)):
                if abs(highs[i] - potential_resistance) / potential_resistance < 0.015:
                    touches_resistance += 1
                if i < len(lows) and abs(lows[i] - post_breakout_low) / post_breakout_low < 0.015:
                    touches_support += 1
            
            oscillations = min(touches_support, touches_resistance)
            
            if oscillations >= min_oscillations:
                logger.info(f"✅ 新区间形成：支撑${post_breakout_low:.2f}，阻力${potential_resistance:.2f}")
                
                return {
                    'range_low': post_breakout_low,
                    'range_high': potential_resistance,
                    'touches_low': touches_support,
                    'touches_high': touches_resistance,
                    'oscillations': oscillations,
                    'formation_confirmed': True,
                    'formation_type': 'post_breakout_down'
                }
        
        return None
    
    def _calculate_range_validity(
        self, 
        high_touches: int, 
        low_touches: int,
        range_width_pct: float,
        duration: int,
        volume_ratio: float = 1.0
    ) -> float:
        """
        计算区间有效性得分（0-100）
        
        评分体系：
        - 触碰次数（40分）：上下沿触碰越多越好
        - 持续时间（20分）：区间维持时间越长越好
        - 振幅合理性（20分）：2-5%最佳
        - 成交量验证（20分）：触碰时成交量放大
        """
        score = 0.0
        
        # 1. 触碰次数得分（40分）
        total_touches = high_touches + low_touches
        if total_touches >= 8:
            touch_score = 40
        elif total_touches >= 6:
            touch_score = 35
        elif total_touches >= 4:
            touch_score = 25
        elif total_touches >= 2:
            touch_score = 15
        else:
            touch_score = 0
        score += touch_score
        
        # 2. 持续时间得分（20分）
        if duration >= 48:
            duration_score = 20
        elif duration >= 24:
            duration_score = 15
        elif duration >= 12:
            duration_score = 10
        elif duration >= 8:
            duration_score = 5
        else:
            duration_score = 0
        score += duration_score
        
        # 3. 振幅合理性（20分）
        if 2.0 <= range_width_pct <= 5.0:
            width_score = 20
        elif 1.5 <= range_width_pct <= 7.0:
            width_score = 15
        elif 1.0 <= range_width_pct <= 10.0:
            width_score = 10
        elif 0.5 <= range_width_pct <= 15.0:
            width_score = 5
        else:
            width_score = 0
        score += width_score
        
        # 4. 成交量验证（20分）
        if volume_ratio >= 1.3:
            volume_score = 20
        elif volume_ratio >= 1.1:
            volume_score = 15
        elif volume_ratio >= 0.9:
            volume_score = 10
        elif volume_ratio >= 0.7:
            volume_score = 5
        else:
            volume_score = 0
        score += volume_score
        
        return min(100, score)
    
    def _find_post_breakout_range(
        self, 
        klines: List, 
        timeframe: str,
        major_range: Optional[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        """
        🔥 改进版：正确识别突破后的新区间
        
        核心改进：
        1. 必须从突破确认点之后开始寻找新区间
        2. 新区间必须包含当前价格
        3. 区分真假突破
        
        Args:
            klines: K线数据
            timeframe: 时间周期
            major_range: 大区间信息
        
        Returns:
            突破后的新区间或None
        """
        if not major_range:
            return None
        
        # 提取价格数据
        highs = []
        lows = []
        closes = []
        volumes = []
        
        for k in klines:
            if isinstance(k, dict):
                highs.append(float(k.get('high', 0)))
                lows.append(float(k.get('low', 0)))
                closes.append(float(k.get('close', 0)))
                volumes.append(float(k.get('volume', 0)))
            elif isinstance(k, (list, tuple)) and len(k) > 5:
                highs.append(float(k[2]))
                lows.append(float(k[3]))
                closes.append(float(k[4]))
                volumes.append(float(k[5]))
        
        if len(closes) < 20:
            return None
        
        current_price = closes[-1]
        major_high = major_range['range_high']
        major_low = major_range['range_low']
        major_width = major_high - major_low
        
        # 🔥 改进：更严格的突破检测
        
        # Step 1: 检测是否有真突破（需要确认）
        breakout_index = None
        breakout_type = None
        confirmed_breakout = False
        
        for i in range(max(0, len(closes) - 30), len(closes) - 5):
            # 需要连续3根K线收盘价突破才算真突破
            if i + 3 < len(closes):
                # 向上突破检测
                if all(closes[j] > major_high * 1.01 for j in range(i, i+3)):  # 需要突破1%
                    # 检查后续是否维持在突破位置
                    post_closes = closes[i+3:]
                    if post_closes and min(post_closes) > major_high * 0.99:  # 回调不超过1%
                        breakout_index = i + 3  # 从确认点开始
                        breakout_type = 'up'
                        confirmed_breakout = True
                        logger.debug(f"✅ 确认向上突破：从K{breakout_index}开始形成新区间")
                        break
                    elif post_closes and max(post_closes) < major_high:
                        logger.debug(f"⚠️ 假突破：价格回落到区间内")
                        return None  # 假突破，不寻找新区间
                
                # 向下突破检测
                elif all(closes[j] < major_low * 0.99 for j in range(i, i+3)):  # 需要突破1%
                    # 检查后续是否维持在突破位置
                    post_closes = closes[i+3:]
                    if post_closes and max(post_closes) < major_low * 1.01:  # 反弹不超过1%
                        breakout_index = i + 3
                        breakout_type = 'down'
                        confirmed_breakout = True
                        logger.debug(f"✅ 确认向下突破：从K{breakout_index}开始形成新区间")
                        break
                    elif post_closes and min(post_closes) > major_low:
                        logger.debug(f"⚠️ 假突破：价格回升到区间内")
                        return None
        
        # Case 2: 小区间触及大区间边界但未完全突破（区间嵌套）
        boundary_touch_index = None
        if not breakout_index:
            for i in range(max(0, len(closes) - 20), len(closes) - 5):
                # 触及上边界
                if major_high * 0.98 < highs[i] < major_high * 1.02:
                    boundary_touch_index = i
                    logger.debug(f"🎯 小区间触及大区间上边界：K{i}")
                    break
                # 触及下边界
                elif major_low * 0.98 < lows[i] < major_low * 1.02:
                    boundary_touch_index = i
                    logger.debug(f"🎯 小区间触及大区间下边界：K{i}")
                    break
        
        # Step 2: 如果没有突破或只是边界触碰，返回None
        if not confirmed_breakout:
            # 检查是否只是边界触碰
            boundary_touch_index = None
            for i in range(max(0, len(closes) - 20), len(closes) - 5):
                # 触及上边界但未突破
                if major_high * 0.98 < highs[i] < major_high * 1.02 and closes[i] < major_high:
                    boundary_touch_index = i
                    logger.debug(f"🎯 触及大区间上边界但未突破")
                    break
                # 触及下边界但未突破
                elif major_low * 0.98 < lows[i] < major_low * 1.02 and closes[i] > major_low:
                    boundary_touch_index = i
                    logger.debug(f"🎯 触及大区间下边界但未突破")
                    break
            
            if boundary_touch_index:
                logger.debug(f"只是边界触碰，不形成新区间")
            return None
        
        # Step 3: 从确认的突破点开始寻找新区间
        if breakout_index and breakout_index < len(closes) - 8:  # 至少需要8根K线
            # 只使用突破确认后的数据
            post_highs = highs[breakout_index:]
            post_lows = lows[breakout_index:]
            post_closes = closes[breakout_index:]
            post_volumes = volumes[breakout_index:] if volumes else []
            
            # 寻找新区间边界
            new_high, high_touches = self._find_range_boundary(post_highs[-24:] if len(post_highs) > 24 else post_highs, 'high')
            new_low, low_touches = self._find_range_boundary(post_lows[-24:] if len(post_lows) > 24 else post_lows, 'low')
            
            # 如果找不到有效边界，使用简单方法
            if not new_high or not new_low:
                new_high = max(post_highs)
                new_low = min(post_lows)
                high_touches = sum(1 for h in post_highs if abs(h - new_high) / new_high < 0.015)
                low_touches = sum(1 for l in post_lows if abs(l - new_low) / new_low < 0.015)
            
            new_width = new_high - new_low
            
            if new_width > 0:
                new_width_pct = new_width / new_low * 100
                
                # 🔥 新增：根据不同情况调整验证标准
                if breakout_type:
                    # 完全突破：新区间可以和大区间一样大
                    max_width_ratio = 1.2
                    min_validity_score = 40  # 降低门槛
                elif boundary_touch_index:
                    # 边界触碰：新区间应该较小
                    max_width_ratio = 0.8
                    min_validity_score = 45
                else:
                    # 内部区间：必须明显小于大区间
                    max_width_ratio = 0.6
                    min_validity_score = 50
                
                # 🔥 关键验证：新区间必须包含当前价格
                position = (current_price - new_low) / new_width * 100 if new_width > 0 else -999
                
                # 价格必须在新区间内（带容忍度）
                if -5 <= position <= 105:
                    # 验证新区间的宽度合理性
                    if 1.5 <= new_width_pct <= 10:  # 宽度在1.5%-10%之间
                        # 计算成交量比率
                        if post_volumes:
                            avg_volume = sum(post_volumes) / len(post_volumes)
                            recent_volume = sum(post_volumes[-3:]) / min(3, len(post_volumes))
                            volume_ratio = recent_volume / avg_volume if avg_volume > 0 else 1.0
                        else:
                            volume_ratio = 1.0
                        
                        validity_score = self._calculate_range_validity(
                            high_touches, low_touches,
                            new_width_pct, len(post_highs),
                            volume_ratio
                        )
                        
                        # 根据突破类型和位置关系调整有效性
                        if breakout_type == 'up' and new_low >= major_high * 0.99:
                            validity_score += 15  # 向上突破后的新区间
                            logger.debug(f"新区间在大区间上方，有效性+15")
                        elif breakout_type == 'down' and new_high <= major_low * 1.01:
                            validity_score += 15  # 向下突破后的新区间
                            logger.debug(f"新区间在大区间下方，有效性+15")
                        
                        # 降低有效性要求（从原来的动态值改为固定40）
                        if validity_score >= 40:
                            logger.info(f"✅ 找到突破后新区间: ${new_low:.2f}-${new_high:.2f} "
                                      f"({new_width_pct:.1f}%), 位置{position:.0f}%, 有效性{validity_score:.0f}")
                            return {
                                'range_high': new_high,
                                'range_low': new_low,
                                'range_width_pct': new_width_pct,
                                'position': position,
                                'touches': {'high': high_touches, 'low': low_touches},
                                'duration': len(post_highs),
                                'timeframe': timeframe,
                                'breakout_detected': False,
                                'breakout_direction': None,
                                'validity_score': min(100, validity_score),
                                'is_valid': True,  # 已经通过验证
                                'is_post_breakout': True,  # 标记为突破后的区间
                                'formation_type': f'post_{breakout_type}_breakout',
                                'relative_to_major': {
                                    'type': breakout_type,
                                    'position_in_major': ((new_low + new_high) / 2 - major_low) / major_width * 100 if major_width > 0 else 50
                                }
                            }
                        else:
                            logger.debug(f"新区间有效性不足: {validity_score:.0f} < 40")
                    else:
                        logger.debug(f"新区间宽度不合理: {new_width_pct:.1f}%")
                else:
                    logger.debug(f"价格不在新区间内: 位置{position:.0f}%")
        
        return None
    
    def _calculate_multi_timeframe_trend(self, market_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        计算多周期趋势对齐分数
        
        权重分配：
        - 1H: 20%（背景）
        - 15M: 50%（核心）  
        - 5M: 30%（触发）
        
        Returns:
            {
                'score': -100到+100,
                'h1_trend': 'bullish'/'bearish'/'ranging',
                'm15_trend': 'bullish'/'bearish'/'ranging',
                'm5_trend': 'bullish'/'bearish'/'ranging'
            }
        """
        multi_tf = market_data.get('multi_timeframe', {})
        score = 0
        
        # 分析1H趋势（20%权重）
        h1_trend = 'ranging'
        klines_1h = multi_tf.get('1h', [])
        if len(klines_1h) >= 20:
            h1_trend = self._analyze_trend_direction(klines_1h[-20:])
            if h1_trend == 'bullish':
                score += 20
            elif h1_trend == 'bearish':
                score -= 20
        
        # 分析15M趋势（50%权重 - 最重要）
        m15_trend = 'ranging'
        klines_15m = multi_tf.get('15m', [])
        if len(klines_15m) >= 20:
            m15_trend = self._analyze_trend_direction(klines_15m[-20:])
            if m15_trend == 'bullish':
                score += 50
            elif m15_trend == 'bearish':
                score -= 50
        
        # 分析5M趋势（30%权重）
        m5_trend = 'ranging'
        klines_5m = multi_tf.get('5m', [])
        if len(klines_5m) >= 20:
            m5_trend = self._analyze_trend_direction(klines_5m[-20:])
            if m5_trend == 'bullish':
                score += 30
            elif m5_trend == 'bearish':
                score -= 30
        
        logger.debug(f"📊 多周期趋势: 1H={h1_trend}, 15M={m15_trend}, 5M={m5_trend}, Score={score}")
        
        return {
            'score': score,
            'h1_trend': h1_trend,
            'm15_trend': m15_trend,
            'm5_trend': m5_trend
        }
    
    def _analyze_trend_direction(self, klines: List) -> str:
        """
        分析K线序列的趋势方向
        
        Returns:
            'bullish'/'bearish'/'ranging'
        """
        if len(klines) < 3:
            return 'ranging'
        
        # 提取收盘价
        closes = []
        for k in klines:
            if isinstance(k, dict):
                closes.append(float(k.get('close', 0)))
            elif isinstance(k, (list, tuple)) and len(k) > 4:
                closes.append(float(k[4]))
        
        if len(closes) < 3:
            return 'ranging'
        
        # 计算移动平均线
        ma_short = sum(closes[-5:]) / min(5, len(closes))
        ma_long = sum(closes[-10:]) / min(10, len(closes))
        
        # 计算趋势强度
        trend_strength = (closes[-1] - closes[0]) / closes[0] if closes[0] > 0 else 0
        
        # 判断趋势
        if ma_short > ma_long * 1.002 and trend_strength > 0.01:
            return 'bullish'
        elif ma_short < ma_long * 0.998 and trend_strength < -0.01:
            return 'bearish'
        else:
            return 'ranging'
    
    def _is_at_resistance_in_downtrend(self, market_data: Dict[str, Any]) -> bool:
        """
        判断是否在下跌趋势中的阻力位（适合做空）
        """
        # 获取当前价格
        current_price = float(market_data.get('price', {}).get('current', 0))
        
        # 检查移动平均线阻力
        indicators = market_data.get('indicators', {})
        ma20 = indicators.get('MA20', 0)
        ma50 = indicators.get('MA50', 0)
        
        # 价格接近MA阻力
        if ma20 > 0 and abs(current_price - ma20) / ma20 < 0.005:  # 0.5%以内
            return True
        if ma50 > 0 and abs(current_price - ma50) / ma50 < 0.005:
            return True
        
        # 检查前期高点阻力
        multi_tf = market_data.get('multi_timeframe', {})
        klines_15m = multi_tf.get('15m', [])
        if len(klines_15m) >= 20:
            recent_highs = []
            for k in klines_15m[-20:]:
                if isinstance(k, dict):
                    recent_highs.append(float(k.get('high', 0)))
                elif isinstance(k, (list, tuple)) and len(k) > 4:
                    recent_highs.append(float(k[2]))
            
            if recent_highs:
                resistance = max(recent_highs[-10:-2]) if len(recent_highs) > 10 else max(recent_highs)
                if abs(current_price - resistance) / resistance < 0.005:
                    return True
        
        return False
    
    def _is_at_support_in_uptrend(self, market_data: Dict[str, Any]) -> bool:
        """
        判断是否在上涨趋势中的支撑位（适合做多）
        """
        # 获取当前价格
        current_price = float(market_data.get('price', {}).get('current', 0))
        
        # 检查移动平均线支撑
        indicators = market_data.get('indicators', {})
        ma20 = indicators.get('MA20', 0)
        ma50 = indicators.get('MA50', 0)
        
        # 价格接近MA支撑
        if ma20 > 0 and abs(current_price - ma20) / ma20 < 0.005:  # 0.5%以内
            return True
        if ma50 > 0 and abs(current_price - ma50) / ma50 < 0.005:
            return True
        
        # 检查前期低点支撑
        multi_tf = market_data.get('multi_timeframe', {})
        klines_15m = multi_tf.get('15m', [])
        if len(klines_15m) >= 20:
            recent_lows = []
            for k in klines_15m[-20:]:
                if isinstance(k, dict):
                    recent_lows.append(float(k.get('low', 0)))
                elif isinstance(k, (list, tuple)) and len(k) > 4:
                    recent_lows.append(float(k[3]))
            
            if recent_lows:
                support = min(recent_lows[-10:-2]) if len(recent_lows) > 10 else min(recent_lows)
                if abs(current_price - support) / support < 0.005:
                    return True
        
        return False
    
    def _is_reversal_setup(
        self,
        symbol: str,
        market_data: Dict[str, Any],
        smc_analysis: Dict
    ) -> Optional[Dict]:
        """
        检测反转设置（区间边界 + 超买超卖 + OB支撑）
        
        条件：
        1. 在区间上沿（>85%）或下沿（<15%）
        2. 超买（RSI > 70）或超卖（RSI < 30）
        3. 有强力OB支撑/阻力（距离 < 0.5%）
        
        Returns:
            {'direction': 'long'/'short', 'reason': str} 或 None
        """
        indicators = market_data.get('indicators', {})
        price_data = market_data.get('price', {})
        
        current_price = float(price_data.get('current', 0))
        rsi = indicators.get('RSI', indicators.get('rsi', 50))
        
        # 1. 检查区间位置
        range_info = self._get_range_position(symbol, market_data)
        if range_info is None:
            return None
        
        # 兼容新旧返回值
        range_position = range_info['position'] if isinstance(range_info, dict) else range_info
        
        at_upper_boundary = range_position > 85  # 接近上沿
        at_lower_boundary = range_position < 15  # 接近下沿
        
        if not (at_upper_boundary or at_lower_boundary):
            return None
        
        # 2. 检查超买超卖
        overbought = rsi > 70
        oversold = rsi < 30
        
        if not (overbought or oversold):
            return None
        
        # 3. 检查OB支撑/阻力
        order_blocks = smc_analysis.get('order_blocks', [])
        
        if at_upper_boundary and overbought:
            # 寻找上方阻力OB（bearish）
            resistance_obs = [
                ob for ob in order_blocks 
                if ob.get('type') == 'bearish' and 
                ob.get('high', 0) > 0 and
                abs(float(ob.get('high', 0)) - current_price) / current_price < 0.005  # 0.5%内
            ]
            if len(resistance_obs) > 0:
                reason = f"上沿{range_position:.0f}%, RSI={rsi:.1f}超买, 阻力OB={len(resistance_obs)}个"
                logger.info(f"✅ {symbol} - 反转设置（做空）: {reason}")
                return {'direction': 'short', 'reason': reason}
        
        if at_lower_boundary and oversold:
            # 寻找下方支撑OB（bullish）
            support_obs = [
                ob for ob in order_blocks 
                if ob.get('type') == 'bullish' and 
                ob.get('low', 0) > 0 and
                abs(current_price - float(ob.get('low', 0))) / current_price < 0.005  # 0.5%内
            ]
            if len(support_obs) > 0:
                reason = f"下沿{range_position:.0f}%, RSI={rsi:.1f}超卖, 支撑OB={len(support_obs)}个"
                logger.info(f"✅ {symbol} - 反转设置（做多）: {reason}")
                return {'direction': 'long', 'reason': reason}
        
        return None
    
    
    def _detect_pullback_entry(
        self, 
        klines_1h: List,
        current_price: float,
        support_resistance: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """
        🚫 突破回踩检测已禁用
        此功能依赖支撑阻力位，现已移除
        """
        # 返回None，不影响策略运行
        return None
    
    def _detect_breakout(
        self,
        symbol: str,
        market_data: Dict[str, Any],
        smc_analysis: Dict
    ) -> Optional[Dict]:
        """
        检测突破
        
        类型：
        1. 区间突破（价格突破区间上沿/下沿）
        2. OB突破（价格突破关键OB边界）
        
        Returns:
            {'direction': 'long'/'short', 'type': str} 或 None
        """
        price_data = market_data.get('price', {})
        orderbook = market_data.get('orderbook', {})
        indicators = market_data.get('indicators', {})
        multi_tf = market_data.get('multi_timeframe', {})
        
        current_price = float(price_data.get('current', 0))
        volume_ratio = indicators.get('volume_ratio', 1.0)
        bid_ask_ratio = orderbook.get('bid_ask_ratio', 1.0)
        
        klines_5m = multi_tf.get('5m', [])
        if not klines_5m or len(klines_5m) < 10:
            return None
        
        # 检查成交量是否放大（突破必须）
        if volume_ratio < 1.3:
            return None
        
        # 类型1：区间突破
        range_info = self._get_range_position(symbol, market_data)
        if range_info is not None:
            # 兼容新旧返回值
            range_position = range_info['position'] if isinstance(range_info, dict) else range_info
            
            # 刚突破上沿（95-105%）
            if 95 < range_position < 105 and bid_ask_ratio > 1.3:
                logger.info(f"✅ {symbol} - 检测到向上突破区间（位置={range_position:.1f}%, 成交量={volume_ratio:.2f}x）")
                return {'direction': 'long', 'type': '区间向上突破'}
            
            # 刚突破下沿（-5% - 5%）
            if -5 < range_position < 5 and bid_ask_ratio < 0.7:
                logger.info(f"✅ {symbol} - 检测到向下突破区间（位置={range_position:.1f}%, 成交量={volume_ratio:.2f}x）")
                return {'direction': 'short', 'type': '区间向下突破'}
        
        # 类型2：OB突破
        order_blocks = smc_analysis.get('order_blocks', [])
        
        # 向上突破熊OB上沿
        for ob in order_blocks:
            if ob.get('type') == 'bearish' and ob.get('high', 0) > 0:
                ob_high = float(ob.get('high', 0))
                if abs(current_price - ob_high) / ob_high < 0.002:  # 0.2%内
                    if bid_ask_ratio > 1.3:
                        logger.info(f"✅ {symbol} - 检测到向上突破OB阻力（价格=${current_price:.2f}, OB上沿=${ob_high:.2f}）")
                        return {'direction': 'long', 'type': 'OB阻力突破'}
        
        # 向下突破牛OB下沿
        for ob in order_blocks:
            if ob.get('type') == 'bullish' and ob.get('low', 0) > 0:
                ob_low = float(ob.get('low', 0))
                if abs(current_price - ob_low) / ob_low < 0.002:  # 0.2%内
                    if bid_ask_ratio < 0.7:
                        logger.info(f"✅ {symbol} - 检测到向下突破OB支撑（价格=${current_price:.2f}, OB下沿=${ob_low:.2f}）")
                        return {'direction': 'short', 'type': 'OB支撑突破'}
        
        return None
    
    def mark_signal_executed(self, symbol: str) -> None:
        """
        标记信号已执行（防止重复开仓）
        
        Args:
            symbol: 交易对
        """
        import time
        self.executed_signals[symbol] = time.time()
        # 同时从信号队列中删除
        if symbol in self.short_term_signals_queue:
            del self.short_term_signals_queue[symbol]
        # 从观察列表中删除
        if symbol in self.watch_list:
            del self.watch_list[symbol]
            logger.info(f"📝 {symbol} - 从观察列表中移除")
        logger.info(f"✅ {symbol} - 信号已标记为已执行")
    
    def _identify_key_levels(self, market_data: Dict[str, Any], current_price: float) -> Dict[str, Any]:
        """
        识别关键支撑阻力位
        
        🔥🔥🔥 改进：整合形态边界与传统支撑阻力
        
        Returns:
            {
                'support_level': float,
                'resistance_level': float,
                'near_support': bool,
                'near_resistance': bool,
                'support_distance_pct': float,
                'resistance_distance_pct': float,
                'support_touches': int,  # 触碰次数
                'resistance_touches': int,
                'support_type': str,  # 'traditional' or 'pattern_enhanced'
                'resistance_type': str
            }
        """
        # 🚫 支撑阻力位功能已禁用，直接返回默认值
        return {
            'near_support': False,
            'near_resistance': False,
            'support_distance_pct': 999,
            'resistance_distance_pct': 999,
            'support_level': 0,
            'resistance_level': 0,
            'support_touches': 0,
            'resistance_touches': 0,
            'support_type': 'disabled',
            'resistance_type': 'disabled'
        }
        
        # 以下代码已禁用
        try:
            # 获取多周期K线数据
            multi_tf = market_data.get('multi_timeframe', {})
            
            # 🔥 修复：直接获取K线数据（可能是list或DataFrame）
            klines_1h = multi_tf.get('1h', [])
            if not klines_1h or len(klines_1h) == 0:
                klines_1h = multi_tf.get('15m', [])
            
            # 转换为DataFrame（如果是list）
            if isinstance(klines_1h, list):
                if len(klines_1h) == 0:
                    return {
                        'near_support': False,
                        'near_resistance': False,
                        'support_distance_pct': 999,
                        'resistance_distance_pct': 999,
                        'support_level': 0,
                        'resistance_level': 0,
                        'support_touches': 0,
                        'resistance_touches': 0
                    }
                
                # 转换list为DataFrame
                klines_df = pd.DataFrame(klines_1h, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
            elif isinstance(klines_1h, pd.DataFrame):
                klines_df = klines_1h
            else:
                return {
                    'near_support': False,
                    'near_resistance': False,
                    'support_distance_pct': 999,
                    'resistance_distance_pct': 999,
                    'support_level': 0,
                    'resistance_level': 0,
                    'support_touches': 0,
                    'resistance_touches': 0
                }
            
            if klines_df.empty or len(klines_df) < 10:
                return {
                    'near_support': False,
                    'near_resistance': False,
                    'support_distance_pct': 999,
                    'resistance_distance_pct': 999,
                    'support_level': 0,
                    'resistance_level': 0,
                    'support_touches': 0,
                    'resistance_touches': 0
                }
            
            # 计算最近的支撑阻力位
            recent_high = klines_df['high'].tail(20).max()  # 20根K线的最高点
            recent_low = klines_df['low'].tail(20).min()    # 20根K线的最低点
            
            # 寻找多次测试的水平位（更可靠）
            price_levels = []
            for i in range(min(50, len(klines_df))):
                price_levels.append(klines_df['high'].iloc[-i-1])
                price_levels.append(klines_df['low'].iloc[-i-1])
            
            # 聚类找出关键水平位
            support_level = recent_low
            resistance_level = recent_high
            support_touches = 0  # 🔥 记录支撑触碰次数
            resistance_touches = 0  # 🔥 记录阻力触碰次数
            
            # 识别最近的有效支撑（多次测试）
            tolerance = 0.003  # 0.3%容差
            for level in sorted(set(price_levels)):
                if level < current_price:
                    # 计算这个价位被测试的次数
                    test_count = sum(1 for p in price_levels if abs(p - level) / level < tolerance)
                    if test_count >= 3:  # 至少3次测试
                        if level > support_level:  # 更新为更强的支撑
                            support_level = level
                            support_touches = test_count  # 🔥 记录触碰次数
                elif level > current_price:
                    test_count = sum(1 for p in price_levels if abs(p - level) / level < tolerance)
                    if test_count >= 3:
                        if level < resistance_level:  # 更新为更强的阻力
                            resistance_level = level
                            resistance_touches = test_count  # 🔥 记录触碰次数
            
            # 🔥🔥🔥 整合形态边界
            support_type = 'traditional'
            resistance_type = 'traditional'
            
            # 检查是否有主导形态
            dominant_pattern = getattr(self, 'dominant_pattern', None)
            if dominant_pattern and dominant_pattern['type'] == '震荡' and dominant_pattern['range']:
                pattern_lower, pattern_upper = dominant_pattern['range']
                
                # 如果形态边界与传统支撑阻力接近（误差<1%），则增强
                if abs(pattern_lower - support_level) / support_level < 0.01:
                    support_touches += 3  # 加强触碰次数
                    support_type = 'pattern_enhanced'
                    logger.info(f"🎯 支撑${support_level:.2f}与形态下边界${pattern_lower:.2f}重合，强度增加")
                elif abs(pattern_upper - resistance_level) / resistance_level < 0.01:
                    resistance_touches += 3  # 加强触碰次数
                    resistance_type = 'pattern_enhanced'
                    logger.info(f"🎯 阻力${resistance_level:.2f}与形态上边界${pattern_upper:.2f}重合，强度增加")
                
                # 如果没有传统支撑阻力，使用形态边界
                if support_level == 0 or resistance_level == float('inf'):
                    support_level = pattern_lower
                    resistance_level = pattern_upper
                    support_type = 'pattern_based'
                    resistance_type = 'pattern_based'
                    support_touches = 5  # 形态边界默认强度高
                    resistance_touches = 5
                    logger.info(f"📦 使用形态边界作为支撑阻力: ${support_level:.2f}-${resistance_level:.2f}")
            
            # 计算距离
            support_distance = (current_price - support_level) / current_price * 100 if support_level > 0 else 999
            resistance_distance = (resistance_level - current_price) / current_price * 100 if resistance_level < float('inf') else 999
            
            # 判断是否接近（0.5%以内算接近）
            near_threshold = 0.5
            near_support = support_distance < near_threshold and support_distance >= 0
            near_resistance = resistance_distance < near_threshold and resistance_distance >= 0
            
            return {
                'support_level': support_level,
                'resistance_level': resistance_level,
                'near_support': near_support,
                'near_resistance': near_resistance,
                'support_distance_pct': support_distance,
                'resistance_distance_pct': resistance_distance,
                'support_touches': support_touches,
                'resistance_touches': resistance_touches,
                'support_type': support_type,  # 🔥 新增
                'resistance_type': resistance_type  # 🔥 新增
            }
            
        except Exception as e:
            logger.error(f"❌ 识别支撑阻力失败: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return {
                'near_support': False,
                'near_resistance': False,
                'support_distance_pct': 999,
                'resistance_distance_pct': 999,
                'support_level': 0,
                'resistance_level': 0,
                'support_touches': 0,  # 🔥 新增
                'resistance_touches': 0  # 🔥 新增
            }
    
    def check_watch_list(self, symbol: str, current_volume_ratio: float, current_price: float = None) -> bool:
        """
        检查观察列表中的信号是否满足执行条件
        
        Args:
            symbol: 交易对
            current_volume_ratio: 当前成交量比率
            current_price: 当前价格
            
        Returns:
            bool: 是否满足执行条件
        """
        if symbol not in self.watch_list:
            return False
        
        watched = self.watch_list[symbol]
        time_elapsed = (datetime.now() - watched['timestamp']).total_seconds() / 60  # 分钟
        
        # 🔥 新增：价格偏离检查
        if current_price and 'entry_price' in watched:
            price_deviation = abs(current_price - watched['entry_price']) / watched['entry_price'] * 100
            
            # 如果价格偏离超过1%，信号失效
            if price_deviation > 1.0:
                logger.warning(f"❌ {symbol} - 观察列表信号失效：价格偏离{price_deviation:.2f}%")
                logger.warning(f"   原始入场价：${watched['entry_price']:.2f}, 当前价：${current_price:.2f}")
                # 从观察列表移除
                del self.watch_list[symbol]
                return False
            
            # 如果价格偏离超过0.5%，需要更严格的条件
            if price_deviation > 0.5:
                logger.info(f"⚠️ {symbol} - 价格已偏离{price_deviation:.2f}%，需要更严格条件")
                # 需要成交量完全恢复才执行
                if current_volume_ratio < 0.8:
                    return False
        
        # 条件1：成交量恢复（从缩量恢复到正常）
        if watched['volume_ratio'] < 0.3 and current_volume_ratio >= 0.5:
            logger.info(f"✅ {symbol} - 观察列表：成交量恢复({watched['volume_ratio']:.1f}x → {current_volume_ratio:.1f}x)")
            return True
        
        # 条件2：等待足够时间后（30分钟）且成交量改善
        if time_elapsed > 30 and current_volume_ratio > watched['volume_ratio'] * 1.5:
            logger.info(f"✅ {symbol} - 观察列表：时间充分+成交量改善")
            return True
        
        # 条件3：超过1小时未执行，移除
        if time_elapsed > 60:
            logger.warning(f"⏰ {symbol} - 观察列表信号超时（{time_elapsed:.0f}分钟），移除")
            del self.watch_list[symbol]
            return False
        
        return False
    
    async def _analyze_and_store_short_term(
        self,
        symbol: str,
        market_data: Dict[str, Any],
        market_data_dict: Dict[str, Any] = None
    ):
        """
        🔥 独立执行超短线分析并存储结果（双轨制）
        
        这个方法在后台异步执行，不阻塞主策略分析
        结果存储到 self.short_term_signals_queue
        
        Args:
            symbol: 交易对
            market_data: 市场数据
            market_data_dict: 所有交易对的市场数据字典（用于市场相关性分析）
        """
        try:
            from config import config
            # 🔥 增强持仓检查（多重验证避免重复开仓）
            try:
                import json
                import os
                positions_file = 'data/positions.json'
                has_position = False
                
                # 方法1: 检查positions.json文件
                if os.path.exists(positions_file):
                    with open(positions_file, 'r', encoding='utf-8') as f:
                        positions = json.load(f)
                        # 检查是否有这个symbol的持仓（不区分方向）
                        has_position = any(p.get('symbol') == symbol for p in positions)
                
                # 方法2: 检查信号队列中是否已执行（永久停止）
                if not has_position and symbol in self.executed_signals:
                    has_position = True
                    logger.info(f"⚠️ {symbol} - 已执行信号，停止生成（交给持仓管理）")
                
                if has_position:
                    logger.info(f"⚠️ {symbol} - 已有持仓，跳过短线信号生成")
                    # 从队列中删除旧信号（如果有）
                    if symbol in self.short_term_signals_queue:
                        del self.short_term_signals_queue[symbol]
                    return
                
                # 🔥 方法3: 检查SignalManager的执行记录（暂时禁用，SignalManager未实现此功能）
                # 获取当前价格用于检查是否有相近价格的已执行信号
                # current_price = market_data.get('price', {}).get('current', 0)
                # if current_price > 0:
                #     # 检查是否有相近价格（±0.5%）的已执行未平仓信号
                #     tolerance = 0.005  # 0.5%容差
                #     for exec_record in self.signal_manager.get_open_executions():
                #         if exec_record['symbol'] == symbol:
                #             price_diff = abs(exec_record['entry_price'] - current_price) / current_price
                #             if price_diff < tolerance:
                #                 logger.info(f"⚠️ {symbol} - SignalManager: 发现相近价格的已执行未平仓信号（入场价{exec_record['entry_price']}），跳过")
                #                 # 从队列中删除旧信号
                #                 if symbol in self.short_term_signals_queue:
                #                     del self.short_term_signals_queue[symbol]
                #                 return
            except Exception as pos_check_err:
                logger.warning(f"⚠️ {symbol} - 持仓检查失败: {pos_check_err}")
            
            # 🔥 先进行分析
            result = await self._analyze_short_term_parallel(symbol, market_data, market_data_dict)
            use_quant = config.SHORT_TERM_USE_QUANT_ANALYSIS
            
            # 🔥 动态置信度阈值（根据市场状态和信号强度）
            def get_dynamic_threshold(market_data: Dict, result) -> float:
                """
                根据市场状态动态调整置信度阈值
                使用新的灵活阈值系统，与新决策框架保持一致
                """
                # Step 1: 根据市场状态推断策略类型
                market_state = market_data.get('market_state', {})
                state_type = market_state.get('state', 'unclear')
                
                # 映射市场状态到策略类型
                if state_type == 'ranging':
                    regime = 'RANGE_TRADING'
                elif state_type == 'breakout':
                    regime = 'PATTERN_BREAKOUT'
                elif state_type == 'trending':
                    regime = 'TREND_FOLLOWING'
                else:
                    regime = 'DEFAULT'
                
                # 使用与新框架一致的基础阈值
                strategy_base_thresholds = {
                    'PATTERN_BREAKOUT': 0.70,    # 突破策略：70%
                    'TREND_FOLLOWING': 0.75,      # 趋势跟随：75%
                    'RANGE_TRADING': 0.80,        # 区间交易：80%
                    'DEFAULT': 0.75               # 默认：75%
                }
                base_threshold = strategy_base_thresholds.get(regime, 0.75)
                
                # Step 2: 风险调整
                threshold_adjustments = []
                
                # 从结果中提取信息
                if result and hasattr(result, 'action') and hasattr(result, 'reasoning'):
                    action = result.action
                    reasoning = str(result.reasoning).lower()
                    
                    # 🔥 2.1 价格位置风险已删除（统一到阶段3的冲突检测）
                    
                    # 2.1 买卖压力（从reasoning中提取）
                    if 'delta' in reasoning:
                        if action == 'short' and ('买压' in reasoning or 'delta+' in reasoning):
                            threshold_adjustments.append(('逆买压做空', 0.05))
                        elif action == 'long' and ('卖压' in reasoning or 'delta-' in reasoning):
                            threshold_adjustments.append(('逆卖压做多', 0.05))
                    
                    # 2.2 成交量（从market_data提取）
                    volume_analysis = market_data.get('volume_analysis', {})
                    volume_ratio = volume_analysis.get('volume_ratio', 1.0)
                    if volume_ratio < 0.3:
                        threshold_adjustments.append(('极度缩量', 0.10))
                    elif volume_ratio < 0.5:
                        threshold_adjustments.append(('缩量', 0.05))
                    
                    # 2.3 积极调整（降低阈值）
                    if 'pin bar' in reasoning and 'excellent' in reasoning:
                        threshold_adjustments.append(('优秀PA形态', -0.05))
                    elif 'ob' in reasoning and 'fvg' in reasoning:
                        threshold_adjustments.append(('OB+FVG确认', -0.05))
                
                # Step 3: 计算最终阈值
                total_adjustment = sum(adj[1] for adj in threshold_adjustments)
                threshold = base_threshold + total_adjustment
                
                # 限制范围（65%-90%）
                threshold = max(0.65, min(0.90, threshold))
                
                # 输出日志
                logger.info(f"📊 短线策略阈值计算:")
                logger.info(f"   市场状态: {state_type} → {regime} (基础{base_threshold:.0%})")
                if threshold_adjustments:
                    logger.info(f"   调整因素: {', '.join([f'{name}({adj:+.0%})' for name, adj in threshold_adjustments])}")
                logger.info(f"   最终阈值: {threshold:.0%}")
                
                return threshold
            
            # 获取动态阈值（仅在启用量化流程时使用）
            MIN_CONFIDENCE = 0.0
            if use_quant:
                MIN_CONFIDENCE = get_dynamic_threshold(market_data, result)
            
            if result and result.action in ['long', 'short'] and result.confidence >= MIN_CONFIDENCE:
                # 🔥 检查是否刚刚生成过相同的信号（避免短时间内重复）
                import time
                current_time = time.time()
                signal_cooldown = 300  # 5分钟冷却时间
                signal_key = f"{symbol}_{result.action}"
                
                if signal_key in self.recent_signals_time:
                    last_signal_time = self.recent_signals_time[signal_key]
                    if current_time - last_signal_time < signal_cooldown:
                        logger.info(f"🔄 {symbol} - {result.action}信号在{(current_time - last_signal_time)/60:.1f}分钟前已生成，保留但不重复保存")
                        # 保持队列中的信号（供UI显示），但不重新保存文件
                        if symbol not in self.short_term_signals_queue:
                            self.short_term_signals_queue[symbol] = result
                        return
                
                # 记录信号生成时间
                self.recent_signals_time[signal_key] = current_time
                # 清理过期的记录（超过1小时的）
                expired_keys = [k for k, t in self.recent_signals_time.items() if current_time - t > 3600]
                for k in expired_keys:
                    del self.recent_signals_time[k]
                
                # 存储到超短线信号队列
                self.short_term_signals_queue[symbol] = result
                logger.info(f"🎉 {symbol} - 超短线{result.action}信号已存储到队列（置信度{result.confidence:.0%}）")
                
                # 🔥 保存短线信号到文件系统（以便在signal history显示）
                try:
                    import os
                    import json
                    from datetime import datetime
                    
                    signals_dir = 'signals'
                    os.makedirs(signals_dir, exist_ok=True)
                    
                    # 🔥 一个币种只有一个信号文件（覆盖旧的）
                    symbol_clean = symbol.replace('/', '_').replace('-', '_')
                    filename = f"{symbol_clean}_short_term_current.json"
                    filepath = os.path.join(signals_dir, filename)
                    
                    # 如果有旧文件，先移到历史
                    if os.path.exists(filepath):
                        history_dir = os.path.join(signals_dir, 'history')
                        os.makedirs(history_dir, exist_ok=True)
                        timestamp_str = datetime.now().strftime('%Y%m%d_%H%M%S')
                        history_filename = f"{timestamp_str}_{symbol_clean}_short_term_{result.action}.json"
                        history_filepath = os.path.join(history_dir, history_filename)
                        import shutil
                        shutil.move(filepath, history_filepath)
                        logger.info(f"📚 {symbol} - 旧信号已移至历史")
                    
                    # 构建完整信号数据
                    # 🔥 确保关键字段在根级别（统一格式）
                    signal_data = {
                        'symbol': symbol,
                        'signal_type': 'short_term',  # 添加信号类型
                        'timestamp': result.timestamp.isoformat() if result.timestamp else datetime.now().isoformat(),
                        'action': result.action,
                        'confidence': result.confidence,
                        # 🔥 关键交易字段直接放在根级别
                        'entry_price': result.entry_price,
                        'stop_loss': result.stop_loss,
                        'take_profit': result.take_profit,
                        'position_size': result.position_size,
                        'leverage': result.leverage,
                        'expected_duration': result.expected_duration,
                        'strategy_used': result.trading_strategy,
                        'trading_strategy': result.trading_strategy,
                        'reasoning': result.reasoning,
                        # 保留decision对象用于向后兼容
                        'decision': {
                            'action': result.action,
                            'entry_price': result.entry_price,
                            'stop_loss': result.stop_loss,
                            'take_profit': result.take_profit,
                            'position_size': result.position_size,
                            'leverage': result.leverage,
                            'confidence': result.confidence,
                            'strategy_used': result.trading_strategy,
                            'trading_strategy': result.trading_strategy,
                            'expected_duration': result.expected_duration,
                            'reasoning': result.reasoning
                        },
                        'market_context': {
                            'symbol_price': result.entry_price,
                            'symbol_change_24h': market_data.get('price', {}).get('change_24h', 0)
                        }
                    }
                    
                    # 保存到文件
                    with open(filepath, 'w', encoding='utf-8') as f:
                        json.dump(signal_data, f, indent=2, ensure_ascii=False)
                    
                    logger.info(f"💾 {symbol} - 短线信号已保存到文件: {filename}")
                    
                    # 🔥 发送Telegram通知
                    try:
                        from utils.telegram_notifier import notify_new_signal
                        if notify_new_signal(signal_data):
                            logger.info(f"📱 {symbol} - 短线信号已推送到Telegram")
                        else:
                            logger.debug(f"📱 {symbol} - Telegram推送未执行（可能未启用或置信度不足）")
                    except Exception as tg_err:
                        logger.warning(f"⚠️ {symbol} - Telegram通知失败: {tg_err}")
                        
                except Exception as save_err:
                    logger.warning(f"⚠️ {symbol} - 保存短线信号到文件失败: {save_err}")
            else:
                # 从队列中删除（如果之前有信号，现在变成hold或低置信度了）
                if symbol in self.short_term_signals_queue:
                    del self.short_term_signals_queue[symbol]
                    if result and result.confidence < MIN_CONFIDENCE:
                        logger.info(f"🔄 {symbol} - 置信度{result.confidence:.0%}<{MIN_CONFIDENCE:.0%}，从队列移除")
                    else:
                        logger.info(f"🔄 {symbol} - 信号变为{result.action if result else 'none'}，从队列移除")
                elif result and result.confidence < MIN_CONFIDENCE:
                    logger.info(f"⚠️ {symbol} - 置信度{result.confidence:.0%}<{MIN_CONFIDENCE:.0%}，不生成信号")
                else:
                    logger.info(f"⚪ {symbol} - 短线未生成开仓信号（action={result.action if result else 'None'}）")
                
                # 🔥 输出技术指标分析结论（如果已计算）
                technical_indicators = market_data.get('technical_indicators', {})
                if technical_indicators:
                    # 提取关键时间周期的技术指标结论
                    key_timeframes = {
                        '入场时机': ['1m', '5m'],
                        '做单趋势': ['15m', '1h'],
                        '背景': ['4h', '1d']
                    }
                    
                    for category, tfs in key_timeframes.items():
                        category_summary = []
                        for tf in tfs:
                            if tf in technical_indicators:
                                summary = technical_indicators[tf].get('summary', {})
                                overall_signal = summary.get('overall_signal', 'neutral')
                                trend_strength = summary.get('trend_strength', 0.5)
                                category_summary.append(f"{tf.upper()}:{overall_signal}(强度{trend_strength:.2f})")
                        
                        if category_summary:
                            logger.info(f"   📊 技术指标-{category}: {', '.join(category_summary)}")
        except Exception as e:
            logger.error(f"❌ {symbol} - 超短线分析失败: {e}")
    
    def _identify_combo_pattern(self, parent, children):
        """
        识别大周期和小周期形态组合成的新形态
        
        Args:
            parent: 大周期形态
            children: 被包裹的小周期形态列表
            
        Returns:
            组合形态信息或None
        """
        try:
            # 检查是否形成特定的组合形态
            parent_type = parent.pattern_type
            parent_direction = parent.direction
            
            # 收集子形态信息
            child_types = [c.pattern_type for c in children]
            child_directions = [c.direction for c in children]
            
            # 规则1: 大周期下降通道包含小周期震荡 = 下降中继
            if 'channel' in parent_type and parent_direction == 'bearish':
                if any('triangle' in t for t in child_types):
                    return {
                        'type': 'combo',
                        'pattern': 'descending_continuation',  
                        'description': f'{parent.timeframe}下降通道内{children[0].timeframe}震荡，预示继续下跌',
                        'parent': parent,
                        'children': children,
                        'direction': 'bearish',
                        'confidence_boost': 1.2,
                        'use_parent': True  # 使用大周期入场点
                    }
            
            # 规则2: 大周期上升通道包含小周期回调 = 上升中继
            elif 'channel' in parent_type and parent_direction == 'bullish':
                bearish_children = [c for c in children if c.direction == 'bearish']
                if bearish_children:
                    return {
                        'type': 'combo',
                        'pattern': 'ascending_continuation',
                        'description': f'{parent.timeframe}上升通道内{bearish_children[0].timeframe}回调，预示继续上涨',
                        'parent': parent,
                        'children': children,
                        'direction': 'bullish',
                        'confidence_boost': 1.2,
                        'use_parent': True
                    }
            
            # 规则3: 大周期三角形包含小周期反向三角形 = 即将突破
            elif 'triangle' in parent_type:
                opposite_triangles = [c for c in children 
                                    if 'triangle' in c.pattern_type and c.direction != parent_direction]
                if opposite_triangles:
                    return {
                        'type': 'combo',
                        'pattern': 'triangle_breakout_pending',
                        'description': f'{parent.timeframe}{parent_type}内含反向{opposite_triangles[0].timeframe}三角，即将突破',
                        'parent': parent,
                        'children': children,
                        'direction': parent_direction,  # 跟随大周期
                        'confidence_boost': 1.5,  # 高置信度
                        'use_parent': True
                    }
            
            # 规则4: 大周期矩形包含小周期趋势 = 假突破陷阱
            elif parent_type == 'rectangle':
                trending_children = [c for c in children 
                                   if any(p in c.pattern_type for p in ['channel', 'flag', 'wedge'])]
                if trending_children:
                    return {
                        'type': 'combo',
                        'pattern': 'false_breakout_trap',
                        'description': f'{parent.timeframe}矩形震荡内{trending_children[0].timeframe}假突破',
                        'parent': parent,
                        'children': children,
                        'direction': 'neutral',  # 中性，等待真突破
                        'confidence_boost': 0.5,  # 降低置信度
                        'use_parent': False,  # 暂不交易
                        'wait_for_breakout': True
                    }
            
        except Exception as e:
            logger.debug(f"组合形态识别异常: {e}")
        
        return None
    
    def _detect_pattern_combination(self, patterns):
        """
        检测同一时间周期内多个形态的组合
        
        Args:
            patterns: 同周期或相近周期的形态列表
            
        Returns:
            组合形态信息或None
        """
        try:
            if len(patterns) < 2:
                return None
            
            # 按时间周期分组
            timeframe_groups = {}
            for p in patterns:
                tf = getattr(p, 'timeframe', 'unknown')
                if tf not in timeframe_groups:
                    timeframe_groups[tf] = []
                timeframe_groups[tf].append(p)
            
            # 检查每个时间周期的形态组合
            for tf, tf_patterns in timeframe_groups.items():
                if len(tf_patterns) < 2:
                    continue
                
                # 获取形态类型和方向
                pattern_types = [p.pattern_type for p in tf_patterns]
                directions = [p.direction for p in tf_patterns]
                
                # 规则1: 上升三角 + 下降三角 = 对称三角（盘整）
                if ('ascending_triangle' in pattern_types and 
                    'descending_triangle' in pattern_types):
                    return {
                        'type': 'combination',
                        'pattern': 'symmetric_triangle',
                        'description': f'{tf}上升三角+下降三角=对称三角盘整',
                        'patterns': tf_patterns,
                        'direction': 'neutral',
                        'recommendation': '等待突破方向',
                        'bullish_patterns': [],
                        'bearish_patterns': [],
                        'use_parent': False
                    }
                
                # 规则2: 多个同向形态 = 强趋势确认
                if len(set(directions)) == 1:  # 所有形态方向一致
                    direction = directions[0]
                    if len(tf_patterns) >= 2:
                        # 计算综合置信度
                        avg_confidence = sum(p.confidence for p in tf_patterns) / len(tf_patterns)
                        
                        return {
                            'type': 'combination',
                            'pattern': f'strong_{direction}_confluence',
                            'description': f'{tf}多重{direction}形态共振（{len(tf_patterns)}个）',
                            'patterns': tf_patterns,
                            'direction': direction,
                            'confidence_boost': 1.5,  # 共振加成
                            'bullish_patterns': tf_patterns if direction == 'bullish' else [],
                            'bearish_patterns': tf_patterns if direction == 'bearish' else [],
                            'use_parent': False,  # 使用组合形态本身
                            'avg_confidence': avg_confidence
                        }
                
                # 规则3: 头肩顶/底 + 其他形态 = 反转确认
                reversal_patterns = ['head_and_shoulders', 'inverse_head_and_shoulders',
                                   'double_top', 'double_bottom', 'triple_top', 'triple_bottom']
                
                reversal_found = [p for p in tf_patterns 
                                if any(r in p.pattern_type for r in reversal_patterns)]
                
                if reversal_found:
                    main_reversal = reversal_found[0]
                    supporting = [p for p in tf_patterns if p != main_reversal]
                    
                    if supporting:
                        # 检查支撑形态是否确认反转
                        confirms_reversal = any(p.direction == main_reversal.direction for p in supporting)
                        
                        if confirms_reversal:
                            return {
                                'type': 'combination',
                                'pattern': f'confirmed_{main_reversal.pattern_type}',
                                'description': f'{tf}{main_reversal.pattern_type}得到{len(supporting)}个形态确认',
                                'patterns': tf_patterns,
                                'direction': main_reversal.direction,
                                'confidence_boost': 1.3,
                                'bullish_patterns': [p for p in tf_patterns if p.direction == 'bullish'],
                                'bearish_patterns': [p for p in tf_patterns if p.direction == 'bearish'],
                                'use_parent': False,
                                'main_pattern': main_reversal
                            }
                
                # 规则4: 旗形/楔形组合 = 持续形态
                continuation_patterns = ['flag', 'pennant', 'wedge']
                continuation_found = [p for p in tf_patterns
                                    if any(c in p.pattern_type for c in continuation_patterns)]
                
                if len(continuation_found) >= 2:
                    # 多个持续形态 = 强烈的趋势延续信号
                    dominant_direction = max(set(directions), key=directions.count)
                    return {
                        'type': 'combination', 
                        'pattern': 'strong_continuation',
                        'description': f'{tf}多个持续形态({len(continuation_found)}个)预示趋势延续',
                        'patterns': tf_patterns,
                        'direction': dominant_direction,
                        'confidence_boost': 1.4,
                        'bullish_patterns': [p for p in tf_patterns if p.direction == 'bullish'],
                        'bearish_patterns': [p for p in tf_patterns if p.direction == 'bearish'],
                        'use_parent': False
                    }
            
        except Exception as e:
            logger.debug(f"形态组合检测异常: {e}")
        
        return None
    
    def _calculate_unified_position(
        self,
        symbol: str,
        multi_tf_klines: Dict[str, List],
        layer2_premium_discount: Dict[str, Any],
        current_price: float = 0
    ) -> Dict[str, float]:
        """
        计算统一的多周期位置
        
        解决多个模块使用不同位置计算的问题
        
        Returns:
            {
                '5m': float,      # 5分钟位置
                '15m': float,     # 15分钟位置
                '1h': float,      # 1小时位置
                'weighted': float # 加权位置（短线策略）
            }
        """
        positions = {}
        
        try:
            if current_price == 0:
                # 回退到layer2计算的位置
                return {
                    '15m': layer2_premium_discount.get('current_position', 0.5),
                    'weighted': layer2_premium_discount.get('current_position', 0.5)
                }
            
            # 计算各周期位置
            for tf, lookback in [('5m', 60), ('15m', 40), ('1h', 20)]:
                klines = multi_tf_klines.get(tf, [])
                if len(klines) >= lookback:
                    recent_high = max(float(k[2]) for k in klines[-lookback:])
                    recent_low = min(float(k[3]) for k in klines[-lookback:])
                    
                    if recent_high > recent_low:
                        positions[tf] = (current_price - recent_low) / (recent_high - recent_low)
                    else:
                        positions[tf] = 0.5
            
            # 如果没有足够数据，使用layer2的计算结果
            if not positions:
                positions['15m'] = layer2_premium_discount.get('current_position', 0.5)
            
            # 计算加权位置（短线策略：15m权重最高）
            if '5m' in positions and '15m' in positions and '1h' in positions:
                weighted = positions['5m'] * 0.20 + positions['15m'] * 0.50 + positions['1h'] * 0.30
            elif '15m' in positions and '1h' in positions:
                weighted = positions['15m'] * 0.60 + positions['1h'] * 0.40
            elif '15m' in positions:
                weighted = positions['15m']
            else:
                weighted = 0.5
            
            positions['weighted'] = weighted
            
            return positions
            
        except Exception as e:
            logger.error(f"❌ {symbol} - 统一位置计算失败: {e}")
            return {
                '15m': layer2_premium_discount.get('current_position', 0.5),
                'weighted': layer2_premium_discount.get('current_position', 0.5)
            }
    
    async def _analyze_short_term_direct_ai(
        self,
        symbol: str,
        market_data: Dict[str, Any],
        market_data_dict: Dict[str, Any] = None
    ) -> Optional[TradingDecision]:
        """
        🔥 直接使用AI输出，跳过量化分析
        
        Args:
            symbol: 交易对
            market_data: 市场数据
            market_data_dict: 所有交易对的市场数据字典
            
        Returns:
            TradingDecision 或 None（如果价格未到达理想入场价）
        """
        try:
            from config import config
            current_price = float(market_data.get('price', {}).get('current', 0))
            if current_price == 0:
                logger.warning(f"⚠️ {symbol} - 无法获取当前价格")
                return None
            
            # 1. 调用AI趋势分析
            ShortTermStrategy._init_ai_trend_analyzer()
            if not ShortTermStrategy._ai_trend_analyzer or not ShortTermStrategy._ai_trend_enabled:
                logger.warning(f"⚠️ {symbol} - AI趋势分析器未启用")
                return None
            
            # 准备K线数据
            multi_tf = market_data.get('multi_timeframe', {})
            klines_5m = multi_tf.get('5m', [])
            klines_15m = multi_tf.get('15m', [])
            klines_1h = multi_tf.get('1h', [])
            klines_4h = multi_tf.get('4h', [])
            klines_1d = multi_tf.get('1d', [])  # 🔥 新增：日线数据
            
            if not klines_15m:
                logger.warning(f"⚠️ {symbol} - 缺少15M K线数据")
                return None
            
            # 调用AI分析
            ai_result = ShortTermStrategy._ai_trend_analyzer.analyze_trend(
                symbol=symbol,
                klines_5m=klines_5m,
                klines_15m=klines_15m,
                klines_1h=klines_1h,
                klines_4h=klines_4h,
                current_price=current_price,
                indicators=None,
                range_info=None,
                chart_patterns=None,
                volume_analysis=None,
                klines_1d=klines_1d  # 🔥 新增：传递日线数据
            )
            
            if not ai_result:
                logger.warning(f"⚠️ {symbol} - AI趋势分析返回空结果")
                return None
            
            # 2. 从AI结果中提取价格信息
            trade_setup = ai_result.get('trade_setup', {})
            ideal_entry = trade_setup.get('ideal_entry_price')
            entry_zone = trade_setup.get('entry_zone', {})
            stop_loss = trade_setup.get('stop_loss_price')
            take_profit = trade_setup.get('take_profit_price')
            suggestion = ai_result.get('suggestion', 'hold')
            confidence = ai_result.get('confidence', 0.5)
            # 不再记录冲突警告，AI的hold决定会被尊重
            ideal_entry_note = trade_setup.get('ideal_entry_note')
            if ideal_entry_note:
                logger.info(f"ℹ️ {symbol} - {ideal_entry_note}")
            
            # 如果没有ideal_entry_price，尝试从entry_zone获取
            if not ideal_entry and entry_zone:
                ideal_entry = entry_zone.get('optimal')
            
            # 3. 价格检查逻辑
            if ideal_entry and ideal_entry > 0:
                # 检查是否在entry_zone内
                if entry_zone:
                    min_price = entry_zone.get('min', ideal_entry)
                    max_price = entry_zone.get('max', ideal_entry)
                    if min_price <= current_price <= max_price:
                        logger.info(f"✅ {symbol} - 价格在入场区间内（${current_price:.2f} 在 ${min_price:.2f}-${max_price:.2f}）")
                    else:
                        price_diff_pct = min(
                            abs(current_price - min_price) / min_price * 100,
                            abs(current_price - max_price) / max_price * 100
                        )
                        logger.info(f"⏳ {symbol} - 价格未到达理想入场区间（当前${current_price:.2f}，目标${min_price:.2f}-${max_price:.2f}，差距{price_diff_pct:.2f}%）")
                        return None  # 返回hold
                else:
                    # 使用容差检查
                    tolerance_pct = config.SHORT_TERM_ENTRY_TOLERANCE_PCT
                    price_diff_pct = abs(current_price - ideal_entry) / ideal_entry * 100
                    if price_diff_pct > tolerance_pct:
                        logger.info(f"⏳ {symbol} - 价格未到达理想入场价（当前${current_price:.2f}，目标${ideal_entry:.2f}，差距{price_diff_pct:.2f}%）")
                        return None  # 返回hold
                    else:
                        logger.info(f"✅ {symbol} - 价格已到达理想入场价（当前${current_price:.2f}，目标${ideal_entry:.2f}，差距{price_diff_pct:.2f}%）")
            else:
                logger.warning(f"⚠️ {symbol} - AI未提供理想入场价格")
                if suggestion == 'hold':
                    return None
            
            # 4. 如果价格到达，创建TradingDecision
            if suggestion in ['long', 'short']:
                # 设置止损止盈（如果没有，使用默认值）
                if not stop_loss or stop_loss <= 0:
                    if suggestion == 'long':
                        stop_loss = current_price * 0.97  # 默认3%止损
                    else:
                        stop_loss = current_price * 1.03
                
                if not take_profit or take_profit <= 0:
                    if suggestion == 'long':
                        take_profit = current_price * 1.06  # 默认6%止盈
                    else:
                        take_profit = current_price * 0.94
                
                decision = TradingDecision(
                    action=suggestion,
                    symbol=symbol,
                    entry_price=ideal_entry or current_price,
                    stop_loss=stop_loss,
                    take_profit=take_profit,
                    position_size=0.05,  # 默认5%仓位
                    leverage=ShortTermStrategy.DEFAULT_LEVERAGE,
                    confidence=confidence,
                    reasoning=ai_result.get('strategy_reasoning', '')[:500],
                    timestamp=datetime.now(),
                    trading_strategy='short_term',
                    expected_duration='2h',
                    strategy_details={
                        'market_cycle': ai_result.get('market_cycle', 'unknown'),
                        'always_in_direction': ai_result.get('always_in_direction', 'unknown'),
                        'trend_strength': ai_result.get('trend_strength', 'unknown'),
                        'trade_setup': trade_setup
                    }
                )
                
                logger.info(f"✅ {symbol} - AI直接输出决策: {suggestion}, 入场${ideal_entry or current_price:.2f}, 止损${stop_loss:.2f}, 止盈${take_profit:.2f}")
                return decision
            else:
                logger.info(f"⏳ {symbol} - AI建议hold")
                return None
                
        except Exception as e:
            logger.error(f"❌ {symbol} - 直接AI分析失败: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return None
    
    async def _analyze_short_term_parallel(
        self,
        symbol: str,
        market_data: Dict[str, Any],
        market_data_dict: Dict[str, Any] = None
    ) -> Optional[TradingDecision]:
        """
        并行执行短线分析（三层量化 + AI决策 + 反转识别）
        
        完全独立的决策系统，不与主策略混淆
        
        Args:
            symbol: 交易对
            market_data: 市场数据
            market_data_dict: 所有交易对的市场数据字典（用于市场相关性分析）
            
        Returns:
            TradingDecision 或 None
        """
        try:
            # 🔥 检查量化分析开关
            from config import config
            USE_QUANT = config.SHORT_TERM_USE_QUANT_ANALYSIS
            
            if not USE_QUANT:
                # 🔥 直接使用AI输出，跳过量化分析
                logger.info(f"⚡ {symbol} - 量化分析已禁用，直接使用AI趋势分析输出")
                return await self._analyze_short_term_direct_ai(symbol, market_data, market_data_dict)
            
            logger.info(f"⚡ {symbol} - 开始短线三层量化分析...")
            
            # ═══════════════════════════════════════════════════════════
            # 反转检测（优先级最高）
            # ═══════════════════════════════════════════════════════════
            reversal_info = ShortTermStrategy.detect_short_term_reversal(market_data)
            
            if reversal_info['is_reversal']:
                logger.warning(f"⚠️ {symbol} - 检测到短线反转: {reversal_info['reason']}")
            
            # ═══════════════════════════════════════════════════════════
            # 第1层：大周期趋势量化（4h/1h）
            # ═══════════════════════════════════════════════════════════
            layer1 = ShortTermStrategy.quantify_macro_trend(symbol, market_data)
            
            # 🔥 保存AI市场阶段判断，供趋势疲劳检测使用
            self.ai_market_phase = layer1.get('ai_market_phase')
            if self.ai_market_phase:
                logger.info(f"🤖 AI市场阶段: {self.ai_market_phase}")
            
            logger.info(f"📊 第1层（4h/1h）: {layer1['ai_suggestion']['notes']}")
            
            # ═══════════════════════════════════════════════════════════
            # 🆕 增强功能：V型反转、关键价位、反弹质量
            # ═══════════════════════════════════════════════════════════
            v_reversal = ShortTermStrategy.detect_v_reversal(market_data)
            key_levels = ShortTermStrategy.identify_key_levels(market_data)
            bounce_quality = ShortTermStrategy.evaluate_bounce_quality(market_data)
            
            if v_reversal.get('detected'):
                logger.warning(f"🔺 {symbol} - 检测到V型反转: {v_reversal['notes']}")
            
            if key_levels.get('current_position') != 'neutral':
                logger.info(f"📍 {symbol} - 关键位置: {key_levels['notes']}")
            
            if bounce_quality.get('bounce_type') in ['strong', 'weak']:
                logger.info(f"📈 {symbol} - 反弹质量: {bounce_quality['notes']}")
            
            # ═══════════════════════════════════════════════════════════
            # 第2层：SMC结构量化（15m主）
            # ═══════════════════════════════════════════════════════════
            current_price = float(market_data.get('price', {}).get('current', 0))
            if current_price == 0:
                logger.warning(f"⚠️ {symbol} - 无法获取当前价格")
                return None
            
            layer2 = ShortTermStrategy.quantify_smc_structure(market_data, current_price)
            
            logger.info(f"🎯 第2层（15m SMC）: {layer2['ai_suggestion']['notes']}")
            
            # ═══════════════════════════════════════════════════════════
            # 第3层：微观入场量化（5m）
            # ═══════════════════════════════════════════════════════════
            layer3 = ShortTermStrategy.quantify_entry_timing(market_data)
            
            logger.info(f"⏱️ 第3层（5m入场）: {layer3['ai_suggestion']['notes']}")
            
            # ═══════════════════════════════════════════════════════════
            # 🆕 增强分析：图表形态 + 成交量 + 假突破过滤
            # ═══════════════════════════════════════════════════════════
            logger.info(f"🔬 {symbol} - 开始增强分析（图表形态+成交量+假突破）...")
            
            # 准备多时间周期K线数据
            multi_tf = market_data.get('multi_timeframe', {})
            klines_dict = {
                '5m': multi_tf.get('5m', []),
                '15m': multi_tf.get('15m', []),
                '1h': multi_tf.get('1h', []),
                '4h': multi_tf.get('4h', [])
            }
            
            # 1. 图表形态识别（智能多周期分析）
            chart_patterns = None
            dominant_pattern = None  # 主导形态（大周期包裹或组合形态）
            
            if klines_dict.get('5m') or klines_dict.get('15m') or klines_dict.get('1h'):
                try:
                    # 🔥🔥🔥 新框架：智能多周期形态分析
                    # 策略：
                    # 1. 先分析各周期形态
                    # 2. 检测嵌套关系（大周期包裹小周期）
                    # 3. 识别组合形态（多个形态组成更大形态）
                    # 4. 根据交易时长选择合适的形态
                    
                    all_timeframe_patterns = {}
                    
                    # Step 1: 分析各周期形态
                    for tf in ['5m', '15m', '1h']:
                        if klines_dict.get(tf):
                            tf_patterns = self.chart_pattern_analyzer.analyze_all_patterns({
                                tf: klines_dict[tf]
                            })
                            all_timeframe_patterns[tf] = tf_patterns
                    
                    # Step 2: 执行多周期形态分析（含嵌套检测）
                    multi_tf_result = self.chart_pattern_analyzer.analyze_multi_timeframe_patterns(
                        klines_dict,
                        holding_hours=2  # 短线策略目标2小时内
                    )
                    
                    # Step 3: 智能处理嵌套和冲突
                    nested_patterns = multi_tf_result.get('nested_patterns', [])
                    entry_patterns = multi_tf_result.get('entry_patterns', [])
                    
                    # 🔥 核心逻辑：处理嵌套关系
                    if nested_patterns:
                        for nested in nested_patterns:
                            parent = nested['parent']  # 大周期形态
                            children = nested['children']  # 被包裹的小周期形态
                            consistency = nested['consistency']  # 方向一致性
                            
                            # 如果大周期包裹了小周期，以大周期为主
                            if parent.timeframe in ['15m', '1h']:
                                # 检查是否形成新的组合形态
                                combo_pattern = self._identify_combo_pattern(parent, children)
                                if combo_pattern:
                                    logger.info(f"🎯 {symbol} - 识别到组合形态: {combo_pattern['description']}")
                                    dominant_pattern = combo_pattern
                                else:
                                    # 使用大周期形态，忽略被包裹的小周期
                                    dominant_pattern = {
                                        'type': 'nested',
                                        'parent': parent,
                                        'children': children,
                                        'use_parent': True,
                                        'reason': f"{parent.timeframe}包裹了{len(children)}个小周期形态",
                                        'description': f"使用{parent.timeframe} {parent.pattern_type}（包裹形态）"
                                    }
                                    logger.info(f"📦 {symbol} - 大周期包裹：使用{parent.timeframe}形态，忽略被包裹的小周期")
                                
                                # 从入场形态中移除被包裹的小周期形态
                                entry_patterns = [p for p in entry_patterns if p not in children]
                    
                    # Step 4: 检测形态组合（如：上升三角+下降三角=盘整）
                    if not dominant_pattern and entry_patterns:
                        combo = self._detect_pattern_combination(entry_patterns)
                        if combo:
                            dominant_pattern = combo
                            logger.info(f"🔀 {symbol} - 形态组合: {combo['description']}")
                    
                    # Step 5: 过滤老形态（超过15根K线的形态直接排除）
                    fresh_patterns = []
                    for p in entry_patterns:
                        # 🔥 根据用户要求：不看老形态，除非他能和新形态组成一个新的形态
                        # 超过15根K线的形态直接排除（更严格的过滤）
                        if hasattr(p, 'pattern_age') and p.pattern_age > 15:
                            logger.debug(f"📉 {symbol} - 老形态直接排除: {p.pattern_type}({p.timeframe}) age={p.pattern_age}根K线前")
                            continue  # 直接跳过，不加入fresh_patterns
                        elif hasattr(p, 'freshness'):
                            if p.freshness == 'old':
                                logger.debug(f"📉 {symbol} - 老形态直接排除: {p.pattern_type}({p.timeframe}) freshness=old")
                                continue  # 直接跳过老形态
                            elif p.freshness == 'medium':
                                p.confidence *= 0.8  # 中期形态轻微降权
                            elif p.freshness == 'recent':
                                p.confidence *= 0.95  # 近期形态几乎不降权
                            # new保持100%
                        
                        # 只要不是老形态都保留
                        fresh_patterns.append(p)
                    
                    # Step 6: 根据趋势分类形态
                    # 1h/4h用于趋势判断（这里只有1h）
                    trend_patterns = []
                    if '1h' in all_timeframe_patterns:
                        trend_patterns = (
                            all_timeframe_patterns['1h'].get('bullish_patterns', []) +
                            all_timeframe_patterns['1h'].get('bearish_patterns', [])
                        )
                        for p in trend_patterns:
                            p.usage = 'trend'  # 标记用途
                    
                    # 15m/5m用于入场（使用过滤后的fresh_patterns）
                    for p in fresh_patterns:
                        p.usage = 'entry'  # 标记用途
                    
                    # Step 7: 构建最终结果
                    if dominant_pattern:
                        # 如果有主导形态，优先使用
                        if dominant_pattern.get('use_parent'):
                            # 使用大周期形态
                            chart_patterns = {
                                'bullish_patterns': [dominant_pattern['parent']] if dominant_pattern['parent'].direction == 'bullish' else [],
                                'bearish_patterns': [dominant_pattern['parent']] if dominant_pattern['parent'].direction == 'bearish' else [],
                                'dominant': dominant_pattern
                            }
                        else:
                            # 使用组合形态
                            chart_patterns = {
                                'bullish_patterns': dominant_pattern.get('bullish_patterns', []),
                                'bearish_patterns': dominant_pattern.get('bearish_patterns', []),
                                'dominant': dominant_pattern
                            }
                    else:
                        # 使用常规形态
                        chart_patterns = {
                            'bullish_patterns': [p for p in fresh_patterns if p.direction == 'bullish'],
                            'bearish_patterns': [p for p in fresh_patterns if p.direction == 'bearish'],
                            'trend_patterns': trend_patterns
                        }
                    
                    # 记录形态信息
                    bullish_count = len(chart_patterns.get('bullish_patterns', []))
                    bearish_count = len(chart_patterns.get('bearish_patterns', []))
                    
                    if dominant_pattern:
                        logger.info(f"🎯 {symbol} - 主导形态: {dominant_pattern.get('description', 'N/A')}")
                    
                    if bullish_count > 0 or bearish_count > 0:
                        logger.info(f"📊 {symbol} - 有效形态: {bullish_count}个看涨, {bearish_count}个看跌")
                        
                        # 记录高质量形态
                        top_patterns = []
                        for p in chart_patterns.get('bullish_patterns', []):
                            if hasattr(p, 'grade') and p.grade in ['A+', 'A']:
                                tf = getattr(p, 'timeframe', 'N/A')
                                usage = getattr(p, 'usage', 'N/A')
                                top_patterns.append(f"{p.pattern_type}({tf}/{p.grade}/{usage})")
                        for p in chart_patterns.get('bearish_patterns', []):
                            if hasattr(p, 'grade') and p.grade in ['A+', 'A']:
                                tf = getattr(p, 'timeframe', 'N/A')
                                usage = getattr(p, 'usage', 'N/A')
                                top_patterns.append(f"{p.pattern_type}({tf}/{p.grade}/{usage})")
                        
                        if top_patterns:
                            logger.info(f"✨ {symbol} - 高质量形态: {', '.join(top_patterns)}")
                    
                    # 保存dominant_pattern供后续使用
                    if dominant_pattern:
                        self.dominant_pattern = dominant_pattern
                    
                except Exception as e:
                    logger.warning(f"⚠️ {symbol} - 图表形态识别失败: {e}")
                    chart_patterns = {'bullish_patterns': [], 'bearish_patterns': []}
            
            # 2. 检测突破（从SMC或图表形态）
            breakout_info = None
            
            # 方法1：从SMC的BOS检测
            if layer2.get('liquidity_sweep', {}).get('detected'):
                sweep = layer2['liquidity_sweep']
                sweep_ob = sweep.get('ob', {})
                if sweep_ob:
                    breakout_info = {
                        'price': sweep_ob.get('zone', {}).get('low' if sweep['type'] == 'bullish_sweep' else 'high', 0),
                        'direction': 'bullish' if sweep['type'] == 'bullish_sweep' else 'bearish'
                    }
                    logger.info(f"🎯 {symbol} - 从流动性扫荡检测到突破: {breakout_info['direction']}")
            
            # 方法2：从图表形态检测（如果SMC未检测到）
            # 🔥 短线优化：优先检测短周期形态的突破
            if not breakout_info and chart_patterns:
                # 🔥 先检查短周期形态突破（5m、15m）
                for pattern in chart_patterns.get('bullish_patterns', []):
                    if pattern.grade in ['A+', 'A'] and pattern.breakout_price and '参考' not in str(getattr(pattern, 'timeframe', '')):
                        breakout_info = {
                            'price': pattern.breakout_price,
                            'direction': 'bullish'
                        }
                        logger.info(f"🎯 {symbol} - 从短周期形态检测到突破: {pattern.pattern_type}({getattr(pattern, 'timeframe', 'N/A')})")
                        break
                
                if not breakout_info:
                    for pattern in chart_patterns.get('bearish_patterns', []):
                        if pattern.grade in ['A+', 'A'] and pattern.breakout_price and '参考' not in str(getattr(pattern, 'timeframe', '')):
                            breakout_info = {
                                'price': pattern.breakout_price,
                                'direction': 'bearish'
                            }
                            logger.info(f"🎯 {symbol} - 从短周期形态检测到突破: {pattern.pattern_type}({getattr(pattern, 'timeframe', 'N/A')})")
                            break
                
                # 🔥 如果短周期没有突破，才考虑1h参考形态（仅A+级）
                if not breakout_info:
                    for pattern in chart_patterns.get('bullish_patterns', []) + chart_patterns.get('bearish_patterns', []):
                        if pattern.grade == 'A+' and pattern.breakout_price and '参考' in str(getattr(pattern, 'timeframe', '')):
                            direction = 'bullish' if pattern in chart_patterns.get('bullish_patterns', []) else 'bearish'
                            breakout_info = {
                                'price': pattern.breakout_price,
                                'direction': direction
                            }
                            logger.info(f"ℹ️ {symbol} - 从1h参考形态检测到突破: {pattern.pattern_type}")
                            break
            
            # 3. 成交量分析增强
            volume_analysis = None
            if klines_dict.get('5m') or klines_dict.get('15m'):
                try:
                    volume_analysis = self.volume_analyzer.comprehensive_volume_analysis(
                        {
                            '5m': klines_dict.get('5m', []),
                            '15m': klines_dict.get('15m', []),
                            '1h': klines_dict.get('1h', [])
                        },
                        breakout_info=breakout_info
                    )
                    logger.info(f"📊 {symbol} - 成交量分析: {volume_analysis.get('summary', 'N/A')}")
                except Exception as e:
                    logger.warning(f"⚠️ {symbol} - 成交量分析失败: {e}")
                    volume_analysis = None
            
            # 4. 假突破过滤（如果检测到突破）
            breakout_analysis = None
            mtf_confirmation = None
            
            if breakout_info and klines_dict.get('15m'):
                try:
                    # 单周期分析
                    breakout_analysis = self.breakout_filter.analyze_breakout(
                        klines=klines_dict.get('15m', []),
                        breakout_level=breakout_info['price'],
                        direction=breakout_info['direction'],
                        volume_analysis=volume_analysis
                    )
                    logger.info(f"🚨 {symbol} - 突破分析: {breakout_analysis.description}")
                    
                    # 多周期确认
                    mtf_confirmation = self.breakout_filter.multi_timeframe_confirmation(
                        klines_dict={
                            '5m': klines_dict.get('5m', []),
                            '15m': klines_dict.get('15m', []),
                            '1h': klines_dict.get('1h', [])
                        },
                        breakout_level=breakout_info['price'],
                        direction=breakout_info['direction']
                    )
                    logger.info(f"📊 {symbol} - {mtf_confirmation.get('description', 'N/A')}")
                    
                    # 🔥 Fix 1: 突破评级与周期确认一致性检查
                    if breakout_analysis and mtf_confirmation:
                        confirmed_count = len(mtf_confirmation.get('confirmed_timeframes', []))
                        original_grade = breakout_analysis.grade
                        
                        # 检查评级与确认周期是否一致
                        if breakout_analysis.grade in ['A+', 'A'] and confirmed_count < 2:
                            # 降低评级
                            if confirmed_count == 0:
                                breakout_analysis.grade = 'F'
                                breakout_analysis.confidence = 0.25
                                breakout_analysis.is_valid = False
                                breakout_analysis.description = f"❌ 无周期确认的假突破（原{original_grade}级降为F）"
                                logger.info(f"⚠️ {symbol} - 突破评级矛盾检测：{original_grade}级但0周期确认，智能降为F级")
                            elif confirmed_count == 1:
                                breakout_analysis.grade = 'D'
                                breakout_analysis.confidence = 0.45
                                breakout_analysis.is_valid = False
                                breakout_analysis.description = f"⚠️ 仅1周期确认的弱突破（原{original_grade}级降为D）"
                                logger.info(f"⚠️ {symbol} - 突破评级矛盾检测：{original_grade}级但仅1周期确认，智能降为D级")
                        
                        # F级但有多周期确认，提升评级
                        elif breakout_analysis.grade == 'F' and confirmed_count >= 2:
                            breakout_analysis.grade = 'C'
                            breakout_analysis.confidence = 0.60
                            breakout_analysis.description = f"🟡 {confirmed_count}周期确认（原F级升为C）"
                            logger.info(f"🔄 {symbol} - 突破评级调整：F级但有{confirmed_count}周期确认，升为C级")
                    
                    # 如果检测到陷阱，记录警告
                    if breakout_analysis.trap_detected:
                        logger.warning(f"⚠️ {symbol} - {breakout_analysis.trap_type}！建议反向{breakout_analysis.reverse_direction}")
                except Exception as e:
                    logger.warning(f"⚠️ {symbol} - 假突破过滤失败: {e}")
            
            # ═══════════════════════════════════════════════════════════
            # 🔥 新框架：情境路由 + 分层过滤决策
            # ═══════════════════════════════════════════════════════════
            
            logger.info(f"🎯 {symbol} - ━━━━ 新决策框架开始 ━━━━")
            
            # 🔥 检查观察列表
            if symbol in self.watch_list:
                current_volume_ratio = volume_analysis.get('volume_ratio', 1.0) if volume_analysis else 1.0
                if self.check_watch_list(symbol, current_volume_ratio, current_price):
                    watched = self.watch_list[symbol]
                    logger.info(f"📝 {symbol} - 观察列表信号满足条件，准备执行")
                    logger.info(f"   原始信号：{watched['action']} (评分{watched['score']})")
                    logger.info(f"   成交量：{watched['volume_ratio']:.1f}x → {current_volume_ratio:.1f}x")
                    # 继续执行，系统会重新评估
                else:
                    if symbol in self.watch_list:  # 检查是否还在列表中（可能被移除）
                        time_elapsed = (datetime.now() - self.watch_list[symbol]['timestamp']).total_seconds() / 60
                        logger.info(f"📝 {symbol} - 仍在观察列表中（{time_elapsed:.0f}分钟），等待条件改善")
            
            # ═══════════════════════════════════════════════════════════
            # 阶段-0.5：统一多周期位置计算（新增）
            # ═══════════════════════════════════════════════════════════
            
            # 获取当前价格
            current_price = market_data.get('price', {}).get('current', 0)
            
            # 🔥 计算多周期位置并加权，确保全局一致性
            multi_tf = market_data.get('multi_timeframe', {})
            unified_position = self._calculate_unified_position(
                symbol=symbol,
                multi_tf_klines=multi_tf,
                layer2_premium_discount=layer2.get('premium_discount', {}),
                current_price=current_price
            )
            
            logger.info(f"📍 {symbol} - 统一位置: {unified_position['weighted']:.1%} "
                       f"(5m:{unified_position.get('5m', 0):.1%}, "
                       f"15m:{unified_position.get('15m', 0):.1%}, "
                       f"1h:{unified_position.get('1h', 0):.1%})")
            
            # ─────────────────────────────────────
            # 阶段0：情境识别 + 支撑阻力检测
            # ─────────────────────────────────────
            
            indicators = market_data.get('indicators', {})
            
            # 🚫 支撑阻力位检测已禁用
            support_resistance = {'near_support': False, 'near_resistance': False, 'support_distance_pct': 999, 'resistance_distance_pct': 999}
            near_support = False
            near_resistance = False
            support_distance = 999
            resistance_distance = 999
            
            regime = self._identify_market_regime(
                layer1=layer1,
                layer2=layer2,
                chart_patterns=chart_patterns,
                indicators=indicators,
                symbol=symbol,
                market_data=market_data
            )
            
            logger.info(f"🎯 {symbol} - 【阶段0】情境识别 → {regime}")
            
            # ═══════════════════════════════════════════════════════════
            # 🔥🔥🔥 阶段0.5：市场状态转换检测（新增）
            # ═══════════════════════════════════════════════════════════
            
            transition_signal = self.transition_detector.get_transition_signal(
                symbol=symbol,
                current_state=regime,
                current_price=current_price,
                market_data=market_data,
                layer1=layer1,
                layer2=layer2,
                chart_patterns=chart_patterns
            )
            
            # 如果检测到震荡突破→趋势转换（高价值信号）
            if transition_signal and transition_signal.get('transition_type') == 'RANGE_TO_TREND':
                if transition_signal.get('entry_signal'):
                    logger.info(f"🚀 {symbol} - 【阶段0.5】震荡突破初步检测：{transition_signal['reason']}")
                    logger.info(f"   突破方向：{transition_signal['action']} | 初步置信度：{transition_signal['confidence']:.0%}")
                    
                    breakout_details = transition_signal.get('details', {})
                    range_info = breakout_details.get('range_info', {})
                    
                    # ═══════════════════════════════════════════════════════════
                    # 🔥 第二轮验证：使用BreakoutFilter进行深度分析
                    # ═══════════════════════════════════════════════════════════
                    
                    try:
                        # 确定突破位和方向
                        if transition_signal['action'] == 'long':
                            breakout_level = range_info.get('upper_bound', current_price)
                            breakout_direction = 'bullish'
                        else:
                            breakout_level = range_info.get('lower_bound', current_price)
                            breakout_direction = 'bearish'
                        
                        logger.info(f"🔍 {symbol} - 【阶段0.5-验证】使用BreakoutFilter验证突破...")
                        logger.info(f"   突破位：${breakout_level:.4f} | 方向：{breakout_direction}")
                        
                        # 1. 单周期K线形态分析
                        klines_15m = multi_tf.get('15m', [])
                        if klines_15m and len(klines_15m) >= 20:
                            breakout_analysis = self.breakout_filter.analyze_breakout(
                                klines=klines_15m,
                                breakout_level=breakout_level,
                                direction=breakout_direction,
                                volume_analysis=volume_analysis
                            )
                            logger.info(f"📊 {symbol} - 【BreakoutFilter】{breakout_analysis.description}")
                            logger.info(f"   评级：{breakout_analysis.grade} | 置信度：{breakout_analysis.confidence:.0%}")
                            
                            # 2. 多周期确认
                            mtf_confirmation = self.breakout_filter.multi_timeframe_confirmation(
                                klines_dict={
                                    '5m': multi_tf.get('5m', []),
                                    '15m': multi_tf.get('15m', []),
                                    '1h': multi_tf.get('1h', [])
                                },
                                breakout_level=breakout_level,
                                direction=breakout_direction
                            )
                            logger.info(f"📊 {symbol} - 【多周期确认】{mtf_confirmation.get('description', 'N/A')}")
                            
                            # ═══════════════════════════════════════════════════════════
                            # 决策逻辑
                            # ═══════════════════════════════════════════════════════════
                            
                            confirmed_timeframes = len(mtf_confirmation.get('confirmed_timeframes', []))
                            is_valid_breakout = breakout_analysis.is_valid
                            breakout_grade = breakout_analysis.grade
                            
                            # 🚫 拒绝条件
                            if breakout_analysis.trap_detected:
                                logger.warning(f"⚠️ {symbol} - 【阶段0.5-验证失败】检测到{breakout_analysis.trap_type}，拒绝信号")
                                logger.info(f"⚪ {symbol} - 继续常规分析流程")
                            
                            elif confirmed_timeframes == 0:
                                logger.warning(f"⚠️ {symbol} - 【阶段0.5-验证失败】0周期确认，可能是假突破")
                                logger.info(f"⚪ {symbol} - 继续常规分析流程")
                            
                            elif breakout_grade in ['D', 'F']:
                                logger.warning(f"⚠️ {symbol} - 【阶段0.5-验证失败】突破质量差（{breakout_grade}级）")
                                logger.info(f"⚪ {symbol} - 继续常规分析流程")
                            
                            # ⚠️ 弱突破：等待回踩
                            elif breakout_grade in ['B', 'C'] or confirmed_timeframes == 1:
                                logger.info(f"⚠️ {symbol} - 【阶段0.5-弱突破】质量{breakout_grade}级，{confirmed_timeframes}周期确认")
                                logger.info(f"📝 {symbol} - 加入观察列表，等待回踩确认")
                                
                                # 加入观察列表（等待回踩到突破位）
                                self.watch_list[symbol] = {
                                    'action': transition_signal['action'],
                                    'score': breakout_details.get('confirmation_score', 60),
                                    'confidence': transition_signal['confidence'] * 0.8,  # 降低置信度
                                    'volume_ratio': 1.0,
                                    'timestamp': datetime.now(),
                                    'reason': f"震荡弱突破-等待回踩: {transition_signal['reason']}",
                                    'breakout_level': breakout_level,
                                    'wait_for_pullback': True,  # 标记为等待回踩
                                    'breakout_grade': breakout_grade,
                                    'metadata': {
                                        'regime': 'RANGE_BREAKOUT_WEAK',
                                        'transition_type': 'RANGE_TO_TREND',
                                        'range_info': range_info
                                    }
                                }
                                logger.info(f"⚪ {symbol} - 继续常规分析流程")
                            
                            # ✅ 强突破：立即入场
                            elif breakout_grade in ['A+', 'A'] and confirmed_timeframes >= 2:
                                logger.info(f"✅ {symbol} - 【阶段0.5-验证通过】高质量突破: {breakout_grade}级, {confirmed_timeframes}周期确认")
                                
                                # 计算最终置信度（结合两个模型）
                                transition_confidence = transition_signal['confidence']
                                breakout_confidence = breakout_analysis.confidence
                                final_confidence = (transition_confidence + breakout_confidence) / 2
                                
                                logger.info(f"📊 {symbol} - 置信度融合: transition={transition_confidence:.0%}, breakout={breakout_confidence:.0%} → 最终={final_confidence:.0%}")
                                
                                # 计算止损和目标
                                if transition_signal['action'] == 'long':
                                    stop_loss = range_info.get('lower_bound', current_price * 0.98)
                                    target = current_price + (current_price - stop_loss) * 2  # 2R
                                else:
                                    stop_loss = range_info.get('upper_bound', current_price * 1.02)
                                    target = current_price - (stop_loss - current_price) * 2  # 2R
                                
                                # 创建突破交易决策
                                decision = TradingDecision(
                                    symbol=symbol,
                                    action=transition_signal['action'],
                                    confidence=final_confidence,
                                    entry_price=current_price,
                                    stop_loss=stop_loss,
                                    take_profit=target,
                                    position_size=0.3,  # 震荡突破使用较小仓位
                                    leverage=3,
                                    reasoning=f"震荡高质量突破({breakout_grade}级, {confirmed_timeframes}TF): {transition_signal['reason']}",
                                    timestamp=datetime.now(),
                                    market_regime='RANGE_BREAKOUT',
                                    trading_strategy='range_breakout',
                                    is_short_term=True,
                                    strategy_details={
                                        'regime': 'RANGE_BREAKOUT',
                                        'transition_type': 'RANGE_TO_TREND',
                                        'confirmation_score': breakout_details.get('confirmation_score', 0),
                                        'range_duration': range_info.get('duration', 0),
                                        'breakout_grade': breakout_grade,
                                        'breakout_confidence': breakout_confidence,
                                        'confirmed_timeframes': confirmed_timeframes,
                                        'breakout_analysis': {
                                            'grade': breakout_grade,
                                            'reasons': breakout_analysis.reasons,
                                            'mtf_confirmation': mtf_confirmation.get('confirmed_timeframes', [])
                                        },
                                        'breakout_details': breakout_details
                                    }
                                )
                                
                                logger.info(f"🚀 {symbol} - 生成震荡高质量突破信号：{transition_signal['action']} @ ${current_price:.4f}")
                                return decision
                            
                            else:
                                logger.info(f"⚪ {symbol} - 【阶段0.5】突破验证未达标（{breakout_grade}级，{confirmed_timeframes}TF），继续常规分析")
                        
                        else:
                            logger.warning(f"⚠️ {symbol} - 【阶段0.5】15m K线数据不足，无法使用BreakoutFilter验证")
                            logger.info(f"⚪ {symbol} - 继续常规分析流程")
                    
                    except Exception as e:
                        logger.error(f"❌ {symbol} - 【阶段0.5】BreakoutFilter验证失败: {e}")
                        logger.info(f"⚪ {symbol} - 继续常规分析流程")
                
                else:
                    logger.info(f"⚪ {symbol} - 【阶段0.5】检测到突破但初步确认不足，继续常规分析")
            
            # 如果检测到趋势整理（不是结束）
            elif transition_signal and transition_signal.get('transition_type') == 'CONSOLIDATION':
                logger.info(f"🔄 {symbol} - 【阶段0.5】趋势整理中：{transition_signal['reason']}")
                logger.info(f"   预期继续：{transition_signal['action']} | 置信度：{transition_signal['confidence']:.0%}")
                # 整理期不入场，等待继续，但记录预期方向
                # 可以考虑在回调到关键位时入场（后续实现）
            
            # 如果是趋势到震荡转换
            elif transition_signal and transition_signal.get('transition_type') == 'TREND_TO_RANGE':
                logger.info(f"📦 {symbol} - 【阶段0.5】趋势→震荡转换，切换到区间交易模式")
                # 状态已经更新，按震荡模式处理
            
            # ─────────────────────────────────────
            # 阶段1：硬性否决检查
            # ─────────────────────────────────────
            
            veto_result = self._check_hard_veto(
                breakout_analysis=breakout_analysis,
                reversal_info=reversal_info,
                layer1=layer1,
                layer3=layer3,
                volume_analysis=volume_analysis,
                regime=regime,  # 🔥 传入情境，用于调整否决条件
                chart_patterns=chart_patterns  # 🔥 传入形态，用于判断形态方向
            )
            
            if veto_result.get('vetoed'):
                logger.warning(f"🚫 {symbol} - 【阶段1】触发硬性否决：{veto_result['reason']}")
                
                # 如果建议反向，可以考虑生成反向信号（需要再次验证）
                if veto_result.get('reverse_opportunity'):
                    logger.info(f"🔄 {symbol} - 检测到反向机会：{veto_result.get('reverse_direction')}（暂不自动反向，交由AI判断）")
                
                # 否决后返回HOLD
                    return None
                
            # 🔥 新增：记录置信度惩罚
            confidence_penalty_from_veto = veto_result.get('confidence_penalty', 0.0)
            if confidence_penalty_from_veto > 0:
                logger.info(f"⚠️ {symbol} - 【阶段1】否决检查通过，但有置信度惩罚：-{confidence_penalty_from_veto:.0%}")
            else:
                logger.info(f"✅ {symbol} - 【阶段1】否决检查通过")
            
            # ─────────────────────────────────────
            # 🔥🔥🔥 阶段1.5：三层协调
            # ─────────────────────────────────────
            
            # 协调三层分析结果（避免冲突）
            dominant_pattern = getattr(self, 'dominant_pattern', None)
            if dominant_pattern:
                logger.info(f"🎛️ {symbol} - 【阶段1.5】执行三层协调")
                coordination = self._coordinate_three_layers(layer1, layer2, layer3, dominant_pattern)
                if coordination.get('coordinated'):
                    # 使用协调后的结果
                    layer1 = coordination['layer1']
                    layer2 = coordination['layer2']
                    layer3 = coordination['layer3']
                    logger.info(f"✅ 协调完成：{dominant_pattern['type']}模式下三层已对齐")
            
            # ─────────────────────────────────────
            # 阶段2：执行对应路线的决策（使用新的层级入场检查）
            # ─────────────────────────────────────
            
            route_result = None
            
            # 🔥🔥🔥 根据regime决定是否需要获取区间信息
            range_info_cached = None
            if regime in ['RANGE_TRADING', 'PATTERN_BREAKOUT', 'PATTERN_DOMINANT']:
                # 只有区间交易相关的策略才需要区间信息
                range_info_cached = self._get_range_position(symbol, market_data) if hasattr(self, '_get_range_position') else None
            # TREND_FOLLOWING模式不需要获取区间信息
            
            # 🔥🔥🔥 根据用户要求：使用新的层级入场检查（1h→15m→5m）
            # 先检查1h能否入场，如果不能再检查15m，最后检查5m
            # 如果15m不能入场，使用4h形态来判断趋势置信度
            hierarchical_entry_result = self._check_hierarchical_entry(
                market_data=market_data,
                layer1=layer1,
                layer2=layer2,
                layer3=layer3,
                chart_patterns=chart_patterns,
                regime=regime
            )
            
            # 如果层级检查找到了入场机会
            if hierarchical_entry_result.get('can_enter', False):
                route_result = {
                    'action': hierarchical_entry_result['direction'],
                    'confidence': hierarchical_entry_result['confidence'],
                    'route': f"{regime} - {hierarchical_entry_result['entry_timeframe']}入场",
                    'reason': hierarchical_entry_result['reason'],
                    'details': hierarchical_entry_result
                }
                logger.info(f"✅ {symbol} - 【阶段2】层级检查找到入场：{hierarchical_entry_result['entry_timeframe']}")
            # 🔥🔥🔥 重要：如果层级检查明确拒绝了（中部位置等），直接返回HOLD
            elif hierarchical_entry_result.get('reason', '').startswith('大区间中部位置') or \
                 hierarchical_entry_result.get('reason', '').startswith('大小区间位置严重不一致') or \
                 hierarchical_entry_result.get('reason', '').startswith('中部位置'):
                logger.warning(f"⚠️ {symbol} - 层级检查拒绝交易：{hierarchical_entry_result['reason']}")
                route_result = {
                    'action': 'hold',
                    'confidence': 0,
                    'route': f"{regime} - 层级检查拒绝",
                    'reason': hierarchical_entry_result['reason'],
                    'details': {}
                }
                # 直接跳过后续路线决策
            else:
                # 如果层级检查未找到入场（但不是明确拒绝），执行原有路线决策（作为后备）
                if regime == 'PATTERN_DOMINANT':
                    logger.info(f"🎯 {symbol} - 【阶段2】执行路线D（形态主导）")
                    route_result = self._decide_pattern_dominant(
                        dominant_pattern=getattr(self, 'dominant_pattern', None),
                        layer1=layer1,
                        layer2=layer2,
                        layer3=layer3,
                        current_price=current_price,
                        volume_analysis=volume_analysis,
                        chart_patterns=chart_patterns
                    )
                
                elif regime == 'TREND_FOLLOWING':
                    logger.info(f"🛤️ {symbol} - 【阶段2】执行路线A（趋势跟随）")
                    route_result = self._decide_trend_following(
                        layer1=layer1,
                        layer2=layer2,
                        layer3=layer3,
                        current_price=current_price,
                        volume_analysis=volume_analysis,  # 🔥 传递成交量数据
                        chart_patterns=chart_patterns,     # 🔥 传递形态数据
                        v_reversal=v_reversal,            # 🆕 V型反转
                        key_levels=key_levels,            # 🆕 关键价位
                        bounce_quality=bounce_quality,    # 🆕 反弹质量
                        range_info=range_info_cached,     # 🔥 传递区间信息
                        market_data=market_data           # 🆕 传递完整市场数据
                    )
                
                elif regime == 'PATTERN_BREAKOUT':
                    logger.info(f"🛤️ {symbol} - 【阶段2】执行路线B（形态突破）")
                    route_result = self._decide_pattern_breakout(
                        chart_patterns=chart_patterns,
                        breakout_analysis=breakout_analysis,
                        volume_analysis=volume_analysis,
                        mtf_confirmation=mtf_confirmation,
                        layer1=layer1,
                        layer2=layer2,
                        layer3=layer3,
                        v_reversal=v_reversal,            # 🆕 V型反转
                        key_levels=key_levels,            # 🆕 关键价位
                        bounce_quality=bounce_quality     # 🆕 反弹质量
                    )
                
                else:  # RANGE_TRADING
                    logger.info(f"🛤️ {symbol} - 【阶段2】执行路线C（区间交易）")
                    route_result = self._decide_range_trading(
                        layer1=layer1,                    # 🔥 传递layer1用于AI判断
                        layer2=layer2,
                        layer3=layer3,
                        volume_analysis=volume_analysis,  # 🔥 传递成交量数据
                        current_price=current_price,      # 🔥 传递当前价格
                        v_reversal=v_reversal,            # 🆕 V型反转
                        key_levels=key_levels,            # 🆕 关键价位
                        bounce_quality=bounce_quality,    # 🆕 反弹质量
                        range_info=range_info_cached      # 🔥 传递缓存的range_info（避免重复计算）
                    )
            
            # 检查路线结果
            if not route_result or route_result.get('action') == 'hold':
                logger.info(f"⚪ {symbol} - 【阶段2】路线决策：HOLD（{route_result.get('reason', '无理由')}）")
                return None
            
            # 🔥🔥🔥 新增：检查置信度是否有效
            if route_result.get('confidence', 0) <= 0:
                logger.error(f"❌ {symbol} - 路线决策置信度无效({route_result.get('confidence', 0)})，强制HOLD")
                return None
            
            # 🔥🔥🔥 如果层级检查已经找到入场信号，跳过支撑/阻力位的反向思考
            if hierarchical_entry_result.get('can_enter', False):
                # 层级检查已经给出了入场信号，直接使用
                action = route_result.get('action', 'hold')
                adjusted_confidence = route_result.get('confidence', 0)
                logger.info(f"📊 {symbol} - 使用层级检查结果，跳过支撑/阻力反向思考")
            else:
                # 只有在层级检查失败时，才进行支撑/阻力位的反向思考
                # 🔥🔥🔥 增强关键位置保护：在支撑/阻力位附近的交易决策优化
                action = route_result.get('action', 'hold')
                original_confidence = route_result.get('confidence', 0)
                adjusted_confidence = original_confidence
                
                # 🚫 支撑阻力位相关保护规则已禁用
                # 以下是原本基于支撑阻力位的保护规则，现已全部移除
            
            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            # 🔥🔥🔥 新增：检测突破后回踩（最高优先级）
            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            
            # 获取1h K线数据
            klines_1h = market_data.get('multi_timeframe', {}).get('1h', [])
            current_price = market_data.get('price', {}).get('current', 0)
            
            pullback_signal = self._detect_pullback_entry(klines_1h, current_price, support_resistance)
            
            if pullback_signal:
                pullback_type = pullback_signal['type']
                pullback_boost = pullback_signal['confidence_boost']
                
                # 检查是否与交易方向一致
                if (pullback_type == 'bullish_pullback' and action == 'long') or \
                   (pullback_type == 'bearish_pullback' and action == 'short'):
                    # 🔥🔥🔥 突破后回踩是最强的信号！
                    logger.info(f"🎯🎯🎯 {symbol} - {pullback_signal['description']}，置信度+{pullback_boost*100:.0f}%")
                    adjusted_confidence = route_result['confidence'] * (1 + pullback_boost)
                    route_result['confidence'] = min(adjusted_confidence, 1.0)
                    route_result['reason'] += f" (🎯突破回踩+{pullback_boost*100:.0f}%)"
                elif (pullback_type == 'bullish_pullback' and action == 'short'):
                    # 检测到向上突破回踩，但要做空 → 危险信号！
                    logger.error(f"❌ {symbol} - 向上突破后回踩（看涨），不应做空！")
                    route_result['confidence'] *= 0.3  # 置信度降低70%
                    route_result['reason'] += f" (❌与突破方向相反-70%)"
                elif (pullback_type == 'bearish_pullback' and action == 'long'):
                    # 检测到向下突破回踩，但要做多 → 危险信号！
                    logger.error(f"❌ {symbol} - 向下突破后回踩（看跌），不应做多！")
                    route_result['confidence'] *= 0.3  # 置信度降低70%
                    route_result['reason'] += f" (❌与突破方向相反-70%)"
            
            logger.info(f"✅ {symbol} - 【阶段2】路线决策：{route_result['action']} @ 置信度{route_result['confidence']:.0%}")
            logger.info(f"   理由：{route_result['reason']}")
            
            # ─────────────────────────────────────
            # 阶段3：冲突解决
            # ─────────────────────────────────────
            
            conflict_adjustments = self._resolve_all_conflicts(
                route_result=route_result,
                breakout_analysis=breakout_analysis,
                layer1=layer1,
                layer2=layer2,
                layer3=layer3,
                volume_analysis=volume_analysis  # 🔥 传递成交量分析结果
            )
            
            # 应用冲突解决结果
            if conflict_adjustments.get('force_hold'):
                logger.warning(f"🚫 {symbol} - 【阶段3】冲突解决：强制HOLD")
                logger.warning(f"   冲突记录：{', '.join(conflict_adjustments['conflicts_log'])}")
                
                # 🔥🔥🔥 新增：二次反向分析机制
                # 当因为冲突而无法做多/空时，自动考虑反方向
                reverse_signal = self._attempt_reverse_analysis(
                    symbol=symbol,
                    original_action=route_result['action'],
                    conflicts=conflict_adjustments['conflicts_log'],
                    market_data=market_data,
                    layer1=layer1,
                    layer2=layer2,
                    layer3=layer3,
                    volume_analysis=volume_analysis,
                    chart_patterns=chart_patterns,
                    current_price=current_price
                )
                
                if reverse_signal:
                    logger.info(f"🔄 {symbol} - 【阶段3.5】二次分析：找到反向机会")
                    return reverse_signal
                else:
                    logger.info(f"⚪ {symbol} - 【阶段3.5】二次分析：反向也不合适，维持HOLD")
                
                return None
            
            action = route_result['action']
            route_confidence = route_result['confidence']
            
            if conflict_adjustments.get('force_reverse'):
                action = conflict_adjustments['new_action']
                logger.warning(f"🔄 {symbol} - 【阶段3】冲突解决：方向调整为{action}")
            
            # 应用置信度调整
            confidence_delta = conflict_adjustments.get('confidence_delta', 0)
            # 🔥 新增：加上否决检查的惩罚
            total_confidence_delta = confidence_delta - confidence_penalty_from_veto
            adjusted_confidence = route_confidence + total_confidence_delta
            
            if conflict_adjustments.get('conflicts_log') or confidence_penalty_from_veto > 0:
                all_adjustments = conflict_adjustments.get('conflicts_log', [])
                if confidence_penalty_from_veto > 0:
                    all_adjustments.insert(0, f"否决检查惩罚-{confidence_penalty_from_veto:.0%}")
                logger.info(f"⚔️ {symbol} - 【阶段3】置信度调整：{', '.join(all_adjustments)}")
                logger.info(f"   最终置信度：{route_confidence:.0%} → {adjusted_confidence:.0%} ({total_confidence_delta:+.0%})")
            else:
                logger.info(f"✅ {symbol} - 【阶段3】无冲突检测")
            
            # ═══════════════════════════════════════════════════════════
            # 🔥🔥🔥 阶段3.5：缩量保护机制（新增）
            # ═══════════════════════════════════════════════════════════
            
            # 获取成交量比率
            volume_ratio = volume_analysis.get('volume_ratio', 1.0) if volume_analysis else 1.0
            signal_quality = 'A'  # 默认为A级
            
            if action in ['long', 'short'] and volume_ratio < 0.5:  # 缩量环境
                logger.info(f"📊 {symbol} - 【阶段3.5】成交量检测：{volume_ratio:.1f}x")
                
                # 评估信号质量等级
                signal_quality_score = 0
                
                # 1. 形态质量（30分）
                if chart_patterns:
                    best_pattern_grade = None
                    for pattern in chart_patterns.get('bullish_patterns', []) + chart_patterns.get('bearish_patterns', []):
                        if pattern.grade in ['A+', 'A']:
                            best_pattern_grade = pattern.grade
                            break
                    if best_pattern_grade == 'A+':
                        signal_quality_score += 30
                    elif best_pattern_grade == 'A':
                        signal_quality_score += 20
                    else:
                        signal_quality_score += 10
                
                # 2. PA质量（30分）
                pa_quality = 'none'
                if layer3 and layer3.get('price_action'):
                    pin_bar = layer3['price_action'].get('pin_bar', {})
                    engulfing = layer3['price_action'].get('engulfing', {})
                    if pin_bar.get('quality') == 'excellent' or engulfing.get('quality') == 'excellent':
                        pa_quality = 'excellent'
                        signal_quality_score += 30
                    elif pin_bar.get('quality') == 'good' or engulfing.get('quality') == 'good':
                        pa_quality = 'good'
                        signal_quality_score += 20
                    elif pin_bar.get('type') or engulfing.get('type'):
                        pa_quality = 'weak'
                        signal_quality_score += 10
                
                # 3. 多周期共振（20分）
                if mtf_confirmation and mtf_confirmation.get('confirmation_rate', 0) > 0.75:
                    signal_quality_score += 20
                elif mtf_confirmation and mtf_confirmation.get('confirmation_rate', 0) > 0.5:
                    signal_quality_score += 10
                
                # 4. 置信度水平（20分）
                if adjusted_confidence > 0.85:
                    signal_quality_score += 20
                elif adjusted_confidence > 0.75:
                    signal_quality_score += 15
                elif adjusted_confidence > 0.65:
                    signal_quality_score += 10
                
                # 确定信号等级
                if signal_quality_score >= 70:
                    signal_quality = 'A'  # 高质量，可直接执行
                elif signal_quality_score >= 50:
                    signal_quality = 'B'  # 中等质量，需要调整
                else:
                    signal_quality = 'C'  # 低质量，建议观望
                
                logger.info(f"📊 {symbol} - 信号质量评分：{signal_quality_score}分 → {signal_quality}级")
                
                # 根据成交量和信号质量决定处理方式
                if volume_ratio < 0.3:  # 极度缩量
                    logger.warning(f"⚠️ {symbol} - 极度缩量({volume_ratio:.1f}x)")
                    
                    if signal_quality == 'A':
                        # A级信号：减小仓位，放宽止损
                        logger.warning(f"🔄 {symbol} - A级信号但极度缩量：仓位减半，止损放宽")
                        # 这里不改变action，但会影响后续的仓位和止损计算
                        # 在决策对象中添加标记
                        volume_adjustment = {
                            'position_size_multiplier': 0.3,  # 仓位减少70%
                            'stop_loss_multiplier': 1.5,      # 止损放宽50%
                            'reason': '极度缩量保护'
                        }
                    elif signal_quality == 'B':
                        # B级信号：转为观望
                        logger.warning(f"⚠️ {symbol} - B级信号+极度缩量 → 转为观望")
                        action = 'hold'
                        reason = f"信号质量中等({signal_quality_score}分) + 极度缩量({volume_ratio:.1f}x)，等待成交量恢复或二次确认"
                        final_confidence = 0
                        # 记录为观察列表
                        original_action = action  # 保存原始方向
                        # 获取形态信息（如果有）
                        pattern_type = None
                        if chart_patterns:
                            for pattern in chart_patterns.get('bullish_patterns', []) + chart_patterns.get('bearish_patterns', []):
                                if pattern.grade in ['A+', 'A']:
                                    pattern_type = pattern.pattern_type
                                    break
                        
                        self.watch_list[symbol] = {
                            'action': route_result.get('action', 'unknown'),  # 原始决策方向
                            'reason': reason,
                            'score': signal_quality_score,
                            'volume_ratio': volume_ratio,
                            'confidence': adjusted_confidence,
                            'pattern': pattern_type,
                            'timestamp': datetime.now(),
                            'entry_price': entry_price
                        }
                        logger.info(f"📝 {symbol} - 已加入观察列表，等待条件改善")
                    else:  # C级
                        # C级信号：直接放弃
                        logger.warning(f"❌ {symbol} - C级信号+极度缩量 → 放弃")
                        action = 'hold'
                        reason = f"信号质量低({signal_quality_score}分) + 极度缩量({volume_ratio:.1f}x)，不适合交易"
                        final_confidence = 0
                
                elif volume_ratio < 0.5:  # 普通缩量
                    logger.info(f"⚠️ {symbol} - 普通缩量({volume_ratio:.1f}x)")
                    
                    if signal_quality == 'A':
                        # A级信号：正常执行但减小仓位
                        logger.info(f"✅ {symbol} - A级信号，缩量但可执行（仓位略减）")
                        volume_adjustment = {
                            'position_size_multiplier': 0.6,  # 仓位减少40%
                            'stop_loss_multiplier': 1.2,      # 止损略宽20%
                            'reason': '缩量调整'
                        }
                    elif signal_quality == 'B':
                        # B级信号：减小仓位和置信度
                        logger.warning(f"⚠️ {symbol} - B级信号+缩量：降低置信度和仓位")
                        adjusted_confidence *= 0.8
                        volume_adjustment = {
                            'position_size_multiplier': 0.4,  # 仓位减少60%
                            'stop_loss_multiplier': 1.3,      # 止损放宽30%
                            'reason': '中等信号缩量保护'
                        }
                    else:  # C级
                        # C级信号：转为观望
                        logger.warning(f"⚠️ {symbol} - C级信号+缩量 → 观望")
                        action = 'hold'
                        reason = f"信号质量低 + 缩量，建议观望"
                        final_confidence = 0
            else:
                # 成交量正常或不是开仓信号
                volume_adjustment = None
                if action in ['long', 'short']:
                    logger.info(f"✅ {symbol} - 【阶段3.5】成交量正常({volume_ratio:.1f}x)，无需调整")
            
            # 🔥 新框架：直接使用路线结果，不再依赖AI
            final_action = action
            final_confidence = max(0, adjusted_confidence)  # 确保不为负
            
            # 记录成交量调整信息（如果有）
            if 'volume_adjustment' in locals() and volume_adjustment:
                logger.info(f"📊 {symbol} - 成交量调整：{volume_adjustment['reason']}")
            
            logger.info(f"🎯 {symbol} - 【阶段4】最终决策（新框架）：{final_action} @ 置信度{final_confidence:.0%}")
            
            # ═══════════════════════════════════════════════════════════
            # 阶段4：趋势疲劳检测（可选）
            # ═══════════════════════════════════════════════════════════
            
            if final_action in ['long', 'short']:
                logger.info(f"🔍 {symbol} - 【阶段4】趋势疲劳检测...")
                # 🔥 获取入场时间框架（如果通过层级检查）
                entry_timeframe = hierarchical_entry_result.get('entry_timeframe') if hierarchical_entry_result.get('can_enter') else None
                exhaustion_result = self._detect_trend_exhaustion(symbol, market_data, final_action, entry_timeframe)
                
                if exhaustion_result['is_exhausted']:
                    severity = exhaustion_result['severity']
                    original_severity = severity  # 记录原始严重度
                    
                    # 🔥🔥🔥 根据AI市场阶段 + 策略路线决定降级幅度
                    ai_market_phase = getattr(self, 'ai_market_phase', None)
                    current_regime = regime  # 当前策略路线
                    dominant_pattern = getattr(self, 'dominant_pattern', None)
                    
                    # 判断是否需要调整疲劳严重度
                    adjusted_severity = severity
                    adjustment_reason = ""
                    
                    if ai_market_phase and 'CONSOLIDATION' in ai_market_phase:
                        # AI识别为盘整状态
                        logger.info(f"🤖 AI识别为盘整状态({ai_market_phase})，根据策略路线调整疲劳")
                        
                        if current_regime == 'RANGE_TRADING':
                            # 区间交易，完全忽略疲劳
                            adjusted_severity = None
                            adjustment_reason = "区间交易模式，忽略趋势疲劳"
                            logger.info(f"🔄 {adjustment_reason}")
                        
                        elif current_regime == 'PATTERN_DOMINANT' and dominant_pattern:
                            # 检查形态类型
                            pattern = dominant_pattern.get('pattern')
                            if pattern:
                                pattern_type = getattr(pattern, 'pattern_type', '').lower()
                                
                                # 反转形态：完全忽略疲劳
                                if any(x in pattern_type for x in ['wedge', 'double_top', 'double_bottom', 'head_shoulders']):
                                    adjusted_severity = None
                                    adjustment_reason = f"盘整反转形态({pattern_type})，忽略趋势疲劳"
                                    logger.info(f"🔄 {adjustment_reason}")
                                
                                # 突破形态且已确认：降到low
                                elif hasattr(pattern, 'breakout_detected') and pattern.breakout_detected:
                                    adjusted_severity = 'low'
                                    adjustment_reason = f"盘整突破形态({pattern_type})，疲劳降到low"
                                    logger.info(f"🔄 {adjustment_reason}")
                                
                                # 其他形态：降一级
                                else:
                                    if severity == 'high':
                                        adjusted_severity = 'medium-high'
                                    elif severity == 'medium-high':
                                        adjusted_severity = 'medium'
                                    elif severity == 'medium':
                                        adjusted_severity = 'low'
                                    else:
                                        adjusted_severity = None
                                    adjustment_reason = f"盘整形态({pattern_type})，疲劳降级"
                                    logger.info(f"🔄 {adjustment_reason}")
                            else:
                                # 无具体形态，降一级
                                if severity == 'high':
                                    adjusted_severity = 'medium'
                                elif severity == 'medium-high':
                                    adjusted_severity = 'low'
                                elif severity == 'medium':
                                    adjusted_severity = None
                                else:
                                    adjusted_severity = None
                                adjustment_reason = "盘整状态，疲劳降级"
                                logger.info(f"🔄 {adjustment_reason}")
                        
                        else:  # TREND_FOLLOWING或其他
                            # 其他情况，降一级
                            if severity == 'high':
                                adjusted_severity = 'medium-high'
                            elif severity == 'medium-high':
                                adjusted_severity = 'medium'
                            elif severity == 'medium':
                                adjusted_severity = 'low'
                            else:
                                adjusted_severity = None
                            adjustment_reason = "盘整状态，疲劳降一级"
                            logger.info(f"🔄 {adjustment_reason}")
                    
                    # 如果不是盘整，检查是否为强趋势形态（也可以降级）
                    elif current_regime == 'PATTERN_DOMINANT' and dominant_pattern:
                        pattern = dominant_pattern.get('pattern')
                        if pattern and hasattr(pattern, 'grade') and pattern.grade in ['A+', 'A']:
                            # A+/A级形态，降低疲劳影响
                            if severity == 'high':
                                adjusted_severity = 'medium'
                            elif severity == 'medium-high':
                                adjusted_severity = 'low'
                            else:
                                adjusted_severity = None
                            adjustment_reason = f"高质量形态({pattern.grade}级)，疲劳降级"
                            logger.info(f"🔄 {adjustment_reason}")
                    
                    # 记录调整
                    if adjusted_severity != original_severity:
                        logger.info(f"📊 趋势疲劳调整：{original_severity} → {adjusted_severity or '忽略'} ({adjustment_reason})")
                    
                    # 使用调整后的严重度
                    severity = adjusted_severity
                    
                    if severity is None:
                        # 完全忽略疲劳
                        logger.info(f"✅ {symbol} - 趋势疲劳已忽略：{adjustment_reason}")
                    else:
                        logger.warning(f"⚠️ {symbol} - 趋势疲劳：{exhaustion_result['reason']} (调整后严重度:{severity})")
                        
                        # 🔥 短线模式：更温和的处理
                        if severity == 'high':
                            # 高严重度 → 降低40%（不再直接取消）
                            original_confidence = final_confidence
                            final_confidence *= 0.6
                            logger.warning(f"⚠️ {symbol} - 高严重度趋势疲劳，置信度{original_confidence:.0%} → {final_confidence:.0%} (降40%)")
                        elif severity == 'medium-high':
                            # 中高严重度 → 降低20%（原来是50%）
                            original_confidence = final_confidence
                            final_confidence *= 0.8
                            logger.warning(f"⚠️ {symbol} - 中高严重度趋势疲劳，置信度{original_confidence:.0%} → {final_confidence:.0%} (降20%)")
                        elif severity == 'medium':
                            # 中严重度 → 降低15%（原来是30%）
                            original_confidence = final_confidence
                            final_confidence *= 0.85
                            logger.warning(f"⚠️ {symbol} - 中等趋势疲劳，置信度{original_confidence:.0%} → {final_confidence:.0%} (降15%)")
                        elif severity == 'low':
                            # 低严重度 → 降低5%（原来是10%）
                            original_confidence = final_confidence
                            final_confidence *= 0.95
                            logger.info(f"ℹ️ {symbol} - 低趋势疲劳，置信度{original_confidence:.0%} → {final_confidence:.0%} (降5%)")
                else:
                    logger.info(f"✅ {symbol} - 【阶段4】无趋势疲劳")
            
            # ═══════════════════════════════════════════════════════════
            # 阶段4.5：市场相关性分析（大盘保护）
            # ═══════════════════════════════════════════════════════════
            
            if final_action in ['long', 'short'] and symbol != 'BTC/USDT' and market_data_dict:
                logger.info(f"🔍 {symbol} - 【阶段4.5】市场相关性分析...")
                
                # 获取BTC数据
                btc_data = market_data_dict.get('BTC/USDT', {})
                if btc_data and 'multi_timeframe' in btc_data:
                    # 获取多时间周期K线数据
                    symbol_multi_tf = market_data.get('multi_timeframe', {})
                    btc_multi_tf = btc_data.get('multi_timeframe', {})
                    
                    symbol_klines_1h = symbol_multi_tf.get('1h', [])
                    btc_klines_1h = btc_multi_tf.get('1h', [])
                    
                    if symbol_klines_1h and btc_klines_1h:
                        # 准备多时间周期数据
                        multi_tf_data = {
                            'symbol_5m': symbol_multi_tf.get('5m', []),
                            'symbol_15m': symbol_multi_tf.get('15m', []),
                            'symbol_1h': symbol_klines_1h,
                            'btc_5m': btc_multi_tf.get('5m', []),
                            'btc_15m': btc_multi_tf.get('15m', []),
                            'btc_1h': btc_klines_1h,
                        }
                        
                        # 🔥 使用统一位置
                        position_for_correlation = unified_position.get('weighted', 0.5)
                        
                        # 计算与BTC的相关性（包含短周期）
                        correlation_result = self.market_correlation.calculate_btc_correlation(
                            symbol=symbol,
                            symbol_klines=symbol_klines_1h,
                            btc_klines=btc_klines_1h,
                            period=30,  # 30根1小时K线（基础）
                            multi_timeframe_data=multi_tf_data  # 短周期数据
                        )
                        
                        # 分析BTC市场状态
                        btc_regime = self.market_correlation.analyze_market_regime(
                            btc_klines=btc_klines_1h,
                            period_4h=42,  # 7天的4小时
                            period_1h=24   # 24小时
                        )
                        
                        # 🔥 获取BTC决策（如果已分析过）
                        btc_decision = market_data_dict.get('BTC_DECISION') if market_data_dict else None
                        
                        # 计算置信度调整（使用统一位置 + BTC决策）
                        adjusted_confidence, adjustments = self.market_correlation.calculate_confidence_adjustment(
                            action=final_action,
                            correlation_result=correlation_result,
                            btc_regime=btc_regime,
                            base_confidence=final_confidence,
                            price_position=position_for_correlation,  # 使用统一位置
                            btc_decision=btc_decision  # 🔥 传递BTC决策
                        )
                        
                        if adjustments:
                            rs_short = correlation_result.get('relative_strength_short', 0)
                            logger.info(f"💹 {symbol} - BTC相关性: {correlation_result['correlation']:.2f}, "
                                       f"短周期RS: {rs_short:+.1%}, BTC趋势: {btc_regime['trend']}")
                            for adj in adjustments:
                                logger.warning(f"   {adj}")
                            
                            final_confidence = adjusted_confidence
                            logger.info(f"   调整后置信度: {final_confidence:.0%}")
                    else:
                        logger.warning(f"⚠️ {symbol} - 缺少K线数据，跳过市场相关性分析")
                else:
                    logger.warning(f"⚠️ {symbol} - 无BTC数据，跳过市场相关性分析")
            
            # 🔥 新增：灵活的阈值系统
            # 根据子策略类型设置基础阈值，然后根据风险因素动态调整
            
            # Step 1: 设置基础阈值（根据子策略类型）
            strategy_base_thresholds = {
                'PATTERN_BREAKOUT': 0.70,    # 突破策略：70%（明确信号）
                'TREND_FOLLOWING': 0.75,      # 趋势跟随：75%（中等要求）
                'RANGE_TRADING': 0.65,        # 区间交易：65%（从80%降低，区间交易胜率稳定）
                'PATTERN_DOMINANT': 0.70,     # 形态主导：70%
                'DEFAULT': 0.75               # 默认：75%
            }
            base_threshold = strategy_base_thresholds.get(regime, 0.75)
            
            # Step 2: 计算风险调整
            threshold_adjustments = []
            
            # 🔥 2.1 价格位置调整已删除（统一到阶段3的冲突检测）
            # 避免双重惩罚：同一个风险不应该既降低置信度又提高阈值
            unified_pos = unified_position.get('weighted', 0.5)
            
            # 2.1 买卖压力调整
            delta_5m = layer3.get('delta', {}).get('value', 0) if layer3 else 0
            if final_action == 'short' and delta_5m > 200:
                threshold_adjustments.append(('强买压做空', 0.10))
            elif final_action == 'short' and delta_5m > 100:
                threshold_adjustments.append(('买压做空', 0.05))
            elif final_action == 'long' and delta_5m < -200:
                threshold_adjustments.append(('强卖压做多', 0.10))
            elif final_action == 'long' and delta_5m < -100:
                threshold_adjustments.append(('卖压做多', 0.05))
            
            # 2.2 成交量调整
            volume_ratio = volume_analysis.get('volume_ratio', 1.0) if volume_analysis else 1.0
            
            # 🔥 区间交易中缩量影响降低（区间内本来就是低成交量震荡）
            if regime == 'RANGE_TRADING':
                if volume_ratio < 0.3:
                    threshold_adjustments.append(('极度缩量(区间)', 0.05))  # 从+10%降低到+5%
                elif volume_ratio < 0.5:
                    threshold_adjustments.append(('缩量(区间)', 0.03))  # 从+5%降低到+3%
            else:
                # 其他策略中缩量影响正常
                if volume_ratio < 0.3:
                    threshold_adjustments.append(('极度缩量', 0.10))
                elif volume_ratio < 0.5:
                    threshold_adjustments.append(('缩量', 0.05))
            
            # 2.3 V型反转调整（如果检测到）
            if 'v_reversal' in locals() and v_reversal and v_reversal.get('detected'):
                v_age = v_reversal.get('v_age_hours', 0)
                if v_age < 3:
                    threshold_adjustments.append(('V型反转<3h', 0.10))
                elif v_age < 5:
                    threshold_adjustments.append(('V型反转<5h', 0.05))
            
            # Step 3: 计算最终阈值
            total_adjustment = sum(adj[1] for adj in threshold_adjustments)
            MIN_CONFIDENCE_THRESHOLD = base_threshold + total_adjustment
            
            # 限制阈值范围（最低65%，最高90%）
            MIN_CONFIDENCE_THRESHOLD = max(0.65, min(0.90, MIN_CONFIDENCE_THRESHOLD))
            
            # 输出阈值信息
            logger.info(f"📊 {symbol} - 阈值计算:")
            logger.info(f"   子策略: {regime} (基础{base_threshold:.0%})")
            if threshold_adjustments:
                logger.info(f"   风险调整: {', '.join([f'{name}({adj:+.0%})' for name, adj in threshold_adjustments])}")
            logger.info(f"   最终阈值: {MIN_CONFIDENCE_THRESHOLD:.0%}")
            
            if final_confidence < MIN_CONFIDENCE_THRESHOLD:
                logger.error(f"❌ {symbol} - 置信度{final_confidence:.0%} < {MIN_CONFIDENCE_THRESHOLD:.0%}，拒绝交易")
                logger.info(f"   理由：置信度不达标")
                if threshold_adjustments:
                    logger.info(f"   风险因素：{', '.join([adj[0] for adj in threshold_adjustments])}")
                
                # 🔥🔥🔥 智能反向思考：当置信度不足时，考虑反向机会
                if final_confidence >= 0.50:  # 至少50%才考虑反向
                    logger.info(f"💡 {symbol} - 置信度不达标，尝试反向分析...")
                    
                    # 🔥 使用完整反向分析，而不是快速检查
                    reverse_signal = self._attempt_reverse_analysis(
                        symbol=symbol,
                        original_action=final_action,
                        conflicts=['低置信度'],
                        market_data=market_data,
                        layer1=layer1,
                        layer2=layer2,
                        layer3=layer3,
                        volume_analysis=volume_analysis,
                        chart_patterns=chart_patterns,
                        current_price=current_price
                    )
                    
                    # 🔥 提高反向信号的门槛到65%
                    REVERSE_MIN_CONFIDENCE = 0.65
                    
                    if reverse_signal and reverse_signal.confidence >= REVERSE_MIN_CONFIDENCE:
                        logger.info(f"🔄 {symbol} - 发现反向机会：{reverse_signal.action} @ {reverse_signal.confidence:.0%}")
                        final_action = reverse_signal.action
                        final_confidence = reverse_signal.confidence
                        route_result['reason'] = reverse_signal.reasoning
                        # 继续执行，不返回null
                    else:
                        logger.info(f"⚠️ {symbol} - 反向分析未通过（需要{REVERSE_MIN_CONFIDENCE:.0%}置信度），维持观望")
                        return None
                else:
                    return None
            
            # ═══════════════════════════════════════════════════════════
            # 阶段5：构建reasoning（新框架版本）
            # ═══════════════════════════════════════════════════════════
            
            # 生成图表风格的reasoning
            k_annotations = layer3.get('k_annotations', {})
            recent_high = k_annotations.get('recent_high')
            recent_low = k_annotations.get('recent_low')
            
            # 🔥 止损和止盈的reasoning（稍后从计算函数获取）
            stop_k = "计算中..."
            target = "1-4h"  # 🔥 默认值（防止未赋值）
            
            batch = 1  # 默认第一笔
            
            # 根据路线生成background和structure
            if regime == 'TREND_FOLLOWING':
                background = f"{'多头' if final_action=='long' else '空头'}趋势回调"
                structure = route_result.get('reason', '')[:40]
            elif regime == 'PATTERN_BREAKOUT':
                pattern_name = route_result.get('pattern', 'unknown')
                background = f"{pattern_name}形态突破"
                structure = f"{route_result.get('pattern_grade', 'A')}级形态"
            else:  # RANGE_TRADING
                background = "震荡区间"
                structure = route_result.get('reason', '')[:40]
            
            # PA信号描述
            pa_analysis = layer3.get('price_action', {})
            pin_bar = pa_analysis.get('pin_bar', {})
            if pin_bar.get('is_pin_bar'):
                signal = f"{pin_bar.get('quality', 'weak')} {pin_bar.get('type', '')} pin bar"
            else:
                signal = "价格回调+买压" if final_action == 'long' else "价格反弹+卖压"
            
            # 🔥 提前计算entry_price和leverage（避免后续使用时未定义）
            entry_price = current_price
            leverage = ShortTermStrategy.DEFAULT_LEVERAGE
            
            # 🔥 订单类型判断（L.Brooks风格）
            order_type = "市价单"
            entry_method = "立即入场"
            if regime == 'PATTERN_BREAKOUT':
                order_type = "Stop Limit挂单"
                entry_method = f"突破${entry_price:.2f}时入场"
            elif pin_bar.get('quality') == 'excellent':
                order_type = "Pin Bar确认挂单"
                entry_method = f"突破Pin Bar高点后入场"
            
            # 🔥 Trailing Stop信息
            trailing_info = f"盈利≥0.8%激活Chandelier Exit"
            
            # 🔥 分批信息
            batch_info = "第1笔30%试探"
            if batch == 2:
                batch_info = "第2笔40%确认（第1笔止损→盈亏平衡）"
            elif batch == 3:
                batch_info = "第3笔30%追加（第2笔止损→1R）"
            
            # 🔥 提前定义tp_details（避免UnboundLocalError）
            tp_details = ""  # 默认值，后面会被更新
            
            chart_style_reasoning = f"""【短线策略】{final_action.upper()} - {regime}

🎯 入场方式: {order_type}（{entry_method}）
📊 仓位管理: {batch_info}
🔄 移动止损: {trailing_info}
⏰ 时间止损: {
    '2.5小时未达0.8%退出' if regime == 'PATTERN_BREAKOUT' 
    else '4小时未达1.2%退出' if regime == 'TREND_FOLLOWING'
    else '2小时未达0.6%退出' if regime == 'RANGE_TRADING'
    else '3小时未达1.0%退出'
}
🔄 反转退出: 检测opposite PA信号立即平仓

━━━━━━━━━━━━━━━━━━━━━━━
【开仓参数】
━━━━━━━━━━━━━━━━━━━━━━━

背景: {background}
结构: {structure}
信号: {signal}
止损: {stop_k}（{stop_reason if 'stop_reason' in locals() else '结构止损'}）
目标: {target}
杠杆: {leverage}x
置信度: {final_confidence:.0%}

━━━━━━━━━━━━━━━━━━━━━━━
【止盈止损详情】
━━━━━━━━━━━━━━━━━━━━━━━

{tp_details}

━━━━━━━━━━━━━━━━━━━━━━━
【量化指标详情】
━━━━━━━━━━━━━━━━━━━━━━━

第1层: 大周期趋势 (4h/1h)
├ 趋势清晰度: {layer1['trend_clarity']:.2f} ({'✅达标' if layer1['trend_clarity'] >= 0.45 else '❌未达标'}, 需>0.45)
├ 周期对齐度: {layer1['alignment']:+.2f} ({'✅一致' if layer1['alignment'] > 0 else '⚠️冲突'})
├ 4h方向: {layer1['4h_direction']:+.2f} ({layer1['4h_change_pct']:+.2%})
└ 1h方向: {layer1['1h_direction']:+.2f} ({layer1['1h_change_pct']:+.2%})

第2层: SMC结构 (15m主)
├ Order Block: {len(layer2['order_blocks'])}个 ({'✅有' if layer2['ai_suggestion']['has_valid_setup'] else '❌无'}有效OB)
├ 最近OB: {layer2['ai_suggestion']['best_ob']['notes'][:40] if layer2['ai_suggestion'].get('best_ob') else '无'}
├ FVG缺口: S级{len(layer2.get('s_grade_fvgs', {}).get('bullish', []))}多/{len(layer2.get('s_grade_fvgs', {}).get('bearish', []))}空
├ 流动性扫荡: {'✅检测到' if layer2['liquidity_sweep']['detected'] else '❌无'}
└ Premium/Discount: {layer2.get('premium_discount', {}).get('notes', 'N/A')[:30]}

第3层: 入场时机 (5m)
├ 入场质量: {layer3['ai_suggestion']['entry_quality']:.2f} ({'✅良好' if layer3['ai_suggestion']['entry_quality'] >= 0.5 else '⚠️一般'}, 需>0.5)
├ Delta(5m): {layer3.get('metrics', {}).get('delta_5m', 0):+.0f} ({'买压' if layer3.get('metrics', {}).get('delta_5m', 0) > 0 else '卖压'})
├ 动量(3根): {layer3.get('metrics', {}).get('momentum_3candles', 0):+.2%}
└ PA评分: {layer3.get('price_action', {}).get('pa_score', 0):+d}分 ({layer3.get('price_action', {}).get('summary', '无')[:25]})"""
            
            # 🆕🆕🆕 添加增强分析信息
            enhanced_sections = []
            
            # 图表形态
            if chart_patterns:
                patterns_text = []
                for p in chart_patterns.get('bullish_patterns', [])[:1]:
                    if p.grade in ['A+', 'A']:
                        patterns_text.append(f"✅ {p.pattern_type}({p.grade}) 看涨 @${p.breakout_price:.2f}")
                for p in chart_patterns.get('bearish_patterns', [])[:1]:
                    if p.grade in ['A+', 'A']:
                        patterns_text.append(f"⚠️ {p.pattern_type}({p.grade}) 看跌 @${p.breakout_price:.2f}")
                
                if patterns_text:
                    enhanced_sections.append("图表形态: " + ", ".join(patterns_text))
            
            # 成交量分析
            if volume_analysis:
                vol_items = []
                
                # 突破确认
                if volume_analysis.get('breakout_confirmed'):
                    bc = volume_analysis['breakout_confirmed']
                    if bc.confidence >= 0.75:
                        vol_items.append(f"真突破(量{bc.strength:.0%})")
                    elif bc.confidence < 0.30:
                        vol_items.append(f"假突破(量仅{bc.strength:.0%})")
                
                # 背离
                for div in volume_analysis.get('divergences', []):
                    if 'bullish' in div.direction:
                        vol_items.append(f"底背离(反转预警)")
                    elif 'bearish' in div.direction:
                        vol_items.append(f"顶背离(反转预警)")
                
                # 买卖压力
                if volume_analysis.get('pressure'):
                    p = volume_analysis['pressure']
                    vol_items.append(f"买压{p.get('buy_strength', 0.5):.0%}/卖压{p.get('sell_strength', 0.5):.0%}")
                
                if vol_items:
                    enhanced_sections.append("成交量: " + ", ".join(vol_items))
            
            # 假突破过滤
            if breakout_analysis:
                if breakout_analysis.trap_detected:
                    enhanced_sections.append(f"⚠️ 陷阱: {breakout_analysis.trap_type} 建议反向{breakout_analysis.reverse_direction}")
                elif breakout_analysis.grade in ['A+', 'A', 'B']:
                    enhanced_sections.append(f"突破质量: {breakout_analysis.grade} ({'✅真突破' if breakout_analysis.is_valid else '⚠️待确认'})")
            
            # 添加决策路径信息
            chart_style_reasoning += f"""

━━━━━━━━━━━━━━━━━━━━━━━
【决策路径】
━━━━━━━━━━━━━━━━━━━━━━━
情境: {regime}
路线: {route_result.get('route', 'N/A')}
否决检查: {'✅ 通过' if not veto_result.get('vetoed') else '❌ 触发'}
冲突解决: {', '.join(conflict_adjustments.get('conflicts_log', [])) if conflict_adjustments.get('conflicts_log') else '✅ 无冲突'}

━━━━━━━━━━━━━━━━━━━━━━━
【路线决策理由】
━━━━━━━━━━━━━━━━━━━━━━━
{route_result.get('reason', '无')}"""
            
            # 添加增强分析（如果有）
            enhanced_sections = []
            
            if chart_patterns:
                for p in chart_patterns.get('bullish_patterns', [])[:1] + chart_patterns.get('bearish_patterns', [])[:1]:
                    if p.grade in ['A+', 'A']:
                        enhanced_sections.append(f"形态: {p.pattern_type}({p.grade})")
            
            if breakout_analysis and not breakout_analysis.trap_detected:
                enhanced_sections.append(f"突破: {breakout_analysis.grade}级")
            
            if volume_analysis and volume_analysis.get('breakout_confirmed'):
                bc = volume_analysis['breakout_confirmed']
                if bc.confidence >= 0.75:
                    enhanced_sections.append(f"成交量: 强确认")
            
            if enhanced_sections:
                chart_style_reasoning += f"\n\n━━━━━━━━━━━━━━━━━━━━━━━\n【增强分析】\n━━━━━━━━━━━━━━━━━━━━━━━\n" + " | ".join(enhanced_sections)
            
            # ═══════════════════════════════════════════════════════════
            # 阶段5：智能止损止盈计算（30分钟-4小时短波段）
            # ═════════════════════════════════════════════════════════
            
            # entry_price和leverage已经在前面定义（第8162-8163行）
            symbol_name = market_data.get('symbol', '')
            
            # 🔥 Step 1: 智能止损计算（考虑杠杆和OB）
            logger.info(f"🛡️ {symbol_name} - 计算智能止损...")
            
            # 获取ATR
            atr_pct = market_data.get('indicators', {}).get('atr_pct', 0.01)
            
            # 查找最近OB边界
            closest_ob = layer2.get('closest_ob')
            ob_boundary = None
            
            # 从路线details获取止损（形态突破模式可能提供）
            if route_result.get('details', {}).get('stop_loss'):
                stop_loss = route_result['details']['stop_loss']
                stop_pct = abs(stop_loss - entry_price) / entry_price
                logger.info(f"📊 使用路线提供的止损：${stop_loss:.6f}（{stop_pct*100:.2f}%）")
            else:
                # 智能计算止损（🔥传入layer2和layer3数据）
                if closest_ob:
                    if final_action == 'short' and closest_ob.get('type') == 'bearish':
                        ob_boundary = closest_ob['zone']['high']  # 做空：OB上沿
                    elif final_action == 'long' and closest_ob.get('type') == 'bullish':
                        ob_boundary = closest_ob['zone']['low']  # 做多：OB下沿
                
                # 🔥 V3.0: 获取多级区间信息
                multi_level_range = None
                if symbol and market_data:
                    multi_level_range = self._get_range_position(symbol, market_data)
                
                # 调用智能止损函数（🔥传入完整的layer2、layer3和形态数据）
                stop_loss, stop_pct, stop_reason = self._calculate_smart_stop_loss(
                    entry_price=entry_price,
                    action=final_action,
                    leverage=leverage,
                    symbol=symbol_name,
                    atr_pct=atr_pct,
                    ob_boundary=ob_boundary,
                    layer2=layer2,  # 🔥传入layer2（包含OB、Premium/Discount）
                    layer3=layer3,  # 🔥传入layer3（包含K线编号）
                    pattern_data=chart_patterns,  # 🔥传入图表形态数据
                    strategy_type=regime,  # 🔥传入策略类型
                    multi_level_range=multi_level_range  # 🔥 V3.0: 传入多级区间
                )
                
                # 🔥 应用成交量调整（如果有）
                if 'volume_adjustment' in locals() and volume_adjustment:
                    original_stop_pct = stop_pct
                    stop_pct = stop_pct * volume_adjustment.get('stop_loss_multiplier', 1.0)
                    # 重新计算止损价格
                    if final_action == 'long':
                        stop_loss = entry_price * (1 - stop_pct)
                    else:  # short
                        stop_loss = entry_price * (1 + stop_pct)
                    
                    stop_reason += f" (放宽{volume_adjustment['stop_loss_multiplier']:.1f}x因{volume_adjustment['reason']})"
                    logger.info(f"📊 止损调整：{original_stop_pct*100:.2f}% → {stop_pct*100:.2f}% ({volume_adjustment['reason']})")
            
            # 🔥 Step 2: 智能止盈计算（分批止盈）
            logger.info(f"🎯 {symbol_name} - 计算智能止盈...")
            
            # 从路线details获取止盈（形态突破模式可能提供）
            if route_result.get('details', {}).get('target_zone'):
                target_zone = route_result['details']['target_zone']
                
                # 🔥🔥🔥 修复止盈Bug：确保做空的止盈低于入场价，做多的止盈高于入场价
                if final_action == 'long':
                    # 做多：选择target_zone中高于入场价的价格
                    if isinstance(target_zone, (list, tuple)) and len(target_zone) > 0:
                        # 找到高于入场价的目标
                        valid_targets = [t for t in target_zone if t > entry_price]
                        if valid_targets:
                            take_profit = min(valid_targets)  # 选择最近的目标
                        else:
                            # 如果没有合适的目标，使用默认止盈（入场价+2.5%）
                            take_profit = entry_price * 1.025
                            logger.warning(f"⚠️ 形态目标{target_zone}都低于入场价{entry_price:.2f}，使用默认止盈2.5%")
                    else:
                        take_profit = entry_price * 1.025
                else:  # short
                    # 做空：选择target_zone中低于入场价的价格
                    if isinstance(target_zone, (list, tuple)) and len(target_zone) > 0:
                        # 找到低于入场价的目标
                        valid_targets = [t for t in target_zone if t < entry_price]
                        if valid_targets:
                            take_profit = max(valid_targets)  # 选择最近的目标
                        else:
                            # 如果没有合适的目标，使用默认止盈（入场价-2.5%）
                            take_profit = entry_price * 0.975
                            logger.warning(f"⚠️ 形态目标{target_zone}都高于入场价{entry_price:.2f}，使用默认止盈-2.5%")
                    else:
                        take_profit = entry_price * 0.975
                
                distance_pct = abs(take_profit - entry_price) / entry_price * 100
                # 正确计算R倍数：止盈距离 / 止损距离
                r_ratio = distance_pct / (stop_pct * 100) if stop_pct > 0 else 1.5
                take_profit_levels = [{'level': 'TP1', 'price': take_profit, 'percentage': 100, 'ratio': r_ratio, 'distance_pct': distance_pct}]
                target = f"{distance_pct:.1f}%"  # 🔥 立即设置target
                logger.info(f"📊 使用路线提供的止盈：${take_profit:.6f}（方向检查：{'✅' if (final_action == 'long' and take_profit > entry_price) or (final_action == 'short' and take_profit < entry_price) else '❌'}）")
            else:
                # 智能计算止盈（🔥传入完整的结构数据）
                take_profit_levels = self._calculate_smart_take_profit(
                    entry_price=entry_price,
                    stop_loss=stop_loss,
                    action=final_action,
                    confidence=final_confidence,
                    target_type='auto',  # 根据置信度自动选择
                    layer1=layer1,  # 🔥传入layer1（Pivot Points）
                    layer2=layer2,  # 🔥传入layer2（OB、Premium/Discount）
                    layer3=layer3,  # 🔥传入layer3（K线编号）
                    market_state=layer3.get('market_state') if layer3 else None,
                    pattern_data=chart_patterns,  # 🔥传入图表形态数据
                    stop_pct=stop_pct,  # 🔥传入止损百分比
                    strategy_type=regime  # 🔥传入策略类型
                )
                
                # 使用第一个止盈目标作为主止盈
                take_profit = take_profit_levels[0]['price'] if take_profit_levels else entry_price * (1.02 if final_action == 'long' else 0.98)
            
            # 🔥 应用动态调整
            if take_profit_levels:
                # 获取市场状态
                market_state = layer3.get('market_state') if layer3 else None
                
                # 应用动态调整
                stop_loss, stop_pct, take_profit_levels = self._apply_dynamic_adjustments(
                    stop_loss=stop_loss,
                    stop_pct=stop_pct,
                    take_profits=take_profit_levels,
                    entry_price=entry_price,
                    action=final_action,
                    volume_analysis=volume_analysis,
                    market_state=market_state,
                    confidence=final_confidence
                )
                
                # 更新主止盈
                take_profit = take_profit_levels[0]['price']
                
                # 确保R倍数正确计算
                if take_profit_levels and take_profit_levels[0]['ratio'] == 0:
                    # 如果ratio为0，重新计算
                    actual_r_ratio = take_profit_levels[0]['distance_pct'] / (stop_pct * 100) if stop_pct > 0 else 1.5
                    take_profit_levels[0]['ratio'] = actual_r_ratio
                
                logger.info(f"🎯 动态调整后 - 止损: {stop_pct*100:.2f}%, 止盈: TP1={take_profit_levels[0]['distance_pct']:.1f}% ({take_profit_levels[0]['ratio']:.1f}R)")
            
            # 🔥 更新stop_k和target（使用实际的止损止盈reasoning）
            stop_k = stop_reason if 'stop_reason' in locals() else (f"{recent_low['label']}低点" if final_action == 'long' and recent_low else "OB下方" if final_action == 'long' else f"{recent_high['label']}高点" if recent_high else "OB上方")
            
            # 🔥 分批止盈详细描述（确保target总是被正确设置）
            tp_details = ""
            if take_profit_levels and len(take_profit_levels) >= 3:
                target = f"TP1:{take_profit_levels[0]['distance_pct']:.1f}%/TP2:{take_profit_levels[1]['distance_pct']:.1f}%/TP3:{take_profit_levels[2]['distance_pct']:.1f}%"
                tp_details = f"""
分批止盈（Rayner Teo风格）:
├ TP1: ${take_profit_levels[0]['price']:.2f} ({take_profit_levels[0]['distance_pct']:.1f}%) → 平{take_profit_levels[0]['percentage']:.0f}%仓，剩余止损→盈亏平衡
├ TP2: ${take_profit_levels[1]['price']:.2f} ({take_profit_levels[1]['distance_pct']:.1f}%) → 平{take_profit_levels[1]['percentage']:.0f}%仓，剩余止损→1R  
└ TP3: ${take_profit_levels[2]['price']:.2f} ({take_profit_levels[2]['distance_pct']:.1f}%) → 平{take_profit_levels[2]['percentage']:.0f}%仓（全部退出），Chandelier Exit跟随"""
            elif take_profit_levels and len(take_profit_levels) >= 1:
                target = f"{take_profit_levels[0]['distance_pct']:.1f}%"
                tp_details = f"单一止盈: ${take_profit_levels[0]['price']:.2f} ({take_profit_levels[0]['distance_pct']:.1f}%)"
            else:
                # 兜底：如果没有take_profit_levels（不应该发生）
                target = "1-4h"
                distance_pct = abs(take_profit - entry_price) / entry_price * 100
                tp_details = f"止盈: ${take_profit:.2f} ({distance_pct:.1f}%)"
                logger.warning(f"⚠️ {symbol_name} - take_profit_levels为空，使用兜底值")
            
            # 🔥🔥🔥 新增：盈亏比检查（必须在构建决策之前）
            risk_pct = abs(stop_loss - entry_price) / entry_price * 100
            reward_pct = abs(take_profit - entry_price) / entry_price * 100
            risk_reward_ratio = reward_pct / risk_pct if risk_pct > 0 else 0
            
            MIN_RISK_REWARD_RATIO = 1.5  # 最小盈亏比要求
            if risk_reward_ratio < MIN_RISK_REWARD_RATIO:
                logger.error(f"❌ {symbol} - 盈亏比{risk_reward_ratio:.2f}:1 < {MIN_RISK_REWARD_RATIO}:1，拒绝交易")
                logger.error(f"   风险：{risk_pct:.2f}%，收益：{reward_pct:.2f}%")
                logger.error(f"   理由：风险回报比不合理，数学期望为负")
                return None
            
            # 仓位
            base_position_size = 0.03  # 第一笔基础仓位30%
            
            # 🔥 应用成交量调整（如果有）
            if 'volume_adjustment' in locals() and volume_adjustment:
                position_size = base_position_size * volume_adjustment.get('position_size_multiplier', 1.0)
                logger.info(f"📊 仓位调整：{base_position_size*100:.0f}% → {position_size*100:.0f}% ({volume_adjustment['reason']})")
            else:
                position_size = base_position_size
            
            # 构建TradingDecision
            short_term_decision = TradingDecision(
                symbol=symbol,
                action=final_action,
                entry_price=entry_price,
                stop_loss=stop_loss,
                take_profit=take_profit,
                position_size=position_size,
                leverage=leverage,
                confidence=final_confidence,
                trading_strategy=f"short_term_batch{batch}_{regime}",  # 🔥 包含regime信息
                expected_duration=f"{target}",
                reasoning=chart_style_reasoning,
                timestamp=datetime.now(),
                # 🔥🔥🔥 分批建仓系统标记
                batch=batch,  # 当前批次（默认1）
                batch_total=3,  # 短线策略总共3批
                batch_size=position_size,  # 本批仓位大小
                batch_condition="形态确认" if batch == 1 else "突破确认" if batch == 2 else "趋势确认",
                is_short_term=True,  # 标记为短线策略
                strategy_details={  # 🔥 存储详细信息
                    'regime': regime,
                    'route': route_result.get('route'),
                    'take_profit_levels': take_profit_levels,  # 🔥 分批止盈配置
                    'initial_stop_loss': stop_loss,  # 🔥 初始止损
                    'stop_reason': stop_reason if 'stop_reason' in locals() else '结构止损',
                    'order_type': order_type,
                    'batch': batch,
                    'layer1_clarity': layer1['trend_clarity'],
                    'layer2_confidence': layer2.get('ai_suggestion', {}).get('confidence', 0),
                    'layer3_quality': layer3.get('ai_suggestion', {}).get('entry_quality', 0)
                }
            )
            
            # 记录交易（如果有风控）
            if hasattr(self, 'short_term_risk_control'):
                self.short_term_risk_control.record_trade(symbol, short_term_decision.action)
            
            logger.info(f"🎉 {symbol} - ━━━━ 新框架决策完成 ━━━━")
            logger.info(f"   情境：{regime}")
            logger.info(f"   路线：{route_result.get('route', 'N/A')}")
            logger.info(f"   信号：{short_term_decision.action} @ ${short_term_decision.entry_price:.6f}")
            logger.info(f"   置信度：{short_term_decision.confidence:.0%}")
            logger.info(f"   止损：${short_term_decision.stop_loss:.6f} ({stop_k})")
            logger.info(f"   止盈：${short_term_decision.take_profit:.6f} ({target})")
            
            # 🔥🔥🔥 新增：如果是BTC/USDT，保存决策供其他币种参考
            if symbol == 'BTC/USDT' and final_action in ['long', 'short'] and market_data_dict:
                btc_decision = {
                    'action': final_action,
                    'confidence': final_confidence,
                    'trend_clarity': layer1.get('trend_clarity', 0),
                    'ai_suggestion': layer1.get('ai_suggestion', {}).get('preferred_direction', final_action),
                    'timestamp': datetime.now(),
                    'reasoning': chart_style_reasoning[:200] if chart_style_reasoning else ''
                }
                market_data_dict['BTC_DECISION'] = btc_decision
                logger.info(f"💾 BTC决策已保存：{final_action} @ {final_confidence:.0%}，供其他币种参考")
            
            return short_term_decision
            
        except Exception as e:
            logger.error(f"❌ {symbol} - 短线分析失败: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return None
    
    
    def _build_technical_indicators_section_for_short_term(
        self, 
        market_data: Dict[str, Any]
    ) -> str:
        """
        构建技术指标分析章节（专门用于短线策略prompt）
        
        按照用户要求：
        - 入场时机：参考1m, 5m的技术指标
        - 做单趋势：参考15m, 1h的技术指标
        - 背景：参考4h, 1d的技术指标
        
        不设硬性阈值，让AI自己分析判断
        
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
        sections.append("\n**⚠️ 重要说明：技术指标是辅助工具，价格行为分析是主要依据！**\n")
        sections.append("\n**核心原则：**\n")
        sections.append("1. **价格行为分析是主要依据**：你仍然需要基于三层量化分析（4h/1h趋势、15m SMC、5m入场）\n")
        sections.append("2. **技术指标用于验证和增强判断**：技术指标可以验证你的价格行为分析是否正确，但不能替代价格行为\n")
        sections.append("3. **每次分析都要把技术指标带进去**：技术指标是实时计算的，每次分析都要考虑\n")
        sections.append("4. **灵活判断，不要硬性阈值**：根据技术指标的整体情况，结合你的经验判断，不要死板地套用规则\n")
        
        # 按用途分类显示
        # 入场时机：1m, 5m
        entry_timeframes = ['1m', '5m']
        # 做单趋势：15m, 1h
        trend_timeframes = ['15m', '1h']
        # 背景：4h, 1d
        background_timeframes = ['4h', '1d']
        
        # 入场时机技术指标
        sections.append("\n**📊 入场时机技术指标（1m, 5m）：**\n")
        entry_indicators_found = False
        for tf in entry_timeframes:
            if tf in technical_indicators:
                entry_indicators_found = True
                indicators = technical_indicators[tf]
                summary = indicators.get('summary', {})
                overall_signal = summary.get('overall_signal', 'neutral')
                trend_strength = summary.get('trend_strength', 0.5)
                overall = summary.get('overall', {})
                
                sections.append(f"\n**{tf.upper()}时间周期：**\n")
                sections.append(f"- 综合信号：{overall_signal}（买入{overall.get('buy', 0)}个，中立{overall.get('neutral', 0)}个，卖出{overall.get('sell', 0)}个）\n")
                sections.append(f"- 趋势强度：{trend_strength:.2f}（基于综合信号计算）\n")
                
                # 显示关键震荡指标
                oscillators = indicators.get('oscillators', {})
                if oscillators:
                    key_oscillators = ['RSI(14)', '平均趋向指数ADX(14)', 'MACD Level (12, 26)', 'Stochastic %K (14, 3, 3)']
                    for name in key_oscillators:
                        if name in oscillators:
                            data = oscillators[name]
                            value = data.get('value', 0)
                            signal = data.get('signal', 'neutral')
                            signal_emoji = {'buy': '🟢', 'sell': '🔴', 'neutral': '⚪'}.get(signal, '⚪')
                            sections.append(f"  - {name}: {value:.2f} ({signal_emoji} {signal})\n")
        
        if not entry_indicators_found:
            sections.append("⚠️ 入场时机技术指标数据不可用\n")
        
        # 做单趋势技术指标
        sections.append("\n**📈 做单趋势技术指标（15m, 1h）：**\n")
        trend_indicators_found = False
        for tf in trend_timeframes:
            if tf in technical_indicators:
                trend_indicators_found = True
                indicators = technical_indicators[tf]
                summary = indicators.get('summary', {})
                overall_signal = summary.get('overall_signal', 'neutral')
                trend_strength = summary.get('trend_strength', 0.5)
                overall = summary.get('overall', {})
                
                sections.append(f"\n**{tf.upper()}时间周期：**\n")
                sections.append(f"- 综合信号：{overall_signal}（买入{overall.get('buy', 0)}个，中立{overall.get('neutral', 0)}个，卖出{overall.get('sell', 0)}个）\n")
                sections.append(f"- 趋势强度：{trend_strength:.2f}（基于综合信号计算）\n")
                
                # 显示关键移动平均线
                moving_averages = indicators.get('moving_averages', {})
                if moving_averages:
                    key_mas = ['指数移动平均线(10)', '指数移动平均线(20)', '指数移动平均线(50)']
                    for name in key_mas:
                        if name in moving_averages:
                            data = moving_averages[name]
                            value = data.get('value', 0)
                            signal = data.get('signal', 'neutral')
                            signal_emoji = {'buy': '🟢', 'sell': '🔴', 'neutral': '⚪'}.get(signal, '⚪')
                            sections.append(f"  - {name}: {value:.2f} ({signal_emoji} {signal})\n")
        
        if not trend_indicators_found:
            sections.append("⚠️ 做单趋势技术指标数据不可用\n")
        
        # 背景技术指标
        sections.append("\n**🌐 背景技术指标（4h, 1d）：**\n")
        background_indicators_found = False
        for tf in background_timeframes:
            if tf in technical_indicators:
                background_indicators_found = True
                indicators = technical_indicators[tf]
                summary = indicators.get('summary', {})
                overall_signal = summary.get('overall_signal', 'neutral')
                trend_strength = summary.get('trend_strength', 0.5)
                overall = summary.get('overall', {})
                
                sections.append(f"\n**{tf.upper()}时间周期：**\n")
                sections.append(f"- 综合信号：{overall_signal}（买入{overall.get('buy', 0)}个，中立{overall.get('neutral', 0)}个，卖出{overall.get('sell', 0)}个）\n")
                sections.append(f"- 趋势强度：{trend_strength:.2f}（基于综合信号计算）\n")
        
        if not background_indicators_found:
            sections.append("⚠️ 背景技术指标数据不可用\n")
        
        # 添加使用指引（灵活，不设硬性阈值）
        sections.append("\n**📋 技术指标使用指引（灵活判断）：**\n")
        sections.append("1. **入场时机判断（1m, 5m）**：\n")
        sections.append("   - 观察1m和5m的技术指标，判断当前是否是好的入场时机\n")
        sections.append("   - 如果技术指标与价格行为一致，增强入场信心\n")
        sections.append("   - 如果技术指标与价格行为冲突，需要更谨慎，或者等待更好的时机\n")
        sections.append("   - **不要硬性套用阈值**，根据整体情况灵活判断\n")
        sections.append("2. **做单趋势判断（15m, 1h）**：\n")
        sections.append("   - 观察15m和1h的技术指标，判断当前趋势方向\n")
        sections.append("   - 如果技术指标显示强趋势，可以适当放宽位置要求\n")
        sections.append("   - 如果技术指标显示弱趋势或震荡，需要更严格的位置要求\n")
        sections.append("   - **趋势强度是参考，不是硬性规则**，结合价格行为综合判断\n")
        sections.append("3. **背景判断（4h, 1d）**：\n")
        sections.append("   - 观察4h和1d的技术指标，了解大背景趋势\n")
        sections.append("   - 如果大背景与做单方向一致，增强信心\n")
        sections.append("   - 如果大背景与做单方向冲突，需要更谨慎\n")
        sections.append("4. **综合判断**：\n")
        sections.append("   - 价格行为分析是主要依据，技术指标是辅助验证\n")
        sections.append("   - 如果价格行为和技术指标都支持，信号更强\n")
        sections.append("   - 如果价格行为和技术指标冲突，需要更谨慎，或者等待更好的时机\n")
        sections.append("   - **每次分析都要把技术指标带进去**，但不要被技术指标绑架\n")
        
        return "".join(sections)
    
    def _build_prompt_for_short_term_v2(
        self,
        symbol: str,
        market_data: Dict[str, Any],
        layer1: Dict[str, Any],
        layer2: Dict[str, Any],
        layer3: Dict[str, Any],
        reversal_info: Dict[str, Any],
        chart_patterns: Optional[Dict[str, List]] = None,  # 🆕 图表形态
        volume_analysis: Optional[Dict[str, Any]] = None,  # 🆕 成交量分析
        breakout_analysis: Optional[Any] = None,  # 🆕 假突破过滤
        mtf_confirmation: Optional[Dict[str, Any]] = None,  # 🆕 多周期确认
        v_reversal: Optional[Dict[str, Any]] = None,  # 🆕 V型反转检测
        key_levels: Optional[Dict[str, Any]] = None,  # 🆕 关键价位
        bounce_quality: Optional[Dict[str, Any]] = None  # 🆕 反弹质量
    ) -> str:
        """
        构建短线AI Prompt（三层量化 + AI决策权）
        
        关键原则：
        1. 量化系统提供数据，不做硬性决策
        2. AI基于"毕生所学"综合判断
        3. 给AI充分的决策权和分析权
        4. 明确说明模糊情况如何处理
        
        Args:
            symbol: 交易对
            market_data: 市场数据
            layer1: 第1层（4h/1h趋势量化）
            layer2: 第2层（15m SMC量化）
            layer3: 第3层（5m入场量化）
            reversal_info: 反转检测信息
            
        Returns:
            完整的AI Prompt
        """
        current_price = market_data.get('price', {}).get('current', 0)
        
        # 🔥 新增：构建技术指标章节
        technical_indicators_section = self._build_technical_indicators_section_for_short_term(market_data)
        
        # 提取关键数据
        market_state = layer3.get('market_state', {})
        k_annotations = layer3.get('k_annotations', {})
        wedge = layer3.get('wedge', {})
        
        prompt = f"""
你是短线交易专家（10分钟-2小时持仓）。请像图表交易者一样思考。

{technical_indicators_section}

═══════════════════════════════════════
【市场阅读】⭐ 第一步：理解当前市场
═══════════════════════════════════════

币种：{symbol} | 价格：${current_price:.2f}

🔥 当前市场状态：{market_state.get('background', '未识别')}
推荐策略方向：{market_state.get('strategy', '观望')}
市场偏向：{market_state.get('bias', 'neutral')}（long/short/neutral）

关键：先读懂市场，再决定怎么做！
- 震荡区间 → 高抛低吸
- 区间突破 → 顺势追单
- 趋势回调 → 等回调买入

═══════════════════════════════════════
【关键结构】⭐ 第二步：识别结构
═══════════════════════════════════════

K线编号（精确止损）：
{k_annotations.get('summary', '未标注')}

形态检测（图表核心）：
- Wedge: {'✅ ' + wedge.get('notes', '') if wedge.get('has_wedge') else '❌ 无'}
- Pin Bar: {'✅ ' + layer3.get('price_action', {}).get('pin_bar', {}).get('notes', '') if layer3.get('price_action', {}).get('pin_bar', {}).get('is_pin_bar') else '❌ 无'}
- Engulfing: {'✅ ' + layer3.get('price_action', {}).get('engulfing', {}).get('notes', '') if layer3.get('price_action', {}).get('engulfing', {}).get('is_engulfing') else '❌ 无'}

ICT结构（保留核心）：
- OB（最近）: {layer2['ai_suggestion']['best_ob']['notes'] if layer2['ai_suggestion'].get('best_ob') else '无'}
- FVG: S级{len(layer2.get('s_grade_fvgs', {}).get('bullish', []))}多/{len(layer2.get('s_grade_fvgs', {}).get('bearish', []))}空
- Sweep: {'✅ ' + layer2['liquidity_sweep']['notes'] if layer2['liquidity_sweep']['detected'] else '❌ 无'}
- Premium/Discount: {layer2.get('premium_discount', {}).get('notes', 'N/A')}

═══════════════════════════════════════════════════════════════
【⚠️ 反转检测】（优先级最高）
═══════════════════════════════════════════════════════════════

检测到反转：{'✅ 是' if reversal_info['is_reversal'] else '❌ 否'}
反转方向：{reversal_info['new_direction'] if reversal_info['is_reversal'] else 'N/A'}
置信度：{reversal_info['confidence']}%
理由：{reversal_info['reason']}

"""
        
        # 🆕 添加V型反转信息
        if v_reversal and v_reversal.get('detected'):
            prompt += f"""
═══════════════════════════════════════════════════════════════
【🔺 V型反转检测】（特殊市场状态）
═══════════════════════════════════════════════════════════════

检测到V型反转：✅ 是
类型：{v_reversal.get('type', 'unknown')}
置信度：{v_reversal.get('confidence', 0)}%
底部价格：${v_reversal.get('bottom_price', 0):.2f}
反弹幅度：{v_reversal.get('bounce_pct', 0):.1%}
最大回调：{v_reversal.get('max_drawdown', 0):.1%}
成交量爆发：{'✅ 是' if v_reversal.get('volume_surge') else '❌ 否'}
在关键位置：{'✅ 是' if v_reversal.get('key_level') else '❌ 否'}

⚠️ V型反转观察期规则：
1. 观察期内（20根15分钟K线）谨慎交易
2. 等待首次像样回调（>1%）确认
3. 仓位减半，杠杆不超过10x
4. 止损收紧1.5倍

"""
        
        # 🆕 添加关键价位信息
        if key_levels:
            support_str = f"${key_levels.get('nearest_support', 0):.2f}" if key_levels.get('nearest_support') else '无'
            resistance_str = f"${key_levels.get('nearest_resistance', 0):.2f}" if key_levels.get('nearest_resistance') else '无'
            
            prompt += f"""
═══════════════════════════════════════════════════════════════
【📍 关键价位分析】
═══════════════════════════════════════════════════════════════

最近支撑：{support_str}
最近阻力：{resistance_str}
当前位置：{key_levels.get('current_position', 'neutral')}

"""
            
            # 列出关键支撑位
            if key_levels.get('support_levels'):
                prompt += "支撑位列表：\n"
                for i, level in enumerate(key_levels.get('support_levels', [])[:3], 1):
                    prompt += f"  S{i}: ${level['price']:.2f} (强度:{level['strength']}, 类型:{level['type']})\n"
            
            # 列出关键阻力位
            if key_levels.get('resistance_levels'):
                prompt += "\n阻力位列表：\n"
                for i, level in enumerate(key_levels.get('resistance_levels', [])[:3], 1):
                    prompt += f"  R{i}: ${level['price']:.2f} (强度:{level['strength']}, 类型:{level['type']})\n"
        
        # 🆕 添加反弹质量信息
        if bounce_quality and bounce_quality.get('bounce_type'):
            prompt += f"""

═══════════════════════════════════════════════════════════════
【📈 反弹质量评估】
═══════════════════════════════════════════════════════════════

反弹类型：{bounce_quality.get('bounce_type', 'unknown')}
质量评分：{bounce_quality.get('quality_score', 0)}/100
反弹速度：{bounce_quality.get('speed', 0):.3f}/根K线
连续性：{bounce_quality.get('consistency', 0):.1%}
最大回调：{bounce_quality.get('max_pullback', 0):.1%}
成交量趋势：{bounce_quality.get('volume_trend', 'unknown')}
突破前高/低：{'✅ 是' if bounce_quality.get('breakout') else '❌ 否'}
可以追单：{'✅ 是' if bounce_quality.get('can_chase') else '❌ 否'}

说明：{bounce_quality.get('notes', '')}

"""
        
        if reversal_info['is_reversal']:
            prompt += f"""
**⚠️⚠️⚠️ 反转警告 ⚠️⚠️⚠️**

系统检测到可能的短线反转！
- 新方向：{reversal_info['new_direction']}
- 置信度：{reversal_info['confidence']}%
- 反转信号：{', '.join(reversal_info['signals'])}

**AI决策建议**：
1. 如果第1层建议方向与反转方向相反 → 强烈建议HOLD（避免逆新趋势）
2. 如果第1层建议方向与反转方向一致 → 可以考虑，但降低仓位/杠杆
3. 反转初期市场极不稳定，建议等待趋势明确后再入场

**你的判断**：
- 你认为这个反转信号可信吗？为什么？
- 如果可信，你会如何调整交易计划？

"""
        
        prompt += f"""
═══════════════════════════════════════════════════════════════
【第1层：大周期趋势分析 - 4h/1h】（40%决策权重）
═══════════════════════════════════════════════════════════════

**量化数据**：

4小时周期：
- 趋势方向：{layer1['4h_direction']:.3f} （-1到+1，正数=上升，负数=下降）
- 趋势强度：{layer1['4h_strength']:.3f} （0-1，越高越强）
- 趋势一致性：{layer1['4h_consistency']:.3f} （0-1，越高越稳定）
- 价格变化：{layer1['4h_change_pct']:.2%}

1小时周期：
- 趋势方向：{layer1['1h_direction']:.3f}
- 趋势强度：{layer1['1h_strength']:.3f}
- 趋势一致性：{layer1['1h_consistency']:.3f}
- 价格变化：{layer1['1h_change_pct']:.2%}

**综合指标**：
- 趋势清晰度：{layer1['trend_clarity']:.3f} （0-1，1=非常清晰，0=完全模糊）
- 周期对齐度：{layer1['alignment']:.3f} （-1到+1，1=完全一致，-1=完全相反）

**🔥 Pivot Points分析**：
- Pivot趋势：{layer1.get('pivot_analysis', {}).get('trend', 'unknown')}
- Pivot信号：{layer1.get('pivot_analysis', {}).get('signal', 'neutral')}
- 今日P点：${layer1.get('pivot_analysis', {}).get('today_pivot', {}).get('P', 0):.2f}
- 今日S1：${layer1.get('pivot_analysis', {}).get('today_pivot', {}).get('S1', 0):.2f}
- 今日R1：${layer1.get('pivot_analysis', {}).get('today_pivot', {}).get('R1', 0):.2f}
- 距P点距离：{layer1.get('pivot_analysis', {}).get('distance_to_P', 0):.2%}
- 接近P点：{'✅ 是' if layer1.get('pivot_analysis', {}).get('near_P', False) else '❌ 否'}
- 说明：{layer1.get('pivot_analysis', {}).get('notes', 'N/A')}

**系统建议**：
- 建议方向：{layer1['ai_suggestion']['preferred_direction']}
- 置信度：{layer1['ai_suggestion']['confidence']:.3f}
- 模糊程度：{layer1['ai_suggestion']['fuzzy_level']:.3f} （越高越模糊）
- 说明：{layer1['ai_suggestion']['notes']}

**AI判断要点（数值解读标准）**：

**趋势清晰度 (trend_clarity)**：
- > 0.65 → 非常清晰，强烈推荐开仓
- 0.45-0.65 → 中等清晰，可以开仓（小仓位或正常仓位）
- 0.30-0.45 → 偏模糊，谨慎考虑（小仓位试探）
- < 0.30 → 非常模糊，建议观望

**周期对齐度 (alignment)**：
- > 0.2 → 4h和1h趋势一致，好信号
- 0到0.2 → 4h和1h轻微不一致（1h可能横盘），正常回调，不是冲突
- -0.2到0 → 4h和1h存在分歧（1h可能横盘或弱反向），需判断是回调还是反转
- < -0.2 → 4h和1h明确冲突（方向相反），谨慎

**关键理解**：
- 1h横盘 ≠ 冲突，可能是4h趋势中的正常回调/整理
- 只有1h明确反向（alignment < -0.2）才算真正冲突
- 对于2小时持仓，4h趋势是"大背景"，1h趋势是"当前状态"

**🔥 Pivot Points**：
- 如果Pivot趋势='uptrend' + 价格接近P点 → 做多信号
- 如果Pivot趋势='downtrend' + 价格接近P点 → 做空信号
- P点是重要的支撑/阻力位，价格回到P点是入场机会
- 如果Pivot信号与趋势一致，提高交易信心

**你的判断**：
- 是否同意系统建议方向？为什么？
- 如果 trend_clarity 低，你认为可以交易吗？
- 4h和1h的关系是什么？（回调/反转/震荡？）
- 🔥 Pivot Points是否支持你的交易方向？

═══════════════════════════════════════════════════════════════
【第2层：SMC结构分析 - 15m主】（30%决策权重）
═══════════════════════════════════════════════════════════════

**Order Blocks数量**：{len(layer2['order_blocks'])}

"""
        
        # 详细列出每个OB
        if layer2['order_blocks']:
            for i, ob in enumerate(layer2['order_blocks'][:3], 1):  # 最多3个
                prompt += f"""
**OB#{i} (15m)**：
- 类型：{ob['type']} ({'看涨' if ob['type']=='bullish' else '看跌'})
- 区域：${ob['zone']['low']:.2f} - ${ob['zone']['high']:.2f}
- 强度评分：{ob['strength_score']:.2f} （0-1）
- 距离当前价：{ob['distance']:.2f}%
- 位置关系：{ob['position']} (above=价格在上方, inside=价格在内部, below=价格在下方)
- 是否接近：{'✅ 是' if ob['is_near'] else '❌ 否'}（<0.5%算接近）
- 说明：{ob['notes']}
"""
        else:
            prompt += "\n❌ 当前无有效Order Block\n"
        
        prompt += f"""
**流动性扫荡**：
- 检测到扫荡：{'✅ 是' if layer2['liquidity_sweep']['detected'] else '❌ 否'}
- 扫荡强度：{layer2['liquidity_sweep']['strength']:.2f} （0-1）
"""
        if layer2['liquidity_sweep']['detected']:
            prompt += f"- 详情：{layer2['liquidity_sweep']['notes']}\n"
        
        # 🔥 新增：FVG信息
        fvgs = layer2.get('fvgs', {'bullish': [], 'bearish': []})
        s_grade_fvgs = layer2.get('s_grade_fvgs', {'bullish': [], 'bearish': []})
        prompt += f"""
**🔥 Fair Value Gaps（FVG - 公允价值缺口）**：
- 看涨FVG总数：{len(fvgs['bullish'])}
- 看跌FVG总数：{len(fvgs['bearish'])}
- S级看涨FVG：{len(s_grade_fvgs['bullish'])} （最重要的）
- S级看跌FVG：{len(s_grade_fvgs['bearish'])} （最重要的）

**FVG说明**：
- FVG是"价格跳空"区域，机构往往会回填这些缺口
- S级FVG：缺口>1%，非常明显，回填概率高
- A级FVG：缺口0.5-1%，中等重要
- B级FVG：缺口<0.5%，参考价值较低

**FVG交易规则**：
- 看涨FVG：价格回调到FVG区域（缺口下沿）时买入
- 看跌FVG：价格反弹到FVG区域（缺口上沿）时卖出
- 有S级FVG + OB同向 → 强信号（机构买/卖区域+缺口回填）
"""
        
        # 详细列出S级FVG（最多2个）
        if len(s_grade_fvgs['bullish']) > 0:
            prompt += "\n**S级看涨FVG详情**：\n"
            for i, fvg in enumerate(s_grade_fvgs['bullish'][:2], 1):
                gap_low = fvg.get('gap_low', 0)
                gap_high = fvg.get('gap_high', 0)
                gap_pct = fvg.get('gap_pct', 0)
                prompt += f"  {i}. 缺口：${gap_low:.2f}-${gap_high:.2f} (gap={gap_pct:.2f}%)\n"
        
        if len(s_grade_fvgs['bearish']) > 0:
            prompt += "\n**S级看跌FVG详情**：\n"
            for i, fvg in enumerate(s_grade_fvgs['bearish'][:2], 1):
                gap_low = fvg.get('gap_low', 0)
                gap_high = fvg.get('gap_high', 0)
                gap_pct = fvg.get('gap_pct', 0)
                prompt += f"  {i}. 缺口：${gap_low:.2f}-${gap_high:.2f} (gap={gap_pct:.2f}%)\n"
        
        # 🔥 新增：Premium/Discount信息
        premium_discount = layer2.get('premium_discount', {})
        prompt += f"""
**🔥 Premium/Discount Zones（溢价/折扣区域）**：
- 当前位置：{premium_discount.get('current_position', 0.5)*100:.1f}% （0-100%，50%为平衡点）
- 区域强度：{premium_discount.get('zone_strength', 0):.2f} （越接近0或100越强）
- 在溢价区：{'✅ 是 (适合卖出)' if premium_discount.get('in_premium', False) else '❌ 否'}
- 在折扣区：{'✅ 是 (适合买入)' if premium_discount.get('in_discount', False) else '❌ 否'}
- 说明：{premium_discount.get('notes', 'N/A')}

**Smart Money规则（灵活应用）**：
- **震荡市**（趋势清晰度<0.4）：严格遵守"折扣区买、溢价区卖"
- **趋势市**（趋势清晰度>0.5）：可以灵活应用
  * 上升趋势中：即使在溢价区（50-75%）仍可做多，只要趋势强度>0.5
  * 下降趋势中：即使在折扣区（25-50%）仍可做空，只要趋势强度>0.5
  * 只有在极端位置（>80%或<20%）才需要特别谨慎
- 如果在折扣区 + 有看涨OB → 做多信号更强
- 如果在溢价区 + 有看跌OB → 做空信号更强

**系统建议**：
- 有有效SMC设置：{'✅ 是' if layer2['ai_suggestion']['has_valid_setup'] else '❌ 否'}
- 最佳OB：{layer2['ai_suggestion']['best_ob']['notes'] if layer2['ai_suggestion']['best_ob'] else '无'}
- 置信度：{layer2['ai_suggestion']['confidence']:.2f}
- 说明：{layer2['ai_suggestion']['notes']}

**AI判断要点（数值解读标准）**：

**Order Block强度 (strength_score)**：
- > 0.7 → 强OB，优先考虑
- 0.5-0.7 → 中等OB，可以考虑
- 0.3-0.5 → 弱OB，需结合其他信号
- < 0.3 → 非常弱，不建议

**关键理解**：
1. Order Block不是简单的支撑阻力，是机构"留下的痕迹"
2. 如果价格在OB内部或接近（<0.5%），是潜在入场区
3. 如果检测到流动性扫荡（strength > 0.6）→ 这是**机会**，不是风险！
   - 看跌扫荡后回撤 = 看涨机会（插针后反弹）
   - 看涨扫荡后回撤 = 看跌机会
4. 如果没有OB或距离太远（>2%），不是好时机

**🔥 FVG（Fair Value Gaps）理解**：
- FVG是价格失衡，代表**交易机会**，不是"不稳定"
- 如果有S级FVG + OB同向 → 非常强的信号（双重确认）
- 看涨FVG：等待价格回调到缺口下沿时买入
- 看跌FVG：等待价格反弹到缺口上沿时卖出
- FVG数量多 → 说明市场活跃，波动大，有更多交易机会

**🔥 Premium/Discount Zones理解**：
- 这个规则要结合趋势灵活应用（见上面的Smart Money规则）
- 不要创造"溢价区与上升趋势冲突"这种错误理解
- 上升趋势中价格到溢价区是正常的，不是冲突
- 如果位置>80% → 极度溢价，谨慎做多
- 如果位置<20% → 极度折扣，谨慎做空
- 50-80%或20-50%之间 → 需结合趋势判断

**你的判断**：
- 当前SMC结构是否支持交易？
- 如果支持，看多还是看空？最佳入场位置在哪里？
- 这些OB与你的经验相符吗？
- 🔥 FVG数量和等级如何？是否有S级FVG可以利用？
- 🔥 当前价格在Premium还是Discount区？这是否支持你的交易方向？

═══════════════════════════════════════════════════════════════
【第3层：5m入场时机】（30%决策权重）
═══════════════════════════════════════════════════════════════

**量化指标**：
"""
        
        if layer3['metrics']:
            metrics = layer3['metrics']
            prompt += f"""
- 3根K线动量：{metrics.get('momentum_3candles', 0):.4f} （正=上涨，负=下跌）
- K线实体大小：{metrics.get('body_size', 0):.4f} （0-1，越大越强）
- 上影线比例：{metrics.get('upper_wick_ratio', 0):.2f}
- 下影线比例：{metrics.get('lower_wick_ratio', 0):.2f}
- Delta (5m)：{metrics.get('delta_5m', 0):.0f} （正=买入压力，负=卖出压力）
- 反转信号评分：{metrics.get('reversal_score', 0):.2f} （0-1，基于K线形态量化）

🔥🔥🔥 **Price Action分析（Rayner Teo）**：
"""
            
            # 🔥 新增：PA详细信息
            pa_data = layer3.get('price_action', {})
            if pa_data and pa_data.get('pa_score', 0) != 0:
                pin_bar = pa_data.get('pin_bar', {})
                engulfing = pa_data.get('engulfing', {})
                trendline = pa_data.get('trendline', {})
                
                prompt += f"""
**Pin Bar（针形K线）**：
- 检测到Pin Bar：{'✅ 是' if pin_bar.get('is_pin_bar', False) else '❌ 否'}
"""
                if pin_bar.get('is_pin_bar'):
                    prompt += f"""  - 类型：{pin_bar['type']} ({'看涨' if pin_bar['type']=='bullish' else '看跌'})
  - 质量：{pin_bar['quality']} (excellent/good/weak)
  - 影线占比：{pin_bar['wick_pct']*100:.0f}%（标准>66%）
  - 实体占比：{pin_bar['body_pct']*100:.0f}%（标准<33%）
  - 拒绝价格：${pin_bar['rejection_price']:.2f}（止损参考）
  - 评分加成：+{pin_bar['score_boost']}分
  - 说明：{pin_bar['notes']}
"""
                
                prompt += f"""
**Engulfing（吞没形态）**：
- 检测到吞没：{'✅ 是' if engulfing.get('is_engulfing', False) else '❌ 否'}
"""
                if engulfing.get('is_engulfing'):
                    prompt += f"""  - 类型：{engulfing['type']} ({'看涨' if engulfing['type']=='bullish' else '看跌'})
  - 质量：{engulfing['quality']} (excellent/good/weak)
  - 实体比例：{engulfing['ratio']:.1f}x（标准>1.5x）
  - 评分加成：+{engulfing['score_boost']}分
  - 说明：{engulfing['notes']}
"""
                
                prompt += f"""
**趋势线分析（1h）**：
- 趋势线存在：{'✅ 是' if trendline.get('trendline_exists', False) else '❌ 否'}
"""
                if trendline.get('trendline_exists'):
                    prompt += f"""  - 方向：{trendline['trend_direction']} ({'上升' if trendline['trend_direction']=='up' else '下降'})趋势线
  - 当前价格@趋势线：${trendline['trendline_price']:.2f}
  - 被突破：{'⚠️ 是' if trendline['is_broken'] else '✅ 否'}
"""
                    if trendline['is_broken']:
                        prompt += f"""  - 突破距离：{trendline['break_distance']*100:.1f}%
  - 评分扣分：-{trendline['score_penalty']}分
  - ⚠️ 趋势线被突破说明原有趋势可能结束，需谨慎！
"""
                    else:
                        prompt += f"""  - 触碰点数：{trendline['touches']}个
  - 趋势线完好，趋势延续概率高
"""
                
                prompt += f"""
**🎯 PA综合评分**：
- PA总评分：{pa_data['pa_score']}分（Pin Bar + Engulfing - 趋势线扣分）
- 置信度调整：{pa_data['pa_confidence_modifier']:+.2%}（-25% to +25%）
- PA总结：{pa_data['summary']}
- 方向一致性：{'✅ 对齐' if pa_data.get('direction_aligned', True) else '❌ 冲突'}

**PA评分理解**：
- +20分以上：有Pin Bar或Engulfing支持，强烈推荐开仓
- +10-20分：部分PA信号，可以考虑
- 0分：无PA信号，需依靠SMC和Delta
- 负分：趋势线被突破或方向冲突，谨慎或HOLD
"""
            else:
                prompt += "\n- PA分析未执行或无有效信号\n"
            
            # 🔥 20MA回调
            ma20 = layer3.get('ma20_pullback', {})
            if ma20 and ma20.get('ma20', 0) > 0:
                prompt += f"""
**🔥 20MA回调分析（Rayner Teo核心策略）**：
- 15m-20MA：${ma20['ma20']:.2f}
- 当前距MA：{ma20['distance_pct']*100:.2f}%
- 趋势判断：{ma20['trend']} ({'看涨' if ma20.get('trend')=='bullish' else '看跌' if ma20.get('trend')=='bearish' else '中性'})
- 回调位置：{'✅ 是（0.5%内）' if ma20.get('is_pullback', False) else '❌ 否'}
- 评分加成：+{ma20.get('score_boost', 0)}分
- 说明：{ma20.get('notes', '')}

**20MA回调理解**：
- 价格在20MA上方 = 上升趋势，回到MA是买入机会
- 价格在20MA下方 = 下降趋势，反弹到MA是卖出机会
- 距离MA < 0.5% = 完美回调位置
- 这是Rayner Teo最推崇的趋势跟随策略
"""
            
            prompt += f"""
"""
        else:
            prompt += "\n❌ 5m数据不足\n"
        
        prompt += f"""
**系统建议**：
- 入场质量：{layer3['ai_suggestion']['entry_quality']:.2f} （0-1）
- 置信度：{layer3['ai_suggestion']['confidence']:.2f}
- 说明：{layer3['ai_suggestion']['notes']}

**AI判断要点（数值解读标准）**：

**入场质量 (entry_quality)**：
- > 0.5 → 好的入场时机，建议立即开仓
- 0.3-0.5 → 中等时机，可以考虑（尤其是第1、2层都好）
- 0.1-0.3 → 偏差的时机，但如果其他层很好，仍可小仓位
- < 0.1 → 时机很差，等待更好的5m信号

**关键理解**：
1. K线形态：你观察当前5m K线，是否有反转信号？（锤子/吞没/启明星等）
2. Delta确认：方向是否与预期一致？
3. 动量：是否有加速迹象？
4. 系统的reversal_score只是参考，你的视觉判断更准确
5. 入场质量=0不代表绝对不能交易，如果第1、2层都很好，可以等待5-15分钟

**你的判断**：
- 当前是否是好的入场时机？
- K线形态如何？（系统无法完美识别，需要你判断）
- Delta是否支持你的方向？
- **技术指标是否支持你的判断？**（参考上面的技术指标章节，灵活判断，不要硬性套用）

═══════════════════════════════════════════════════════════════
【综合决策 - 智能评分系统】
═══════════════════════════════════════════════════════════════

🔥🔥🔥 **新：智能评分框架（SMC + Price Action融合）**

**评分计算方法**：

```
基础分 = 50分

【SMC加分】（第1层+第2层）
+ 趋势清晰度 × 30分（0.7清晰度 = +21分）
+ 周期对齐度 × 15分（0.6对齐度 = +9分）
+ OB强度评分 × 15分（0.8强度 = +12分）
+ OB位置正确（在内部/接近）= +10分
+ 在Discount Zone（做多）/Premium Zone（做空）= +10分
+ 流动性扫荡检测 × 15分（0.8强度 = +12分）
+ FVG同向（S级）= +8分
+ Delta支持（>3000）= +10分

【Price Action加分】（第3层）- 🔥 NEW
+ Pin Bar检测 = +20-25分（quality越高加分越多）
+ Engulfing检测 = +20-25分（ratio越大加分越多）
+ 20MA回调 = +0-15分（越接近MA加分越多）

【技术指标验证】（辅助参考）- 🔥🔥🔥 新增
+ 入场时机技术指标（1m, 5m）支持 = 增强入场信心（灵活加分）
+ 做单趋势技术指标（15m, 1h）支持 = 增强趋势信心（灵活加分）
+ 背景技术指标（4h, 1d）支持 = 增强背景信心（灵活加分）
- 技术指标与价格行为冲突 = 需要更谨慎（灵活扣分）
⚠️ 注意：技术指标是辅助验证，不是硬性规则，根据整体情况灵活判断

【扣分项】
- 趋势线被突破 = -25分
- PA方向冲突（Pin Bar与趋势相反）= -30分
- 反转检测（>50%置信度）= -20分
- Premium/Discount极端位置错误 = -15分

总分范围：0-150分（上限100分）
```

**🎯 开仓标准（新）**：

| 总分 | 决策 | 置信度 | 仓位建议 |
|------|------|-------|---------|
| **≥90分** | ✅ 强烈推荐开仓 | 0.85-0.95 | 正常仓位（0.05-0.08）|
| **80-89分** | ✅ 推荐开仓 | 0.75-0.84 | 正常仓位（0.05）|
| **70-79分** | ⚠️ 可以开仓 | 0.70-0.74 | 小仓位（0.03-0.04）|
| **60-69分** | ⚠️ 谨慎考虑 | 0.60-0.69 | 试探仓位（0.03）|
| **<60分** | ❌ HOLD | 0 | 不开仓 |

**🔥 典型高分组合（≥85分）**：

**组合1：OB + Pin Bar（最经典）**
```
基础50 + 趋势清晰21 + OB强度12 + OB位置10 + Pin Bar(excellent) 25 = 118分 → 100分
→ 置信度95%，SMC结构 + PA确认，双重保障！
```

**组合2：OB + Engulfing + Delta**
```
基础50 + 趋势清晰18 + OB强度10 + Engulfing(good) 22 + Delta 10 = 110分 → 100分
→ 置信度90%，情绪反转信号明确！
```

**组合3：Sweep + Pin Bar + 20MA**
```
基础50 + 扫荡12 + Pin Bar 20 + 20MA回调15 + Delta 10 = 107分 → 100分
→ 置信度90%，假突破后的反转！
```

**⚠️ 典型低分组合（<60分，HOLD）**：

**组合1：只有OB，无PA**
```
基础50 + OB强度10 = 60分
→ HOLD，等待PA确认（Pin Bar或Engulfing）
```

**组合2：Pin Bar好，但趋势线刚突破**
```
基础50 + Pin Bar 25 - 趋势线突破25 = 50分
→ HOLD，趋势可能反转，等待确认
```

**组合3：PA方向冲突**
```
基础50 + OB 15 + Pin Bar(bearish) 20 - 方向冲突30 = 55分
→ HOLD，信号相互矛盾
```

**关键原则**：
- ✅ 中等确定性（指标0.4-0.6）应该尝试，而不是观望
- ✅ 短线交易是"试错游戏"，小仓位试探是正常的
- ✅ 不要等待"完美"的机会，完美机会很少
- ⚠️ 只有在趋势非常模糊（<0.3）或明确冲突时才观望

═══════════════════════════════════════
【建仓决策】⭐ 第三步：简洁决策
═══════════════════════════════════════

🔥 请模仿图表交易者的风格输出（简洁、精准、可执行）

**决策模板（严格遵守，每个字段<20字）**：

1. background（背景）：10-15字描述市场状态
   ✅ 好例子："震荡区间" / "区间向上突破" / "多头趋势回调"
   ❌ 坏例子："4h上涨+2.91%，1h上涨+2.86%，核心周期..."（太长）

2. structure（结构）：15-20字描述关键结构
   ✅ 好例子："区间顶部wedge压制" / "突破后回踩k36支撑" / "OB+FVG同向"
   ❌ 坏例子："当前处于4h上涨趋势中的健康回调，订单簿显示..."（太复杂）

3. signal（信号）：15-20字描述入场触发
   ✅ 好例子："k21十字星突破wedge" / "k36 pinbar拒绝" / "k15吞没+买压"
   ❌ 坏例子："5m出现看涨吞没，实体比例2.0倍，Delta+4500..."（太详细）

4. stop_k（止损）：用K线编号
   ✅ 好例子："k12高点" / "k9低点" / "k15针尖"
   ❌ 坏例子："基于OB下方或ATR*2.5"（太模糊）

5. target（目标）：用R表示
   ✅ "1R" / "2R" / "scalp" / "3R+"

6. batch（第几笔）：
   - 1 = 第一笔（试探30%仓位）
   - 2 = 第二笔（确认40%仓位，移第一笔保本）
   - 3 = 第三笔（追加30%仓位，移盈利止损）

请严格按此格式返回JSON：

{{
    "action": "long/short/hold",
    "batch": 1,  // 第几笔（1/2/3）
    
    // 🔥 简洁三段论（图表风格）
    "background": "<10-15字>",
    "structure": "<15-20字>",  
    "signal": "<15-20字>",
    
    "entry_price": {current_price},
    "stop_loss": price,
    "stop_k": "<kX点位>",  // 例如："k12高点"
    "take_profit": price,
    "target": "<1R/2R/scalp>",
    
    "position_size": 0.03-0.05,
    "leverage": 15-20,
    "confidence": 0.75-0.95
}}

示例（学习图表）：

例子1（震荡区间）：
{{
    "background": "震荡区间",
    "structure": "区间顶部wedge",
    "signal": "k21十字星突破wedge",
    "stop_k": "k19高点",
    "target": "1R"
}}

例子2（区间突破）：
{{
    "background": "区间向上突破",
    "structure": "突破后回踩k36支撑",
    "signal": "k36十字星+买压",
    "stop_k": "k33低点",
    "target": "2R"
}}

例子3（趋势回调）：
{{
    "background": "多头趋势回调",
    "structure": "回调到OB+20MA",
    "signal": "k15 pinbar拒绝",
    "stop_k": "k15针尖",
    "target": "scalp"
}}

**ICT核心要点（保留）**：
- ✅ OB是机构订单区，回测OB=高概率入场
- ✅ FVG是价格失衡，S级FVG回填=强信号
- ✅ Liquidity Sweep是假突破陷阱，扫荡后反转=金机会
- ✅ Discount Zone做多，Premium Zone做空（趋势中灵活应用）

**决策原则**：
- ✅ 持仓10分钟-2小时（快进快出）
- ✅ 第一笔30%试探，确认后加仓
- ✅ 简洁输出（background/structure/signal各<20字）
- ✅ 止损用K线编号（如"k12高点"）

═══════════════════════════════════════════════════════════════
【🆕 增强分析 - 经典图表形态 + 成交量 + 假突破过滤】
═══════════════════════════════════════════════════════════════
"""
        
        # ===== 🆕 图表形态识别 =====
        if chart_patterns and (chart_patterns.get('bullish_patterns') or chart_patterns.get('bearish_patterns')):
            prompt += f"""
**📊 经典图表形态识别**：
"""
            # 看涨形态
            if chart_patterns.get('bullish_patterns'):
                prompt += f"\n**看涨形态（{len(chart_patterns['bullish_patterns'])}个）**：\n"
                for i, pattern in enumerate(chart_patterns['bullish_patterns'][:2], 1):  # 最多2个
                    prompt += f"""
{i}. **{pattern.pattern_type}** (评级: {pattern.grade}, 置信度: {pattern.confidence:.0%})
   - 方向: {'看涨' if pattern.direction == 'bullish' else '看跌'}
   - 描述: {pattern.description}
   - 入场区间: ${pattern.entry_zone[0]:.2f} - ${pattern.entry_zone[1]:.2f}
   - 目标价位: ${pattern.target_zone[0]:.2f} - ${pattern.target_zone[1]:.2f}
   - 止损位: ${pattern.stop_loss:.2f}
"""
            
            # 看跌形态
            if chart_patterns.get('bearish_patterns'):
                prompt += f"\n**看跌形态（{len(chart_patterns['bearish_patterns'])}个）**：\n"
                for i, pattern in enumerate(chart_patterns['bearish_patterns'][:2], 1):
                    prompt += f"""
{i}. **{pattern.pattern_type}** (评级: {pattern.grade}, 置信度: {pattern.confidence:.0%})
   - 方向: {'看涨' if pattern.direction == 'bullish' else '看跌'}
   - 描述: {pattern.description}
   - 入场区间: ${pattern.entry_zone[0]:.2f} - ${pattern.entry_zone[1]:.2f}
   - 目标价位: ${pattern.target_zone[0]:.2f} - ${pattern.target_zone[1]:.2f}
   - 止损位: ${pattern.stop_loss:.2f}
"""
            
            prompt += f"""
**图表形态理解**：
- A+/A级形态 = 强信号，应给予较高权重
- B级形态 = 中等信号，可参考
- C级形态 = 弱信号，谨慎
- 如果有A+级双底/双顶或头肩顶/底 → 这是非常强的反转信号！
- 三角形/旗形突破 = 延续信号，配合趋势方向
"""
        else:
            prompt += f"\n**📊 经典图表形态识别**: ❌ 未识别到经典形态（无A/B级形态）\n"
        
        # ===== 🆕 成交量分析 =====
        if volume_analysis:
            prompt += f"""
**📊 成交量深度分析**：
- 综合评估: {volume_analysis.get('summary', 'N/A')}

"""
            # 突破确认
            if volume_analysis.get('breakout_confirmed'):
                bc = volume_analysis['breakout_confirmed']
                prompt += f"""**突破成交量确认**：
- {bc.description}
- 强度: {bc.strength:.0%}
- 置信度: {bc.confidence:.0%}
"""
            
            # 量价背离
            if volume_analysis.get('divergences'):
                prompt += f"\n**⚠️ 量价背离检测**：\n"
                for div in volume_analysis['divergences']:
                    prompt += f"- {div.description} (强度{div.strength:.0%})\n"
            
            # 成交量异常
            if volume_analysis.get('anomalies'):
                top_anomalies = sorted(volume_analysis['anomalies'], key=lambda x: x.confidence, reverse=True)[:2]
                prompt += f"\n**成交量异常**：\n"
                for anom in top_anomalies:
                    prompt += f"- {anom.description}\n"
            
            # 买卖压力
            if volume_analysis.get('pressure'):
                pressure = volume_analysis['pressure']
                prompt += f"""
**买卖压力分析**：
- {pressure.get('description', 'N/A')}
- 买压: {pressure.get('buy_strength', 0.5):.0%}
- 卖压: {pressure.get('sell_strength', 0.5):.0%}
- 净压力: {pressure.get('net_pressure', 0):+.2f} (-1到+1)
"""
            
            prompt += f"""
**成交量分析理解**：
- ✅ 真突破 = 突破量>1.5x + 后续量持续 → 可以追
- ❌ 假突破 = 缩量突破(<1.0x) → 避免追单
- ⚠️ 顶背离 = 价格新高但量能下降 → 上涨动能衰竭
- ⚠️ 底背离 = 价格新低但量能下降 → 下跌动能衰竭
- 🔥 高潮量 = 成交量>3x → 往往是反转信号（买/卖盘耗尽）
"""
        else:
            prompt += f"\n**📊 成交量分析**: ⚠️ 数据不足，未执行\n"
        
        # ===== 🆕 假突破过滤 =====
        if breakout_analysis:
            prompt += f"""
**🚨 假突破过滤 - 突破质量分析**：
- {breakout_analysis.description}
- 评级: {breakout_analysis.grade} (A+到F)
- 置信度: {breakout_analysis.confidence:.0%}
- 是否真突破: {'✅ 是' if breakout_analysis.is_valid else '❌ 否'}
- 陷阱检测: {'🚨 检测到 ' + breakout_analysis.trap_type if breakout_analysis.trap_detected else '✅ 无'}

**详细理由**：
"""
            for reason in breakout_analysis.reasons:
                prompt += f"  {reason}\n"
            
            if breakout_analysis.trap_detected:
                prompt += f"""
**⚠️⚠️⚠️ 陷阱警告 ⚠️⚠️⚠️**
检测到{breakout_analysis.trap_type}（{'多头陷阱' if breakout_analysis.trap_type == 'bull_trap' else '空头陷阱'}）！
建议：{'反向做空' if breakout_analysis.reverse_direction == 'short' else '反向做多'}可能是更好的选择
"""
            
            # 多周期确认
            if mtf_confirmation:
                prompt += f"""
**多周期确认**：
- {mtf_confirmation.get('description', 'N/A')}
- 确认周期: {', '.join(mtf_confirmation.get('confirmed_timeframes', []))}
- 确认率: {mtf_confirmation.get('confirmation_rate', 0):.0%}
"""
            
            prompt += f"""
**假突破过滤理解**：
- A+/A级突破 = 高质量，可以追
- B/C级突破 = 中等质量，谨慎追
- D/F级突破 = 假突破警告，避免追单
- 多周期确认率<50% = 弱突破，等待
- 检测到陷阱 = 反向交易机会！
"""
        else:
            prompt += f"\n**🚨 假突破过滤**: ⚪ 未检测到突破，无需过滤\n"
        
        prompt += f"""
═══════════════════════════════════════════════════════════════
【🎯 AI综合决策要求 - 整合所有信息】
═══════════════════════════════════════════════════════════════

**决策流程**：
1. **先看图表形态** - 有无A+/A级形态？（最直观）
2. **再看成交量** - 量价是否配合？有无背离？（验证）
3. **检查突破** - 如果有突破，是真是假？（过滤）
4. **结合SMC** - Order Block, FVG, Sweep（专业）
5. **最后看PA** - Pin Bar, Engulfing（确认）

**核心原则**：
✅ 无量突破 = 假突破 → 避免追单
✅ 检测到陷阱 = 反向机会 → 逆向思维
✅ A+级形态 = 强信号 → 提高权重
✅ 量价背离 = 反转预警 → 谨慎或反向
✅ 多周期确认率<50% = 观望

**权重建议**（基于Rayner Teo + 南瓜图表教学）：
- Price Action: 40% ⬆️（Rayner核心：Pin Bar + Engulfing是主要信号）
- 图表形态: 30% ✅（南瓜核心：双顶双底、头肩顶）
- 成交量验证: 15% ⬇️（量价配合，辅助验证）
- 假突破过滤: 10% ⬇️（防守性指标）
- SMC结构: 5% ⬇️（辅助，不是主导）

**决策原则**：
- ✅ 持仓10分钟-2小时（快进快出）
- ✅ 第一笔30%试探，确认后加仓
- ✅ 简洁输出（background/structure/signal各<20字）
- ✅ 止损用K线编号（如"k12高点"）

现在返回JSON（严格按格式）：
"""
        
        return prompt
    
    # ═════════════════════════════════════════════════════════════
    # 🔥🔥🔥 新框架：情境路由 + 分层过滤决策系统
    # ═════════════════════════════════════════════════════════════
    
    def _identify_dominant_pattern(
        self,
        chart_patterns: Optional[Dict[str, List]],
        layer1: Dict[str, Any],
        layer2: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        🔥🔥🔥 新增：识别主导形态（从大周期到小周期）
        
        Returns:
            {
                'type': '震荡' / '趋势' / '反转' / '无',
                'level': '4h' / '1h' / '15m' / '5m',
                'pattern': pattern对象或None,
                'range': [lower, upper] 或 None,
                'strength': 0-1
            }
        """
        try:
            if not chart_patterns:
                return {'type': '无', 'level': None, 'pattern': None, 'range': None, 'strength': 0}
            
            # 🔥 核心改变：从大周期开始找（1h → 15m → 5m）
            all_patterns = chart_patterns.get('bullish_patterns', []) + chart_patterns.get('bearish_patterns', [])
            
            # 按周期分组
            patterns_by_tf = {'1h': [], '15m': [], '5m': []}
            for p in all_patterns:
                tf = str(getattr(p, 'timeframe', '')).replace('(参考)', '').strip()
                if tf in patterns_by_tf:
                    patterns_by_tf[tf].append(p)
            
            # 从大周期开始寻找主导形态
            for timeframe in ['1h', '15m', '5m']:
                tf_patterns = patterns_by_tf[timeframe]
                if not tf_patterns:
                    continue
                    
                # 找最高质量的形态
                best_pattern = None
                for p in tf_patterns:
                    if p.grade in ['A+', 'A']:
                        if best_pattern is None or p.confidence > best_pattern.confidence:
                            best_pattern = p
                
                if best_pattern:
                    # 判断形态类型
                    pattern_type = best_pattern.pattern_type.lower()
                    
                    # 震荡形态：矩形、三角形（非突破）、楔形（整理）
                    if any(x in pattern_type for x in ['rectangle', '矩形', 'triangle_consolidation', '整理三角形']):
                        pattern_range = None
                        if hasattr(best_pattern, 'resistance_zone') and hasattr(best_pattern, 'support_zone'):
                            pattern_range = [best_pattern.support_zone[0], best_pattern.resistance_zone[0]]
                        
                        logger.info(f"📊 识别到{timeframe}主导震荡形态：{best_pattern.pattern_type}")
                        return {
                            'type': '震荡',
                            'level': timeframe,
                            'pattern': best_pattern,
                            'range': pattern_range,
                            'strength': best_pattern.confidence
                        }
                    
                    # 反转形态：双顶/底、头肩、V型
                    elif any(x in pattern_type for x in ['double_top', 'double_bottom', '双顶', '双底', 'head_shoulder', 'v_']):
                        logger.info(f"🔄 识别到{timeframe}主导反转形态：{best_pattern.pattern_type}")
                        return {
                            'type': '反转',
                            'level': timeframe,
                            'pattern': best_pattern,
                            'range': None,
                            'strength': best_pattern.confidence
                        }
                    
                    # 趋势形态：通道、旗形、上升/下降三角形（突破型）
                    elif any(x in pattern_type for x in ['channel', 'flag', 'ascending_triangle', 'descending_triangle', '上升三角形', '下降三角形']):
                        logger.info(f"📈 识别到{timeframe}主导趋势形态：{best_pattern.pattern_type}")
                        return {
                            'type': '趋势',
                            'level': timeframe,
                            'pattern': best_pattern,
                            'range': None,
                            'strength': best_pattern.confidence
                        }
            
            # 如果没有明确形态，根据趋势判断
            trend_clarity = layer1.get('trend_clarity', 0)
            if trend_clarity > 0.7:
                return {'type': '趋势', 'level': '4h/1h', 'pattern': None, 'range': None, 'strength': trend_clarity}
            elif trend_clarity < 0.3:
                # 可能是震荡
                zone_strength = layer2.get('premium_discount', {}).get('zone_strength', 0)
                if zone_strength > 0.5:
                    return {'type': '震荡', 'level': '15m', 'pattern': None, 'range': None, 'strength': zone_strength}
            
            return {'type': '无', 'level': None, 'pattern': None, 'range': None, 'strength': 0}
            
        except Exception as e:
            logger.error(f"❌ 主导形态识别失败: {e}")
            return {'type': '无', 'level': None, 'pattern': None, 'range': None, 'strength': 0}
    
    def _identify_market_regime(
        self,
        layer1: Dict[str, Any],
        layer2: Dict[str, Any],
        chart_patterns: Optional[Dict[str, List]],
        indicators: Dict[str, Any],
        symbol: str = None,  # 新增：用于日志和转换检测
        market_data: Dict[str, Any] = None  # 新增：用于转换检测
    ) -> str:
        """
        识别市场情境（AI优先架构）
        
        🔥🔥🔥 新架构：AI是决策者，量化指标是验证工具
        
        流程：
        1. AI综合分析 → 推荐策略
        2. 根据AI推荐路由到对应子策略
        3. 子策略内部进行量化验证
        
        Returns:
            'PATTERN_DOMINANT' / 'TREND_FOLLOWING' / 'PATTERN_BREAKOUT' / 'RANGE_TRADING'
        """
        try:
            # ════════════════════════════════════════════════════════════
            # 🔥🔥🔥 阶段0：AI综合分析（最高优先级）
            # ════════════════════════════════════════════════════════════
            
            ai_market_phase = layer1.get('ai_market_phase')
            ai_recommended_strategy = layer1.get('recommended_strategy')  # 🔥 AI推荐的策略
            ai_strategy_confidence = layer1.get('strategy_confidence', 0)
            ai_strategy_reasoning = layer1.get('strategy_reasoning', '')
            
            # 🔥🔥🔥 新增：如果layer1没有AI推荐，用完整信息重新调用AI
            if not ai_recommended_strategy and symbol and market_data:
                logger.info(f"📊 Layer1无AI推荐，使用完整信息调用AI分析...")
                
                try:
                    # 获取区间信息（静默获取，不输出日志）
                    range_info = None
                    try:
                        # 静默获取区间信息（不输出日志）
                        range_info = self._get_range_position(symbol, market_data, silent=True)
                    except Exception as e:
                        logger.debug(f"获取区间信息失败: {e}")
                    
                    # 准备AI分析器
                    from src.short_term_strategy import ShortTermStrategy
                    if ShortTermStrategy._ai_trend_analyzer and ShortTermStrategy._ai_trend_enabled:
                        # 获取K线数据
                        multi_tf = market_data.get('multi_timeframe', {})
                        klines_5m = multi_tf.get('5m', [])
                        klines_15m = multi_tf.get('15m', [])
                        klines_1h = multi_tf.get('1h', [])
                        klines_4h = multi_tf.get('4h', [])
                        klines_1d = multi_tf.get('1d', [])  # 🔥 新增：日线数据
                        current_price = float(market_data.get('price', {}).get('current', 0))
                        
                        # 🔥 用完整信息调用AI
                        enhanced_ai_result = ShortTermStrategy._ai_trend_analyzer.analyze_trend(
                            symbol=symbol,
                            klines_5m=klines_5m,
                            klines_15m=klines_15m,
                            klines_1h=klines_1h,
                            klines_4h=klines_4h,
                            current_price=current_price,
                            indicators=indicators,
                            range_info=range_info,  # 🔥 传入区间信息
                            chart_patterns=chart_patterns,  # 🔥 传入形态信息
                            volume_analysis=None,  # 成交量分析在后面，暂时不传
                            klines_1d=klines_1d  # 🔥 新增：传递日线数据
                        )
                        
                        if enhanced_ai_result:
                            # 使用增强AI结果
                            ai_recommended_strategy = enhanced_ai_result.get('recommended_strategy')
                            ai_strategy_confidence = enhanced_ai_result.get('strategy_confidence', 0)
                            ai_strategy_reasoning = enhanced_ai_result.get('strategy_reasoning', '')
                            ai_market_phase = enhanced_ai_result.get('market_phase')
                            
                            logger.info(f"✅ 增强AI分析完成：{ai_recommended_strategy}（{ai_strategy_confidence:.0%}）")
                            
                            # 更新layer1（供后续使用）
                            layer1['recommended_strategy'] = ai_recommended_strategy
                            layer1['strategy_confidence'] = ai_strategy_confidence
                            layer1['strategy_reasoning'] = ai_strategy_reasoning
                            layer1['key_observations'] = enhanced_ai_result.get('key_observations', [])
                            layer1['alternative_strategy'] = enhanced_ai_result.get('alternative_strategy')
                            layer1['alternative_confidence'] = enhanced_ai_result.get('alternative_confidence', 0)
                
                except Exception as e:
                    logger.warning(f"⚠️ 增强AI分析失败: {e}，继续使用传统逻辑")
            
            if ai_recommended_strategy:
                logger.info(f"🤖 AI推荐策略：{ai_recommended_strategy}（置信度{ai_strategy_confidence:.0%}）")
                logger.info(f"   推理：{ai_strategy_reasoning[:100]}...")
                
                # 🔥 根据AI推荐直接路由
                # 策略映射：AI输出 → 系统路线
                strategy_mapping = {
                    'TREND_FOLLOWING': 'TREND_FOLLOWING',
                    'RANGE_TRADING': 'RANGE_TRADING',
                    'PATTERN_BREAKOUT': 'PATTERN_BREAKOUT',
                    'HOLD': 'TREND_FOLLOWING'  # HOLD也走趋势跟随，但会返回hold
                }
                
                mapped_strategy = strategy_mapping.get(ai_recommended_strategy)
                
                if mapped_strategy:
                    logger.info(f"✅ 采用AI推荐：{ai_recommended_strategy} → {mapped_strategy}")
                    
                    # 🔥 新增：AI增强子策略处理
                    sub_strategy = enhanced_ai_result.get('sub_strategy', '')
                    range_rec = enhanced_ai_result.get('range_recommendation', {})
                    trade_setup = enhanced_ai_result.get('trade_setup', {})
                    
                    # 存储AI推荐信息供子策略使用（增强版）
                    self.ai_recommendation = {
                        'strategy': ai_recommended_strategy,
                        'sub_strategy': sub_strategy,
                        'confidence': ai_strategy_confidence,
                        'reasoning': ai_strategy_reasoning,
                        'alternative': layer1.get('alternative_strategy'),
                        'alternative_confidence': layer1.get('alternative_confidence', 0),
                        'key_observations': layer1.get('key_observations', []),
                        # 🔥 区间建议
                        'range_recommendation': range_rec,
                        # 🔥 交易设置
                        'trade_setup': trade_setup
                    }
                    
                    # 🔥🔥 应用AI增强策略细化
                    try:
                        enhanced_decision = self._apply_ai_enhanced_strategy(
                            symbol=symbol,
                            ai_result=enhanced_ai_result,
                            market_data=market_data,
                            mapped_strategy=mapped_strategy
                        )
                        
                        if enhanced_decision:
                            # AI建议观望或需要等待
                            if enhanced_decision.get('action') == 'HOLD':
                                logger.info(f"⚪ {symbol} - AI细化判断：{enhanced_decision.get('reason', '暂不入场')}")
                                # 不返回策略，继续后续判断（可能有其他机会）
                            # AI确认可以继续
                            else:
                                logger.info(f"✅ {symbol} - AI细化确认：{enhanced_decision.get('reason', '可以入场')}")
                                # 记录增强信息供后续使用
                                self.ai_enhanced_info = enhanced_decision
                    
                    except Exception as e:
                        logger.warning(f"⚠️ AI增强策略应用失败: {e}，继续使用基础AI推荐")
                    
                    return mapped_strategy
                else:
                    logger.warning(f"⚠️ AI推荐的策略{ai_recommended_strategy}无法映射，使用传统逻辑")
            
            # ════════════════════════════════════════════════════════════
            # 如果AI未推荐策略，使用传统量化逻辑（向后兼容）
            # ════════════════════════════════════════════════════════════
            logger.info(f"📊 AI未推荐策略，使用传统量化逻辑")
            
            # 🔥🔥🔥 阶段0.5：区间突破检测（量化逻辑）
            # 参照 range_to_trend_transition_complete_flow.md
            # "场景1：震荡突破→趋势（高价值！）"
            
            if symbol and market_data:
                # 获取完整的区间信息（V3.0多级区间）
                try:
                    range_info = self._get_range_position(symbol, market_data)
                except Exception as e:
                    logger.warning(f"⚠️ 获取区间信息失败: {e}")
                    range_info = None
                
                if range_info and isinstance(range_info, dict):
                    # 🚨🚨🚨 最高优先级：检查区间是否已失效
                    if range_info.get('range_invalidated'):
                        logger.warning(f"🚨 {symbol} - 区间已完全失效，强制进入趋势跟随模式")
                        
                        # 检查是否有新区间形成
                        if range_info.get('new_range_forming'):
                            multi_tf = market_data.get('multi_timeframe', {})
                            klines_15m = multi_tf.get('15m', [])
                            
                            new_range = self._validate_new_range_formation(
                                klines=klines_15m,
                                old_range=range_info,
                                breakout_direction=range_info.get('breakout_direction')
                            )
                            
                            if new_range and new_range.get('formation_confirmed'):
                                logger.info(f"✅ {symbol} - 新区间已形成，可以进行区间交易")
                                # 更新range_info为新区间，后续可以用
                                # 但这次先继续观察，确保新区间稳定
                                logger.info(f"⏳ {symbol} - 新区间形成初期，继续趋势跟随")
                                return 'TREND_FOLLOWING'
                            else:
                                logger.info(f"⏳ {symbol} - 新区间尚未形成，保持趋势跟随")
                                return 'TREND_FOLLOWING'
                        else:
                            logger.info(f"📈 {symbol} - 区间失效，进入趋势跟随")
                            return 'TREND_FOLLOWING'
                    
                    # 🚨 先检查突破（比共振优先级更高）
                    if range_info.get('breakout_detected'):
                        direction = range_info.get('breakout_direction')
                        validity_score = range_info.get('validity_score', 50)
                        
                        # 高有效性区间的突破更可靠
                        if validity_score >= 70:
                            logger.warning(f"🚀 {symbol} - 【阶段0.5】高有效性区间({validity_score:.0f}分)突破{direction}！")
                        else:
                            logger.warning(f"🚨 {symbol} - 【阶段0.5】检测到{direction}突破（有效性{validity_score:.0f}分）")
                        
                        # 从transition_detector获取确认（如果存在）
                        if hasattr(self, 'transition_detector') and self.transition_detector:
                            try:
                                transition_result = self.transition_detector.detect_transition(
                                    symbol=symbol,
                                    market_data=market_data,
                                    premium_discount=layer2.get('premium_discount', {})
                                )
                                
                                if transition_result and transition_result.get('range_breakout'):
                                    breakout = transition_result['range_breakout']
                                    
                                    # 高质量突破（分数>70）→ 直接进入PATTERN_BREAKOUT
                                    if breakout.get('confirmation_score', 0) >= 70:
                                        logger.info(f"🚀 {symbol} - 高质量突破确认(分数{breakout['confirmation_score']:.0f}) → PATTERN_BREAKOUT")
                                        
                                        # 记录突破信息作为dominant_pattern
                                        range_bounds = None
                                        if 'range_low' in range_info and 'range_high' in range_info:
                                            range_bounds = [range_info['range_low'], range_info['range_high']]
                                        
                                        self.dominant_pattern = {
                                            'type': '突破',
                                            'level': range_info.get('timeframe', '1h'),
                                            'pattern': None,
                                            'range': range_bounds,
                                            'strength': breakout['confirmation_score'] / 100.0,
                                            'breakout_type': direction,
                                            'breakout_confirmed': True
                                        }
                                        
                                        return 'PATTERN_BREAKOUT'
                                    
                                    # 中等质量突破（分数40-70）→ 需要进一步验证
                                    elif breakout.get('confirmation_score', 0) >= 40:
                                        logger.info(f"📊 {symbol} - 中等质量突破(分数{breakout['confirmation_score']:.0f})，继续常规判断...")
                                    else:
                                        logger.info(f"⚠️ {symbol} - 低质量突破(分数{breakout['confirmation_score']:.0f})，忽略")
                            except Exception as e:
                                logger.debug(f"transition_detector检测失败: {e}")
                        
                        # 没有transition_detector或检测失败，使用简单逻辑
                        else:
                            # 检查成交量（必须放大）
                            volume_ratio = indicators.get('volume_ratio', 1.0)
                            if volume_ratio >= 1.5:
                                logger.info(f"📈 {symbol} - 突破伴随放量({volume_ratio:.1f}x) → PATTERN_BREAKOUT")
                                
                                range_bounds = None
                                if 'range_low' in range_info and 'range_high' in range_info:
                                    range_bounds = [range_info['range_low'], range_info['range_high']]
                                
                                self.dominant_pattern = {
                                    'type': '突破',
                                    'level': range_info.get('timeframe', '1h'),
                                    'pattern': None,
                                    'range': range_bounds,
                                    'strength': 0.7,
                                    'breakout_type': direction,
                                    'breakout_confirmed': True
                                }
                                return 'PATTERN_BREAKOUT'
                    
                    # 🎯 然后检查多级区间共振（在突破检测之后）
                    multi_level = range_info.get('multi_level', {})
                    if multi_level.get('resonance'):
                        resonance_strength = multi_level.get('resonance_strength', 0)
                        major_range = multi_level.get('major')
                        minor_range = multi_level.get('minor')
                        
                        if resonance_strength >= 0.3:  # 强共振
                            # 🔥🔥🔥 新增：验证触碰对称性（防止将趋势误判为震荡）
                            touch_ratio = self._calculate_touch_symmetry(major_range) if major_range else 1.0
                            
                            if touch_ratio < 0.3 or touch_ratio > 3.0:
                                logger.warning(f"⚠️ {symbol} - 触碰不对称(比例{touch_ratio:.2f})，这是趋势而非震荡")
                                logger.info(f"   大区间触碰：高{major_range.get('touches', {}).get('high', 0)}次 / 低{major_range.get('touches', {}).get('low', 0)}次")
                                # 不返回RANGE_TRADING，继续后续判断
                            elif not major_range.get('is_symmetric', True):
                                logger.warning(f"⚠️ {symbol} - 区间触碰不对称，跳过共振交易")
                                # 不返回RANGE_TRADING，继续后续判断
                            # 判断共振方向
                            # 🔥🔥 修复Bug 5：只在区间内才触发共振，确保major和minor都在0-100范围内
                            elif major_range and 'position' in major_range and 75 <= major_range['position'] <= 100:
                                # 🔥 同时检查minor_range也在合理范围内（70-100%为顶部共振）
                                if minor_range and 'position' in minor_range and 70 <= minor_range['position'] <= 100:
                                    logger.warning(f"🔥🔥 {symbol} - 【多级共振】大区间{major_range['position']:.0f}%，小区间{minor_range['position']:.0f}% → 强烈做空信号！")
                                    
                                    # 安全地构建range数据
                                    range_data = {}
                                    if 'range_low' in major_range and 'range_high' in major_range:
                                        range_data['major'] = [major_range['range_low'], major_range['range_high']]
                                    if minor_range and 'range_low' in minor_range and 'range_high' in minor_range:
                                        range_data['minor'] = [minor_range['range_low'], minor_range['range_high']]
                                    
                                    self.dominant_pattern = {
                                        'type': '共振',
                                        'level': 'multi',
                                        'pattern': None,
                                        'range': range_data,
                                        'strength': resonance_strength,
                                        'direction': 'short'
                                    }
                                    # 直接进入区间交易，但置信度更高
                                    return 'RANGE_TRADING'
                                
                            elif major_range and 'position' in major_range and 0 <= major_range['position'] <= 25:
                                # 🔥 同时检查minor_range也在合理范围内（0-30%为底部共振）
                                if minor_range and 'position' in minor_range and 0 <= minor_range['position'] <= 30:
                                    logger.warning(f"🔥🔥 {symbol} - 【多级共振】大区间{major_range['position']:.0f}%，小区间{minor_range['position']:.0f}% → 强烈做多信号！")
                                    
                                    # 安全地构建range数据
                                    range_data = {}
                                    if 'range_low' in major_range and 'range_high' in major_range:
                                        range_data['major'] = [major_range['range_low'], major_range['range_high']]
                                    if minor_range and 'range_low' in minor_range and 'range_high' in minor_range:
                                        range_data['minor'] = [minor_range['range_low'], minor_range['range_high']]
                                    
                                    self.dominant_pattern = {
                                        'type': '共振',
                                        'level': 'multi',
                                        'pattern': None,
                                        'range': range_data,
                                        'strength': resonance_strength,
                                        'direction': 'long'
                                    }
                                    return 'RANGE_TRADING'
                    
                    
                    # 区间无效（太宽或没有触碰）
                    elif not range_info.get('is_valid'):
                        logger.info(f"📊 {symbol} - 区间无效（宽度{range_info.get('range_width_pct', 0):.1f}%），可能已进入趋势")
                        # 不返回，让后续逻辑判断
            
            # 🔥🔥🔥 Step 0: 优先使用AI的市场阶段判断（原有逻辑）
            ai_market_phase = layer1.get('ai_market_phase')
            ai_is_ranging = layer1.get('ai_is_ranging', False)
            
            if ai_market_phase:
                logger.info(f"🤖 使用AI市场阶段判断：{ai_market_phase}")
                
                # 计算统一位置（用于判断是否在边界）
                multi_tf_klines = market_data.get('multi_timeframe', {}) if market_data else {}
                unified_position = self._calculate_unified_position(
                    symbol=symbol or 'UNKNOWN',
                    multi_tf_klines=multi_tf_klines,
                    layer2_premium_discount=layer2.get('premium_discount', {}),
                    current_price=float(market_data.get('price', {}).get('current', 0)) if market_data else 0
                )
                unified_pos = unified_position.get('weighted', 0.5)
                
                # AI识别为盘整状态
                if "CONSOLIDATION" in ai_market_phase or ai_is_ranging:
                    logger.info(f"📦 AI识别为盘整状态，检查具体情况...")
                    
                    # 1. 优先检查价格位置（极端区域判断）
                    if unified_pos >= 0.75 or unified_pos <= 0.25:
                        logger.info(f"📍 在极端区域({unified_pos:.1%})，检查是否有高质量形态...")
                        
                        # 1.1 极端区域 + 高质量形态 → PATTERN_DOMINANT
                        if chart_patterns:
                            all_patterns = chart_patterns.get('bullish_patterns', []) + chart_patterns.get('bearish_patterns', [])
                            for pattern in all_patterns:
                                if hasattr(pattern, 'grade') and pattern.grade in ['A+', 'A']:
                                    # 检查形态方向是否与位置匹配
                                    pattern_type = getattr(pattern, 'pattern_type', '').lower()
                                    is_bearish_pattern = any(x in pattern_type for x in ['rising_wedge', 'double_top', 'head_shoulders'])
                                    is_bullish_pattern = any(x in pattern_type for x in ['falling_wedge', 'double_bottom', 'inverse_head'])
                                    
                                    # Premium区域(>75%)应该有看跌形态，Discount区域(<25%)应该有看涨形态
                                    position_match = (unified_pos >= 0.75 and is_bearish_pattern) or (unified_pos <= 0.25 and is_bullish_pattern)
                                    
                                    if position_match:
                                        # 检查是否已突破
                                        if hasattr(pattern, 'breakout_detected') and pattern.breakout_detected:
                                            logger.info(f"🎯 极端区域({unified_pos:.1%}) + {pattern.grade}级突破形态 → PATTERN_DOMINANT")
                                            self.dominant_pattern = {
                                                'type': '形态主导',
                                                'level': str(getattr(pattern, 'timeframe', '5m')),
                                                'pattern': pattern,
                                                'strength': 0.9  # 极端位置+形态，强度更高
                                            }
                                            return 'PATTERN_DOMINANT'
                                        # 反转形态（wedge, double_top/bottom）在极端位置可以直接交易
                                        elif pattern.pattern_type in ['rising_wedge', 'falling_wedge', 'double_top', 'double_bottom']:
                                            logger.info(f"🎯 极端区域({unified_pos:.1%}) + {pattern.grade}级反转形态 → PATTERN_DOMINANT")
                                            self.dominant_pattern = {
                                                'type': '形态主导',
                                                'level': str(getattr(pattern, 'timeframe', '5m')),
                                                'pattern': pattern,
                                                'strength': 0.85
                                            }
                                            return 'PATTERN_DOMINANT'
                                    else:
                                        logger.info(f"⚠️ 形态方向与位置不匹配：{unified_pos:.1%}位置出现{pattern.pattern_type}")
                        
                        # 1.2 极端区域但没有合适的高质量形态 → RANGE_TRADING
                        logger.info(f"📦 极端区域({unified_pos:.1%})但无匹配的高质量形态 → RANGE_TRADING")
                        self.dominant_pattern = {'type': '震荡', 'level': 'boundary', 'pattern': None, 'range': None, 'strength': 0.6}
                        return 'RANGE_TRADING'
                    
                    # 2. 中间位置（25% < pos < 75%）的处理
                    else:
                        logger.info(f"📍 在中间位置({unified_pos:.1%})...")
                        
                        # 即使有高质量形态，中间位置也不走PATTERN_DOMINANT
                        if chart_patterns:
                            all_patterns = chart_patterns.get('bullish_patterns', []) + chart_patterns.get('bearish_patterns', [])
                            high_quality_patterns = [p for p in all_patterns if hasattr(p, 'grade') and p.grade in ['A+', 'A']]
                            if high_quality_patterns:
                                logger.info(f"⚠️ 中间位置发现{len(high_quality_patterns)}个高质量形态，但需要等待极端位置")
                        
                        # 中间位置默认等待或区间交易
                        logger.info(f"📦 中间位置({unified_pos:.1%}) → RANGE_TRADING（等待极端位置）")
                        self.dominant_pattern = {'type': '震荡', 'level': 'middle', 'pattern': None, 'range': None, 'strength': 0.4}
                        return 'RANGE_TRADING'
                
                # AI识别为强趋势
                elif "STRONG_UPTREND" in ai_market_phase or "STRONG_DOWNTREND" in ai_market_phase:
                    logger.info(f"📈 AI识别为强趋势 → TREND_FOLLOWING")
                    self.dominant_pattern = {'type': '趋势', 'level': '4h/1h', 'pattern': None, 'range': None, 'strength': 0.8}
                    return 'TREND_FOLLOWING'
                
                # AI识别为弱趋势
                elif "WEAK_UPTREND" in ai_market_phase or "WEAK_DOWNTREND" in ai_market_phase:
                    # 弱趋势时也要考虑价格位置
                    if unified_pos >= 0.75 or unified_pos <= 0.25:
                        # 极端位置的弱趋势，优先看形态
                        if chart_patterns:
                            all_patterns = chart_patterns.get('bullish_patterns', []) + chart_patterns.get('bearish_patterns', [])
                            for pattern in all_patterns:
                                if hasattr(pattern, 'grade') and pattern.grade in ['A+', 'A']:
                                    pattern_type = getattr(pattern, 'pattern_type', '').lower()
                                    is_reversal = any(x in pattern_type for x in [
                                        'double_top', 'double_bottom', 'head_shoulders', 
                                        'inverse_head_shoulders', 'rising_wedge', 'falling_wedge'
                                    ])
                                    
                                    # 检查形态方向是否与位置匹配
                                    is_bearish_pattern = any(x in pattern_type for x in ['rising_wedge', 'double_top', 'head_shoulders'])
                                    is_bullish_pattern = any(x in pattern_type for x in ['falling_wedge', 'double_bottom', 'inverse_head'])
                                    position_match = (unified_pos >= 0.75 and is_bearish_pattern) or (unified_pos <= 0.25 and is_bullish_pattern)
                                    
                                    if is_reversal and position_match:
                                        # 极端位置的反转形态，可以交易
                                        logger.info(f"🎯 弱趋势+极端位置({unified_pos:.1%})+{pattern.grade}级反转形态 → PATTERN_DOMINANT")
                                        self.dominant_pattern = {
                                            'type': '形态主导',
                                            'level': str(getattr(pattern, 'timeframe', '5m')),
                                            'pattern': pattern,
                                            'strength': 0.75
                                        }
                                        return 'PATTERN_DOMINANT'
                                    elif not is_reversal:
                                        # 延续形态在极端位置要谨慎
                                        logger.warning(f"⚠️ 极端位置({unified_pos:.1%})的延续形态，继续趋势跟随")
                        
                        # 极端位置的弱趋势，没有形态就区间交易
                        logger.info(f"📈 弱趋势+极端位置({unified_pos:.1%}) → RANGE_TRADING")
                        self.dominant_pattern = {'type': '震荡', 'level': 'boundary', 'pattern': None, 'range': None, 'strength': 0.5}
                        return 'RANGE_TRADING'
                    else:
                        # 中间位置的弱趋势，继续趋势跟随
                        logger.info(f"📈 弱趋势+中间位置({unified_pos:.1%}) → TREND_FOLLOWING")
                        self.dominant_pattern = {'type': '趋势', 'level': '4h/1h', 'pattern': None, 'range': None, 'strength': 0.6}
                        return 'TREND_FOLLOWING'
                
                # AI识别为纯震荡
                elif "RANGE_BOUND" in ai_market_phase:
                    logger.info(f"📦 AI识别为区间震荡 → RANGE_TRADING")
                    self.dominant_pattern = {'type': '震荡', 'level': 'range', 'pattern': None, 'range': None, 'strength': 0.7}
                    return 'RANGE_TRADING'
                
                # AI识别为反转
                elif "REVERSAL" in ai_market_phase:
                    logger.info(f"🔄 AI识别为反转，检查形态确认...")
                    # 反转需要形态确认
                    if chart_patterns:
                        all_patterns = chart_patterns.get('bullish_patterns', []) + chart_patterns.get('bearish_patterns', [])
                        for pattern in all_patterns:
                            if hasattr(pattern, 'grade') and pattern.grade in ['A+', 'A', 'B']:
                                if pattern.pattern_type in ['double_top', 'double_bottom', 'head_shoulders', 'rising_wedge', 'falling_wedge']:
                                    logger.info(f"🔄 反转形态确认 → PATTERN_DOMINANT")
                                    self.dominant_pattern = {
                                        'type': '反转',
                                        'level': str(getattr(pattern, 'timeframe', '5m')),
                                        'pattern': pattern,
                                        'strength': 0.8
                                    }
                                    return 'PATTERN_DOMINANT'
                    
                    # 无形态确认，按趋势处理
                    logger.info(f"🔄 反转待确认 → TREND_FOLLOWING")
                    return 'TREND_FOLLOWING'
            
            # 🔥🔥🔥 Step 1: 先检查是否有高质量形态（新增：形态最优先）
            if chart_patterns:
                all_patterns = chart_patterns.get('bullish_patterns', []) + chart_patterns.get('bearish_patterns', [])
                
                # 检查A级以上的DB/DT/Wedge形态
                for pattern in all_patterns:
                    if hasattr(pattern, 'grade') and hasattr(pattern, 'pattern_type'):
                        # DB/DT形态直接交易
                        if pattern.grade in ['A+', 'A'] and pattern.pattern_type in ['double_bottom', 'double_top']:
                            logger.info(f"🎯 检测到{pattern.grade}级{pattern.pattern_type}形态 → PATTERN_DOMINANT模式")
                            self.dominant_pattern = {
                                'type': '形态主导',
                                'level': str(getattr(pattern, 'timeframe', '5m')),
                                'pattern': pattern,
                                'strength': 0.8
                            }
                            return 'PATTERN_DOMINANT'
                        # Wedge形态也直接交易
                        elif pattern.grade in ['A+', 'A', 'B'] and 'wedge' in pattern.pattern_type.lower():
                            logger.info(f"🎯 检测到{pattern.grade}级{pattern.pattern_type}形态 → PATTERN_DOMINANT模式")
                            self.dominant_pattern = {
                                'type': '形态主导',
                                'level': str(getattr(pattern, 'timeframe', '5m')),
                                'pattern': pattern,
                                'strength': 0.7
                            }
                            return 'PATTERN_DOMINANT'
            
            # 🔥🔥🔥 Step 2: 原有的主导形态识别（降级为第二步）
            dominant_pattern = self._identify_dominant_pattern(chart_patterns, layer1, layer2)
            
            # 🔥🔥🔥 Step 3: 根据主导形态选择路线
            if dominant_pattern['type'] == '震荡':
                # 震荡形态主导 → 区间交易
                logger.info(f"📦 主导形态是{dominant_pattern['level']}震荡 → RANGE_TRADING模式")
                # 存储主导形态信息（后续使用）
                self.dominant_pattern = dominant_pattern
                return 'RANGE_TRADING'
                
            elif dominant_pattern['type'] == '反转':
                # 反转形态需要确认
                logger.info(f"🔄 主导形态是{dominant_pattern['level']}反转 → 需要突破确认")
                
                # 🔥🔥🔥 新增：使用转换检测器检查反转形态是否突破
                pattern = dominant_pattern.get('pattern')
                if pattern:
                    breakout_check = self.transition_detector.detect_reversal_pattern_breakout(
                        symbol=symbol,
                        pattern=pattern,
                        current_price=float(market_data.get('price', {}).get('current', 0)),
                        market_data=market_data
                    )
                    
                    if breakout_check['breakout_confirmed'] and breakout_check['entry_signal']:
                        logger.info(f"✅ 反转形态突破确认：{breakout_check['reason']}")
                        self.dominant_pattern = dominant_pattern
                        # 记录突破信息供后续使用
                        self.dominant_pattern['breakout_info'] = breakout_check
                        return 'PATTERN_BREAKOUT'
                    elif breakout_check['breakout_confirmed'] and not breakout_check['entry_signal']:
                        logger.info(f"⚠️ 反转形态试探性突破，建议等待确认")
                
                # 检查形态自带的突破标记（向后兼容）
                if dominant_pattern['pattern'] and hasattr(dominant_pattern['pattern'], 'breakout_detected'):
                    if dominant_pattern['pattern'].breakout_detected:
                        self.dominant_pattern = dominant_pattern
                        return 'PATTERN_BREAKOUT'
                
                # 未突破，等待
                logger.info(f"⏳ 反转形态待确认，暂时按趋势处理")
                self.dominant_pattern = dominant_pattern
                return 'TREND_FOLLOWING'
                
            elif dominant_pattern['type'] == '趋势':
                # 趋势形态主导，但需要验证趋势清晰度
                trend_clarity = layer1.get('trend_clarity', 0)
                
                # 🔥🔥🔥 检查趋势清晰度是否足够
                if trend_clarity < 0.30:  # 趋势清晰度太低
                    # 🔥 如果是15m或更小周期的趋势形态（如上升/下降三角形），给予更多信任
                    pattern_names = []
                    if dominant_pattern.get('pattern'):
                        pattern_names.append(dominant_pattern['pattern'].pattern_type)
                    
                    # 检查是否为明确的趋势形态
                    is_clear_trend_pattern = any(name in str(pattern_names) for name in ['triangle', 'flag', 'channel', 'wedge'])
                    
                    if dominant_pattern['level'] in ['5m', '15m'] and is_clear_trend_pattern:
                        # 短周期趋势形态，即使大周期趋势不清晰也可以相信
                        logger.info(f"📈 {dominant_pattern['level']}趋势形态({pattern_names})有效，虽然大周期趋势清晰度低({trend_clarity:.0%})但仍按趋势处理")
                        self.dominant_pattern = dominant_pattern
                        return 'TREND_FOLLOWING'
                    
                    # 大周期趋势形态但清晰度低，需要进一步判断
                    logger.warning(f"⚠️ 虽然有{dominant_pattern['level']}趋势形态，但趋势清晰度仅{trend_clarity:.0%}")
                    
                    # 检查layer2是否明确指出震荡
                    smc_notes = layer2.get('ai_suggestion', {}).get('notes', '').lower()
                    if '震荡' in smc_notes or 'ranging' in smc_notes or '区间' in smc_notes:
                        logger.info(f"📦 15m SMC明确指出震荡状态 → RANGE_TRADING模式")
                        self.dominant_pattern = {'type': '震荡', 'level': '15m', 'pattern': None, 'range': None, 'strength': 0.5}
                        return 'RANGE_TRADING'
                    
                    # 检查Premium/Discount极端位置
                    premium_discount = layer2.get('premium_discount', {})
                    current_position = premium_discount.get('current_position', 0.5)
                    
                    # 🔥 提高阈值：只有极端位置（>85%或<15%）才考虑为震荡
                    if current_position > 0.85 or current_position < 0.15:
                        logger.info(f"📦 Premium/Discount极端位置({current_position*100:.0f}%)，可能是震荡 → RANGE_TRADING模式")
                        self.dominant_pattern = {'type': '震荡', 'level': 'P/D', 'pattern': None, 'range': None, 'strength': 0.5}
                        return 'RANGE_TRADING'
                    
                    # 如果都不满足，默认为震荡（因为趋势不清晰）
                    logger.info(f"📦 趋势清晰度太低，保守处理 → RANGE_TRADING模式")
                    self.dominant_pattern = {'type': '震荡', 'level': 'unclear', 'pattern': None, 'range': None, 'strength': 0.3}
                    return 'RANGE_TRADING'
                
                # 趋势清晰度足够，确认为趋势
                logger.info(f"📈 主导形态是{dominant_pattern['level']}趋势（清晰度{trend_clarity:.0%}） → TREND_FOLLOWING模式")
                self.dominant_pattern = dominant_pattern
                return 'TREND_FOLLOWING'
            
            # 🔥 Step 3: 没有主导形态时，看是否有小周期突破（但要验证）
            if chart_patterns:
                all_patterns = chart_patterns.get('bullish_patterns', []) + chart_patterns.get('bearish_patterns', [])
                
                # 只有在没有大周期震荡约束时，才考虑小周期突破
                for pattern in all_patterns:
                    tf = str(getattr(pattern, 'timeframe', ''))
                    # 小周期高质量突破形态
                    if pattern.grade in ['A+', 'A'] and '5m' in tf:
                        # 检查是否在大周期支撑阻力位附近（真突破的特征）
                        if self._is_pattern_at_key_level(pattern, layer2):
                            logger.info(f"✅ 检测到5m {pattern.grade}级突破在关键位置 → PATTERN_BREAKOUT模式")
                            return 'PATTERN_BREAKOUT'
            
            # Step 4: 如果仍无明确情境，使用改进逻辑
            trend_clarity = layer1.get('trend_clarity', 0)
            adx = indicators.get('ADX', indicators.get('adx', 0))
            change_4h = abs(layer1.get('4h_change_pct', 0))
            change_1h = abs(layer1.get('1h_change_pct', 0))
            
            # 🔥🔥🔥 优先检查是否适合震荡交易（不再过度依赖趋势清晰度）
            # 检查layer2的SMC判断
            smc_notes = layer2.get('ai_suggestion', {}).get('notes', '').lower()
            premium_discount = layer2.get('premium_discount', {})
            current_position = premium_discount.get('current_position', 0.5)
            zone_strength = premium_discount.get('zone_strength', 0)
            
            # 🔥 新增：增强的趋势疲劳检测
            trend_direction_4h = layer1.get('4h_direction', 0)
            trend_direction_1h = layer1.get('1h_direction', 0)
            trend_strength_4h = abs(layer1.get('4h_strength', 0))
            trend_strength_1h = abs(layer1.get('1h_strength', 0))
            change_1h = abs(layer1.get('1h_change_pct', 0))
            change_15m = 0
            
            # 获取15m变化率（关键改进）- 从layer1或layer2获取multi_tf数据
            # 尝试从layer1获取multi_timeframe数据
            multi_tf_data = layer1.get('multi_timeframe', {})
            if not multi_tf_data:
                # 尝试从layer2获取
                multi_tf_data = layer2.get('multi_timeframe', {})
            
            if '15m' in multi_tf_data and len(multi_tf_data.get('15m', [])) >= 8:
                klines_15m = multi_tf_data['15m']
                close_8_ago = float(klines_15m[-8][4])
                close_now = float(klines_15m[-1][4])
                change_15m = abs((close_now - close_8_ago) / close_8_ago) if close_8_ago > 0 else 0
            
            # 趋势疲劳的特征（增强版）
            is_trend_fatigue = False
            fatigue_reasons = []
            
            # 1. 4H和1H方向不一致
            if trend_direction_4h != 0 and trend_direction_1h != 0:
                if trend_direction_4h != trend_direction_1h:
                    is_trend_fatigue = True
                    fatigue_reasons.append("4h/1h方向冲突")
                elif trend_strength_1h < trend_strength_4h * 0.3:  # 更严格
                    is_trend_fatigue = True
                    fatigue_reasons.append("1h强度衰减")
            
            # 2. 15m已经横盘（新增）
            if change_15m < 0.005:  # 15m变化不到0.5%
                is_trend_fatigue = True
                fatigue_reasons.append(f"15m横盘({change_15m:.2%})")
            
            # 3. 历史趋势但当前停滞（新增）
            if abs(trend_direction_4h) > 0.8 and change_1h < 0.01:
                is_trend_fatigue = True
                fatigue_reasons.append("历史趋势但当前停滞")
            
            # 🔥 新增：小周期震荡形态检测（关键改进）
            has_small_tf_range_pattern = False
            range_pattern_count = 0
            if chart_patterns:
                for pattern in chart_patterns.get('bullish_patterns', []) + chart_patterns.get('bearish_patterns', []):
                    tf = str(getattr(pattern, 'timeframe', ''))
                    pattern_type = getattr(pattern, 'pattern_type', '').lower()
                    # 15m或5m的矩形、楔形（收敛）、三角形整理
                    if ('15m' in tf or '5m' in tf) and any(x in pattern_type for x in ['rectangle', 'wedge', '矩形', '楔形', 'consolidation']):
                        has_small_tf_range_pattern = True
                        range_pattern_count += 1
            
            # 🔥 新增：1h弱趋势检测（小时级横盘）
            is_1h_weak_trend = change_1h < 0.015  # 1小时变化<1.5%视为横盘
            
            # === 震荡市场判断（优先级最高）===
            range_score = 0
            range_reasons = []
            
            # 1. ADX判断（权重25%）
            if adx < 20:
                range_score += 25
                range_reasons.append(f"ADX低({adx:.1f})")
            elif adx < 25:
                range_score += 12
                range_reasons.append(f"ADX中等({adx:.1f})")
            
            # 2. 价格位置（权重15%）
            if 0.3 < current_position < 0.7:  # 在区间中部
                range_score += 15
                range_reasons.append(f"区间中部({current_position:.1%})")
            
            # 3. 趋势疲劳（权重25% - 提高权重）
            if is_trend_fatigue:
                range_score += 25  # 从20提高到25
                if fatigue_reasons:
                    range_reasons.append(f"趋势疲劳({';'.join(fatigue_reasons)})")
                else:
                    range_reasons.append("趋势疲劳")
            
            # 4. SMC判断（权重10%）
            if ('震荡' in smc_notes or 'ranging' in smc_notes or '区间' in smc_notes):
                range_score += 10
                range_reasons.append("SMC指出震荡")
            
            # 5. 价格变化小（权重15% - 提高权重）
            if change_4h < 0.02 and change_1h < 0.01:
                range_score += 15  # 从10提高到15
                range_reasons.append(f"价格变化小(4h:{change_4h:.1%}, 1h:{change_1h:.1%})")
            elif change_1h < 0.008:  # 新增：只看1h
                range_score += 10
                range_reasons.append(f"1h变化极小({change_1h:.2%})")
            
            # 🔥 6. 小周期震荡形态（权重20% - 提高权重）
            if has_small_tf_range_pattern:
                range_score += 20  # 从15提高到20
                range_reasons.append(f"小周期震荡形态({range_pattern_count}个)")
            
            # 🔥 7. 1h弱趋势/横盘（权重15%）
            if is_1h_weak_trend:
                range_score += 15
                range_reasons.append(f"1h横盘({change_1h:.2%})")
            
            # 🔥 8. 15m横盘（权重10% - 新增）
            if change_15m < 0.005:
                range_score += 10
                range_reasons.append(f"15m横盘({change_15m:.2%})")
            
            # === 决策逻辑 ===
            # 🔥🔥🔥 短线策略专用：更敏感的震荡识别
            # 降低阈值，让系统更容易识别震荡
            if range_score >= 50:  # 从60降到50
                logger.info(f"📦 震荡特征明显(得分{range_score}/100) → RANGE_TRADING模式 | 原因: {', '.join(range_reasons)}")
                return 'RANGE_TRADING'
            
            # 只有在明确不适合震荡交易时，才考虑趋势跟随
            # 🔥 提高趋势跟随的要求
            if trend_clarity > 0.65 and adx > 25 and range_score < 35:  # 更严格的条件
                logger.info(f"✅ 趋势清晰度{trend_clarity:.0%}>65% + ADX{adx:.1f}>25 + 震荡得分低({range_score}) → TREND_FOLLOWING模式")
                return 'TREND_FOLLOWING'
            elif change_4h > 0.03 and change_1h > 0.015 and trend_clarity > 0.5 and range_score < 35:  # 更严格
                logger.info(f"✅ 价格变化明显 + 趋势清晰 + 震荡得分低({range_score}) → TREND_FOLLOWING模式")
                return 'TREND_FOLLOWING'
            elif adx > 30 and trend_clarity > 0.5 and range_score < 35:  # ADX要求更高
                logger.info(f"✅ ADX={adx:.1f}>30 + 趋势清晰度{trend_clarity:.0%}>50% + 震荡得分低({range_score}) → TREND_FOLLOWING模式")
                return 'TREND_FOLLOWING'
            
            # 🔥 再次检查是否适合震荡（更宽松的条件）
            if range_score >= 40:  # 从45降到40
                logger.info(f"📦 震荡特征较明显(得分{range_score}/100) → RANGE_TRADING模式 | 原因: {', '.join(range_reasons)}")
                return 'RANGE_TRADING'
            
            # 如果既不适合趋势也不适合震荡，看形态
            if len(chart_patterns.get('bullish_patterns', []) + chart_patterns.get('bearish_patterns', [])) > 0:
                logger.info(f"⚪ 无明确趋势或震荡，但有形态 → PATTERN_DOMINANT模式")
                return 'PATTERN_DOMINANT'
            
            # 默认震荡（更安全）
            logger.info(f"⚪ 无明确情境，默认RANGE_TRADING模式（更保守）")
            return 'RANGE_TRADING'
            
        except Exception as e:
            logger.error(f"❌ 情境识别失败: {e}")
            return 'TREND_FOLLOWING'
    
    def _get_dynamic_weights(self, trend_clarity: float) -> Dict[str, float]:
        """
        🔥🔥🔥 动态权重系统：根据趋势清晰度动态调整各指标权重
        
        Returns:
            权重字典 {'trend': 0.4, 'pattern': 0.3, 'position': 0.15, 'volume': 0.1, 'delta': 0.05}
        """
        if trend_clarity > 0.6:
            # 强趋势：趋势主导
            return {
                'trend': 0.40,
                'pattern': 0.30,
                'position': 0.15,
                'volume': 0.10,
                'delta': 0.05
            }
        elif trend_clarity > 0.4:
            # 中等趋势：均衡
            return {
                'trend': 0.25,
                'pattern': 0.35,
                'position': 0.20,
                'volume': 0.10,
                'delta': 0.10
            }
        else:
            # 弱趋势：形态主导
            return {
                'trend': 0.10,
                'pattern': 0.40,
                'position': 0.25,
                'volume': 0.15,
                'delta': 0.10
            }
    
    def _coordinate_three_layers(
        self,
        layer1: Dict[str, Any],
        layer2: Dict[str, Any],
        layer3: Dict[str, Any],
        dominant_pattern: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        🔥🔥🔥 三层协调器：协调三层分析结果，避免冲突
        """
        try:
            # 如果没有主导形态，直接返回原始结果
            if not dominant_pattern:
                return {
                    'coordinated': False,
                    'layer1': layer1,
                    'layer2': layer2,
                    'layer3': layer3
                }
            
            coordinated_result = {
                'coordinated': True,
                'dominant_type': dominant_pattern['type'],
                'layer1': layer1.copy(),
                'layer2': layer2.copy(),
                'layer3': layer3.copy()
            }
            
            # 根据主导形态类型协调
            # 🔥 修复：统一处理震荡和共振（本质相同，都是区间交易）
            if dominant_pattern['type'] in ['震荡', '共振']:
                # 震荡/共振市场：layer2（SMC结构）最重要
                # 如果layer1说趋势，但我们在震荡中，就忽略趋势
                if layer1.get('ai_suggestion', {}).get('preferred_direction') in ['long', 'short']:
                    pattern_label = '共振' if dominant_pattern['type'] == '共振' else '震荡'
                    logger.info(f"🔄 协调器：{pattern_label}形态中忽略大周期趋势信号")
                    coordinated_result['layer1']['ai_suggestion']['preferred_direction'] = 'hold'
                    coordinated_result['layer1']['ai_suggestion']['notes'] += f' [{pattern_label}中忽略]'
                
                # layer3的小周期PA只在边界有效
                premium_discount = layer2.get('premium_discount', {})
                position = premium_discount.get('current_position', 0.5)
                if 0.2 < position < 0.8:  # 中间位置
                    if layer3.get('ai_suggestion', {}).get('entry_quality', 0) > 0:
                        logger.info(f"🔄 协调器：震荡中部忽略入场信号")
                        coordinated_result['layer3']['ai_suggestion']['entry_quality'] = 0
                        coordinated_result['layer3']['ai_suggestion']['notes'] += ' [中部等待]'
                        
            elif dominant_pattern['type'] == '趋势':
                # 趋势市场：layer1最重要
                trend_direction = layer1.get('ai_suggestion', {}).get('preferred_direction')
                
                # 如果layer2的SMC方向与趋势冲突，以趋势为准
                if layer2.get('ai_suggestion', {}).get('smc_bias'):
                    smc_bias = layer2['ai_suggestion']['smc_bias']
                    if (trend_direction == 'long' and smc_bias == 'bearish') or \
                       (trend_direction == 'short' and smc_bias == 'bullish'):
                        logger.info(f"🔄 协调器：趋势市场SMC与趋势冲突，以趋势为准")
                        coordinated_result['layer2']['ai_suggestion']['smc_bias'] = 'neutral'
                        coordinated_result['layer2']['ai_suggestion']['notes'] += ' [服从趋势]'
                        
            elif dominant_pattern['type'] == '反转':
                # 反转市场：需要多层确认
                # layer3的PA最重要
                if layer3.get('price_action', {}).get('pin_bar', {}).get('type'):
                    pa_type = layer3['price_action']['pin_bar']['type']
                    # 如果是反转形态，PA必须支持
                    expected_pa = 'bullish' if '底' in str(dominant_pattern.get('pattern', {}).pattern_type if dominant_pattern.get('pattern') else '') else 'bearish'
                    if pa_type != expected_pa:
                        logger.warning(f"⚠️ 协调器：反转形态但PA不支持，降低信号质量")
                        coordinated_result['layer3']['ai_suggestion']['entry_quality'] *= 0.5
            
            return coordinated_result
            
        except Exception as e:
            logger.error(f"❌ 三层协调失败: {e}")
            return {
                'coordinated': False,
                'layer1': layer1,
                'layer2': layer2,
                'layer3': layer3
            }
    
    def _is_pattern_at_key_level(
        self,
        pattern: Any,
        layer2: Dict[str, Any]
    ) -> bool:
        """
        🔥 辅助函数：判断形态是否在关键位置
        """
        try:
            # 获取形态位置
            if not hasattr(pattern, 'current_price'):
                return False
            
            pattern_price = pattern.current_price
            
            # 获取支撑阻力
            premium_discount = layer2.get('premium_discount', {})
            eq_high = premium_discount.get('eq_high', 0)
            eq_low = premium_discount.get('eq_low', 0)
            
            if eq_high == 0 or eq_low == 0:
                return False
            
            # 判断是否在边界附近（顶部或底部）
            price_position = (pattern_price - eq_low) / (eq_high - eq_low)
            
            # 在顶部(>85%)或底部(<15%)都算关键位置
            if price_position > 0.85 or price_position < 0.15:
                return True
                
            return False
            
        except Exception as e:
            logger.error(f"❌ 关键位置判断失败: {e}")
            return False
    
    def _calculate_weighted_signal_score(
        self,
        signals: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        🔥 P1-2: 信号加权评分系统
        
        Args:
            signals: [
                {'type': 'trend/pattern/momentum/volume', 
                 'timeframe': '1d/4h/1h/15m/5m',
                 'direction': 'bullish/bearish/neutral',
                 'strength': 0.0-1.0,
                 'confirmed': True/False}
            ]
        
        Returns:
            {
                'bull_score': float,
                'bear_score': float,
                'dominant_direction': 'bullish/bearish/neutral',
                'confidence': float,
                'conflicts': List[str],
                'decision': 'long/short/hold'
            }
        """
        # 🔥 权重配置优化：更合理的多周期权重分配
        WEIGHTS = {
            # 周期权重（根据趋势状态动态调整）
            'timeframe': {
                '1w': 1.2,   # 周线最高权重（长期结构）
                '1d': 1.0,   # 日线次高（主要趋势）
                '4h': 0.75,  # 4小时（中期趋势）
                '1h': 0.5,   # 1小时（短期趋势）
                '15m': 0.3,  # 15分钟（入场时机）
                '5m': 0.15   # 5分钟（精确入场）
            },
            # 信号类型权重（形态提升重要性）
            'signal_type': {
                'trend': 1.0,           # 趋势信号最重要
                'pattern': 0.9,         # 🔥 形态权重提升（从0.8到0.9）
                'structure': 0.85,      # 🔥 新增：市场结构（支撑阻力）
                'liquidity': 0.7,       # 流动性扫荡
                'momentum': 0.6,        # 动量
                'volume': 0.5,          # 成交量
                'orderbook': 0.4,       # 订单簿
                'oscillator': 0.3       # 震荡指标最低
            },
            # 确认状态权重
            'confirmation': {
                True: 1.0,              # 已确认
                False: 0.5              # 未确认
            },
            # 🔥 新增：形态新鲜度权重
            'freshness': {
                'new': 1.0,             # 刚形成（3根K线内）
                'recent': 0.8,          # 近期（10根K线内）
                'medium': 0.5,          # 中期（20根K线内）
                'old': 0.2              # 老形态（20根K线以上）
            }
        }
        
        # 初始化分数
        bull_score = 0.0
        bear_score = 0.0
        neutral_count = 0
        conflicts = []
        
        # 计算加权分数
        for signal in signals:
            # 获取权重
            tf_weight = WEIGHTS['timeframe'].get(signal.get('timeframe', '1h'), 0.5)
            type_weight = WEIGHTS['signal_type'].get(signal.get('type', 'other'), 0.3)
            conf_weight = WEIGHTS['confirmation'].get(signal.get('confirmed', False), 0.5)
            
            # 计算信号权重
            signal_weight = tf_weight * type_weight * conf_weight * signal.get('strength', 0.5)
            
            # 根据方向累加分数
            direction = signal.get('direction', 'neutral')
            if direction == 'bullish':
                bull_score += signal_weight
            elif direction == 'bearish':
                bear_score += signal_weight
            else:
                neutral_count += 1
            
            # 记录冲突（高权重信号相反）
            if signal_weight > 0.5:  # 高权重信号
                if direction == 'bullish' and bear_score > bull_score:
                    conflicts.append(f"{signal['type']}({signal['timeframe']}) 看涨 vs 主方向看跌")
                elif direction == 'bearish' and bull_score > bear_score:
                    conflicts.append(f"{signal['type']}({signal['timeframe']}) 看跌 vs 主方向看涨")
        
        # 确定主导方向
        score_diff = abs(bull_score - bear_score)
        total_score = bull_score + bear_score
        
        if total_score == 0:
            dominant_direction = 'neutral'
            confidence = 0.0
            decision = 'hold'
        else:
            # 计算方向和置信度
            if bull_score > bear_score:
                dominant_direction = 'bullish'
                confidence = bull_score / (bull_score + bear_score)
                
                # 根据分差决定行动
                if score_diff / total_score > 0.3:  # 差距>30%
                    decision = 'long'
                else:
                    decision = 'hold'  # 势均力敌
                    conflicts.append(f"多空接近({bull_score:.2f} vs {bear_score:.2f})")
            
            elif bear_score > bull_score:
                dominant_direction = 'bearish'
                confidence = bear_score / (bull_score + bear_score)
                
                if score_diff / total_score > 0.3:
                    decision = 'short'
                else:
                    decision = 'hold'
                    conflicts.append(f"多空接近({bull_score:.2f} vs {bear_score:.2f})")
            
            else:  # 完全相等
                dominant_direction = 'neutral'
                confidence = 0.5
                decision = 'hold'
                conflicts.append(f"多空平衡({bull_score:.2f} = {bear_score:.2f})")
        
        # 记录详细信息
        result = {
            'bull_score': bull_score,
            'bear_score': bear_score,
            'score_ratio': f"{bull_score:.2f}:{bear_score:.2f}",
            'dominant_direction': dominant_direction,
            'confidence': confidence,
            'conflicts': conflicts,
            'decision': decision,
            'neutral_signals': neutral_count,
            'total_signals': len(signals)
        }
        
        # 日志输出
        if conflicts:
            logger.warning(f"⚠️ 信号冲突: {', '.join(conflicts)}")
        
        logger.info(f"📊 加权评分: 多头{bull_score:.2f} vs 空头{bear_score:.2f} → {dominant_direction} ({confidence:.0%})")
        
        return result
    
    def _adjust_pattern_weights_by_dominant(
        self,
        dominant_pattern: Dict[str, Any]
    ) -> Dict[str, float]:
        """
        🔥🔥🔥 新增：根据主导形态动态调整权重
        """
        if dominant_pattern['type'] == '震荡':
            # 🔥🔥🔥 震荡市场：改为5m主导（短线交易）
            return {
                '1h': 0.2,   # 参考
                '15m': 0.3,  # 辅助
                '5m': 0.8    # 🔥 5m主导（关键位置反转）
            }
        elif dominant_pattern['type'] == '趋势':
            # 🔥 趋势市场：提高5m权重（突破入场）
            return {
                '1h': 0.3,   # 趋势方向
                '15m': 0.4,  # 确认
                '5m': 0.7    # 🔥 入场时机（提高）
            }
        elif dominant_pattern['type'] == '反转':
            # 🔥 反转市场：5m反转信号最敏感
            return {
                '1h': 0.3,
                '15m': 0.4,  # 确认
                '5m': 0.8    # 🔥 5m最敏感（提高）
            }
        else:
            # 🔥🔥🔥 默认权重：5m为主（短线交易核心）
            return {
                '1h': 0.2,   # 背景参考
                '15m': 0.3,  # 确认
                '5m': 0.8    # 🔥 5m主导（核心！）
            }
    
    def _check_multi_timeframe_pattern_consistency(
        self,
        chart_patterns: Dict[str, List],
        trend_direction: str,
        layer1: Dict[str, Any],
        current_price: float
    ) -> Dict[str, Any]:
        """
        🔥🔥🔥 多周期形态一致性检查（智能嵌套版）
        
        核心逻辑变更：
        1. 优先使用dominant_pattern（大周期包裹或组合形态）
        2. 如果有嵌套，不计算被包裹的小周期形态分数
        3. 组合形态（如上升三角+下降三角=盘整）特殊处理
        4. 老形态降权，除非与新形态组成新pattern
        
        Args:
            chart_patterns: 图表形态数据
            trend_direction: 交易方向 ('long' or 'short')
            layer1: 第1层趋势数据
            current_price: 当前价格
            
        Returns:
            {
                'has_conflict': bool,
                'has_support': bool,
                'confidence_adjustment': float,  # -0.5 到 +0.2
                'conflict_reason': str,
                'support_reason': str
            }
        """
        try:
            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            # 🔥🔥🔥 新逻辑：优先处理主导形态
            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            
            dominant_pattern = chart_patterns.get('dominant')
            
            # 如果有主导形态（嵌套或组合），直接使用其结果
            if dominant_pattern:
                pattern_type = dominant_pattern.get('type')
                
                if pattern_type == 'nested':
                    # 嵌套形态：大周期包裹小周期
                    parent = dominant_pattern['parent']
                    parent_direction = parent.direction
                    
                    # 检查与交易方向的一致性
                    if parent_direction == 'bullish' and trend_direction == 'long':
                        return {
                            'has_conflict': False,
                            'has_support': True,
                            'confidence_adjustment': 0.15,  # 嵌套确认加成
                            'support_reason': f"{parent.timeframe}包裹形态支持做多",
                            'conflict_reason': None
                        }
                    elif parent_direction == 'bearish' and trend_direction == 'short':
                        return {
                            'has_conflict': False,
                            'has_support': True,
                            'confidence_adjustment': 0.15,
                            'support_reason': f"{parent.timeframe}包裹形态支持做空",
                            'conflict_reason': None
                        }
                    else:
                        # 方向冲突
                        return {
                            'has_conflict': True,
                            'has_support': False,
                            'confidence_adjustment': -0.30,  # 嵌套冲突重罚
                            'conflict_reason': f"{parent.timeframe}包裹形态({parent_direction})与交易方向({trend_direction})冲突",
                            'support_reason': None
                        }
                
                elif pattern_type == 'combo':
                    # 组合形态（如下降通道内震荡）
                    combo_direction = dominant_pattern.get('direction')
                    confidence_boost = dominant_pattern.get('confidence_boost', 1.0)
                    
                    if combo_direction == 'neutral':
                        # 中性组合（如盘整），降低置信度
                        return {
                            'has_conflict': False,
                            'has_support': False,
                            'confidence_adjustment': -0.20,
                            'conflict_reason': f"组合形态显示盘整：{dominant_pattern.get('description', '')}",
                            'support_reason': None
                        }
                    elif (combo_direction == 'bullish' and trend_direction == 'long') or \
                         (combo_direction == 'bearish' and trend_direction == 'short'):
                        # 方向一致
                        adjustment = 0.10 * confidence_boost
                        return {
                            'has_conflict': False,
                            'has_support': True,
                            'confidence_adjustment': adjustment,
                            'support_reason': f"组合形态确认：{dominant_pattern.get('description', '')}",
                            'conflict_reason': None
                        }
                    else:
                        # 方向冲突
                        return {
                            'has_conflict': True,
                            'has_support': False,
                            'confidence_adjustment': -0.25,
                            'conflict_reason': f"组合形态冲突：{dominant_pattern.get('description', '')}",
                            'support_reason': None
                        }
                
                elif pattern_type == 'combination':
                    # 同周期多形态组合
                    combo_direction = dominant_pattern.get('direction')
                    confidence_boost = dominant_pattern.get('confidence_boost', 1.0)
                    
                    if combo_direction == 'neutral':
                        return {
                            'has_conflict': False,
                            'has_support': False,
                            'confidence_adjustment': -0.15,
                            'conflict_reason': f"形态组合显示震荡：{dominant_pattern.get('description', '')}",
                            'support_reason': None
                        }
                    elif (combo_direction == 'bullish' and trend_direction == 'long') or \
                         (combo_direction == 'bearish' and trend_direction == 'short'):
                        adjustment = 0.12 * confidence_boost
                        return {
                            'has_conflict': False,
                            'has_support': True,
                            'confidence_adjustment': adjustment,
                            'support_reason': f"多形态共振：{dominant_pattern.get('description', '')}",
                            'conflict_reason': None
                        }
                    else:
                        return {
                            'has_conflict': True,
                            'has_support': False,
                            'confidence_adjustment': -0.20,
                            'conflict_reason': f"形态组合冲突：{dominant_pattern.get('description', '')}",
                            'support_reason': None
                        }
            
            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            # 如果没有主导形态，使用原有逻辑（但改进权重）
            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            
            bullish_patterns = chart_patterns.get('bullish_patterns', [])
            bearish_patterns = chart_patterns.get('bearish_patterns', [])
            
            # 🔥 新逻辑：区分入场形态和趋势形态
            entry_patterns = [p for p in (bullish_patterns + bearish_patterns) 
                            if getattr(p, 'usage', '') == 'entry']
            trend_patterns = [p for p in (bullish_patterns + bearish_patterns)
                            if getattr(p, 'usage', '') == 'trend']
            
            # 如果没有形态，返回中性
            if not entry_patterns and not trend_patterns:
                return {
                    'has_conflict': False,
                    'has_support': False,
                    'confidence_adjustment': 0,
                    'conflict_reason': None,
                    'support_reason': None
                }
            
            # 评估入场形态（15m/5m）
            entry_support = 0
            entry_conflict = 0
            
            for p in entry_patterns:
                if p.grade not in ['A+', 'A', 'B']:
                    continue
                    
                # 应用新鲜度权重
                freshness_weight = {
                    'new': 1.0,
                    'recent': 0.8,
                    'medium': 0.5,
                    'old': 0.2
                }.get(getattr(p, 'freshness', 'recent'), 0.8)
                
                grade_weight = {'A+': 1.0, 'A': 0.9, 'B': 0.7}.get(p.grade, 0.5)
                
                # 根据形态方向计算支持/冲突
                if (p.direction == 'bullish' and trend_direction == 'long') or \
                   (p.direction == 'bearish' and trend_direction == 'short'):
                    entry_support += freshness_weight * grade_weight
                else:
                    entry_conflict += freshness_weight * grade_weight
            
            # 评估趋势形态（1h/4h）- 仅作参考
            trend_support = 0
            trend_conflict = 0
            
            for p in trend_patterns:
                if p.grade not in ['A+', 'A']:  # 趋势形态要求更高质量
                    continue
                
                freshness_weight = {
                    'new': 1.0,
                    'recent': 0.8,
                    'medium': 0.5,
                    'old': 0.2
                }.get(getattr(p, 'freshness', 'recent'), 0.8)
                
                grade_weight = {'A+': 1.0, 'A': 0.8}.get(p.grade, 0.5)
                
                if (p.direction == 'bullish' and trend_direction == 'long') or \
                   (p.direction == 'bearish' and trend_direction == 'short'):
                    trend_support += freshness_weight * grade_weight * 0.3  # 趋势形态权重较低
                else:
                    trend_conflict += freshness_weight * grade_weight * 0.3
            
            # 计算最终调整值
            total_support = entry_support + trend_support
            total_conflict = entry_conflict + trend_conflict
            
            # 判断结果
            if total_conflict > total_support * 1.5:
                # 明显冲突
                # 🔥 短线模式：大幅降低形态冲突的影响
                if hasattr(self, 'trading_mode') and self.trading_mode == 'short_term':
                    adjustment = -0.05 - (total_conflict - total_support) * 0.02
                    adjustment = max(-0.10, adjustment)  # 短线最多扣10%（原40%）
                else:
                    adjustment = -0.15 - (total_conflict - total_support) * 0.04
                    adjustment = max(-0.30, adjustment)  # 常规最多扣30%（降低）
                
                return {
                    'has_conflict': True,
                    'has_support': False,
                    'confidence_adjustment': adjustment,
                    'conflict_reason': f"形态冲突：看涨{entry_support:.1f} vs 看跌{entry_conflict:.1f}",
                    'support_reason': None
                }
            elif total_support > total_conflict * 1.5:
                # 明显支持
                # 🔥 短线模式：适度提高形态支持的加成
                if hasattr(self, 'trading_mode') and self.trading_mode == 'short_term':
                    adjustment = 0.05 + (total_support - total_conflict) * 0.02
                    adjustment = min(0.10, adjustment)  # 短线最多加10%（降低）
                else:
                    adjustment = 0.08 + (total_support - total_conflict) * 0.03
                    adjustment = min(0.15, adjustment)  # 常规最多加15%（降低）
                
                return {
                    'has_conflict': False,
                    'has_support': True,
                    'confidence_adjustment': adjustment,
                    'support_reason': f"形态支持：方向一致性{total_support:.1f}",
                    'conflict_reason': None
                }
            else:
                # 中性或混合信号
                return {
                    'has_conflict': False,
                    'has_support': False,
                    'confidence_adjustment': 0,
                    'conflict_reason': None,
                    'support_reason': "形态信号混合"
                }
            
        except Exception as e:
            logger.error(f"❌ 形态一致性检查失败: {e}")
            return {
                'has_conflict': False,
                'has_support': False,
                'confidence_adjustment': 0,
                'conflict_reason': None,
                'support_reason': None
            }
    
    def _adjust_pattern_weights_by_dominant(self, dominant_pattern):
        """
        根据主导形态动态调整各周期权重
        
        Args:
            dominant_pattern: 主导形态信息
            
        Returns:
            调整后的周期权重字典
        """
        try:
            pattern_type = dominant_pattern.get('type')
            
            if pattern_type == 'nested':
                # 嵌套形态：大周期权重提升
                parent = dominant_pattern.get('parent')
                if parent:
                    parent_tf = parent.timeframe
                    if parent_tf == '15m':
                        return {
                            '4h': 0.05,
                            '1h': 0.10,
                            '15m': 0.90,  # 包裹周期最高权重
                            '5m': 0.10    # 被包裹周期降低
                        }
                    elif parent_tf == '1h':
                        return {
                            '4h': 0.10,
                            '1h': 0.85,   # 包裹周期最高权重
                            '15m': 0.15,
                            '5m': 0.05
                        }
            
            elif pattern_type == 'combo' or pattern_type == 'combination':
                # 组合形态：平衡各周期权重
                return {
                    '4h': 0.15,
                    '1h': 0.25,
                    '15m': 0.35,
                    '5m': 0.25
                }
            
            # 默认权重
            return {
                '4h': 0.10,
                '1h': 0.20,
                '15m': 0.30,
                '5m': 0.40
            }
        
        except Exception as e:
            logger.debug(f"权重调整失败: {e}")
            return {
                '4h': 0.10,
                '1h': 0.20,
                '15m': 0.30,
                '5m': 0.40
            }
    
    def _check_hard_veto(
        self,
        breakout_analysis: Optional[Any],
        reversal_info: Dict[str, Any],
        layer1: Dict[str, Any],
        layer3: Dict[str, Any],
        volume_analysis: Optional[Dict[str, Any]],
        regime: Optional[str] = None,  # 🔥 新增：情境类型
        chart_patterns: Optional[Dict[str, List]] = None  # 🔥 新增：图表形态
    ) -> Dict[str, Any]:
        """
        硬性否决检查（🔥 简化：只保留2个关键否决）
        
        原则：只否决真正危险的信号，其余改为置信度调整
        
        Returns:
            {
                'vetoed': True/False,
                'reason': str,
                'veto_type': str,
                'reverse_opportunity': bool,
                'reverse_direction': str,
                'confidence_penalty': float  # 🔥 新增：置信度惩罚
            }
        """
        try:
            result = {
                'vetoed': False,
                'confidence_penalty': 0.0  # 🔥 累积置信度惩罚
            }
            
            # ─────────────────────────────────────
            # 否决1：极端假突破陷阱（只否决F级）
            # ─────────────────────────────────────
            if breakout_analysis:
                if breakout_analysis.trap_detected and breakout_analysis.grade == 'F':
                    if breakout_analysis.confidence > 0.8:  # 提高到0.8
                        logger.error(f"🚫 否决1触发：F级假突破陷阱（置信度{breakout_analysis.confidence:.0%}）")
                        return {
                            'vetoed': True,
                            'reason': f'F级假突破陷阱（{breakout_analysis.trap_type}，置信度{breakout_analysis.confidence:.0%}）',
                            'veto_type': 'trap',
                            'reverse_opportunity': True,
                            'reverse_direction': breakout_analysis.reverse_direction,
                            'confidence_penalty': 0
                        }
                    # D级陷阱不否决，但扣分
                    elif breakout_analysis.grade == 'D':
                        result['confidence_penalty'] += 0.15
                        logger.warning(f"⚠️ D级突破质量，扣15%置信度")
            
            # ─────────────────────────────────────
            # 否决2：高置信度反转（只有80%以上才否决）
            # ─────────────────────────────────────
            if reversal_info.get('is_reversal') and reversal_info.get('confidence', 0) > 80:  # 🔥 提高到80%
                trend_clarity = layer1.get('trend_clarity', 0)
                main_direction = layer1.get('ai_suggestion', {}).get('preferred_direction', 'hold')
                reverse_direction = reversal_info.get('new_direction', 'hold')
                
                if main_direction != reverse_direction and main_direction != 'hold':
                    logger.error(f"🚫 否决2触发：高置信度反转({reverse_direction}，{reversal_info['confidence']}%)")
                    return {
                        'vetoed': True,
                        'reason': f'高置信度反转（{reverse_direction}，置信度{reversal_info["confidence"]}%）',
                        'veto_type': 'reversal_conflict',
                        'reverse_opportunity': True,
                        'reverse_direction': reverse_direction,
                        'confidence_penalty': 0
                    }
            # 中等置信度反转不否决，但扣分
            elif reversal_info.get('is_reversal') and reversal_info.get('confidence', 0) > 60:
                result['confidence_penalty'] += 0.10
                logger.warning(f"⚠️ 中等反转信号（{reversal_info['confidence']}%），扣10%置信度")
            
            # ─────────────────────────────────────
            # 🔥 原否决3和4改为置信度调整
            # ─────────────────────────────────────
            
            # PA冲突检查（不再否决，只扣分）
            if layer3.get('price_action'):
                pin_bar = layer3.get('price_action', {}).get('pin_bar', {})
                main_direction = layer1.get('ai_suggestion', {}).get('preferred_direction', 'hold')
                
                if pin_bar.get('quality') == 'excellent':
                    pa_type = pin_bar.get('type')
                    
                    # PA与趋势冲突
                    if (pa_type == 'bearish' and main_direction == 'long') or \
                       (pa_type == 'bullish' and main_direction == 'short'):
                        # 🔥 不否决，但扣分
                        if regime == 'PATTERN_BREAKOUT':
                            result['confidence_penalty'] += 0.08  # 形态模式扣少点
                            logger.warning(f"⚠️ Excellent {pa_type} Pin Bar冲突（形态优先），扣8%")
                        else:
                            result['confidence_penalty'] += 0.15  # 其他模式扣多点
                            logger.warning(f"⚠️ Excellent {pa_type} Pin Bar冲突，扣15%")
            
            # 量价背离检查（不再否决，只扣分）
            if volume_analysis:
                for div in volume_analysis.get('divergences', []):
                    if hasattr(div, 'grade') and div.grade in ['A+', 'A']:
                        if hasattr(div, 'confidence') and div.confidence > 0.6:
                            # 🔥 不否决，但扣分
                            result['confidence_penalty'] += 0.12
                            logger.warning(f"⚠️ {div.grade}级量价背离，扣12%置信度")
                            break  # 只扣一次
            
            # 返回结果
            return result
            
        except Exception as e:
            logger.error(f"❌ 硬性否决检查失败: {e}")
            return {'vetoed': False}
    
    def _decide_trend_following(
        self,
        layer1: Dict[str, Any],
        layer2: Dict[str, Any],
        layer3: Dict[str, Any],
        current_price: float,
        volume_analysis: Optional[Dict[str, Any]] = None,  # 🔥 添加成交量参数
        chart_patterns: Optional[Dict[str, List]] = None,   # 🔥 添加形态参数
        v_reversal: Optional[Dict[str, Any]] = None,        # 🆕 V型反转
        key_levels: Optional[Dict[str, Any]] = None,        # 🆕 关键价位
        bounce_quality: Optional[Dict[str, Any]] = None,    # 🆕 反弹质量
        range_info: Optional[Dict[str, Any]] = None,        # 🔥 区间信息
        market_data: Optional[Dict[str, Any]] = None        # 🆕 完整市场数据
    ) -> Dict[str, Any]:
        """
        路线A：趋势跟随决策逻辑
        
        主导：4h/1h趋势 + Pivot Points
        辅助：ICT OB（入场定位）+ Premium/Discount
        验证：PA Pin Bar/Engulfing（时机确认）
        """
        try:
            # ──────────────────────────────────
            # Step 1: 确定趋势方向（主导40%）
            # ──────────────────────────────────
            
            trend_direction = layer1.get('ai_suggestion', {}).get('preferred_direction', 'hold')
            trend_confidence = layer1.get('trend_clarity', 0)
            
            # 🔥 降低要求：从0.5降低到0.4（40%清晰度即可）
            if trend_direction == 'hold' or trend_confidence < 0.4:
                return {
                    'action': 'hold',
                    'confidence': 0,
                    'route': 'A - 趋势跟随',
                    'reason': f'趋势不清晰（{trend_confidence:.0%}<40%）或无明确方向，不符合趋势跟随模式',
                    'details': {}
                }
            
            # Pivot Points确认（加成30%）
            pivot = layer1.get('pivot_analysis', {})
            pivot_boost = 0
            
            pivot_signal = pivot.get('signal', 'neutral')
            if pivot_signal == trend_direction and pivot.get('near_P', False):
                pivot_boost = 0.15  # Pivot信号同向且接近P点 → +15%
                logger.info(f"✅ Pivot确认：{pivot_signal}信号 + 接近P点 → 加成15%")
            elif pivot_signal == trend_direction:
                pivot_boost = 0.08  # Pivot同向但不接近 → +8%
            
            # ──────────────────────────────────
            # Step 2: 入场定位检查（辅助20%）
            # ──────────────────────────────────
            
            closest_ob = layer2.get('closest_ob')
            premium_discount = layer2.get('premium_discount', {})
            
            # 🔥🔥🔥 TREND_FOLLOWING模式下，动态调整位置权重
            # 保留真实位置，但根据趋势强度调整其影响
            real_position = premium_discount.get('current_position', 0.5)
            
            # 📊 日志：P/D位置 vs RSI（避免混淆）
            rsi_value = layer1.get('technical', {}).get('rsi', 50) if layer1 else 50
            logger.info(f"📊 位置指标对比: P/D位置={real_position*100:.0f}% (基于Swing High/Low) | RSI={rsi_value:.0f} (基于动量)")
            
            # 位置权重系数（趋势越强，位置权重越低，但不会完全忽略）
            if trend_confidence >= 0.8:
                # 超强趋势：位置权重降低60%，但保留40%
                position_weight = 0.4
                logger.info(f"📍 超强趋势({trend_confidence:.0%})，位置权重40%，真实位置: {real_position*100:.0f}%")
            elif trend_confidence >= 0.7:
                # 强趋势：位置权重降低40%，保留60%
                position_weight = 0.6
                logger.info(f"📍 强趋势({trend_confidence:.0%})，位置权重60%，真实位置: {real_position*100:.0f}%")
            elif trend_confidence >= 0.5:
                # 中等趋势：位置权重80%
                position_weight = 0.8
                logger.info(f"📍 中等趋势({trend_confidence:.0%})，位置权重80%，真实位置: {real_position*100:.0f}%")
            else:
                # 弱趋势：位置权重100%
                position_weight = 1.0
                logger.info(f"📍 弱趋势({trend_confidence:.0%})，位置权重100%，真实位置: {real_position*100:.0f}%")
            
            # 用于计算的有效位置（融合真实位置和趋势影响）
            # 公式：有效位置 = 真实位置 * 位置权重 + 0.5 * (1 - 位置权重)
            # 这样可以在强趋势时部分忽略位置，但不会完全忽略
            current_position = real_position * position_weight + 0.5 * (1 - position_weight)
            
            # ══════════════════════════════════════════════════════════
            # 🔥 极端位置硬性保护（基于Premium/Discount，非RSI）
            # ══════════════════════════════════════════════════════════
            # 说明：
            # - Premium/Discount基于Swing High/Low的斐波那契位置
            # - 0%=区间底部（极端折扣区），100%=区间顶部（极端溢价区）
            # - 与RSI不同：RSI是动量指标，P/D是结构性位置指标
            # ══════════════════════════════════════════════════════════
            extreme_position_penalty = 0
            
            # 做空保护（在极端折扣区做空 - 区间底部风险高）
            if trend_direction == 'short':
                if real_position < 0.10:
                    # 极端折扣区(<10%)：区间最底部，扣30%，需要趋势>85%才考虑
                    if trend_confidence < 0.85:
                        logger.error(f"❌ 极端折扣区(P/D位置{real_position*100:.0f}%)做空被拒绝：趋势{trend_confidence:.0%}<85%，底部做空风险极高")
                        return {
                            'action': 'hold',
                            'confidence': 0,
                            'route': 'A - 趋势跟随',
                            'reason': f'极端折扣区(P/D位置{real_position*100:.0f}%)风险过高，需要超强趋势(>85%)',
                            'details': {}
                        }
                    extreme_position_penalty = -0.30
                    logger.warning(f"🔴 极端折扣区(P/D位置{real_position*100:.0f}%)做空：扣30%")
                elif real_position < 0.20:
                    # 深度折扣区(10-20%)：接近底部，扣20%，需要趋势>75%才考虑
                    if trend_confidence < 0.75:
                        logger.error(f"❌ 深度折扣区(P/D位置{real_position*100:.0f}%)做空被拒绝：趋势{trend_confidence:.0%}<75%")
                        return {
                            'action': 'hold',
                            'confidence': 0,
                            'route': 'A - 趋势跟随',
                            'reason': f'深度折扣区(P/D位置{real_position*100:.0f}%)风险较高，需要强趋势(>75%)',
                            'details': {}
                        }
                    extreme_position_penalty = -0.20
                    logger.warning(f"🟡 深度折扣区(P/D位置{real_position*100:.0f}%)做空：扣20%")
                elif real_position < 0.25:
                    # 一般折扣区(20-25%)：扣5%
                    extreme_position_penalty = -0.05
                    logger.info(f"🟢 折扣区({real_position*100:.0f}%)做空：轻微扣5%")
            
            # 做多保护（在极端溢价区做多 - 区间顶部风险高）
            elif trend_direction == 'long':
                if real_position > 0.90:
                    # 极端溢价区(>90%)：区间最顶部，扣30%，需要趋势>85%才考虑
                    if trend_confidence < 0.85:
                        logger.error(f"❌ 极端溢价区(P/D位置{real_position*100:.0f}%)做多被拒绝：趋势{trend_confidence:.0%}<85%，顶部做多风险极高")
                        return {
                            'action': 'hold',
                            'confidence': 0,
                            'route': 'A - 趋势跟随',
                            'reason': f'极端溢价区(P/D位置{real_position*100:.0f}%)风险过高，需要超强趋势(>85%)',
                            'details': {}
                        }
                    extreme_position_penalty = -0.30
                    logger.warning(f"🔴 极端溢价区(P/D位置{real_position*100:.0f}%)做多：扣30%")
                elif real_position > 0.80:
                    # 深度溢价区(80-90%)：接近顶部，扣20%，需要趋势>75%才考虑
                    if trend_confidence < 0.75:
                        logger.error(f"❌ 深度溢价区(P/D位置{real_position*100:.0f}%)做多被拒绝：趋势{trend_confidence:.0%}<75%")
                        return {
                            'action': 'hold',
                            'confidence': 0,
                            'route': 'A - 趋势跟随',
                            'reason': f'深度溢价区(P/D位置{real_position*100:.0f}%)风险较高，需要强趋势(>75%)',
                            'details': {}
                        }
                    extreme_position_penalty = -0.20
                    logger.warning(f"🟡 深度溢价区(P/D位置{real_position*100:.0f}%)做多：扣20%")
                elif real_position > 0.75:
                    # 一般溢价区(75-80%)：扣5%
                    extreme_position_penalty = -0.05
                    logger.info(f"🟢 溢价区({real_position*100:.0f}%)做多：轻微扣5%")
            
            entry_valid = False
            entry_reason = ""
            entry_boost = 0
            
            if trend_direction == 'long':
                # 做多：检查入场位置
                # 🔥 短线模式：提高位置权重
                if hasattr(self, 'trading_mode') and self.trading_mode == 'short_term':
                    # 短线更看重位置
                    if current_position <= 0.25:  # 深度折扣区
                        entry_valid = True
                        entry_reason = f"价格位置{current_position*100:.0f}%（深度折扣区）"
                        entry_boost = 0.15  # 大幅提高（原5%）
                    elif current_position <= 0.35:  # 折扣区
                        entry_valid = True
                        entry_reason = f"价格位置{current_position*100:.0f}%（折扣区优势）"
                        entry_boost = 0.10  # 提高（原5%）
                    elif current_position < 0.6:  # 中性区
                        entry_valid = True
                        entry_reason = f"价格位置{current_position*100:.0f}%（中性区）"
                        entry_boost = 0.03
                else:
                    # 常规模式：原有逻辑
                    if current_position < 0.6:  # 在折扣区或中性区
                        entry_valid = True
                        entry_reason = f"价格位置{current_position*100:.0f}%（适合买入）"
                        entry_boost = 0.05
                
                # 条件2：OB支撑
                if closest_ob and closest_ob.get('type') == 'bullish':
                    if closest_ob.get('is_near') or closest_ob.get('position') == 'inside':
                        entry_valid = True
                        entry_reason += " + 在看涨OB附近"
                        entry_boost += closest_ob.get('strength_score', 0) * 0.10
                
                # 🔥🔥🔥 新增：突破区间的特殊处理（位置>100%）
                if current_position > 1.0:
                    # 价格已突破区间上沿
                    logger.info(f"📍 检测到突破区间（位置{current_position*100:.0f}%）")
                    
                    # 如果是强趋势（>70%），允许追踪突破
                    if trend_confidence >= 0.7:
                        entry_valid = True
                        entry_boost -= 0.15  # 突破追踪风险较高，扣15%
                        entry_reason = f"突破追踪（位置{current_position*100:.0f}%，强趋势{trend_confidence:.0%}）"
                        logger.info(f"✅ 强趋势({trend_confidence:.0%})突破追踪，扣15%风险溢价")
                    # 中等趋势（50-70%），谨慎处理
                    elif trend_confidence >= 0.5:
                        logger.warning(f"⚠️ 突破但趋势中等({trend_confidence:.0%})，拒绝追高")
                        return {
                            'action': 'hold',
                            'confidence': 0,
                            'route': 'A - 趋势跟随',
                            'reason': f'突破但趋势中等({trend_confidence:.0%})，等待回踩',
                            'details': {}
                        }
                    # 弱趋势，拒绝
                    else:
                        logger.error(f"❌ 突破但趋势弱({trend_confidence:.0%})，禁止追高")
                        return {
                            'action': 'hold',
                            'confidence': 0,
                            'route': 'A - 趋势跟随',
                            'reason': f'突破但趋势弱({trend_confidence:.0%})，不追高',
                            'details': {}
                        }
                # 🔥 优化：基于真实位置的溢价区处理
                # 使用real_position进行极端位置判断
                if real_position > 0.75:  # 深度溢价区做多风险评估
                    if real_position > 0.90:
                        # 极端溢价区，已在前面扣分，这里进一步检查
                        entry_reason += f" (极端溢价区P/D{real_position*100:.0f}%，风险极高)"
                        if trend_confidence < 0.85:
                            logger.error(f"❌ 极端溢价区(P/D{real_position*100:.0f}%)+趋势不够强({trend_confidence:.0%}<85%)，拒绝做多")
                            return {
                                'action': 'hold',
                                'confidence': 0,
                                'route': 'A - 趋势跟随',
                                'reason': f'极端溢价区(P/D位置{real_position*100:.0f}%)做多风险过高，需要超强趋势(>85%)才考虑',
                                'details': {}
                            }
                    elif real_position > 0.80:
                        # 深度溢价区，已在前面扣分
                        entry_reason += f" (深度溢价区P/D{real_position*100:.0f}%，风险高)"
                        if trend_confidence < 0.75:
                            logger.warning(f"⚠️ 深度溢价区(P/D{real_position*100:.0f}%)+趋势不强({trend_confidence:.0%}<75%)，谨慎")
                            entry_boost -= 0.10  # 额外扣10%
                    else:
                        # 一般溢价区（75-80%）
                        entry_reason += f" (溢价区P/D{real_position*100:.0f}%，有风险)"
                        entry_boost -= 0.05  # 轻微扣5%
                
                # 对于非极端位置，根据有效位置（current_position）给予适当调整
                elif current_position > 0.65 and not (closest_ob and closest_ob.get('is_near')):
                    # 中等溢价区，根据趋势强度调整
                    if trend_confidence > 0.7:
                        entry_boost -= 0.05  # 强趋势轻微扣分
                        entry_reason += f" (中等溢价区{real_position*100:.0f}%)"
                    else:
                        entry_boost -= 0.10  # 中等趋势扣更多
                        entry_reason += f" (中等溢价区{real_position*100:.0f}%，趋势不强)"
            
            elif trend_direction == 'short':
                # 做空：检查入场位置
                # 🔥 短线模式：提高位置权重
                entry_valid = True  # 始终有效
                if hasattr(self, 'trading_mode') and self.trading_mode == 'short_term':
                    # 短线更看重位置
                    if current_position >= 0.75:  # 深度溢价区
                        entry_reason = f"价格位置{current_position*100:.0f}%（深度溢价区）"
                        entry_boost = 0.15  # 大幅提高（原5%）
                    elif current_position >= 0.65:  # 溢价区
                        entry_reason = f"价格位置{current_position*100:.0f}%（溢价区优势）"
                        entry_boost = 0.10  # 提高（原5%）
                    elif current_position > 0.4:  # 中性区
                        entry_reason = f"价格位置{current_position*100:.0f}%（中性区）"
                        entry_boost = 0.03
                    else:
                        entry_reason = f"价格位置{current_position*100:.0f}%（折扣区做空，风险高）"
                        # entry_boost会在后面根据具体位置扣减
                else:
                    # 常规模式：原有逻辑
                    if current_position > 0.4:  # 在溢价区或中性区
                        entry_reason = f"价格位置{current_position*100:.0f}%（适合卖出）"
                        entry_boost = 0.05
                    else:
                        entry_reason = f"价格位置{current_position*100:.0f}%（折扣区做空，风险高）"
                        # entry_boost会在后面根据具体位置扣减
                
                if closest_ob and closest_ob.get('type') == 'bearish':
                    if closest_ob.get('is_near') or closest_ob.get('position') == 'inside':
                        entry_reason += " + 在看跌OB附近"
                        entry_boost += closest_ob.get('strength_score', 0) * 0.10
                
                # 🔥🔥🔥 折扣区做空风险评估（基于真实位置，不是有效位置）
                if real_position < 0.25:  # 使用real_position而非current_position
                    if real_position < 0.10:
                        # 极端折扣区，已在前面扣分，这里只记录
                        entry_reason += f" (极端折扣区P/D{real_position*100:.0f}%，风险极高)"
                        # 如果趋势不够强，直接拒绝
                        if trend_confidence < 0.85:
                            logger.error(f"❌ 极端折扣区(P/D{real_position*100:.0f}%)+趋势不够强({trend_confidence:.0%}<85%)，拒绝做空")
                            return {
                                'action': 'hold',
                                'confidence': 0,
                                'route': 'A - 趋势跟随',
                                'reason': f'极端折扣区(P/D位置{real_position*100:.0f}%)做空风险过高，需要超强趋势(>85%)才考虑',
                                'details': {}
                            }
                    elif real_position < 0.20:
                        # 深度折扣区，已在前面扣分
                        entry_reason += f" (深度折扣区P/D{real_position*100:.0f}%，风险高)"
                        if trend_confidence < 0.75:
                            logger.warning(f"⚠️ 深度折扣区(P/D{real_position*100:.0f}%)+趋势不强({trend_confidence:.0%}<75%)，谨慎")
                            entry_boost -= 0.10  # 额外扣10%
                    else:
                        # 一般折扣区（20-25%）
                        entry_reason += f" (折扣区P/D{real_position*100:.0f}%，有风险)"
                        entry_boost -= 0.05  # 轻微扣5%
            
            if not entry_valid:
                return {
                    'action': 'hold',
                    'confidence': 0,
                    'route': 'A - 趋势跟随',
                    'reason': '入场位置不佳',
                    'details': {}
                }
            
            # ──────────────────────────────────
            # Step 3: PA确认时机（验证10%）
            # ──────────────────────────────────
            
            pa_analysis = layer3.get('price_action', {})
            pin_bar = pa_analysis.get('pin_bar', {})
            engulfing = pa_analysis.get('engulfing', {})
            
            pa_confirmed = False
            pa_boost = 0
            pa_conflict = False
            
            # 检查PA方向
            if trend_direction == 'long':
                # 期望看涨PA
                if pin_bar.get('type') == 'bullish':
                    pa_confirmed = True
                    if pin_bar.get('quality') == 'excellent':
                        pa_boost = 0.15
                    elif pin_bar.get('quality') == 'good':
                        pa_boost = 0.10
                elif pin_bar.get('type') == 'bearish' and pin_bar.get('quality') in ['excellent', 'good']:
                    # 🔥🔥🔥 强烈的反向Pin Bar，应该拒绝交易
                    logger.error(f"❌ 趋势做多但出现{pin_bar.get('quality')}级看跌Pin Bar，强烈反向信号")
                    pa_conflict = True
                    pa_boost = -0.30  # 增大惩罚
                
                if engulfing.get('type') == 'bullish':
                    pa_confirmed = True
                    if engulfing.get('quality') == 'excellent':
                        pa_boost = max(pa_boost, 0.12)
                    elif engulfing.get('quality') == 'good':
                        pa_boost = max(pa_boost, 0.08)
            
            elif trend_direction == 'short':
                # 期望看跌PA
                if pin_bar.get('type') == 'bearish':
                    pa_confirmed = True
                    if pin_bar.get('quality') == 'excellent':
                        pa_boost = 0.15
                    elif pin_bar.get('quality') == 'good':
                        pa_boost = 0.10
                elif pin_bar.get('type') == 'bullish' and pin_bar.get('quality') in ['excellent', 'good']:
                    # 🔥🔥🔥 强烈的反向Pin Bar，应该拒绝交易
                    logger.error(f"❌ 趋势做空但出现{pin_bar.get('quality')}级看涨Pin Bar，强烈反向信号")
                    pa_conflict = True
                    pa_boost = -0.30  # 增大惩罚
                
                if engulfing.get('type') == 'bearish':
                    pa_confirmed = True
                    if engulfing.get('quality') == 'excellent':
                        pa_boost = max(pa_boost, 0.12)
                    elif engulfing.get('quality') == 'good':
                        pa_boost = max(pa_boost, 0.08)
            
            # 20MA回调加成
            if layer3.get('ma20_pullback', {}).get('is_pullback'):
                pa_boost += 0.05
            
            # ──────────────────────────────────
            # Step 3.5: 🔥🔥🔥 成交量严格惩罚机制
            # ──────────────────────────────────
            
            volume_boost = 0
            
            # 优先使用volume_analysis（更准确）
            if volume_analysis:
                volume_5m = volume_analysis.get('5m', {})
                volume_15m = volume_analysis.get('15m', {})
                ratio_5m = volume_5m.get('ratio_to_average', 1.0)
                ratio_15m = volume_15m.get('ratio_to_average', 1.0)
                volume_ratio = min(ratio_5m, ratio_15m)  # 使用更小的值（更保守）
            else:
                # 降级使用layer3的volume_info
                volume_info = layer3.get('volume_info', {})
                volume_ratio = volume_info.get('volume_ratio', 1.0)
            
            volume_trend = layer3.get('volume_info', {}).get('trend', 'neutral')  # 'increasing', 'decreasing', 'neutral'
            
            # 🔥🔥🔥 极度缩量惩罚（<0.3x）
            if volume_ratio < 0.3:
                # 🔥 根据交易模式调整惩罚程度
                if hasattr(self, 'trading_mode') and self.trading_mode == 'short_term':
                    # 短线模式：大幅降低成交量惩罚（短线不那么依赖成交量）
                    if trend_direction == 'short' and current_position < 0.20:
                        volume_boost = -0.12  # 大幅降低（原-25%）
                        logger.warning(f"⚠️ [短线]极度缩量{volume_ratio:.1f}x + 折扣区{current_position*100:.0f}% = -12%")
                    elif trend_direction == 'long' and current_position > 0.80:
                        volume_boost = -0.12  # 大幅降低（原-25%）
                        logger.warning(f"⚠️ [短线]极度缩量{volume_ratio:.1f}x + 溢价区{current_position*100:.0f}% = -12%")
                    else:
                        volume_boost = -0.08  # 大幅降低（原-18%）
                        logger.info(f"⚪ [短线]极度缩量{volume_ratio:.1f}x = -8%")
                else:
                    # 常规模式：稍微降低惩罚
                    if trend_direction == 'short' and current_position < 0.20:
                        volume_boost = -0.20  # 略降低（原-25%）
                        logger.error(f"❌ 极度缩量{volume_ratio:.1f}x + 极端折扣区{current_position*100:.0f}% = 卖压枯竭（-20%）")
                    elif trend_direction == 'long' and current_position > 0.80:
                        volume_boost = -0.20  # 略降低（原-25%）
                        logger.error(f"❌ 极度缩量{volume_ratio:.1f}x + 极端溢价区{current_position*100:.0f}% = 买盘枯竭（-20%）")
                    else:
                        volume_boost = -0.15  # 略降低（原-18%）
                        logger.warning(f"⚠️ 极度缩量{volume_ratio:.1f}x = 流动性枯竭（-15%）")
            
            # 普通缩量惩罚（0.3-0.5x）
            elif volume_ratio < 0.5:
                # 🔥 普通缩量只根据成交量本身扣分，不再考虑位置因素（避免重复扣分）
                volume_boost = -0.10  # 统一扣10%
                logger.info(f"⚪ 缩量{volume_ratio:.1f}x = 市场观望（-10%）")
            
            elif volume_ratio > 1.5:  # 放量
                if volume_trend == 'increasing':
                    # 持续放量 = 趋势确认
                    volume_boost = 0.10
                    logger.info(f"✅ 放量{volume_ratio:.1f}x + 量能递增 = 趋势确认（+10%）")
                else:
                    # 突发放量 = 可能是高潮量
                    if volume_ratio > 3.0:
                        volume_boost = -0.10
                        logger.warning(f"⚠️ 高潮量{volume_ratio:.1f}x = 可能反转（-10%）")
                    else:
                        volume_boost = 0.05
                        logger.info(f"✅ 放量{volume_ratio:.1f}x = 趋势支持（+5%）")
            
            # ──────────────────────────────────
            # Step 3.6: 🔥🔥🔥 多周期形态一致性检查（增强版）
            # ──────────────────────────────────
            
            pattern_penalty = 0
            if chart_patterns:
                # 调用多周期一致性检查函数
                mtf_pattern_result = self._check_multi_timeframe_pattern_consistency(
                    chart_patterns=chart_patterns,
                    trend_direction=trend_direction,
                    layer1=layer1,
                    current_price=layer3.get('entry_timing', {}).get('current_price', 0) if layer3 else 0
                )
                
                pattern_penalty = mtf_pattern_result.get('confidence_adjustment', 0)
                
                # 🔥 短线模式：大幅限制形态影响
                if hasattr(self, 'trading_mode') and self.trading_mode == 'short_term':
                    # 短线：形态影响降低75%
                    pattern_penalty = pattern_penalty * 0.25
                    # 并限制最大影响范围
                    pattern_penalty = max(-0.10, min(0.10, pattern_penalty))
                    if pattern_penalty != 0:
                        logger.info(f"📊 短线模式：形态影响{mtf_pattern_result.get('confidence_adjustment', 0):.0%} → {pattern_penalty:.0%}")
                
                # 记录冲突和支持
                if mtf_pattern_result.get('has_conflict'):
                    logger.warning(f"⚠️ 多周期形态冲突：{mtf_pattern_result.get('conflict_reason', '')}")
                elif mtf_pattern_result.get('has_support'):
                    logger.info(f"✅ 多周期形态支持：{mtf_pattern_result.get('support_reason', '')}")
            
            # ──────────────────────────────────
            # Step 4: Liquidity Sweep加成
            # ──────────────────────────────────
            
            sweep_boost = 0
            if layer2.get('liquidity_sweep', {}).get('detected'):
                sweep_type = layer2['liquidity_sweep']['type']
                if (sweep_type == 'bullish_sweep' and trend_direction == 'long') or \
                   (sweep_type == 'bearish_sweep' and trend_direction == 'short'):
                    sweep_boost = 0.10
                    logger.info(f"✅ Liquidity Sweep确认：{sweep_type} → 加成10%")
            
            # ──────────────────────────────────
            # Step 4.5: 入场质量检查（新增）
            # ──────────────────────────────────
            
            entry_quality_adjustment = 0
            entry_quality = 0.5  # 默认值
            
            # 从layer3获取入场质量
            if layer3 and layer3.get('entry_timing'):
                entry_quality = layer3['entry_timing'].get('quality', 0.5)
            
            # 趋势跟随需要更高的入场质量
            if entry_quality < 0.40:
                entry_quality_adjustment = -0.15
                logger.info(f"⚠️ 入场质量低({entry_quality:.2f}) -15%")
            elif entry_quality < 0.50:
                entry_quality_adjustment = -0.08
                logger.info(f"⚠️ 入场质量一般({entry_quality:.2f}) -8%")
            elif entry_quality >= 0.70:
                entry_quality_adjustment = 0.10
                logger.info(f"✅ 入场质量优秀({entry_quality:.2f}) +10%")
            
            # ──────────────────────────────────
            # Step 5: 计算最终置信度
            # ──────────────────────────────────
            
            # 🔥 基础分：根据交易模式调整权重
            if hasattr(self, 'trading_mode') and self.trading_mode == 'short_term':
                # 短线模式：提高基础分权重（趋势为王）
                base_confidence = trend_confidence * 0.80 + 0.15
                # 超强趋势额外加成
                if trend_confidence > 0.80:
                    base_confidence += 0.05
                    logger.info(f"✅ 超强趋势({trend_confidence:.0%})，基础分额外+5%")
            else:
                # 常规模式：保持原有
                base_confidence = trend_confidence * 0.75 + 0.10
            
            # 总置信度（加入极端位置惩罚）
            final_confidence = base_confidence + pivot_boost + entry_boost + pa_boost + volume_boost + pattern_penalty + entry_quality_adjustment + sweep_boost + extreme_position_penalty
            final_confidence = min(0.90, max(0.50, final_confidence))  # 🔥 限制最高90%（更现实）
            
            # 日志输出优化：显示所有调整项
            log_parts = [f"基础{base_confidence:.0%}"]
            if pivot_boost != 0: log_parts.append(f"Pivot{pivot_boost:+.0%}")
            if entry_boost != 0: log_parts.append(f"入场{entry_boost:+.0%}")
            if pa_boost != 0: log_parts.append(f"PA{pa_boost:+.0%}")
            if volume_boost != 0: log_parts.append(f"成交量{volume_boost:+.0%}")
            if pattern_penalty != 0: log_parts.append(f"形态{pattern_penalty:+.0%}")
            if entry_quality_adjustment != 0: log_parts.append(f"质量{entry_quality_adjustment:+.0%}")
            if sweep_boost != 0: log_parts.append(f"Sweep{sweep_boost:+.0%}")
            if extreme_position_penalty != 0: 
                log_parts.append(f"🔴极端位置{extreme_position_penalty:+.0%}")
            
            logger.info(f"📊 路线A置信度计算：{' + '.join(log_parts)} = {final_confidence:.0%}")
            
            return {
                'action': trend_direction,
                'confidence': final_confidence,
                'route': 'A - 趋势跟随',
                'reason': f"趋势{trend_direction}（清晰度{trend_confidence:.0%}），{entry_reason}，PA{'确认' if pa_confirmed else '冲突' if pa_conflict else '中性'}",
                'details': {
                    'trend_clarity': trend_confidence,
                    'pivot_confirmed': pivot_boost > 0,
                    'entry_position': current_position,
                    'pa_confirmed': pa_confirmed,
                    'pa_conflict': pa_conflict,
                    'sweep_confirmed': sweep_boost > 0
                }
            }
            
        except Exception as e:
            logger.error(f"❌ 路线A决策失败: {e}")
            return {
                'action': 'hold',
                'confidence': 0,
                'route': 'A - 趋势跟随',
                'reason': f'决策失败: {e}',
                'details': {}
            }
    
    def _decide_pattern_breakout(
        self,
        chart_patterns: Optional[Dict[str, List]],
        breakout_analysis: Optional[Any],
        volume_analysis: Optional[Dict[str, Any]],
        mtf_confirmation: Optional[Dict[str, Any]],
        layer1: Dict[str, Any],
        layer2: Dict[str, Any],
        layer3: Dict[str, Any],
        v_reversal: Optional[Dict[str, Any]] = None,        # 🆕 V型反转
        key_levels: Optional[Dict[str, Any]] = None,        # 🆕 关键价位
        bounce_quality: Optional[Dict[str, Any]] = None     # 🆕 反弹质量
    ) -> Dict[str, Any]:
        """
        路线B：形态突破决策逻辑
        
        主导：Chart Patterns（50%）+ 假突破过滤（30%）
        支持：成交量确认（10%）+ 多周期确认（5%）
        验证：ICT OB（3%）+ PA（2%）+ 🔥动量检查（防止逆势）
        """
        try:
            # ──────────────────────────────────
            # Step 1: 选择最高质量的形态
            # ──────────────────────────────────
            
            if not chart_patterns:
                return {
                    'action': 'hold',
                    'confidence': 0,
                    'route': 'B - 形态突破',
                    'reason': '无图表形态数据',
                    'details': {}
                }
            
            best_pattern = None
            pattern_direction = None
            
            # 遍历看涨形态
            for pattern in chart_patterns.get('bullish_patterns', []):
                if pattern.grade in ['A+', 'A']:
                    if best_pattern is None or pattern.confidence > best_pattern.confidence:
                        best_pattern = pattern
                        pattern_direction = 'long'
            
            # 遍历看跌形态
            for pattern in chart_patterns.get('bearish_patterns', []):
                if pattern.grade in ['A+', 'A']:
                    if best_pattern is None or pattern.confidence > best_pattern.confidence:
                        best_pattern = pattern
                        pattern_direction = 'short'
            
            if not best_pattern:
                return {
                    'action': 'hold',
                    'confidence': 0,
                    'route': 'B - 形态突破',
                    'reason': '无A+/A级图表形态，不符合形态突破模式',
                    'details': {}
                }
            
            # ──────────────────────────────────
            # Step 2: 假突破过滤（严格标准）
            # 🔥🔥🔥 F级突破必须拒绝，无论形态质量如何
            # ──────────────────────────────────
            
            if breakout_analysis:
                # 检查陷阱（优先级最高）
                # 🔥 D级陷阱必须拒绝，F级突破也必须拒绝
                if breakout_analysis.trap_detected:
                    trap_type = breakout_analysis.trap_type
                    # 如果陷阱方向与形态方向一致
                    if (trap_type == 'bull_trap' and pattern_direction == 'long') or \
                       (trap_type == 'bear_trap' and pattern_direction == 'short'):
                        # 🔥🔥🔥 D级或F级trap都必须拒绝
                        if breakout_analysis.grade in ['D', 'F']:
                            logger.error(f"❌ 检测到{trap_type}（{breakout_analysis.grade}级），必须拒绝")
                            return {
                                'action': 'hold',
                                'confidence': 0,
                                'route': 'B - 形态突破',
                                'reason': f'{best_pattern.pattern_type}({best_pattern.grade})形态，但检测到{trap_type}（{breakout_analysis.grade}级），不应交易',
                                'details': {'pattern': best_pattern.pattern_type, 'trap': trap_type, 'trap_grade': breakout_analysis.grade}
                            }
                
                # 🔥 调整：检查突破质量
                # F级通常是"未找到突破K线"，对于A+/A级形态，这可能只是还没突破，不应该拒绝
                # 只有D级（明确的弱突破）才拒绝
                if breakout_analysis.grade == 'D':
                    # D级突破：明确的弱突破（有突破但质量差）
                    return {
                        'action': 'hold',
                        'confidence': 0,
                        'route': 'B - 形态突破',
                        'reason': f'{best_pattern.pattern_type}形态，但突破质量差（{breakout_analysis.grade}级）',
                        'details': {}
                    }
                elif breakout_analysis.grade == 'F':
                    # 🔥🔥🔥 F级突破必须拒绝，无论形态多好！
                    logger.error(f"❌ {best_pattern.pattern_type}({best_pattern.grade})形态但F级突破，必须拒绝")
                    return {
                        'action': 'hold',
                        'confidence': 0,
                        'route': 'B - 形态突破',
                        'reason': f'{best_pattern.pattern_type}({best_pattern.grade})形态，但突破质量F级（无效突破/矛盾），不应交易',
                        'details': {
                            'pattern': best_pattern.pattern_type,
                            'pattern_grade': best_pattern.grade,
                            'breakout_grade': 'F',
                            'decision': 'REJECT - F级突破必须拒绝'
                        }
                    }
            
            # ──────────────────────────────────
            # Step 3: 成交量确认（支持10%）
            # ──────────────────────────────────
            
            volume_boost = 0
            volume_reason = ""
            
            if volume_analysis:
                bc = volume_analysis.get('breakout_confirmed')
                volume_ratio = volume_analysis.get('volume_ratio', 1.0)  # 🔥 获取成交量比率
                
                if bc:
                    # 🔥 修复：删除扣分，只在后面用乘法调整base_confidence
                    # 避免双重惩罚
                    if volume_ratio < 0.2:  # 极度缩量（<20%平均量）
                        volume_boost = 0  # 不扣分，后面会用乘法调整
                        volume_reason = f"极度缩量{volume_ratio:.1f}x，市场停滞"
                        logger.error(f"❌ 极度缩量{volume_ratio:.1f}x，将在基础置信度中调整")
                    elif volume_ratio < 0.3:  # 严重缩量（20-30%）
                        volume_boost = 0  # 不扣分
                        volume_reason = f"严重缩量{volume_ratio:.1f}x，假突破风险"
                        logger.warning(f"⚠️ 严重缩量{volume_ratio:.1f}x，将在基础置信度中调整")
                    elif bc.confidence < 0.30 or volume_ratio < 0.5:
                        # 普通缩量（30-50%）或置信度低
                        volume_boost = 0  # 不扣分
                        volume_reason = f"缩量{volume_ratio:.1f}x({bc.description})"
                        
                        # 🔥 特殊情况：如果检测到底背离，缩量是好事
                        for div in volume_analysis.get('divergences', []):
                            if 'bottom' in str(div.description).lower() or 'bullish' in div.direction:
                                volume_boost = -0.10  # 仍扣10%，但减轻惩罚
                                volume_reason = "缩量但有底背离（抛压衰竭）"
                                logger.info(f"✅ 检测到底背离，缩量惩罚减轻")
                                
                                # 🔥 新增：底背离不应做空
                                if pattern_direction == 'short':
                                    logger.error(f"❌ 底背离（卖压衰竭）时不应做空，反转信号")
                                    return {
                                        'action': 'hold',
                                        'confidence': 0,
                                        'route': 'B - 形态突破',
                                        'reason': f'{best_pattern.pattern_type}形态，但检测到底背离（卖压衰竭），不宜做空',
                                        'details': {}
                                    }
                                break
                            elif 'top' in str(div.description).lower() or 'bearish' in div.direction:
                                volume_boost = 0  # 不扣分
                                volume_reason = "缩量但有顶背离（买压衰竭）"
                                logger.info(f"✅ 检测到顶背离，缩量不扣分")
                                
                                # 🔥 新增：顶背离不应做多
                                if pattern_direction == 'long':
                                    logger.error(f"❌ 顶背离（买压衰竭）时不应做多，反转信号")
                                    return {
                                        'action': 'hold',
                                        'confidence': 0,
                                        'route': 'B - 形态突破',
                                        'reason': f'{best_pattern.pattern_type}形态，但检测到顶背离（买压衰竭），不宜做多',
                                        'details': {}
                                    }
                                break
                    
                    elif bc.confidence >= 0.75:
                        volume_boost = 0.15
                        volume_reason = "成交量强确认"
                    elif bc.confidence >= 0.50:
                        volume_boost = 0.08
                        volume_reason = "成交量中等确认"
                    else:
                        volume_boost = 0.03
                        volume_reason = "成交量弱确认"
            
            # ──────────────────────────────────
            # Step 4: 多周期确认（支持5%）
            # ──────────────────────────────────
            
            mtf_boost = 0
            if mtf_confirmation:
                rate = mtf_confirmation.get('confirmation_rate', 0)
                if rate >= 0.75:
                    mtf_boost = 0.10
                elif rate >= 0.5:
                    mtf_boost = 0.05
            
            # ──────────────────────────────────
            # Step 4.5: 🔥 P0修复：极端位置检查（防止在极端位置追单）
            # ──────────────────────────────────
            
            position_penalty = 0
            premium_discount = layer2.get('premium_discount', {})
            current_position = premium_discount.get('current_position', 0.5)
            
            # 极端位置保护 - 🔥 Fix 4: 加强折扣区限制
            if pattern_direction == 'short' and current_position < 0.10:  # <10% 极端折扣区
                position_penalty = -0.35  # 从-50%降低到-35%
                logger.warning(f"⚠️ 极端折扣区(P/D位置{current_position*100:.0f}%)，做空风险极高，扣35%")
            elif pattern_direction == 'short' and current_position < 0.25:  # 10-25% 深度折扣区（从20%提高到25%）
                # 🔥🔥🔥 更严格的处理：折扣区做空风险极高
                position_penalty = -0.30  # 从-40%降低到-30%
                logger.warning(f"⚠️ 深度折扣区(P/D位置{current_position*100:.0f}%)，做空风险极高，扣30%")
                
                # 🔥 如果还有反转信号，额外扣分
                k_reversal = layer3.get('k_reversal', {}) if layer3 else {}
                reversal_score = k_reversal.get('reversal_score', 0)
                if reversal_score > 0.65:  # 强反转信号
                    position_penalty -= 0.20  # 额外扣20%
                    logger.warning(f"⚠️ 折扣区{current_position*100:.0f}%出现强反转信号(score={reversal_score:.2f})，额外扣20%")
                
            elif pattern_direction == 'long' and current_position > 0.90:  # >90% 极端溢价区
                logger.error(f"❌ 极端溢价区(P/D位置{current_position*100:.0f}%)，不应做多")
                return {
                    'action': 'hold',
                    'confidence': 0,
                    'route': 'B - 形态突破',
                    'reason': f'{best_pattern.pattern_type}形态，但在极端溢价区(P/D位置{current_position*100:.0f}%)，不宜追多',
                    'details': {}
                }
            elif pattern_direction == 'long' and current_position > 0.80:  # 80-90% 深度溢价区
                position_penalty = -0.15  # 扣15%
                logger.warning(f"⚠️ 深度溢价区(P/D位置{current_position*100:.0f}%)，做多风险高，扣15%")
            
            # ──────────────────────────────────
            # Step 4.6: 🔥 形态目标完成度检查
            # ──────────────────────────────────
            
            pattern_completion_penalty = 0
            if best_pattern.target_zone:
                # 获取当前价格
                current_price = layer3.get('entry_timing', {}).get('current_price', 0) if layer3 else 0
                if current_price <= 0:
                    # 如果没有当前价格，使用layer1中的价格
                    current_price = layer1.get('current_price', 0)
                
                if current_price > 0 and isinstance(best_pattern.target_zone, (list, tuple)) and len(best_pattern.target_zone) > 0:
                    # 计算距离目标的百分比
                    if pattern_direction == 'short':
                        # 做空：找最近的下方目标
                        targets_below = [t for t in best_pattern.target_zone if t < current_price]
                        if targets_below:
                            nearest_target = max(targets_below)
                            distance_to_target_pct = abs(nearest_target - current_price) / current_price * 100
                            
                            if distance_to_target_pct < 1.5:  # 距离目标不到1.5%
                                pattern_completion_penalty = -0.30
                                logger.warning(f"⚠️ 形态目标接近完成，距离目标仅{distance_to_target_pct:.1f}%，扣30%")
                            elif distance_to_target_pct < 3:  # 距离目标1.5-3%
                                pattern_completion_penalty = -0.20
                                logger.warning(f"⚠️ 形态目标大部分完成，距离目标{distance_to_target_pct:.1f}%，扣20%")
                            elif distance_to_target_pct < 5:  # 距离目标3-5%
                                pattern_completion_penalty = -0.10
                                logger.info(f"ℹ️ 形态目标部分完成，距离目标{distance_to_target_pct:.1f}%，扣10%")
                    else:  # long
                        # 做多：找最近的上方目标
                        targets_above = [t for t in best_pattern.target_zone if t > current_price]
                        if targets_above:
                            nearest_target = min(targets_above)
                            distance_to_target_pct = abs(nearest_target - current_price) / current_price * 100
                            
                            if distance_to_target_pct < 1.5:  # 距离目标不到1.5%
                                pattern_completion_penalty = -0.30
                                logger.warning(f"⚠️ 形态目标接近完成，距离目标仅{distance_to_target_pct:.1f}%，扣30%")
                            elif distance_to_target_pct < 3:  # 距离目标1.5-3%
                                pattern_completion_penalty = -0.20
                                logger.warning(f"⚠️ 形态目标大部分完成，距离目标{distance_to_target_pct:.1f}%，扣20%")
                            elif distance_to_target_pct < 5:  # 距离目标3-5%
                                pattern_completion_penalty = -0.10
                                logger.info(f"ℹ️ 形态目标部分完成，距离目标{distance_to_target_pct:.1f}%，扣10%")
            
            # ──────────────────────────────────
            # Step 5: 计算最终置信度
            # ──────────────────────────────────
            
            # 🔥🔥🔥 修复：动态调整形态权重，考虑市场环境
            base_confidence = best_pattern.confidence  # 形态本身置信度（通常0.8左右）
            
            # 1. 趋势冲突检查（最重要）
            if layer1 and layer1.get('trend_direction'):
                h4_trend = layer1['trend_direction'].get('4h', 0)
                # 如果4h强下降但形态看涨，或4h强上涨但形态看跌
                if (h4_trend < -0.5 and pattern_direction == 'long') or \
                   (h4_trend > 0.5 and pattern_direction == 'short'):
                    base_confidence *= 0.5  # 趋势冲突，权重减半
                    logger.warning(f"⚠️ 形态与4h趋势冲突，置信度减半：{base_confidence:.2f}")
            
            # 2. 极度缩量惩罚（极度缩量时形态不可靠）
            if volume_analysis and volume_analysis.get('volume_ratio', 1.0) < 0.2:
                base_confidence *= 0.5  # 极度缩量（<0.2x），权重保留50%（从0.3提高）
                logger.warning(f"⚠️ 极度缩量<0.2x，形态置信度降低：{base_confidence:.2f}")
            elif volume_analysis and volume_analysis.get('volume_ratio', 1.0) < 0.3:
                base_confidence *= 0.6  # 严重缩量（0.2-0.3x），权重保留60%（从0.5提高）
                logger.warning(f"⚠️ 严重缩量<0.3x，形态置信度降低：{base_confidence:.2f}")
            elif volume_analysis and volume_analysis.get('volume_ratio', 1.0) < 0.5:
                base_confidence *= 0.75  # 普通缩量（0.3-0.5x），权重保留75%（从0.7提高）
            
            # 3. 震荡市场调整（震荡市场形态不可靠）
            market_state = layer1.get('market_state', {})
            if market_state.get('state') == 'ranging' or \
               (layer1.get('trend_clarity', 0) < 0.4):  # 趋势不清晰也视为震荡
                base_confidence *= 0.7  # 震荡市场，权重降低30%
                logger.warning(f"⚠️ 震荡市场，形态置信度降低：{base_confidence:.2f}")
            
            # 🔥 新增：价格动量检查（市场节奏感）- 防止"涨的时候急着做空"
            momentum_penalty = 0
            
            # 检查1h趋势方向
            momentum_1h = layer1.get('1h_change_pct', 0)
            
            # 检查5m短期动量
            metrics = layer3.get('metrics', {})
            momentum_5m = metrics.get('momentum_3candles', 0)
            
            if pattern_direction == 'short':
                # 做空信号，检查价格是否还在涨（逆势）
                if momentum_1h > 0.02:  # 1h涨超过2%
                    momentum_penalty -= 0.15  # 扣15%
                    logger.warning(f"⚠️ 路线B：1h强势上涨{momentum_1h:.1%}，做空逆势，扣15%置信度")
                
                if momentum_5m > 0.001:  # 5m还在涨
                    momentum_penalty -= 0.10  # 扣10%
                    logger.warning(f"⚠️ 路线B：5m动量正值{momentum_5m:.2%}，价格还在涨，扣10%置信度")
            
            elif pattern_direction == 'long':
                # 做多信号，检查价格是否还在跌（逆势）
                if momentum_1h < -0.02:  # 1h跌超过2%
                    momentum_penalty -= 0.15  # 扣15%
                    logger.warning(f"⚠️ 路线B：1h强势下跌{momentum_1h:.1%}，做多逆势，扣15%置信度")
                
                if momentum_5m < -0.001:  # 5m还在跌
                    momentum_penalty -= 0.10  # 扣10%
                    logger.warning(f"⚠️ 路线B：5m动量负值{momentum_5m:.2%}，价格还在跌，扣10%置信度")
            
            final_confidence = base_confidence + volume_boost + mtf_boost + momentum_penalty + position_penalty + pattern_completion_penalty
            final_confidence = min(0.90, max(0.50, final_confidence))  # 🔥 限制最高90%（更现实）
            
            logger.info(f"📊 路线B置信度计算：形态{base_confidence:.0%} + 成交量{volume_boost:+.0%} + 多周期{mtf_boost:+.0%} + 动量{momentum_penalty:+.0%} + 位置{position_penalty:+.0%} + 完成度{pattern_completion_penalty:+.0%} = {final_confidence:.0%}")
            
            return {
                'action': pattern_direction,
                'confidence': final_confidence,
                'route': 'B - 形态突破',
                'pattern': best_pattern.pattern_type,
                'pattern_grade': best_pattern.grade,
                'breakout_quality': breakout_analysis.grade if breakout_analysis else 'N/A',
                'reason': f"{best_pattern.pattern_type}({best_pattern.grade})形态突破，{volume_reason}，多周期确认{mtf_confirmation.get('confirmation_rate', 0):.0%}",
                'details': {
                    'pattern_confidence': best_pattern.confidence,
                    'entry_zone': best_pattern.entry_zone,
                    'target_zone': best_pattern.target_zone,
                    'stop_loss': best_pattern.stop_loss
                }
            }
            
        except Exception as e:
            logger.error(f"❌ 路线B决策失败: {e}")
            return {
                'action': 'hold',
                'confidence': 0,
                'route': 'B - 形态突破',
                'reason': f'决策失败: {e}',
                'details': {}
            }
    
    def _calculate_position_value_curve(self, position: float, direction: str) -> float:
        """
        🔥 位置价值非线性曲线
        越接近边界，价值指数增长
        
        Returns:
            0-1的价值系数
        """
        # 🔥 修复：将position归一化到0-1范围，处理突破的情况（>100%或<0%）
        normalized_position = max(0, min(1.0, position))
        
        if direction == 'short':
            # 做空时，计算距离顶部的价值
            # 如果position > 1（突破上方），视为在极端顶部
            if position > 1.0:
                value = 1.0  # 突破上方，做空价值最大
            else:
                distance_from_top = 1.0 - normalized_position
                
                if normalized_position >= 0.85:
                    # 极端顶部：价值曲线陡峭（平方根）
                    # 确保不会计算负数的平方根
                    value = 1.0 - (abs(distance_from_top) ** 0.5)
                elif normalized_position >= 0.75:
                    value = 1.0 - (abs(distance_from_top) ** 0.7)
                elif normalized_position >= 0.65:
                    value = 1.0 - abs(distance_from_top)  # 线性
                else:
                    # 中部及以下：价值快速衰减
                    value = max(0, 0.3 - abs(distance_from_top))
        
        else:  # long
            # 做多时，计算距离底部的价值
            # 如果position < 0（突破下方），视为在极端底部
            if position < 0:
                value = 1.0  # 突破下方，做多价值最大
            else:
                if normalized_position <= 0.15:
                    value = 1.0 - (normalized_position ** 0.5)
                elif normalized_position <= 0.25:
                    value = 1.0 - (normalized_position ** 0.7)
                elif normalized_position <= 0.35:
                    value = 1.0 - normalized_position
                else:
                    value = max(0, 0.3 - normalized_position)
        
        return max(0, min(1.0, value))
    
    def _calculate_boundary_rejection_strength(
        self,
        layer3: Dict[str, Any],
        position: float,
        direction: str,
        current_price: float
    ) -> tuple:
        """
        🔥 边界拒绝强度检测（替代简单的Sweep）
        
        检测价格在边界的拒绝行为：
        1. 长影线（能量耗尽）
        2. 连续无法突破
        3. 快速回落/反弹
        4. 成交量萎缩
        
        Returns:
            (rejection_score, signals_detected)
        """
        rejection_signals = []
        
        if not layer3:
            return 0, []
        
        try:
            # 获取最近K线
            pa_analysis = layer3.get('price_action', {})
            pin_bar = pa_analysis.get('pin_bar', {})
            
            if direction == 'short' and position >= 0.75:
                # ═══ 检查顶部拒绝信号 ═══
                
                # 信号1：长上影线（经典拒绝）
                if pin_bar.get('type') == 'bearish':
                    tail_ratio = pin_bar.get('tail_ratio', 0)
                    if tail_ratio >= 2.0:
                        strength = min(0.04, tail_ratio / 50)  # 最多4%
                        rejection_signals.append(('long_upper_shadow', strength))
                        logger.info(f"✅ 边界拒绝1：长上影线({tail_ratio:.1f}倍) +{strength*100:.1f}%")
                
                # 信号2：连续K线无法突破（停顿）
                metrics = layer3.get('metrics', {})
                momentum_3c = metrics.get('momentum_3candles', 0)
                if abs(momentum_3c) < 0.002:  # 3根K线动量<0.2%
                    rejection_signals.append(('stall_at_top', 0.03))
                    logger.info(f"✅ 边界拒绝2：顶部停顿(动量{momentum_3c:.2%}) +3%")
                
                # 信号3：价格快速回落
                change_5m = layer3.get('metrics', {}).get('change_1candle', 0)
                if change_5m < -0.003:  # 最新K线跌>0.3%
                    rejection_signals.append(('quick_reversal', 0.04))
                    logger.info(f"✅ 边界拒绝3：快速回落({change_5m:.2%}) +4%")
                
                # 信号4：高位长阴线（能量耗尽）
                # 文章：区间内的长K线往往是能量耗尽
                if layer3.get('k_annotations'):
                    # 检查最近是否有大阴线
                    # 这里简化处理，通过momentum判断
                    if momentum_3c < -0.005:
                        rejection_signals.append(('exhaustion_candle', 0.03))
                        logger.info(f"✅ 边界拒绝4：能量耗尽K线 +3%")
            
            elif direction == 'long' and position <= 0.25:
                # ═══ 检查底部拒绝信号 ═══
                
                # 信号1：长下影线
                if pin_bar.get('type') == 'bullish':
                    tail_ratio = pin_bar.get('tail_ratio', 0)
                    if tail_ratio >= 2.0:
                        strength = min(0.04, tail_ratio / 50)
                        rejection_signals.append(('long_lower_shadow', strength))
                        logger.info(f"✅ 边界拒绝1：长下影线({tail_ratio:.1f}倍) +{strength*100:.1f}%")
                
                # 信号2：底部停顿
                metrics = layer3.get('metrics', {})
                momentum_3c = metrics.get('momentum_3candles', 0)
                if abs(momentum_3c) < 0.002:
                    rejection_signals.append(('stall_at_bottom', 0.03))
                    logger.info(f"✅ 边界拒绝2：底部停顿 +3%")
                
                # 信号3：快速反弹
                change_5m = layer3.get('metrics', {}).get('change_1candle', 0)
                if change_5m > 0.003:
                    rejection_signals.append(('quick_bounce', 0.04))
                    logger.info(f"✅ 边界拒绝3：快速反弹({change_5m:.2%}) +4%")
                
                # 信号4：低位长阳线
                if momentum_3c > 0.005:
                    rejection_signals.append(('exhaustion_candle', 0.03))
                    logger.info(f"✅ 边界拒绝4：能量耗尽K线 +3%")
            
            # 计算总分（有协同效应）
            if len(rejection_signals) >= 3:
                total = sum(s[1] for s in rejection_signals) * 1.2  # 3+信号协同
            elif len(rejection_signals) == 2:
                total = sum(s[1] for s in rejection_signals) * 1.1
            else:
                total = sum(s[1] for s in rejection_signals)
            
            return min(0.10, total), rejection_signals
        
        except Exception as e:
            logger.debug(f"边界拒绝检测失败: {e}")
            return 0, []
    
    def _decide_range_trading(
        self,
        layer1: Dict[str, Any] = None,         # 🔥 新增layer1用于AI判断
        layer2: Dict[str, Any] = None,
        layer3: Dict[str, Any] = None,
        volume_analysis: Optional[Dict[str, Any]] = None,
        current_price: Optional[float] = None,  # 🔥 新增当前价格参数
        v_reversal: Optional[Dict[str, Any]] = None,        # 🆕 V型反转
        key_levels: Optional[Dict[str, Any]] = None,        # 🆕 关键价位
        bounce_quality: Optional[Dict[str, Any]] = None,    # 🆕 反弹质量
        range_info: Optional[Dict[str, Any]] = None         # 🔥 新增：缓存的range_info
    ) -> Dict[str, Any]:
        """
        路线C：区间交易决策逻辑
        
        🔥🔥🔥 改进：优先使用震荡形态的边界
        
        主导：形态边界 或 Premium/Discount位置
        支持：ICT OB + Liquidity Sweep
        验证：PA Pin Bar（必须）
        """
        try:
            # 参数默认值处理
            layer1 = layer1 or {}
            layer2 = layer2 or {}
            layer3 = layer3 or {}
            
            # 🔥🔥🔥 初始化关键变量（确保所有代码路径都有默认值）
            zone_strength = 0.0
            position = 0.5
            effective_position = 0.5
            lower_bound = None
            upper_bound = None
            
            # 🔥🔥🔥 核心原则：获取多级区间位置
            # 优先使用传入的缓存range_info（避免重复计算和数据不一致）
            if range_info is None:
                # 如果没有传入，才从self获取（向后兼容）
                symbol = getattr(self, 'current_symbol', 'UNKNOWN')
                market_data = getattr(self, 'current_market_data', {})
                range_info = self._get_range_position(symbol, market_data) if hasattr(self, '_get_range_position') else None
                logger.warning(f"⚠️ range_info未传入，从self重新获取（可能导致数据不一致）")
            
            # ──────────────────────────────────
            # 🚨 Step -1: 检查区间状态（最高优先级）
            # ──────────────────────────────────
            
            # 🔥 新增：首先检查区间是否已失效
            if range_info and range_info.get('range_invalidated'):
                logger.error(f"❌ 区间已失效，不应该进入RANGE_TRADING！")
                return {
                    'action': 'hold',
                    'confidence': 0,
                    'reason': '区间已突破失效，等待新区间形成',
                    'strategy_used': 'range_trading_invalid'
                }
            
            # 🔥 新增：检查是否在等待新区间
            if range_info and range_info.get('new_range_forming'):
                logger.warning(f"⏳ 正在等待新区间形成，暂不交易")
                return {
                    'action': 'hold',
                    'confidence': 0,
                    'reason': '突破后等待新区间形成',
                    'strategy_used': 'awaiting_new_range'
                }
            
            # 🔥 新增：检查触碰对称性（防止将趋势误判为震荡）
            if range_info:
                touch_symmetry = range_info.get('touch_symmetry', 1.0)
                if touch_symmetry < 0.3 or touch_symmetry > 3.0:
                    logger.warning(f"⚠️ 触碰不对称(比例{touch_symmetry:.2f})，这可能是趋势而非震荡")
                    logger.info(f"   建议：谨慎交易或转为趋势跟随")
                    # 降低置信度，但不强制返回（可能是新形成的区间）
            
            # ──────────────────────────────────
            # Step 0: 检查是否有主导震荡形态
            # ──────────────────────────────────
            
            dominant_pattern = getattr(self, 'dominant_pattern', None)
            upper_bound = None
            lower_bound = None
            
            # 🎯 V3.0: 优先检查多级区间共振
            multi_resonance = False
            resonance_strength = 0.0
            
            # 🔥 初始化变量（必须在使用前定义）
            major_range = None
            minor_range = None
            
            # 从range_info获取大小区间
            if range_info and isinstance(range_info, dict):
                multi_level = range_info.get('multi_level', {})
                major_range = multi_level.get('major') or range_info
                minor_range = multi_level.get('minor')
            
            # 🔥🔥🔥 核心原则3：大区间优先于小区间
            # 获取大小区间位置用于方向判断
            major_position = None
            minor_position = None
            if major_range:
                major_position = major_range.get('position', 50) / 100  # 转换为0-1
            if minor_range:
                minor_position = minor_range.get('position', 50) / 100
            
            # 如果没有获取到位置，使用默认值
            if major_position is None:
                major_position = 0.5
            if minor_position is None:
                minor_position = major_position
            
            logger.info(f"🔍 多级区间位置：大区间{major_position*100:.0f}%，小区间{minor_position*100:.0f}%")
            
            # ═══════════════════════════════════════════════════════════
            # 🔥🔥🔥 核心改进：强趋势反逆势过滤（改动2）
            # ═══════════════════════════════════════════════════════════
            
            # 获取AI判断和趋势信息
            ai_phase = layer1.get('ai_market_phase', 'UNKNOWN')
            trend_clarity = layer1.get('trend_clarity', 0)
            ai_suggestion = layer1.get('ai_suggestion', 'hold')
            trend_4h = layer1.get('4h_direction', 0)
            trend_1h = layer1.get('1h_direction', 0)
            
            # 获取形态信息
            chart_patterns = getattr(self, 'current_chart_patterns', {})
            bullish_patterns = chart_patterns.get('bullish_patterns', []) if chart_patterns else []
            bearish_patterns = chart_patterns.get('bearish_patterns', []) if chart_patterns else []
            
            # 计算高质量形态数量
            high_quality_bullish = [p for p in bullish_patterns if hasattr(p, 'grade') and p.grade in ['A+', 'A']]
            high_quality_bearish = [p for p in bearish_patterns if hasattr(p, 'grade') and p.grade in ['A+', 'A']]
            
            logger.info(f"📊 趋势检查：AI={ai_phase}, clarity={trend_clarity:.0%}, suggestion={ai_suggestion}")
            logger.info(f"📊 形态检查：{len(high_quality_bullish)}个A级看涨, {len(high_quality_bearish)}个A级看跌")
            
            # ───────────────────────────────────────────────────────────
            # 检查1：强上升趋势中不做空（除非有明确反转信号）
            # ───────────────────────────────────────────────────────────
            
            if trend_clarity > 0.65 and ai_suggestion == 'long':
                # 强上升趋势
                logger.info(f"📈 检测到强上升趋势（clarity={trend_clarity:.0%}）")
                
                if major_position > 0.75:  # 在高位
                    logger.warning(f"⚠️ 高位({major_position*100:.0f}%)但强上升趋势")
                    
                    # 检查是否有足够的反转证据
                    reversal_signals = 0
                    reversal_reasons = []
                    
                    # 1. 高质量看跌形态
                    if len(high_quality_bearish) >= 1:
                        reversal_signals += 2
                        reversal_reasons.append(f"{len(high_quality_bearish)}个A级看跌形态")
                    
                    # 2. Price Action反转信号
                    pa_signals = layer3.get('price_action', {})
                    if pa_signals:
                        pa_type = pa_signals.get('pattern_type', '')
                        if 'bearish' in pa_type.lower() or '看跌' in pa_type.lower():
                            quality = pa_signals.get('quality', 'medium')
                            if quality in ['excellent', 'good']:
                                reversal_signals += 1
                                reversal_reasons.append(f"看跌PA({quality})")
                    
                    # 3. 成交量背离
                    if volume_analysis:
                        summary = volume_analysis.get('summary', '')
                        if '背离' in summary and '看跌' in summary:
                            reversal_signals += 1
                            reversal_reasons.append("成交量看跌背离")
                    
                    logger.info(f"🔍 反转信号数量：{reversal_signals}, 原因：{reversal_reasons}")
                    
                    if reversal_signals < 2:
                        # 反转信号不足，不做空
                        logger.info(f"⚪ 反转信号不足（{reversal_signals}/2），不在强上升趋势中逆势做空")
                        logger.info(f"💡 建议：等待回调到{major_position*0.7:.0f}%-{major_position*0.8:.0f}%区域做多")
                        return {
                            'action': 'hold',
                            'confidence': 0.0,
                            'reasoning': f"强上升趋势（clarity={trend_clarity:.0%}）在高位({major_position*100:.0f}%)，"
                                       f"但反转信号不足（{reversal_signals}/2），不逆势做空。"
                                       f"等待明确反转信号或回调做多。",
                            'regime': 'RANGE_TRADING'
                        }
                    else:
                        logger.info(f"✅ 有{reversal_signals}个反转信号，允许尝试逆势做空")
                        logger.info(f"   反转证据：{', '.join(reversal_reasons)}")
            
            # ───────────────────────────────────────────────────────────
            # 检查2：强下降趋势中不做多（除非有明确反转信号）
            # ───────────────────────────────────────────────────────────
            
            if trend_clarity > 0.65 and ai_suggestion == 'short':
                logger.info(f"📉 检测到强下降趋势（clarity={trend_clarity:.0%}）")
                
                if major_position < 0.25:  # 在低位
                    logger.warning(f"⚠️ 低位({major_position*100:.0f}%)但强下降趋势")
                    
                    # 检查反转信号
                    reversal_signals = 0
                    reversal_reasons = []
                    
                    if len(high_quality_bullish) >= 1:
                        reversal_signals += 2
                        reversal_reasons.append(f"{len(high_quality_bullish)}个A级看涨形态")
                    
                    pa_signals = layer3.get('price_action', {})
                    if pa_signals:
                        pa_type = pa_signals.get('pattern_type', '')
                        if 'bullish' in pa_type.lower() or '看涨' in pa_type.lower():
                            quality = pa_signals.get('quality', 'medium')
                            if quality in ['excellent', 'good']:
                                reversal_signals += 1
                                reversal_reasons.append(f"看涨PA({quality})")
                    
                    if volume_analysis:
                        summary = volume_analysis.get('summary', '')
                        if '背离' in summary and '看涨' in summary:
                            reversal_signals += 1
                            reversal_reasons.append("成交量看涨背离")
                    
                    logger.info(f"🔍 反转信号数量：{reversal_signals}, 原因：{reversal_reasons}")
                    
                    if reversal_signals < 2:
                        logger.info(f"⚪ 反转信号不足（{reversal_signals}/2），不在强下降趋势中逆势做多")
                        logger.info(f"💡 建议：等待反弹到{major_position*1.3:.0f}%-{major_position*1.5:.0f}%区域做空")
                        return {
                            'action': 'hold',
                            'confidence': 0.0,
                            'reasoning': f"强下降趋势（clarity={trend_clarity:.0%}）在低位({major_position*100:.0f}%)，"
                                       f"但反转信号不足（{reversal_signals}/2），不逆势做多。"
                                       f"等待明确反转信号或反弹做空。",
                            'regime': 'RANGE_TRADING'
                        }
                    else:
                        logger.info(f"✅ 有{reversal_signals}个反转信号，允许尝试逆势做多")
                        logger.info(f"   反转证据：{', '.join(reversal_reasons)}")
            
            # ═══════════════════════════════════════════════════════════
            # 继续原有的逻辑
            # ═══════════════════════════════════════════════════════════
            
            if dominant_pattern and dominant_pattern.get('type') == '共振':
                # 多级共振模式
                multi_resonance = True
                resonance_strength = dominant_pattern.get('strength', 0.5)
                zone_strength = resonance_strength  # 🔥 共振强度就是区域强度
                
                # 使用小区间边界（更精确）
                if dominant_pattern.get('range') and 'minor' in dominant_pattern['range']:
                    lower_bound, upper_bound = dominant_pattern['range']['minor']
                    logger.info(f"🔥🔥 使用多级共振小区间: ${lower_bound:.2f}-${upper_bound:.2f} (强度{resonance_strength:.2f})")
                elif dominant_pattern.get('range') and 'major' in dominant_pattern['range']:
                    lower_bound, upper_bound = dominant_pattern['range']['major']
                    logger.info(f"🔥 使用多级共振大区间: ${lower_bound:.2f}-${upper_bound:.2f}")
            
            # 🔥🔥🔥 如果有震荡形态，使用形态边界
            elif dominant_pattern and dominant_pattern['type'] == '震荡' and dominant_pattern['range']:
                lower_bound, upper_bound = dominant_pattern['range']
                logger.info(f"📦 使用{dominant_pattern['level']}震荡形态边界: ${lower_bound:.2f}-${upper_bound:.2f}")
                
                # 计算在形态内的位置（使用独立变量pattern_position，不覆盖position）
                pattern_position = 0.5  # 默认值
                if current_price and lower_bound and upper_bound and upper_bound > lower_bound:
                    pattern_position = (current_price - lower_bound) / (upper_bound - lower_bound)
                    zone_strength = dominant_pattern.get('strength', 0.7)  # 形态强度就是区间强度
                else:
                    # 使用原来的Premium/Discount
                    premium_discount = layer2.get('premium_discount', {})
                    pattern_position = premium_discount.get('current_position', 0.5)
                    zone_strength = premium_discount.get('zone_strength', 0)
                # 🔥 将pattern_position赋值给position，但后续会被effective_position覆盖
                position = pattern_position
            else:
                # 没有震荡形态，使用原来的逻辑
                premium_discount = layer2.get('premium_discount', {})
                position = premium_discount.get('current_position', 0.5)
                zone_strength = premium_discount.get('zone_strength', 0)
            
            # 🔥🔥🔥 核心原则4：中部位置绝对不做
            # 🔥🔥🔥 智能区间选择（考虑触碰次数和位置一致性）
            
            # 获取区间触碰次数（验证程度）
            major_touches = 0
            minor_touches = 0
            if major_range and isinstance(major_range, dict):
                touches_dict = major_range.get('touches', {})
                if isinstance(touches_dict, dict):
                    major_touches = touches_dict.get('high', 0) + touches_dict.get('low', 0)
                else:
                    # 旧格式兼容
                    major_touches = major_range.get('touch_high', 0) + major_range.get('touch_low', 0)
            if minor_range and isinstance(minor_range, dict):
                touches_dict = minor_range.get('touches', {})
                if isinstance(touches_dict, dict):
                    minor_touches = touches_dict.get('high', 0) + touches_dict.get('low', 0)
                else:
                    # 旧格式兼容
                    minor_touches = minor_range.get('touch_high', 0) + minor_range.get('touch_low', 0)
            
            # 计算位置差异
            position_difference = abs(major_position - minor_position) if (major_position is not None and minor_position is not None and major_range and minor_range) else 0
            
            # 🔥 智能选择有效区间
            use_major = True  # 默认使用大区间
            
            if position_difference > 30:
                logger.warning(f"⚠️ 大小区间位置差异过大: 大区间{major_position*100:.0f}% vs 小区间{minor_position*100:.0f}% (差异{position_difference:.0f}%)")
                
                # 🔥 改进：考虑震荡验证的可靠性评估
                major_oscillated = major_range.get('oscillation_validated', False) if major_range else False
                minor_oscillated = minor_range.get('oscillation_validated', False) if minor_range else False
                
                # 评分权重：震荡验证50% + 有效性30% + 触碰20%
                major_score = 0
                minor_score = 0
                
                if major_range:
                    major_score = (50 if major_oscillated else major_range.get('crosses', 0) * 5) + \
                                 major_range.get('validity_score', 50) * 0.3 + \
                                 min(20, major_touches * 1)
                
                if minor_range:
                    minor_score = (50 if minor_oscillated else minor_range.get('crosses', 0) * 5) + \
                                 minor_range.get('validity_score', 50) * 0.3 + \
                                 min(20, minor_touches * 1)
                
                logger.info(f"📊 区间可靠性评分: 大区间={major_score:.0f} (震荡={major_oscillated}, 触碰{major_touches}), 小区间={minor_score:.0f} (震荡={minor_oscillated}, 触碰{minor_touches})")
                
                # 震荡验证优先级最高
                if minor_oscillated and not major_oscillated:
                    use_major = False
                    logger.info(f"✅ 使用小区间（震荡验证通过），大区间可能是趋势而非区间")
                elif major_oscillated and not minor_oscillated:
                    use_major = True
                    logger.info(f"✅ 使用大区间（震荡验证通过），小区间可能在突破")
                # 都有震荡或都没震荡，比较得分
                elif minor_score > major_score + 20:
                    use_major = False
                    logger.info(f"✅ 使用小区间位置({minor_position*100:.0f}%)，因为可靠性更高(+{minor_score-major_score:.0f}分)")
                # 如果差异太大且都没有震荡验证，拒绝交易
                elif position_difference > 40 and not major_oscillated and not minor_oscillated:
                    logger.error(f"❌ 区间严重不一致且都未通过震荡验证，拒绝交易！")
                    return {
                        'action': 'hold',
                        'confidence': 0,
                        'route': 'C - 区间交易',
                        'reason': f'大小区间位置严重不一致(差异{position_difference:.0f}%)且无震荡验证，等待同步',
                        'details': {
                            'major_position': major_position * 100,
                            'minor_position': minor_position * 100,
                            'position_difference': position_difference,
                            'major_touches': major_touches,
                            'minor_touches': minor_touches
                        }
                    }
                else:
                    logger.info(f"⚠️ 位置差异大但使用大区间（更稳定）")
            else:
                # 位置差异不大，但仍根据触碰次数微调
                if minor_touches > major_touches * 1.5 and minor_range:
                    logger.info(f"📌 小区间触碰更频繁({minor_touches} vs {major_touches})，考虑小区间位置")
                    # 加权平均：大区间60%，小区间40%
                    effective_position = major_position * 0.6 + minor_position * 0.4
                    logger.info(f"📊 使用加权位置: {effective_position*100:.0f}% (大区间60% + 小区间40%)")
                else:
                    use_major = True
            
            # 决定最终使用的位置
            # 🔥 修复：统一使用0-1范围，显示时才转换为百分比
            if use_major:
                effective_position = major_position if major_position is not None else position
                logger.info(f"📍 使用大区间位置: {effective_position*100:.0f}%")
            else:
                effective_position = minor_position if minor_position is not None else position
                logger.info(f"📍 使用小区间位置: {effective_position*100:.0f}%")
            
            # 🔥🔥🔥 核心原则4：中部位置绝对不做
            if 0.35 < effective_position < 0.65:
                logger.warning(f"⚠️ 有效位置在中部({effective_position*100:.0f}%)，拒绝区间交易！")
                return {
                    'action': 'hold',
                    'confidence': 0,
                    'route': 'C - 区间交易',
                    'reason': f'有效位置在中部({effective_position*100:.0f}%)，等待边界',
                    'details': {
                        'effective_position': effective_position * 100,
                        'major_position': major_position * 100 if major_position else None,
                        'minor_position': minor_position * 100 if minor_position else None,
                        'position_difference': position_difference,
                        'decision': 'use_major' if use_major else 'use_minor'
                    }
                }
            
            # 🔥🔥🔥 放宽区域强度要求（原50%，现30%）
            # 即使区间不太清晰，只要有一定强度就可以交易
            if zone_strength < 0.3:
                # 🔥 但如果价格在极端位置，即使区域强度低也考虑
                if effective_position >= 0.85 or effective_position <= 0.15:
                    logger.info(f"⚠️ 区域强度较低({zone_strength:.0%})，但价格在极端位置({effective_position*100:.0f}%)，继续评估")
                    zone_strength = 0.3  # 给个最低强度
                else:
                    return {
                        'action': 'hold',
                        'confidence': 0,
                        'route': 'C - 区间交易',
                        'reason': f'区间边界不清晰（强度{zone_strength:.0%}<30%）',
                        'details': {}
                    }
            
            # 🔥🔥🔥 核心原则1：位置决定方向
            direction = None
            position_reason = ""
            position_allowed_direction = None
            
            # 首先根据大区间位置确定允许的方向
            if effective_position <= 0.35:
                position_allowed_direction = 'long'
                logger.info(f"✅ 大区间底部位置({effective_position*100:.0f}%)，只允许做多")
            elif effective_position >= 0.65:
                position_allowed_direction = 'short'
                logger.info(f"✅ 大区间顶部位置({effective_position*100:.0f}%)，只允许做空")
            
            # 🔥 如果有形态边界，使用更精确的判断
            if upper_bound and lower_bound:
                # 顶部附近（距离上边界<2%）→ 做空
                if current_price and current_price > upper_bound * 0.98:
                    # 🔥🔥🔥 核心原则1：检查是否允许做空
                    if position_allowed_direction and position_allowed_direction != 'short':
                        logger.warning(f"⚠️ 形态上边界但大区间位置不允许做空（{effective_position*100:.0f}%）")
                        direction = None
                    else:
                        direction = 'short'
                        position_reason = f"形态上边界${upper_bound:.2f}附近"
                # 底部附近（距离下边界<2%）→ 做多
                elif current_price and current_price < lower_bound * 1.02:
                    # 🔥🔥🔥 核心原则1：检查是否允许做多
                    if position_allowed_direction and position_allowed_direction != 'long':
                        logger.warning(f"⚠️ 形态下边界但大区间位置不允许做多（{effective_position*100:.0f}%）")
                        direction = None
                    else:
                        direction = 'long'
                        position_reason = f"形态下边界${lower_bound:.2f}附近"
                else:
                    # 中间位置，使用形态内的相对位置判断（需要重新计算）
                    pattern_relative_position = 0.5  # 默认中间
                    if current_price and lower_bound and upper_bound and upper_bound > lower_bound:
                        pattern_relative_position = (current_price - lower_bound) / (upper_bound - lower_bound)
                    
                    if pattern_relative_position >= 0.85:  # 靠近上边界
                        if position_allowed_direction != 'short':
                            direction = None
                        else:
                            direction = 'short'
                            position_reason = f"靠近形态顶部({pattern_relative_position*100:.0f}%)"
                    elif pattern_relative_position <= 0.15:  # 靠近下边界
                        if position_allowed_direction != 'long':
                            direction = None
                        else:
                            direction = 'long'
                            position_reason = f"靠近形态底部({pattern_relative_position*100:.0f}%)"
            else:
                # 没有形态边界，使用改进判断
                # 🔥🔥🔥 核心原则1：位置决定方向（使用大区间位置）
                if effective_position >= 0.65:  # Premium区域
                    if position_allowed_direction == 'short':
                        direction = 'short'
                        position_reason = f"Premium区域({effective_position*100:.0f}%)"
                    else:
                        logger.warning(f"⚠️ Premium区域但大区间不允许做空")
                        direction = None
                elif effective_position <= 0.35:  # Discount区域
                    if position_allowed_direction == 'long':
                        direction = 'long'
                        position_reason = f"Discount区域({effective_position*100:.0f}%)"
                    else:
                        logger.warning(f"⚠️ Discount区域但大区间不允许做多")
                        direction = None
                # 注意：35%-65%的中部位置已经在前面被过滤掉了，不会走到这里
            
            # 中间区域 → 观望
            if direction is None:
                # 🔥 修复：使用effective_position而不是position
                return {
                    'action': 'hold',
                    'confidence': 0,
                    'route': 'C - 区间交易',
                    'reason': f'价格在区间中部({effective_position*100:.0f}%)，等待到达边界',
                    'details': {
                        'effective_position': effective_position * 100,
                        'major_position': major_position * 100 if major_position else None,
                        'minor_position': minor_position * 100 if minor_position else None,
                        'zone_strength': zone_strength
                    }
                }
            
            # ──────────────────────────────────
            # Step 3: PA Pin Bar确认（优选但非必须）
            # ──────────────────────────────────
            
            pa_analysis = layer3.get('price_action', {})
            pin_bar = pa_analysis.get('pin_bar', {})
            
            pa_confirmed = False
            pa_quality_boost = 0
            
            # 🔥 新增：极端位置或AI建议方向一致时不强制要求Pin Bar
            # 使用effective_position（实际的大区间位置）而不是position
            is_extreme_position = (effective_position >= 0.75 or effective_position <= 0.25)
            
            # 获取AI趋势建议
            ai_suggestion_direction = layer1.get('ai_suggestion', {}).get('preferred_direction')
            ai_confidence = layer1.get('ai_suggestion', {}).get('confidence', 0)
            
            # 🔥 新增：检查是否有反转形态
            has_reversal_pattern = False
            reversal_pattern_name = ""
            if dominant_pattern and dominant_pattern.get('pattern'):
                pattern = dominant_pattern['pattern']
                pattern_type = getattr(pattern, 'pattern_type', '').lower()
                # 检查是否为反转形态
                if any(x in pattern_type for x in ['wedge', 'double_top', 'double_bottom', 'head_shoulders']):
                    has_reversal_pattern = True
                    reversal_pattern_name = pattern_type
            
            if direction == 'short':
                # 🔥🔥🔥 首先检查是否有反向Pin Bar（优先级最高）
                if pin_bar.get('type') == 'bullish':
                    # Premium区域出现bullish pin bar是反转信号，绝对不能做空！
                    logger.error(f"❌ Premium区域({effective_position*100:.0f}%)出现看涨Pin Bar({pin_bar.get('quality')})，反转信号，拒绝做空")
                    return {
                        'action': 'hold',
                        'confidence': 0,
                        'route': 'C - 区间交易',
                        'reason': f'Premium区域出现看涨Pin Bar({pin_bar.get("quality")})，可能反转，不应做空',
                        'details': {
                            'position': effective_position,
                            'effective_position': effective_position,
                            'original_position': position,
                            'pin_bar_type': pin_bar.get('type'),
                            'conflict': 'bullish pin bar vs short direction'
                        }
                    }
                
                # 顶部需要看跌Pin Bar
                if pin_bar.get('type') == 'bearish' and pin_bar.get('quality') in ['excellent', 'good']:
                    # 🔥 新增：检查Pin Bar影线长度
                    pin_bar_tail_ratio = pin_bar.get('tail_ratio', 0)  # 影线/实体比例
                    if pin_bar_tail_ratio > 3.0:
                        # 影线过长，止损距离太远
                        logger.warning(f"⚠️ Pin Bar影线过长({pin_bar_tail_ratio:.1f}倍实体)，止损距离太远，降低权重")
                        # 不直接拒绝，但降低加成
                        pa_confirmed = True
                        pa_quality_boost = 0.05  # 降低加成
                    else:
                        pa_confirmed = True
                        pa_quality_boost = 0.15 if pin_bar.get('quality') == 'excellent' else 0.10
                elif is_extreme_position:
                    # 极端Premium区域（≥75%），但要确保没有反向Pin Bar
                    if not pin_bar.get('type'):  # 没有Pin Bar
                        pa_confirmed = True
                        logger.info(f"📍 极端Premium区域({effective_position*100:.0f}%)，无Pin Bar，可以做空")
                    # 如果有Pin Bar但不是bearish，已经在上面处理了
                elif ai_suggestion_direction == 'short' and ai_confidence >= 0.6:
                    # AI强烈建议做空，但仍要检查是否有反向Pin Bar
                    if pin_bar.get('type') != 'bullish':  # 不是看涨Pin Bar
                        pa_confirmed = True
                        logger.info(f"🤖 AI建议做空(置信度{ai_confidence:.0%})，无反向Pin Bar")
                elif has_reversal_pattern and any(x in reversal_pattern_name for x in ['rising_wedge', 'double_top', 'head_shoulders']):
                    # 🔥 新增：有看跌反转形态，但仍要检查是否有反向Pin Bar
                    if pin_bar.get('type') != 'bullish':  # 不是看涨Pin Bar
                        pa_confirmed = True
                        logger.info(f"📊 检测到看跌反转形态({reversal_pattern_name})，无反向Pin Bar")
            elif direction == 'long':
                # 🔥🔥🔥 首先检查是否有反向Pin Bar（优先级最高）
                if pin_bar.get('type') == 'bearish':
                    # Discount区域出现bearish pin bar是继续下跌信号，绝对不能做多！
                    logger.error(f"❌ Discount区域({effective_position*100:.0f}%)出现看跌Pin Bar({pin_bar.get('quality')})，下跌信号，拒绝做多")
                    return {
                        'action': 'hold',
                        'confidence': 0,
                        'route': 'C - 区间交易',
                        'reason': f'Discount区域出现看跌Pin Bar({pin_bar.get("quality")})，可能继续下跌，不应做多',
                        'details': {
                            'position': effective_position,
                            'effective_position': effective_position,
                            'original_position': position,
                            'pin_bar_type': pin_bar.get('type'),
                            'conflict': 'bearish pin bar vs long direction'
                        }
                    }
                
                # 底部需要看涨Pin Bar
                if pin_bar.get('type') == 'bullish' and pin_bar.get('quality') in ['excellent', 'good']:
                    # 🔥 新增：检查Pin Bar影线长度
                    pin_bar_tail_ratio = pin_bar.get('tail_ratio', 0)  # 影线/实体比例
                    if pin_bar_tail_ratio > 3.0:
                        # 影线过长，止损距离太远
                        logger.warning(f"⚠️ Pin Bar影线过长({pin_bar_tail_ratio:.1f}倍实体)，止损距离太远，降低权重")
                        # 不直接拒绝，但降低加成
                        pa_confirmed = True
                        pa_quality_boost = 0.05  # 降低加成
                    else:
                        pa_confirmed = True
                        pa_quality_boost = 0.15 if pin_bar.get('quality') == 'excellent' else 0.10
                elif is_extreme_position:
                    # 极端Discount区域（≤25%），但要确保没有反向Pin Bar
                    if not pin_bar.get('type'):  # 没有Pin Bar
                        pa_confirmed = True
                        logger.info(f"📍 极端Discount区域({effective_position*100:.0f}%)，无Pin Bar，可以做多")
                    # 如果有Pin Bar但不是bullish，已经在上面处理了
                elif ai_suggestion_direction == 'long' and ai_confidence >= 0.6:
                    # AI强烈建议做多，但仍要检查是否有反向Pin Bar
                    if pin_bar.get('type') != 'bearish':  # 不是看跌Pin Bar
                        pa_confirmed = True
                        logger.info(f"🤖 AI建议做多(置信度{ai_confidence:.0%})，无反向Pin Bar")
                elif has_reversal_pattern and any(x in reversal_pattern_name for x in ['falling_wedge', 'double_bottom', 'inverse_head_shoulders']):
                    # 🔥 新增：有看涨反转形态，但仍要检查是否有反向Pin Bar
                    if pin_bar.get('type') != 'bearish':  # 不是看跌Pin Bar
                        pa_confirmed = True
                        logger.info(f"📊 检测到看涨反转形态({reversal_pattern_name})，无反向Pin Bar")
            
            if not pa_confirmed:
                # 根据实际位置判断是否极端
                if is_extreme_position:
                    # 极端位置但其他条件不满足
                    reason = f'价格在{position_reason}（极端位置），但缺少确认信号（需要Pin Bar/AI建议/反转形态）'
                else:
                    # 非极端位置需要Pin Bar确认
                    reason = f'价格在{position_reason}（中间位置），需要Pin Bar确认'
                
                return {
                    'action': 'hold',
                    'confidence': 0,
                    'route': 'C - 区间交易',
                    'reason': reason,
                    'details': {
                        'position': effective_position,
                        'effective_position': effective_position,
                        'original_position': position,
                        'is_extreme': is_extreme_position,
                        'pa_confirmed': pa_confirmed
                    }
                }
            
            # ──────────────────────────────────
            # Step 4: 🔥🔥🔥 智能置信度计算系统
            # ──────────────────────────────────
            
            logger.info(f"🧠 开始智能置信度计算...")
            
            # ════════════════════════════════════════
            # 第一层：动态基础分（52%-63%）
            # ════════════════════════════════════════
            base = 0.52
            
            # 1.1 区间强度影响
            if zone_strength >= 0.7:
                base += 0.04
                logger.info(f"  ├─ 强区间(强度{zone_strength:.0%}) +4%")
            elif zone_strength >= 0.5:
                base += 0.03
                logger.info(f"  ├─ 中等区间(强度{zone_strength:.0%}) +3%")
            elif zone_strength >= 0.3:
                base += 0.01
                logger.info(f"  ├─ 弱区间(强度{zone_strength:.0%}) +1%")
            
            # 1.2 触碰次数影响（区间可靠性）
            touches = 0
            if dominant_pattern and dominant_pattern.get('pattern'):
                touches = getattr(dominant_pattern['pattern'], 'touches', 0)
            
            if touches >= 8:
                base += 0.04
                logger.info(f"  ├─ 多次验证({touches}次触碰) +4%")
            elif touches >= 6:
                base += 0.03
                logger.info(f"  ├─ 充分验证({touches}次触碰) +3%")
            elif touches >= 4:
                base += 0.02
            
            # 🎯 V3.0: 多级共振加成
            if multi_resonance and resonance_strength > 0:
                resonance_bonus = min(0.08, resonance_strength * 0.15)
                base += resonance_bonus
                logger.info(f"  ├─ 🔥 多级共振(强度{resonance_strength:.2f}) +{resonance_bonus*100:.0f}%")
                logger.info(f"  ├─ 基础验证({touches}次触碰) +2%")
            
            # 1.3 持续时间影响（区间惯性）
            duration = 0  # TODO: 从somewhere获取区间持续时间
            if duration >= 100:
                base += 0.03
                logger.info(f"  ├─ 长期区间({duration}根) +3%")
            elif duration >= 50:
                base += 0.02
                logger.info(f"  ├─ 中期区间({duration}根) +2%")
            
            base_confidence = min(0.63, base)
            logger.info(f"  └─ 动态基础分：{base_confidence:.0%}")
            
            # ════════════════════════════════════════
            # 第二层：位置价值曲线（0-12%）
            # ════════════════════════════════════════
            # 🔥 修复：确保传入的position是0-1范围（effective_position可能是百分比）
            normalized_position = effective_position / 100 if effective_position > 1 else effective_position
            position_value = self._calculate_position_value_curve(normalized_position, direction)
            position_boost = position_value * 0.12
            # 显示时转换为百分比
            display_position = effective_position * 100 if effective_position <= 1 else effective_position
            logger.info(f"  ├─ 位置价值({display_position:.0f}%)：{position_value:.2f} → +{position_boost*100:.1f}%")
            
            # ════════════════════════════════════════
            # 第三层：信号识别与协同
            # ════════════════════════════════════════
            signals_present = []
            signal_details = []
            
            # 核心信号 - 🔥🔥🔥 必须检查方向匹配
            if pin_bar.get('type') in ['bullish', 'bearish'] and pin_bar.get('quality') in ['excellent', 'good']:
                # 只有方向匹配的Pin Bar才是支持信号
                if (direction == 'short' and pin_bar.get('type') == 'bearish') or \
                   (direction == 'long' and pin_bar.get('type') == 'bullish'):
                    signals_present.append('pin_bar')
                    signal_details.append(f"{pin_bar.get('type')} Pin Bar({pin_bar.get('quality')})")
                else:
                    # 反向Pin Bar是强烈的警告信号，应该已经在上面被拒绝了
                    logger.error(f"❌ 检测到反向Pin Bar: {pin_bar.get('type')} vs {direction}，这不应该发生！")
            
            # OB支持
            closest_ob = layer2.get('closest_ob')
            if closest_ob and closest_ob.get('is_near'):
                if (direction == 'short' and closest_ob.get('type') == 'bearish') or \
                   (direction == 'long' and closest_ob.get('type') == 'bullish'):
                    signals_present.append('ob_support')
                    signal_details.append(f"OB支持({closest_ob.get('strength', 'weak')})")
            
            # Sweep（作为支持信号）
            if layer2.get('liquidity_sweep', {}).get('detected'):
                sweep_type = layer2['liquidity_sweep']['type']
                if (sweep_type == 'bullish_sweep' and direction == 'long') or \
                   (sweep_type == 'bearish_sweep' and direction == 'short'):
                    signals_present.append('sweep')
                    signal_details.append("Liquidity Sweep")
            
            # 反转形态
            if has_reversal_pattern:
                signals_present.append('reversal_pattern')
                signal_details.append(f"反转形态({reversal_pattern_name})")
            
            # 极端位置
            if effective_position >= 0.85 or effective_position <= 0.15:
                signals_present.append('extreme_position')
                signal_details.append(f"极端位置({effective_position*100:.0f}%)")
            
            # AI确认
            if ai_suggestion_direction == direction and ai_confidence >= 0.6:
                signals_present.append('ai_confirmation')
                signal_details.append(f"AI确认({ai_confidence:.0%})")
            
            # 区间质量
            if zone_strength >= 0.6:
                signals_present.append('zone_quality')
                signal_details.append(f"高质量区间")
            
            # 信号协同计算
            signal_count = len(signals_present)
            
            # 定义信号权重
            signal_weights = {
                'pin_bar': 0.12,
                'ob_support': 0.06,
                'sweep': 0.06,
                'reversal_pattern': 0.10,
                'extreme_position': 0.08,
                'ai_confirmation': 0.05,
                'zone_quality': 0.04
            }
            
            # 计算基础信号分
            base_signal_score = sum([signal_weights.get(s, 0) for s in signals_present])
            
            # 协同乘数（信号越多，乘数越大）
            if signal_count >= 4:
                synergy_multiplier = 1.25
                logger.info(f"  ├─ 多信号协同：{signal_count}个信号 ×1.25倍")
            elif signal_count == 3:
                synergy_multiplier = 1.2
                logger.info(f"  ├─ 中等协同：{signal_count}个信号 ×1.2倍")
            elif signal_count == 2:
                synergy_multiplier = 1.1
                logger.info(f"  ├─ 轻微协同：{signal_count}个信号 ×1.1倍")
            elif signal_count == 1:
                synergy_multiplier = 0.9  # 单一信号惩罚
                logger.info(f"  ├─ 单一信号：{signal_count}个信号 ×0.9倍（惩罚）")
            else:
                synergy_multiplier = 0.8
                logger.info(f"  ├─ 无信号：×0.8倍（重度惩罚）")
            
            signal_boost = min(0.20, base_signal_score * synergy_multiplier)
            logger.info(f"  └─ 信号协同分：{base_signal_score*100:.1f}% × {synergy_multiplier} = +{signal_boost*100:.1f}%")
            if signal_details:
                logger.info(f"     信号列表：{', '.join(signal_details)}")
            
            # ════════════════════════════════════════
            # 第3.5层：入场质量检查（新增）
            # ════════════════════════════════════════
            entry_quality = 0.3  # 默认值
            entry_quality_adjustment = 0
            
            # 从layer3获取入场质量
            if layer3 and layer3.get('entry_timing'):
                entry_quality = layer3['entry_timing'].get('quality', 0.3)
            
            # 根据入场质量调整置信度
            if entry_quality < 0.30:
                # 入场质量极低，强制减分
                entry_quality_adjustment = -0.20
                logger.info(f"  ├─ 入场质量极低({entry_quality:.2f}) -20%")
            elif entry_quality < 0.40:
                # 入场质量低，减分
                entry_quality_adjustment = -0.10
                logger.info(f"  ├─ 入场质量低({entry_quality:.2f}) -10%")
            elif entry_quality < 0.50:
                # 入场质量一般，轻微减分
                entry_quality_adjustment = -0.05
                logger.info(f"  ├─ 入场质量一般({entry_quality:.2f}) -5%")
            elif entry_quality >= 0.70:
                # 入场质量优秀，加分
                entry_quality_adjustment = 0.08
                logger.info(f"  ├─ 入场质量优秀({entry_quality:.2f}) +8%")
            else:  # 0.50 <= entry_quality < 0.70
                # 入场质量良好，不调整
                logger.info(f"  ├─ 入场质量良好({entry_quality:.2f}) 不调整")
            
            # ════════════════════════════════════════
            # 第四层：边界拒绝强度（0-10%）
            # ════════════════════════════════════════
            rejection_boost, rejection_signals = self._calculate_boundary_rejection_strength(
                layer3, position, direction, current_price
            )
            if rejection_boost > 0:
                logger.info(f"  └─ 边界拒绝强度：+{rejection_boost*100:.1f}% ({len(rejection_signals)}个拒绝信号)")
            
            # ════════════════════════════════════════
            # 第五层：风险调整（-20%~0%）
            # ════════════════════════════════════════
            risk_penalty = 0
            
            # 5.1 成交量风险
            volume_ratio = 1.0
            if volume_analysis:
                volume_5m = volume_analysis.get('5m', {})
                volume_15m = volume_analysis.get('15m', {})
                ratio_5m = volume_5m.get('ratio_to_average', 1.0)
                ratio_15m = volume_15m.get('ratio_to_average', 1.0)
                volume_ratio = min(ratio_5m, ratio_15m)
            else:
                volume_info = layer3.get('volume_info', {})
                volume_ratio = volume_info.get('volume_ratio', 1.0)
            
            if volume_ratio < 0.3:
                # 极度缩量：根据区间质量调整惩罚
                if zone_strength >= 0.6:
                    risk_penalty -= 0.08
                    logger.info(f"  ├─ 极度缩量({volume_ratio:.2f}x) -8%（区间优质减轻）")
                else:
                    risk_penalty -= 0.12
                    logger.info(f"  ├─ 极度缩量({volume_ratio:.2f}x) -12%")
            elif volume_ratio < 0.5:
                risk_penalty -= 0.05
                logger.info(f"  ├─ 缩量({volume_ratio:.2f}x) -5%")
            elif volume_ratio > 2.5:
                # 极度放量可能是突破前兆
                risk_penalty -= 0.03
                logger.info(f"  ├─ 极度放量({volume_ratio:.2f}x) -3%（可能假突破）")
            
            # 5.2 位置风险（离边界太远）
            if direction == 'short':
                if position < 0.65:
                    distance_penalty = (0.65 - position) * 0.15
                    risk_penalty -= distance_penalty
                    logger.info(f"  ├─ 位置不够高({position*100:.0f}%) -{distance_penalty*100:.1f}%")
            else:  # long
                if position > 0.35:
                    distance_penalty = (position - 0.35) * 0.15
                    risk_penalty -= distance_penalty
                    logger.info(f"  ├─ 位置不够低({position*100:.0f}%) -{distance_penalty*100:.1f}%")
            
            # 5.3 区间质量风险
            if zone_strength < 0.4:
                risk_penalty -= 0.06
                logger.info(f"  ├─ 区间不清晰(强度{zone_strength:.0%}) -6%")
            
            logger.info(f"  └─ 风险调整总计：{risk_penalty:+.0%}")
            
            # ════════════════════════════════════════
            # 最终置信度计算
            # ════════════════════════════════════════
            final_confidence = (
                base_confidence +
                position_boost +
                signal_boost +
                entry_quality_adjustment +  # 新增入场质量调整
                rejection_boost +
                risk_penalty
            )
            
            final_confidence = max(0.50, min(0.85, final_confidence))
            
            logger.info(f"")
            logger.info(f"📊 ═══════════════════════════════════════")
            logger.info(f"📊 路线C智能置信度计算：")
            logger.info(f"   基础分：     {base_confidence:.0%} (动态)")
            logger.info(f"   位置价值：   +{position_boost:.0%} (非线性)")
            logger.info(f"   信号协同：   +{signal_boost:.0%} (×{synergy_multiplier:.2f})")
            logger.info(f"   入场质量：   {entry_quality_adjustment:+.0%}")
            if multi_resonance:
                logger.info(f"   🔥共振加成：  +{resonance_bonus*100:.0f}% (多级)")
            logger.info(f"   边界拒绝：   +{rejection_boost:.0%}")
            logger.info(f"   风险调整：   {risk_penalty:+.0%}")
            logger.info(f"   ─────────────────────────────────────")
            logger.info(f"   最终置信度： {final_confidence:.0%}")
            logger.info(f"📊 ═══════════════════════════════════════")
            logger.info(f"")
            
            # 构建详细理由
            reason_parts = [position_reason]
            if signal_details:
                reason_parts.append(f"{len(signals_present)}个信号({', '.join(signal_details[:2])})")
            if rejection_signals:
                reason_parts.append(f"{len(rejection_signals)}个边界拒绝")
            
            return {
                'action': direction,
                'confidence': final_confidence,
                'route': 'C - 区间交易',
                'reason': '，'.join(reason_parts),
                'details': {
                    'position': effective_position,
                    'effective_position': effective_position,
                    'original_position': position,
                    'position_value': position_value,
                    'zone_strength': zone_strength,
                    'signal_count': signal_count,
                    'signals': signal_details,
                    'rejection_signals': len(rejection_signals),
                    'synergy_multiplier': synergy_multiplier
                }
            }
            
        except Exception as e:
            logger.error(f"❌ 路线C决策失败: {e}")
            return {
                'action': 'hold',
                'confidence': 0,
                'route': 'C - 区间交易',
                'reason': f'决策失败: {e}',
                'details': {}
            }
    
    def _check_hierarchical_entry(
        self,
        market_data: Dict[str, Any],
        layer1: Dict[str, Any],
        layer2: Dict[str, Any],
        layer3: Dict[str, Any],
        chart_patterns: Dict[str, List],
        regime: str
    ) -> Dict[str, Any]:
        """
        🔥 新增：层级入场检查（根据用户要求）
        按照 1h → 15m → 5m 顺序检查入场机会
        如果15m无法入场，使用4h形态判断趋势置信度
        
        核心原则：
        1. TREND_FOLLOWING模式：跟随趋势，寻找回踩入场点
        2. RANGE_TRADING模式：位置决定方向（底部只做多，顶部只做空）
        3. 形态必须新鲜（老形态只能参考）
        4. 大区间优先于小区间（大格局决定小操作）
        5. 中部位置绝对不做（仅限RANGE_TRADING模式）
        
        Returns:
            {
                'can_enter': bool,
                'entry_timeframe': str,  # '1h', '15m', '5m'
                'direction': str,  # 'long' or 'short'
                'confidence': float,
                'reason': str,
                'use_4h_patterns': bool  # 是否使用了4h形态
            }
        """
        result = {
            'can_enter': False,
            'entry_timeframe': None,
            'direction': 'hold',
            'confidence': 0.0,
            'reason': '未找到合适入场点',
            'use_4h_patterns': False
        }
        
        try:
            # 获取多周期K线数据
            multi_tf = market_data.get('multi_timeframe', {})
            klines_1h = multi_tf.get('1h', [])
            klines_15m = multi_tf.get('15m', [])
            klines_5m = multi_tf.get('5m', [])
            klines_4h = multi_tf.get('4h', [])
            current_price = float(market_data.get('price', {}).get('current', 0))
            
            # 🔥🔥🔥 根据不同regime采用不同的入场策略
            if regime == 'TREND_FOLLOWING':
                # ═══════════════════════════════════════════════════════════
                # 🔥 趋势跟随模式：跟随趋势方向，寻找回踩入场点
                # ═══════════════════════════════════════════════════════════
                logger.info(f"📈 趋势跟随模式：分析趋势方向和回踩机会")
                
                # 获取AI趋势判断
                ai_suggestion = layer1.get('ai_suggestion', {})
                ai_direction = ai_suggestion.get('preferred_direction', 'hold')
                trend_clarity = layer1.get('trend_clarity', 0)
                trend_alignment = layer1.get('alignment', 0)
                
                # 从AI推荐中获取策略置信度
                ai_recommendation = getattr(self, 'ai_recommendation', {})
                strategy_confidence = ai_recommendation.get('confidence', 0)
                
                # 趋势方向必须明确
                if ai_direction == 'hold' or trend_clarity < 0.5:
                    logger.warning(f"⚠️ 趋势不明确(clarity={trend_clarity:.0%})，等待")
                    result['reason'] = f"趋势不明确(clarity={trend_clarity:.0%})，等待明确信号"
                    return result
                
                logger.info(f"🎯 趋势方向：{ai_direction}, 清晰度：{trend_clarity:.0%}, AI置信度：{strategy_confidence:.0%}")
                
                # 设置允许的交易方向（只做顺势）
                position_allowed_direction = ai_direction
                
                # 跳过区间位置检查，直接进入形态和入场点分析
                logger.info(f"✅ TREND_FOLLOWING模式，跳过区间位置检查")
                
                # 设置effective_position为None，表示不基于位置判断
                effective_position = None
                breakthrough_mode = False
                
            elif regime in ['RANGE_TRADING', 'PATTERN_BREAKOUT', 'PATTERN_DOMINANT']:
                # ═══════════════════════════════════════════════════════════
                # 原有的区间交易逻辑
                # ═══════════════════════════════════════════════════════════
                # 🔥🔥🔥 核心检查1：位置判断（最高优先级）
                # 获取多级区间位置
                range_info = self._get_range_position(market_data.get('symbol', 'UNKNOWN'), market_data)
                if range_info and isinstance(range_info, dict):
                    multi_level = range_info.get('multi_level', {})
                    
                    # 大区间位置（最重要）
                    major_range = multi_level.get('major') or range_info
                    major_position = major_range.get('position', 50)
                    
                    # 小区间位置
                    minor_range = multi_level.get('minor')
                    minor_position = minor_range.get('position', 50) if minor_range else major_position
                    
                    # 🔥🔥🔥 智能区间选择（与_decide_range_trading保持一致）
                    
                    # 获取区间触碰次数
                    major_touches = major_range.get('touch_high', 0) + major_range.get('touch_low', 0)
                    minor_touches = minor_range.get('touch_high', 0) + minor_range.get('touch_low', 0) if minor_range else 0
                    
                    # 计算位置差异
                    position_difference = abs(major_position - minor_position) if minor_range else 0
                    
                    # 智能选择有效区间
                    if position_difference > 30:
                        logger.warning(f"⚠️ 大小区间位置差异过大: 大区间{major_position:.0f}% vs 小区间{minor_position:.0f}% (差异{position_difference:.0f}%)")
                        
                        # 🔥 改进：考虑震荡验证的可靠性评估
                        major_oscillated = major_range.get('oscillation_validated', False)
                        minor_oscillated = minor_range.get('oscillation_validated', False) if minor_range else False
                        
                        # 评分权重：震荡验证50% + 有效性30% + 触碰20%
                        major_score = (50 if major_oscillated else major_range.get('crosses', 0) * 5) + \
                                     major_range.get('validity_score', 50) * 0.3 + \
                                     min(20, major_touches * 1)
                        
                        minor_score = 0
                        if minor_range:
                            minor_score = (50 if minor_oscillated else minor_range.get('crosses', 0) * 5) + \
                                         minor_range.get('validity_score', 50) * 0.3 + \
                                         min(20, minor_touches * 1)
                        
                        # 震荡验证优先级最高
                        if minor_oscillated and not major_oscillated:
                            effective_position = minor_position
                            logger.info(f"✅ 使用小区间（震荡验证通过），大区间可能是趋势")
                        elif major_oscillated and not minor_oscillated:
                            effective_position = major_position
                            logger.info(f"✅ 使用大区间（震荡验证通过），小区间可能在突破")
                        elif minor_score > major_score + 20:
                            effective_position = minor_position
                            logger.info(f"✅ 使用小区间位置({effective_position:.0f}%)，因为可靠性更高")
                        elif position_difference > 40 and not major_oscillated and not minor_oscillated:
                            logger.error(f"❌ 区间严重不一致且都未通过震荡验证，拒绝交易")
                            result['reason'] = f"大小区间位置严重不一致(差异{position_difference:.0f}%)且无震荡验证，等待同步"
                            return result
                        else:
                            effective_position = major_position
                            logger.info(f"📍 使用大区间位置({effective_position:.0f}%)，更稳定")
                    else:
                        # 位置差异不大，根据触碰次数微调
                        if minor_touches > major_touches * 1.5 and minor_range:
                            effective_position = major_position * 0.6 + minor_position * 0.4
                            logger.info(f"📊 使用加权位置: {effective_position:.0f}% (大60%+小40%)")
                        else:
                            effective_position = major_position
                            logger.info(f"📍 使用大区间位置: {effective_position:.0f}%")
                else:
                    # 🔥 range_info无效，设置默认值
                    logger.warning(f"⚠️ 无法获取区间信息，设置默认位置50%")
                    effective_position = 50.0
                    # 继续执行，让后续逻辑决定是否交易
                
                # 🔥🔥🔥 核心原则4：中部位置绝对不做
                if 35 < effective_position < 65:
                    logger.warning(f"⚠️ 大区间中部位置({effective_position:.0f}%)，拒绝所有交易！")
                    result['reason'] = f"大区间中部位置({effective_position:.0f}%)，等待边界"
                    return result
                
                # 🔥🔥🔥 核心原则1：位置决定方向（但首先检查是否突破）
                position_allowed_direction = None
                breakthrough_mode = False
                breakthrough_direction = None
                
                if effective_position < 0 or effective_position > 100:
                    # 🔥🔥🔥 突破情况：不直接拒绝，而是检查AI趋势判断
                    logger.warning(f"⚠️ 价格已突破区间（位置{effective_position:.0f}%）")
                    
                    # 获取AI趋势判断
                    ai_trend = layer1.get('ai_suggestion', {}).get('preferred_direction', 'hold')
                    trend_clarity = layer1.get('trend_clarity', 0)
                    
                    # 判断突破方向
                    if effective_position > 100:
                        breakthrough_direction = 'long'  # 向上突破
                    else:
                        breakthrough_direction = 'short'  # 向下突破
                    
                    # 🔥 如果AI识别为强趋势且方向一致，允许追踪突破
                    if ai_trend == breakthrough_direction and trend_clarity >= 0.7:
                        logger.info(f"✅ 突破+强趋势一致({ai_trend}, {trend_clarity:.0%})，允许追踪")
                        breakthrough_mode = True
                        position_allowed_direction = breakthrough_direction
                    # 🔥 中等趋势：谨慎追踪，等待回踩
                    elif ai_trend == breakthrough_direction and trend_clarity >= 0.5:
                        logger.warning(f"⚠️ 突破+中等趋势({ai_trend}, {trend_clarity:.0%})，等待回踩")
                        result['reason'] = f"突破但趋势中等({trend_clarity:.0%})，等待回踩确认"
                        result['need_pullback'] = True
                        return result
                    # 🔥 弱趋势或趋势不一致：拒绝
                    else:
                        logger.error(f"❌ 突破但趋势弱或不一致(AI:{ai_trend}/{trend_clarity:.0%}，突破:{breakthrough_direction})")
                        result['reason'] = f"价格突破区间但趋势不支持(AI:{ai_trend}/{trend_clarity:.0%})"
                        return result
                elif effective_position <= 35:
                    position_allowed_direction = 'long'  # 底部只允许做多
                    logger.info(f"✅ 底部位置({effective_position:.0f}%)，只允许做多")
                elif effective_position >= 65:
                    position_allowed_direction = 'short'  # 顶部只允许做空
                    logger.info(f"✅ 顶部位置({effective_position:.0f}%)，只允许做空")
            else:
                # 无法获取位置信息，使用layer2的premium_discount
                premium_discount = layer2.get('premium_discount', {})
                effective_position = premium_discount.get('current_position', 0.5) * 100
                
                if 35 < effective_position < 65:
                    logger.warning(f"⚠️ 中部位置({effective_position:.0f}%)，拒绝交易！")
                    result['reason'] = f"中部位置({effective_position:.0f}%)，等待边界"
                    return result
                
                position_allowed_direction = 'long' if effective_position <= 35 else 'short' if effective_position >= 65 else None
            
            # 🔥 软否决：三层协调器的entry_quality会影响后续置信度计算
            # 但不直接拒绝，让后续逻辑综合判断
            entry_quality = layer3.get('ai_suggestion', {}).get('entry_quality', 1.0)
            if entry_quality == 0:
                logger.info(f"📝 三层协调器建议谨慎（entry_quality=0），将影响置信度")
            
            # ─────────────────────────────────────
            # Step 1: 检查1h能否入场（最优先）
            # ─────────────────────────────────────
            logger.info(f"🔍 === 开始层级入场检查（1h→15m→5m）===")
            logger.info(f"   允许方向：{position_allowed_direction or '未限制'}")
            
            if len(klines_1h) >= 20:
                # 检查1h图表形态（带位置和方向过滤）
                logger.debug(f"🔍 开始检查1h形态...")
                h1_patterns = self._filter_patterns_by_timeframe_with_position(chart_patterns, '1h', effective_position, position_allowed_direction)
                logger.info(f"📊 1h形态检查结果: has_signal={h1_patterns['has_signal']}, pattern={h1_patterns.get('pattern_name', 'None')}, is_reference={h1_patterns.get('is_reference', False)}")
                
                if h1_patterns['has_signal']:
                    # 🔥 区分直接入场和趋势参考
                    if not h1_patterns.get('is_reference', False):
                        # 新鲜形态，可以直接入场
                        # 检查1h的SMC结构（如OB、FVG等）
                        h1_smc_valid = self._check_timeframe_smc(klines_1h, current_price, h1_patterns['direction'])
                        logger.info(f"📊 1h SMC检查结果: valid={h1_smc_valid['valid']}, score={h1_smc_valid.get('score', 0)}")
                        
                        if h1_smc_valid['valid']:
                            base_confidence = h1_patterns['confidence'] if h1_patterns['confidence'] > 0 else 0.7
                            smc_score = h1_smc_valid['score'] if h1_smc_valid['score'] > 0 else 0.7
                            result['can_enter'] = True
                            result['entry_timeframe'] = '1h'
                            result['direction'] = h1_patterns['direction']
                            result['confidence'] = min(0.8, base_confidence * smc_score)
                            result['reason'] = f"1h形态（{h1_patterns['pattern_name']}）+ SMC确认"
                            result['breakthrough_mode'] = breakthrough_mode  # 🔥 标记是否为突破追踪模式
                            logger.info(f"✅ 1h直接入场信号: {result['reason']} @ {result['confidence']:.2f}置信度")
                            
                            if result['confidence'] < 0.5:
                                logger.warning(f"⚠️ 1h信号置信度太低({result['confidence']:.2f})，跳过")
                                result['can_enter'] = False
                                result['confidence'] = 0.0
                            else:
                                return result
                    else:
                        # 🔥 趋势参考形态，记录下来供15m/5m使用
                        result['h1_reference'] = {
                            'direction': h1_patterns['direction'],
                            'pattern': h1_patterns['pattern_name'],
                            'confidence': h1_patterns['confidence']
                        }
                        logger.info(f"📊 1h趋势参考形态: {h1_patterns['pattern_name']}，将用于辅助15m/5m判断")
                else:
                    logger.info(f"❌ 1h无有效形态或全部被过滤")
            else:
                logger.info(f"❌ 1h K线数据不足: 只有{len(klines_1h)}根（需要>=20）")
            
            # ─────────────────────────────────────
            # Step 2: 1h无法入场，检查15m
            # ─────────────────────────────────────
            
            if len(klines_15m) >= 40:
                # 检查15m图表形态（带位置和方向过滤）
                m15_patterns = self._filter_patterns_by_timeframe_with_position(chart_patterns, '15m', effective_position, position_allowed_direction)
                
                # 🔥 如果15m无明显形态，优先使用1h趋势参考，其次使用4h形态
                if not m15_patterns['has_signal']:
                    # 先检查是否有 1h趋势参考
                    if result.get('h1_reference'):
                        # 使用1h趋势参考指导15m入场
                        result['use_h1_reference'] = True
                        m15_patterns = {
                            'has_signal': True,
                            'direction': result['h1_reference']['direction'],
                            'confidence': result['h1_reference']['confidence'] * 0.8,  # 1h参考形态降权20%
                            'pattern_name': f"1h{result['h1_reference']['pattern']}趋势指导"
                        }
                        logger.info(f"📊 使用1h趋势参考形态指导15m入场")
                    elif len(klines_4h) >= 10:
                        # 没有1h参考，检查4h形态（也要带位置过滤）
                        h4_patterns = self._filter_patterns_by_timeframe_with_position(chart_patterns, '4h', effective_position, position_allowed_direction)
                        if h4_patterns['has_signal']:
                            # 使用4h形态指导15m入场方向
                            result['use_4h_patterns'] = True
                            m15_patterns = {
                                'has_signal': True,
                                'direction': h4_patterns['direction'],
                                'confidence': h4_patterns['confidence'] * 0.7,  # 4h形态降权30%
                                'pattern_name': f"4h{h4_patterns['pattern_name']}指导"
                            }
                            logger.info(f"📊 使用4h形态({h4_patterns['pattern_name']})指导15m入场")
                
                if m15_patterns['has_signal']:
                    # 🔥🔥🔥 核心双重检查：方向必须与位置一致
                    if position_allowed_direction and m15_patterns['direction'] != position_allowed_direction:
                        logger.error(f"❌ 15m形态方向({m15_patterns['direction']})与位置允许方向({position_allowed_direction})不一致，拒绝！")
                        if effective_position is not None:
                            logger.info(f"   形态：{m15_patterns['pattern_name']}，位置：{effective_position:.0f}%")
                        else:
                            logger.info(f"   形态：{m15_patterns['pattern_name']}，趋势模式")
                        # 不返回，继续检查5m
                    else:
                        # 检查15m的SMC结构
                        m15_smc = layer2  # 15m的SMC已在layer2中
                        if m15_smc.get('ai_suggestion', {}).get('has_valid_setup'):
                            # 🔥 修复：确保置信度计算正确
                            base_confidence = m15_patterns['confidence'] if m15_patterns['confidence'] > 0 else 0.65
                            smc_confidence = m15_smc.get('smc_confidence', 0.7) if m15_smc.get('smc_confidence', 0) > 0 else 0.7
                            calculated_confidence = min(0.75, base_confidence * smc_confidence)
                            
                            # 🔥 如果置信度太低，不应该入场
                            if calculated_confidence >= 0.5:
                                result['can_enter'] = True
                                result['entry_timeframe'] = '15m'
                                result['direction'] = m15_patterns['direction']
                                result['confidence'] = calculated_confidence
                                result['reason'] = f"15m形态（{m15_patterns['pattern_name']}）+ SMC结构"
                                result['breakthrough_mode'] = breakthrough_mode  # 🔥 标记是否为突破追踪模式
                                if result['use_4h_patterns']:
                                    result['reason'] += " [4h形态辅助]"
                                logger.info(f"✅ 15m入场信号: {result['reason']} @ {result['confidence']:.2f}置信度")
                                return result
                            else:
                                logger.warning(f"⚠️ 15m信号置信度太低({calculated_confidence:.2f})，继续检查5m")
            
            # ─────────────────────────────────────
            # Step 3: 15m也无法入场，检查5m
            # ─────────────────────────────────────
            
            if len(klines_5m) >= 60:
                # 5m主要看PA（Price Action）
                pa_analysis = layer3.get('price_action', {})
                pin_bar = pa_analysis.get('pin_bar', {})
                engulfing = pa_analysis.get('engulfing', {})
                
                # 检查Pin Bar
                if pin_bar.get('is_pin_bar') and pin_bar.get('quality') in ['excellent', 'good']:
                    direction = 'long' if pin_bar.get('type') == 'bullish' else 'short'
                    
                    # 5m入场需要更高的其他条件支持
                    # 检查是否有趋势支持（来自layer1）
                    trend_support = layer1.get('ai_suggestion', {}).get('preferred_direction', 'hold')
                    if trend_support == direction:
                        result['can_enter'] = True
                        result['entry_timeframe'] = '5m'
                        result['direction'] = direction
                        quality_score = 0.9 if pin_bar.get('quality') == 'excellent' else 0.7
                        result['confidence'] = min(0.65, quality_score * layer1.get('trend_clarity', 0.5))
                        result['reason'] = f"5m {pin_bar.get('quality')} Pin Bar + 趋势支持"
                        result['breakthrough_mode'] = breakthrough_mode  # 🔥 标记是否为突破追踪模式
                        logger.info(f"✅ 5m入场信号: {result['reason']} @ {result['confidence']:.2f}置信度")
                        return result
                
                # 检查Engulfing
                if engulfing.get('is_engulfing') and engulfing.get('quality') in ['excellent', 'good']:
                    direction = 'long' if engulfing.get('type') == 'bullish' else 'short'
                    trend_support = layer1.get('ai_suggestion', {}).get('preferred_direction', 'hold')
                    if trend_support == direction:
                        result['can_enter'] = True
                        result['entry_timeframe'] = '5m'
                        result['direction'] = direction
                        quality_score = 0.85 if engulfing.get('quality') == 'excellent' else 0.65
                        result['confidence'] = min(0.60, quality_score * layer1.get('trend_clarity', 0.5))
                        result['reason'] = f"5m {engulfing.get('quality')} Engulfing + 趋势支持"
                        result['breakthrough_mode'] = breakthrough_mode  # 🔥 标记是否为突破追踪模式
                        logger.info(f"✅ 5m入场信号: {result['reason']} @ {result['confidence']:.2f}置信度")
                        return result
            
            # ─────────────────────────────────────
            # Step 4: 所有时间框架都无法入场 → HOLD
            # ─────────────────────────────────────
            
            logger.info(f"⚪ 层级检查完成：1h/15m/5m均无合适入场点，建议HOLD")
            result['reason'] = "1h/15m/5m均无明确入场信号，等待更好机会"
            
        except Exception as e:
            logger.error(f"❌ 层级入场检查失败: {e}")
            import traceback
            logger.error(traceback.format_exc())
        
        return result
    
    def _filter_patterns_by_timeframe(self, chart_patterns: Dict[str, List], timeframe: str) -> Dict[str, Any]:
        """
        过滤特定时间框架的形态（使用差异化的年龄限制）
        """
        result = {
            'has_signal': False,
            'direction': 'hold',
            'confidence': 0.0,
            'pattern_name': '',
            'pattern_age': None,  # 记录形态年龄
            'is_reference': False  # 标记是否只作为趋势参考
        }
        
        if not chart_patterns:
            return result
        
        # 🔥 差异化的时间框架年龄限制
        AGE_LIMITS = {
            '4h': 60,   # 允许10天的形态（60根4h K线）
            '1h': 48,   # 允许2天的形态（48根1h K线）  
            '15m': 96,  # 允许1天的形态（96根15m K线）
            '5m': 120   # 允许10小时的形态（120根5m K线）
        }
        
        # 🔥 直接入场的年龄限制（更严格）
        DIRECT_ENTRY_AGE = {
            '4h': 24,   # 4天内的4h形态可直接入场
            '1h': 12,   # 12小时内的1h形态可直接入场
            '15m': 24,  # 6小时内的15m形态可直接入场
            '5m': 60    # 5小时内的5m形态可直接入场
        }
        
        age_limit = AGE_LIMITS.get(timeframe, 15)
        direct_entry_age = DIRECT_ENTRY_AGE.get(timeframe, 10)
        
        # 查找该时间框架的最佳形态
        best_pattern = None
        reference_pattern = None  # 趋势参考形态
        timeframe_patterns = []  # 记录该时间框架的所有形态
        
        for pattern in chart_patterns.get('bullish_patterns', []) + chart_patterns.get('bearish_patterns', []):
            # 先检查时间框架是否匹配
            if hasattr(pattern, 'timeframe') and pattern.timeframe == timeframe:
                timeframe_patterns.append(pattern)
                
                pattern_age = getattr(pattern, 'pattern_age', 0)
                
                # 🔥 根据时间框架使用不同的年龄限制
                if pattern_age > age_limit:
                    logger.debug(f"📉 过滤{timeframe}老形态: {pattern.pattern_type} age={pattern_age}根K线前 (限制={age_limit})")
                    continue  # 跳过太老的形态
                
                # 🔥 检查形态等级
                if pattern.grade not in ['A+', 'A', 'B']:
                    logger.debug(f"📉 {timeframe}形态等级太低: {pattern.pattern_type}({pattern.grade})")
                    continue
                
                # 🔥 判断是直接入场还是趋势参考
                if pattern_age <= direct_entry_age:
                    # 可直接入场的新鲜形态
                    if best_pattern is None or pattern.confidence > best_pattern.confidence:
                        best_pattern = pattern
                        result['is_reference'] = False
                else:
                    # 较老但仍有效的形态，作为趋势参考
                    if reference_pattern is None or pattern.confidence > reference_pattern.confidence:
                        reference_pattern = pattern
                    logger.info(f"📊 {timeframe}形态({pattern.pattern_type})年龄={pattern_age}，作为趋势参考")
        
        # 输出该时间框架的所有形态信息
        if timeframe_patterns:
            logger.debug(f"📊 {timeframe}共有{len(timeframe_patterns)}个形态: {[(p.pattern_type, getattr(p, 'pattern_age', 'N/A')) for p in timeframe_patterns]}")
        
        # 🔥 优先使用新鲜形态，其次使用参考形态（降权）
        if best_pattern:
            result['has_signal'] = True
            result['confidence'] = best_pattern.confidence
            result['pattern_name'] = best_pattern.pattern_type
            result['pattern_age'] = getattr(best_pattern, 'pattern_age', 0)
            result['direction'] = 'long' if best_pattern in chart_patterns.get('bullish_patterns', []) else 'short'
        elif reference_pattern and timeframe in ['1h', '4h']:  # 只有较大时间框架才使用参考形态
            result['has_signal'] = True
            result['confidence'] = reference_pattern.confidence * 0.7  # 降权30%
            result['pattern_name'] = f"{reference_pattern.pattern_type}(趋势参考)"
            result['pattern_age'] = getattr(reference_pattern, 'pattern_age', 0)
            result['direction'] = 'long' if reference_pattern in chart_patterns.get('bullish_patterns', []) else 'short'
            result['is_reference'] = True
            logger.info(f"📊 使用{timeframe}趋势参考形态: {reference_pattern.pattern_type}, 置信度={result['confidence']:.2f}")
        
        return result
    
    def _filter_patterns_by_timeframe_with_position(
        self, 
        chart_patterns: Dict[str, List], 
        timeframe: str,
        position: float,  # 当前位置（0-100）
        allowed_direction: str = None  # 允许的方向（'long', 'short', None）
    ) -> Dict[str, Any]:
        """
        🔥🔥🔥 新增：带位置和方向过滤的形态筛选
        核心原则：
        1. 位置决定方向（底部只看多，顶部只看空）
        2. 形态必须新鲜
        3. 形态方向必须与位置匹配
        """
        result = {
            'has_signal': False,
            'direction': 'hold',
            'confidence': 0.0,
            'pattern_name': '',
            'pattern_age': None,
            'is_reference': False
        }
        
        if not chart_patterns:
            return result
        
        # 形态年龄限制（核心原则2：形态必须新鲜）
        DIRECT_ENTRY_AGE = {
            '4h': 24,   # 4天内
            '1h': 12,   # 12小时内
            '15m': 24,  # 6小时内 
            '5m': 60    # 5小时内
        }
        
        REFERENCE_AGE = {
            '4h': 60,   # 10天内可作参考
            '1h': 48,   # 2天内可作参考
            '15m': 96,  # 1天内可作参考
            '5m': 120   # 10小时内可作参考
        }
        
        direct_age_limit = DIRECT_ENTRY_AGE.get(timeframe, 10)
        reference_age_limit = REFERENCE_AGE.get(timeframe, 30)
        
        # 查找符合条件的形态
        best_pattern = None
        reference_pattern = None
        
        for pattern in chart_patterns.get('bullish_patterns', []) + chart_patterns.get('bearish_patterns', []):
            # 检查时间框架
            if not (hasattr(pattern, 'timeframe') and pattern.timeframe == timeframe):
                continue
            
            # 获取形态信息
            pattern_age = getattr(pattern, 'pattern_age', 0)
            pattern_type = getattr(pattern, 'pattern_type', '').lower()
            pattern_grade = getattr(pattern, 'grade', 'C')
            
            # 判断形态方向
            is_bullish = pattern in chart_patterns.get('bullish_patterns', [])
            pattern_direction = 'long' if is_bullish else 'short'
            
            # 🔥🔥🔥 核心原则1：位置决定方向
            # 检查形态方向是否与允许方向一致
            if allowed_direction and pattern_direction != allowed_direction:
                logger.debug(f"📉 过滤{timeframe}形态: {pattern_type}，方向不符（需要{allowed_direction}，实际{pattern_direction}）")
                continue
            
            # 🔥🔥🔥 额外检查：形态与位置的逻辑一致性
            # 只在有位置信息时进行位置逻辑检查（RANGE_TRADING模式）
            if position is not None:
                # 底部区域（<35%）不应该有看跌反转形态
                if position <= 35:
                    if any(x in pattern_type for x in ['rising_wedge', 'double_top', 'head_shoulders']):
                        logger.warning(f"⚠️ 底部区域({position:.0f}%)出现看跌形态{pattern_type}，逻辑矛盾，过滤！")
                        continue
                # 顶部区域（>65%）不应该有看涨反转形态
                elif position >= 65:
                    if any(x in pattern_type for x in ['falling_wedge', 'double_bottom', 'inverse_head']):
                        logger.warning(f"⚠️ 顶部区域({position:.0f}%)出现看涨形态{pattern_type}，逻辑矛盾，过滤！")
                        continue
            
            # 🔥🔥🔥 核心原则2：形态必须新鲜
            if pattern_age > reference_age_limit:
                logger.debug(f"📉 过滤{timeframe}老形态: {pattern_type} age={pattern_age}根K线前 (限制={reference_age_limit})")
                continue
            
            # 检查形态等级
            if pattern_grade not in ['A+', 'A', 'B']:
                logger.debug(f"📉 {timeframe}形态等级太低: {pattern_type}({pattern_grade})")
                continue
            
            # 判断是直接入场还是参考形态
            if pattern_age <= direct_age_limit:
                # 新鲜形态，可直接入场
                if best_pattern is None or pattern.confidence > best_pattern.confidence:
                    best_pattern = pattern
            else:
                # 较老但仍有效的形态，作为参考
                if reference_pattern is None or pattern.confidence > reference_pattern.confidence:
                    reference_pattern = pattern
                    logger.info(f"📊 {timeframe}形态({pattern_type})年龄={pattern_age}，作为趋势参考")
        
        # 优先使用新鲜形态
        if best_pattern:
            result['has_signal'] = True
            result['confidence'] = best_pattern.confidence
            result['pattern_name'] = best_pattern.pattern_type
            result['pattern_age'] = getattr(best_pattern, 'pattern_age', 0)
            result['direction'] = 'long' if best_pattern in chart_patterns.get('bullish_patterns', []) else 'short'
            result['is_reference'] = False
            logger.info(f"✅ {timeframe}新鲜形态: {result['pattern_name']}，年龄={result['pattern_age']}根K线")
        elif reference_pattern and timeframe in ['1h', '4h']:
            # 只有较大时间框架才使用参考形态
            result['has_signal'] = True
            result['confidence'] = reference_pattern.confidence * 0.7  # 降低30%
            result['pattern_name'] = f"{reference_pattern.pattern_type}(趋势参考)"
            result['pattern_age'] = getattr(reference_pattern, 'pattern_age', 0)
            result['direction'] = 'long' if reference_pattern in chart_patterns.get('bullish_patterns', []) else 'short'
            result['is_reference'] = True
            logger.info(f"📊 使用{timeframe}参考形态: {reference_pattern.pattern_type}")
        
        return result
    
    def _check_timeframe_smc(self, klines: List, current_price: float, direction: str) -> Dict[str, Any]:
        """
        检查特定时间框架的SMC结构
        """
        result = {'valid': False, 'score': 0.0}
        
        try:
            # 这里简化实现，实际应该调用SmartMoneyAnalyzer
            # 检查是否有OB支撑/阻力
            if len(klines) >= 10:
                # 简单检查：价格是否在合理位置
                highs = [float(k[2]) if isinstance(k, list) else float(k.get('high', 0)) for k in klines[-10:]]
                lows = [float(k[3]) if isinstance(k, list) else float(k.get('low', 0)) for k in klines[-10:]]
                
                avg_high = sum(highs) / len(highs)
                avg_low = sum(lows) / len(lows)
                
                if direction == 'long':
                    # 做多：价格应该在中下部
                    if current_price < avg_high * 0.98:
                        result['valid'] = True
                        result['score'] = 0.7
                elif direction == 'short':
                    # 做空：价格应该在中上部
                    if current_price > avg_low * 1.02:
                        result['valid'] = True
                        result['score'] = 0.7
        
        except Exception as e:
            logger.warning(f"SMC检查失败: {e}")
        
        return result
    
    def _decide_pattern_dominant(
        self,
        dominant_pattern: Dict[str, Any],
        layer1: Dict[str, Any],
        layer2: Dict[str, Any],
        layer3: Dict[str, Any],
        current_price: float,
        volume_analysis: Optional[Dict[str, Any]] = None,
        chart_patterns: Optional[Dict[str, List]] = None
    ) -> Dict[str, Any]:
        """
        🔥🔥🔥 路线D：形态主导交易（新增）
        
        特点：
        - DB/DT/Wedge形态完成即交易
        - 不需要Pin Bar确认
        - 不需要多周期共振
        - 形态质量决定置信度
        
        置信度：
        - A+级DB/DT: 80%
        - A级DB/DT: 75%
        - B级DB/DT: 70%
        - Wedge: 65-70%
        """
        try:
            # 获取形态信息
            pattern = dominant_pattern.get('pattern')
            if not pattern:
                return {
                    'action': 'hold',
                    'confidence': 0,
                    'route': 'D - 形态主导',
                    'reason': '无有效形态',
                    'details': {}
                }
            
            # 确定交易方向
            pattern_type = pattern.pattern_type.lower()
            if 'double_bottom' in pattern_type or 'ascending' in pattern_type or 'bullish' in pattern_type:
                action = 'long'
            elif 'double_top' in pattern_type or 'descending' in pattern_type or 'bearish' in pattern_type:
                action = 'short'
            else:
                # 默认根据形态方向
                action = 'long' if pattern.direction == 'bullish' else 'short'
            
            # 计算基础置信度（根据形态质量）
            grade = pattern.grade
            if pattern_type in ['double_bottom', 'double_top']:
                # DB/DT形态给高置信度
                if grade == 'A+':
                    base_confidence = 0.80
                elif grade == 'A':
                    base_confidence = 0.75
                elif grade == 'B':
                    base_confidence = 0.70
                else:
                    base_confidence = 0.65
            elif 'wedge' in pattern_type:
                # Wedge形态（三推楔形胜率较高）
                if grade in ['A+', 'A']:
                    base_confidence = 0.75  # 从0.70提高到0.75
                else:
                    base_confidence = 0.70  # 从0.65提高到0.70
                logger.info(f"📐 楔形形态基础置信度提升（胜率较高）")
            else:
                # 其他形态
                if grade == 'A+':
                    base_confidence = 0.70
                elif grade == 'A':
                    base_confidence = 0.65
                else:
                    base_confidence = 0.60
            
            logger.info(f"🎯 {pattern.grade}级{pattern.pattern_type}形态 → 基础置信度{base_confidence:.0%}")
            
            # 🔥 新增：检查反转形态是否与AI趋势冲突
            ai_market_phase = layer1.get('ai_market_phase', '')
            is_reversal_pattern = any(x in pattern_type for x in [
                'double_top', 'double_bottom', 'head_shoulders', 
                'inverse_head_shoulders', 'rising_wedge', 'falling_wedge'
            ])
            
            if is_reversal_pattern:
                # 检查是否与趋势方向冲突
                if ('UPTREND' in ai_market_phase and action == 'short') or \
                   ('DOWNTREND' in ai_market_phase and action == 'long'):
                    logger.warning(f"⚠️ 反转形态与趋势冲突：{ai_market_phase} vs {action}")
                    base_confidence *= 0.7  # 降低30%置信度
                    logger.info(f"   置信度调整：{base_confidence:.0%}（趋势冲突-30%）")
            
            # ──────────────────────────────────
            # 加成项（可选，不是必须）
            # ──────────────────────────────────
            
            confidence_boost = 0
            
            # 1. 成交量支持（可选）
            if volume_analysis and volume_analysis.get('ratio', 1.0) > 1.5:
                confidence_boost += 0.05
                logger.info(f"✅ 成交量放大{volume_analysis['ratio']:.1f}x → +5%")
            
            # 2. 位置优势（可选）
            premium_discount = layer2.get('premium_discount', {})
            position = premium_discount.get('current_position', 0.5)
            
            if action == 'long' and position < 0.35:  # Discount区做多
                confidence_boost += 0.10
                logger.info(f"✅ Discount区({position:.0%})做多 → +10%")
            elif action == 'short' and position > 0.65:  # Premium区做空
                confidence_boost += 0.10
                logger.info(f"✅ Premium区({position:.0%})做空 → +10%")
            
            # 🔥 新增：楔形在极端位置额外加分
            if 'wedge' in pattern_type:
                # Rising wedge在区间顶部(>75%) 或 Falling wedge在区间底部(<25%)
                if ('rising_wedge' in pattern_type and position > 0.75) or \
                   ('falling_wedge' in pattern_type and position < 0.25):
                    confidence_boost += 0.05
                    logger.info(f"✅ 楔形在极端位置({position:.0%}) → +5%")
                # 楔形在区间边界附近（60-75%或25-40%）也有优势
                elif ('rising_wedge' in pattern_type and 0.60 < position <= 0.75) or \
                     ('falling_wedge' in pattern_type and 0.25 <= position < 0.40):
                    confidence_boost += 0.03
                    logger.info(f"✅ 楔形接近边界({position:.0%}) → +3%")
            
            # 3. 趋势支持（可选）
            trend_direction = layer1.get('ai_suggestion', {}).get('direction')
            if trend_direction == action:
                confidence_boost += 0.05
                logger.info(f"✅ 趋势支持 → +5%")
            
            # 4. 入场质量检查（新增）
            entry_quality_adjustment = 0
            entry_quality = 0.5  # 默认值
            
            # 从layer3获取入场质量
            if layer3 and layer3.get('entry_timing'):
                entry_quality = layer3['entry_timing'].get('quality', 0.5)
            
            # 形态交易也需要一定的入场质量
            if entry_quality < 0.35:
                entry_quality_adjustment = -0.10
                logger.info(f"⚠️ 入场质量低({entry_quality:.2f}) -10%")
            elif entry_quality < 0.45:
                entry_quality_adjustment = -0.05
                logger.info(f"⚠️ 入场质量一般({entry_quality:.2f}) -5%")
            elif entry_quality >= 0.65:
                entry_quality_adjustment = 0.05
                logger.info(f"✅ 入场质量优秀({entry_quality:.2f}) +5%")
            
            # 最终置信度
            final_confidence = min(0.90, base_confidence + confidence_boost + entry_quality_adjustment)
            
            # 获取形态的目标位和止损位
            entry_zone = getattr(pattern, 'entry_zone', None)
            target_zone = getattr(pattern, 'target_zone', None)
            stop_loss = getattr(pattern, 'stop_loss', None)
            
            logger.info(f"📊 路线D置信度：基础{base_confidence:.0%} + 加成{confidence_boost:.0%} + 质量{entry_quality_adjustment:.0%} = {final_confidence:.0%}")
            logger.info(f"   形态：{pattern.pattern_type}({pattern.grade})")
            logger.info(f"   入场：{entry_zone}")
            logger.info(f"   目标：{target_zone}")
            logger.info(f"   止损：{stop_loss}")
            
            return {
                'action': action,
                'confidence': final_confidence,
                'route': 'D - 形态主导',
                'pattern': pattern.pattern_type,
                'pattern_grade': pattern.grade,
                'reason': f"{pattern.grade}级{pattern.pattern_type}形态完成，直接交易",
                'details': {
                    'pattern_confidence': getattr(pattern, 'confidence', 0),
                    'entry_zone': entry_zone,
                    'target_zone': target_zone,
                    'stop_loss': stop_loss,
                    'timeframe': str(getattr(pattern, 'timeframe', ''))
                }
            }
            
        except Exception as e:
            logger.error(f"❌ 路线D决策失败: {e}")
            return {
                'action': 'hold',
                'confidence': 0,
                'route': 'D - 形态主导',
                'reason': f'决策失败: {e}',
                'details': {}
            }
    
    def _calculate_pattern_based_levels(
        self,
        pattern_data: dict,
        entry_price: float,
        action: str,
        confidence: float
    ) -> dict:
        """
        🔥 基于形态特性计算止损止盈建议
        
        核心原则：
        1. 不同形态有不同的止损止盈逻辑
        2. 确保盈亏比至少1.5:1
        3. 根据置信度动态调整
        
        Returns:
            {
                'stop_loss': {'price': xxx, 'pct': xxx, 'reason': xxx},
                'take_profits': [
                    {'price': xxx, 'pct': xxx, 'ratio': xxx, 'reason': xxx},
                    ...
                ]
            }
        """
        results = {'stop_loss': None, 'take_profits': []}
        
        if not pattern_data or 'patterns' not in pattern_data:
            return results
        
        # 找到主导形态
        dominant_pattern = None
        for patterns_list in pattern_data['patterns'].values():
            for p in patterns_list:
                if hasattr(p, 'is_dominant') and p.is_dominant:
                    dominant_pattern = p
                    break
            if dominant_pattern:
                break
        
        if not dominant_pattern:
            return results
        
        pattern_type = dominant_pattern.pattern_type.lower()
        
        # 基于形态类型计算止损止盈
        if 'double_bottom' in pattern_type or 'double_top' in pattern_type:
            # DB/DT形态：止损在颈线另一侧，止盈按形态高度
            neckline = getattr(dominant_pattern, 'neckline', None)
            pattern_height = getattr(dominant_pattern, 'pattern_height', None)
            
            if neckline and pattern_height:
                # 止损：颈线另一侧 + 缓冲
                buffer = 0.003  # 0.3%缓冲
                if action == 'long':
                    stop_price = neckline * (1 - buffer)
                else:
                    stop_price = neckline * (1 + buffer)
                
                stop_pct = abs(entry_price - stop_price) / entry_price
                
                # 限制止损范围
                max_stop_pct = 0.015  # 最大1.5%
                if stop_pct > max_stop_pct:
                    if action == 'long':
                        stop_price = entry_price * (1 - max_stop_pct)
                    else:
                        stop_price = entry_price * (1 + max_stop_pct)
                    stop_pct = max_stop_pct
                
                results['stop_loss'] = {
                    'price': stop_price,
                    'pct': stop_pct,
                    'reason': f"{pattern_type}颈线止损"
                }
                
                # 止盈：基于形态高度的倍数
                # 高置信度用更大倍数
                if confidence >= 0.75:
                    multiples = [1.0, 1.618, 2.0]
                else:
                    multiples = [0.8, 1.2, 1.5]
                
                for i, mult in enumerate(multiples, 1):
                    tp_distance = pattern_height * mult
                    if action == 'long':
                        tp_price = entry_price + tp_distance
                    else:
                        tp_price = entry_price - tp_distance
                    
                    tp_pct = abs(tp_price - entry_price) / entry_price
                    
                    # 计算R倍数
                    if stop_pct > 0:
                        ratio = tp_pct / stop_pct
                    else:
                        ratio = 1.5
                    
                    results['take_profits'].append({
                        'price': tp_price,
                        'pct': tp_pct,
                        'ratio': ratio,
                        'reason': f"{pattern_type}形态高度x{mult}"
                    })
        
        elif 'wedge' in pattern_type:
            # 楔形形态：止损在楔形边缘，止盈按突破预期
            if hasattr(dominant_pattern, 'upper_line') and hasattr(dominant_pattern, 'lower_line'):
                upper_price = dominant_pattern.upper_line[-1] if dominant_pattern.upper_line else entry_price
                lower_price = dominant_pattern.lower_line[-1] if dominant_pattern.lower_line else entry_price
                
                # 止损：楔形边缘外
                buffer = 0.002  # 0.2%缓冲
                if 'rising' in pattern_type or action == 'short':
                    stop_price = upper_price * (1 + buffer)
                else:
                    stop_price = lower_price * (1 - buffer)
                
                stop_pct = abs(entry_price - stop_price) / entry_price
                
                # 限制止损
                max_stop_pct = 0.012
                if stop_pct > max_stop_pct:
                    if action == 'long':
                        stop_price = entry_price * (1 - max_stop_pct)
                    else:
                        stop_price = entry_price * (1 + max_stop_pct)
                    stop_pct = max_stop_pct
                
                results['stop_loss'] = {
                    'price': stop_price,
                    'pct': stop_pct,
                    'reason': f"{pattern_type}边缘止损"
                }
                
                # 止盈：楔形高度的倍数
                wedge_height = abs(upper_price - lower_price)
                if confidence >= 0.70:
                    multiples = [1.0, 1.5, 2.0]
                else:
                    multiples = [0.8, 1.2, 1.5]
                
                for i, mult in enumerate(multiples, 1):
                    tp_distance = wedge_height * mult
                    if action == 'long':
                        tp_price = entry_price + tp_distance
                    else:
                        tp_price = entry_price - tp_distance
                    
                    tp_pct = abs(tp_price - entry_price) / entry_price
                    ratio = tp_pct / stop_pct if stop_pct > 0 else 1.5
                    
                    results['take_profits'].append({
                        'price': tp_price,
                        'pct': tp_pct,
                        'ratio': ratio,
                        'reason': f"{pattern_type}高度x{mult}"
                    })
        
        elif 'triangle' in pattern_type or 'rectangle' in pattern_type:
            # 三角形/矩形：止损在形态边缘，止盈按形态高度
            if hasattr(dominant_pattern, 'resistance') and hasattr(dominant_pattern, 'support'):
                resistance = dominant_pattern.resistance
                support = dominant_pattern.support
                pattern_height = abs(resistance - support)
                
                # 止损
                buffer = 0.003
                if action == 'long':
                    stop_price = support * (1 - buffer)
                else:
                    stop_price = resistance * (1 + buffer)
                
                stop_pct = abs(entry_price - stop_price) / entry_price
                
                # 限制止损
                max_stop_pct = 0.015
                if stop_pct > max_stop_pct:
                    if action == 'long':
                        stop_price = entry_price * (1 - max_stop_pct)
                    else:
                        stop_price = entry_price * (1 + max_stop_pct)
                    stop_pct = max_stop_pct
                
                results['stop_loss'] = {
                    'price': stop_price,
                    'pct': stop_pct,
                    'reason': f"{pattern_type}边缘止损"
                }
                
                # 止盈
                if confidence >= 0.70:
                    multiples = [0.8, 1.2, 1.618]
                else:
                    multiples = [0.6, 1.0, 1.2]
                
                for i, mult in enumerate(multiples, 1):
                    tp_distance = pattern_height * mult
                    if action == 'long':
                        tp_price = entry_price + tp_distance
                    else:
                        tp_price = entry_price - tp_distance
                    
                    tp_pct = abs(tp_price - entry_price) / entry_price
                    ratio = tp_pct / stop_pct if stop_pct > 0 else 1.5
                    
                    results['take_profits'].append({
                        'price': tp_price,
                        'pct': tp_pct,
                        'ratio': ratio,
                        'reason': f"{pattern_type}高度x{mult}"
                    })
        
        # 确保至少1.5:1的盈亏比
        if results['stop_loss'] and results['take_profits']:
            stop_pct = results['stop_loss']['pct']
            
            # 如果第一个止盈的盈亏比小于1.5，调整止盈
            for i, tp in enumerate(results['take_profits']):
                min_ratio = 1.5 if i == 0 else 2.0 if i == 1 else 2.5
                
                if tp['ratio'] < min_ratio:
                    # 调整止盈以达到最小盈亏比
                    new_tp_pct = stop_pct * min_ratio
                    
                    if action == 'long':
                        tp['price'] = entry_price * (1 + new_tp_pct)
                    else:
                        tp['price'] = entry_price * (1 - new_tp_pct)
                    
                    tp['pct'] = new_tp_pct
                    tp['ratio'] = min_ratio
                    tp['reason'] += f"(调整至{min_ratio}R)"
        
        return results
    
    def _apply_dynamic_adjustments(
        self,
        stop_loss: float,
        stop_pct: float,
        take_profits: List[Dict],
        entry_price: float,
        action: str,
        volume_analysis: Dict[str, Any],
        market_state: Dict[str, Any],
        confidence: float
    ) -> tuple:
        """
        🔥 动态调整止损止盈
        
        调整因素：
        1. 成交量状态（放量/缩量）
        2. 市场状态（趋势/震荡）
        3. 置信度
        4. 波动率
        
        Returns:
            (adjusted_stop_loss, adjusted_stop_pct, adjusted_take_profits)
        """
        # 初始值
        adjusted_stop_loss = stop_loss
        adjusted_stop_pct = stop_pct
        adjusted_take_profits = take_profits.copy()
        
        # ═════════════════════════════════════════
        # 1. 成交量调整
        # ═════════════════════════════════════════
        
        if volume_analysis:
            volume_ratio = volume_analysis.get('ratio', 1.0)
            
            if volume_ratio < 0.5:
                # 缩量：收紧止损，降低止盈预期
                logger.info(f"📉 缩量调整：成交量仅{volume_ratio:.1f}x，收紧止损15%，降低止盈10%")
                
                # 收紧止损15%
                if action == 'long':
                    adjusted_stop_loss = entry_price - (entry_price - stop_loss) * 0.85
                else:
                    adjusted_stop_loss = entry_price + (stop_loss - entry_price) * 0.85
                adjusted_stop_pct = abs(entry_price - adjusted_stop_loss) / entry_price
                
                # 降低止盈10%
                for tp in adjusted_take_profits:
                    if action == 'long':
                        tp['price'] = entry_price + (tp['price'] - entry_price) * 0.9
                    else:
                        tp['price'] = entry_price - (entry_price - tp['price']) * 0.9
                    tp['distance_pct'] = abs(tp['price'] - entry_price) / entry_price * 100
                    tp['ratio'] = tp['distance_pct'] / 100 / adjusted_stop_pct if adjusted_stop_pct > 0 else 1.5
                    
            elif volume_ratio > 2.0:
                # 放量：可以适当放宽
                logger.info(f"📈 放量调整：成交量{volume_ratio:.1f}x，放宽止损10%，提高止盈15%")
                
                # 放宽止损10%（但不超过2%）
                if action == 'long':
                    new_stop = entry_price - (entry_price - stop_loss) * 1.1
                else:
                    new_stop = entry_price + (stop_loss - entry_price) * 1.1
                
                new_stop_pct = abs(entry_price - new_stop) / entry_price
                if new_stop_pct <= 0.02:  # 不超过2%
                    adjusted_stop_loss = new_stop
                    adjusted_stop_pct = new_stop_pct
                
                # 提高止盈15%
                for tp in adjusted_take_profits:
                    if action == 'long':
                        tp['price'] = entry_price + (tp['price'] - entry_price) * 1.15
                    else:
                        tp['price'] = entry_price - (entry_price - tp['price']) * 1.15
                    tp['distance_pct'] = abs(tp['price'] - entry_price) / entry_price * 100
                    tp['ratio'] = tp['distance_pct'] / 100 / adjusted_stop_pct if adjusted_stop_pct > 0 else 1.5
        
        # ═════════════════════════════════════════
        # 2. 市场状态调整
        # ═════════════════════════════════════════
        
        if market_state:
            state = market_state.get('state', '')
            
            if '震荡' in state or 'RANGING' in state:
                # 震荡市：收紧止损，快速止盈
                logger.info(f"📊 震荡市调整：收紧止损10%，降低止盈目标")
                
                # 收紧止损
                if action == 'long':
                    adjusted_stop_loss = entry_price - (entry_price - adjusted_stop_loss) * 0.9
                else:
                    adjusted_stop_loss = entry_price + (adjusted_stop_loss - entry_price) * 0.9
                adjusted_stop_pct = abs(entry_price - adjusted_stop_loss) / entry_price
                
                # 调整止盈比例：更多仓位在第一档
                if len(adjusted_take_profits) >= 3:
                    adjusted_take_profits[0]['percentage'] = 80
                    adjusted_take_profits[1]['percentage'] = 15
                    adjusted_take_profits[2]['percentage'] = 5
                    
            elif '趋势' in state or 'TRENDING' in state:
                # 趋势市：可以持有更久
                logger.info(f"📈 趋势市调整：保持止损，提高远期止盈")
                
                # 调整止盈比例：更平均的分布
                if len(adjusted_take_profits) >= 3:
                    adjusted_take_profits[0]['percentage'] = 40
                    adjusted_take_profits[1]['percentage'] = 35
                    adjusted_take_profits[2]['percentage'] = 25
        
        # ═════════════════════════════════════════
        # 3. 置信度调整
        # ═════════════════════════════════════════
        
        if confidence < 0.6:
            # 低置信度：更保守
            logger.info(f"⚠️ 低置信度{confidence:.0%}调整：收紧止损，快速止盈")
            
            # 收紧止损5%
            if action == 'long':
                adjusted_stop_loss = entry_price - (entry_price - adjusted_stop_loss) * 0.95
            else:
                adjusted_stop_loss = entry_price + (adjusted_stop_loss - entry_price) * 0.95
            adjusted_stop_pct = abs(entry_price - adjusted_stop_loss) / entry_price
            
            # 第一档止盈占比提高到80%
            if adjusted_take_profits:
                adjusted_take_profits[0]['percentage'] = 80
                if len(adjusted_take_profits) > 1:
                    adjusted_take_profits[1]['percentage'] = 15
                if len(adjusted_take_profits) > 2:
                    adjusted_take_profits[2]['percentage'] = 5
        
        # ═════════════════════════════════════════
        # 4. 最终验证
        # ═════════════════════════════════════════
        
        # 确保止损不超过2%
        if adjusted_stop_pct > 0.02:
            if action == 'long':
                adjusted_stop_loss = entry_price * 0.98
            else:
                adjusted_stop_loss = entry_price * 1.02
            adjusted_stop_pct = 0.02
            logger.warning(f"⚠️ 止损超过2%，强制调整为2%")
        
        # 确保第一档止盈至少1.5R
        if adjusted_take_profits and adjusted_stop_pct > 0:
            tp1_ratio = adjusted_take_profits[0]['distance_pct'] / 100 / adjusted_stop_pct
            if tp1_ratio < 1.5:
                # 调整第一档止盈到1.5R
                tp1_distance = adjusted_stop_pct * 1.5
                if action == 'long':
                    adjusted_take_profits[0]['price'] = entry_price * (1 + tp1_distance)
                else:
                    adjusted_take_profits[0]['price'] = entry_price * (1 - tp1_distance)
                adjusted_take_profits[0]['distance_pct'] = tp1_distance * 100
                adjusted_take_profits[0]['ratio'] = 1.5
                logger.info(f"📊 第一档止盈调整至1.5R")
        
        return adjusted_stop_loss, adjusted_stop_pct, adjusted_take_profits
    
    def _calculate_smart_stop_loss(
        self,
        entry_price: float,
        action: str,
        leverage: int,
        symbol: str,
        atr_pct: float,
        ob_boundary: float = None,
        layer2: dict = None,
        layer3: dict = None,
        pattern_data: dict = None,  # 新增形态数据参数
        strategy_type: str = None,  # 新增策略类型参数
        multi_level_range: dict = None  # 🔥 V3.0：多级区间信息
    ) -> tuple:
        """
        🔥 智能止损计算（基于策略类型和市场结构）
        
        核心原则：
        1. 不同策略使用不同止损逻辑
        2. 优先使用结构止损，其次使用固定止损
        3. 根据币种波动性调整
        4. 严格限制范围防止爆仓
        
        策略优先级：
        - RANGE_TRADING: 支撑阻力 > Swing结构 > OB边界 > 固定止损
        - PATTERN_DOMINANT: 形态边界 > Swing结构 > 固定止损  
        - TREND_FOLLOWING: Swing结构 > OB边界 > ATR动态 > 固定止损
        
        Returns:
            (stop_loss_price, stop_loss_pct, stop_reason)
        """
        # ═════════════════════════════════════════
        # Step 1: 根据策略类型和币种确定基础止损
        # ═════════════════════════════════════════
        
        # 策略类型差异化处理
        if strategy_type == 'RANGE_TRADING':
            # 区间交易：止损要更紧
            if symbol in ['BTC/USDT', 'ETH/USDT']:
                base_stop_pct = 0.008 if leverage >= 20 else 0.010
                MIN_STOP = 0.008  # 最小0.8%（不是0.5%）
                MAX_STOP = 0.015  # 最大1.5%
            else:
                base_stop_pct = 0.006 if leverage >= 20 else 0.008  
                MIN_STOP = 0.006
                MAX_STOP = 0.012
                
        elif strategy_type == 'PATTERN_DOMINANT':
            # 形态交易：止损适中
            if symbol in ['BTC/USDT', 'ETH/USDT']:
                base_stop_pct = 0.012 if leverage >= 20 else 0.015
                MIN_STOP = 0.010  # 最小1.0%
                MAX_STOP = 0.020  # 最大2.0%
            else:
                base_stop_pct = 0.010 if leverage >= 20 else 0.012
                MIN_STOP = 0.008
                MAX_STOP = 0.018
                
        elif strategy_type == 'TREND_FOLLOWING':
            # 趋势跟随：止损可以更宽
            if symbol in ['BTC/USDT', 'ETH/USDT']:
                base_stop_pct = 0.015 if leverage >= 20 else 0.018
                MIN_STOP = 0.012  # 最小1.2%
                MAX_STOP = 0.025  # 最大2.5%
            else:
                base_stop_pct = 0.012 if leverage >= 20 else 0.015
                MIN_STOP = 0.010
                MAX_STOP = 0.020
        else:
            # 默认值
            if symbol in ['BTC/USDT', 'ETH/USDT']:
                base_stop_pct = 0.010 if leverage >= 20 else 0.012
                MIN_STOP = 0.008
                MAX_STOP = 0.015
            else:
                base_stop_pct = 0.008 if leverage >= 20 else 0.010
                MIN_STOP = 0.006
                MAX_STOP = 0.012
        
        # ═════════════════════════════════════════
        # Step 2: 🔥 基于策略类型查找结构止损
        # ═════════════════════════════════════════
        
        structure_stop = None
        stop_reason = f"固定止损({base_stop_pct*100:.1f}%)"
        
        # 区间交易策略
        if strategy_type == 'RANGE_TRADING':
            # 🎯 V3.0: 优先使用多级区间信息
            if multi_level_range and multi_level_range.get('multi_level'):
                multi_level = multi_level_range['multi_level']
                
                # 如果有共振，使用更精确的止损
                if multi_level.get('resonance'):
                    major = multi_level.get('major')
                    minor = multi_level.get('minor')
                    
                    if action == 'short' and minor:
                        # 共振做空：使用小区间上沿（更紧）
                        stop_price = minor['range_high'] * 1.002  # 上沿外0.2%
                        stop_pct = abs(stop_price - entry_price) / entry_price
                        if MIN_STOP <= stop_pct <= MAX_STOP:
                            structure_stop = {'price': stop_price, 'distance': stop_pct,
                                           'reason': f"小区间上沿${minor['range_high']:.2f}+0.2%(共振)"}
                    elif action == 'long' and minor:
                        # 共振做多：使用小区间下沿
                        stop_price = minor['range_low'] * 0.998
                        stop_pct = abs(entry_price - stop_price) / entry_price
                        if MIN_STOP <= stop_pct <= MAX_STOP:
                            structure_stop = {'price': stop_price, 'distance': stop_pct,
                                           'reason': f"小区间下沿${minor['range_low']:.2f}-0.2%(共振)"}
                
                # 没有共振，但有区间信息
                if not structure_stop:
                    # 选择最合适的区间
                    range_to_use = multi_level.get('minor') or multi_level.get('major') or multi_level_range
                    
                    if action == 'short' and range_to_use:
                        stop_price = range_to_use['range_high'] * 1.003
                        stop_pct = abs(stop_price - entry_price) / entry_price
                        if MIN_STOP <= stop_pct <= MAX_STOP:
                            structure_stop = {'price': stop_price, 'distance': stop_pct,
                                           'reason': f"区间上沿${range_to_use['range_high']:.2f}+0.3%"}
                    elif action == 'long' and range_to_use:
                        stop_price = range_to_use['range_low'] * 0.997
                        stop_pct = abs(entry_price - stop_price) / entry_price
                        if MIN_STOP <= stop_pct <= MAX_STOP:
                            structure_stop = {'price': stop_price, 'distance': stop_pct,
                                           'reason': f"区间下沿${range_to_use['range_low']:.2f}-0.3%"}
            
            # 备用：使用旧的premium_discount
            if not structure_stop and layer2 and layer2.get('premium_discount'):
                pd = layer2['premium_discount']
                range_high = pd.get('range_high', 0)
                range_low = pd.get('range_low', 0)
                
                if action == 'short' and range_high > entry_price:
                    # 做空：止损在区间上沿外
                    stop_price = range_high * 1.003  # 上沿外0.3%
                    stop_pct = abs(stop_price - entry_price) / entry_price
                    if MIN_STOP <= stop_pct <= MAX_STOP:
                        structure_stop = {'price': stop_price, 'distance': stop_pct, 
                                        'reason': f"区间上沿${range_high:.2f}+0.3%"}
                elif action == 'long' and range_low < entry_price:
                    # 做多：止损在区间下沿外
                    stop_price = range_low * 0.997  # 下沿外0.3%
                    stop_pct = abs(entry_price - stop_price) / entry_price
                    if MIN_STOP <= stop_pct <= MAX_STOP:
                        structure_stop = {'price': stop_price, 'distance': stop_pct,
                                        'reason': f"区间下沿${range_low:.2f}-0.3%"}
        
        # 形态交易策略
        elif strategy_type == 'PATTERN_DOMINANT' and pattern_data:
            # 使用形态止损
            pattern_levels = self._calculate_pattern_based_levels(
                pattern_data=pattern_data,
                entry_price=entry_price,
                action=action,
                confidence=0.7
            )
            
            if pattern_levels.get('stop_loss'):
                pattern_stop = pattern_levels['stop_loss']
                stop_pct = pattern_stop['pct']
                
                # 验证止损是否在合理范围
                if MIN_STOP <= stop_pct <= MAX_STOP:
                    structure_stop = {'price': pattern_stop['price'], 
                                    'distance': stop_pct,
                                    'reason': pattern_stop['reason']}
                elif stop_pct > MAX_STOP:
                    # 形态止损太远，使用最大值
                    if action == 'short':
                        stop_price = entry_price * (1 + MAX_STOP)
                    else:
                        stop_price = entry_price * (1 - MAX_STOP)
                    structure_stop = {'price': stop_price, 'distance': MAX_STOP,
                                    'reason': f"形态止损太远，限制为{MAX_STOP*100:.1f}%"}
        
        # 趋势跟随策略
        elif strategy_type == 'TREND_FOLLOWING':
            # 使用ATR动态止损
            if atr_pct > 0:
                atr_based_stop = min(MAX_STOP, max(MIN_STOP, atr_pct * 1.5))
                if action == 'short':
                    stop_price = entry_price * (1 + atr_based_stop)
                else:
                    stop_price = entry_price * (1 - atr_based_stop)
                structure_stop = {'price': stop_price, 'distance': atr_based_stop,
                                'reason': f"ATR动态止损(1.5×ATR={atr_based_stop*100:.1f}%)"}
        
        # ═════════════════════════════════════════
        # Step 3: 🔥 其次寻找结构止损
        # ═════════════════════════════════════════
        
        structure_stop = None
        
        if action == 'long':
            # 做多止损：找最近的结构低点（止损应该在下方）
            candidates = []
            
            # 🔥 优先级1：Swing Low（K线编号）
            if layer3 and layer3.get('k_annotations'):
                k_annotations = layer3['k_annotations']
                recent_low = k_annotations.get('recent_low')
                if recent_low and recent_low.get('price'):
                    swing_low = recent_low['price']
                    if swing_low < entry_price:
                        # 止损在Swing Low下方0.3%
                        stop_price = swing_low * 0.997
                        stop_distance = abs(entry_price - stop_price) / entry_price
                        if 0.003 <= stop_distance <= 0.015:  # 0.3%-1.5%范围内
                            candidates.append({
                                'price': stop_price,
                                'distance': stop_distance,
                                'reason': f"Swing Low({recent_low.get('label', '')}@${swing_low:.2f})-0.3%",
                                'priority': 1
                            })
            
            # 🔥 优先级2：OB下沿
            if layer2 and layer2.get('closest_ob'):
                closest_ob = layer2['closest_ob']
                if closest_ob.get('type') == 'bullish' and closest_ob.get('zone'):
                    ob_low = closest_ob['zone'].get('low', 0)
                    if ob_low > 0 and ob_low < entry_price:
                        # 止损在OB下沿外侧0.2%
                        stop_price = ob_low * 0.998
                        stop_distance = abs(entry_price - stop_price) / entry_price
                        if 0.003 <= stop_distance <= 0.015:
                            candidates.append({
                                'price': stop_price,
                                'distance': stop_distance,
                                'reason': f"OB下沿@${ob_low:.2f}-0.2%",
                                'priority': 2
                            })
            
            # 🔥 优先级3：Premium/Discount底部
            if layer2 and layer2.get('premium_discount'):
                pd = layer2['premium_discount']
                if pd.get('in_discount') and pd.get('range_low'):
                    range_low = pd['range_low']
                    if range_low > 0 and range_low < entry_price:
                        # 止损在折扣区底部下方0.5%
                        stop_price = range_low * 0.995
                        stop_distance = abs(entry_price - stop_price) / entry_price
                        if 0.003 <= stop_distance <= 0.015:
                            candidates.append({
                                'price': stop_price,
                                'distance': stop_distance,
                                'reason': f"折扣区底部@${range_low:.2f}-0.5%",
                                'priority': 3
                            })
            
            # 选择优先级最高的结构止损
            if candidates:
                candidates.sort(key=lambda x: (x['priority'], x['distance']))
                structure_stop = candidates[0]
                logger.info(f"🎯 找到 {len(candidates)} 个结构止损候选，选择：{structure_stop['reason']}")
        
        else:  # action == 'short'
            # 做空止损：找最近的结构高点（止损应该在上方）
            candidates = []
            
            # 🔥 优先级1：Swing High
            if layer3 and layer3.get('k_annotations'):
                k_annotations = layer3['k_annotations']
                recent_high = k_annotations.get('recent_high')
                if recent_high and recent_high.get('price'):
                    swing_high = recent_high['price']
                    if swing_high > entry_price:
                        # 止损在Swing High上方0.3%
                        stop_price = swing_high * 1.003
                        stop_distance = abs(stop_price - entry_price) / entry_price
                        if 0.003 <= stop_distance <= 0.015:
                            candidates.append({
                                'price': stop_price,
                                'distance': stop_distance,
                                'reason': f"Swing High({recent_high.get('label', '')}@${swing_high:.2f})+0.3%",
                                'priority': 1
                            })
            
            # 🔥 优先级2：OB上沿
            if layer2 and layer2.get('closest_ob'):
                closest_ob = layer2['closest_ob']
                if closest_ob.get('type') == 'bearish' and closest_ob.get('zone'):
                    ob_high = closest_ob['zone'].get('high', 0)
                    if ob_high > 0 and ob_high > entry_price:
                        # 止损在OB上沿外侧0.2%
                        stop_price = ob_high * 1.002
                        stop_distance = abs(stop_price - entry_price) / entry_price
                        if 0.003 <= stop_distance <= 0.015:
                            candidates.append({
                                'price': stop_price,
                                'distance': stop_distance,
                                'reason': f"OB上沿@${ob_high:.2f}+0.2%",
                                'priority': 2
                            })
            
            # 🔥 优先级3：Premium/Discount顶部
            if layer2 and layer2.get('premium_discount'):
                pd = layer2['premium_discount']
                if pd.get('in_premium') and pd.get('range_high'):
                    range_high = pd['range_high']
                    if range_high > 0 and range_high > entry_price:
                        # 止损在溢价区顶部上方0.5%
                        stop_price = range_high * 1.005
                        stop_distance = abs(stop_price - entry_price) / entry_price
                        if 0.003 <= stop_distance <= 0.015:
                            candidates.append({
                                'price': stop_price,
                                'distance': stop_distance,
                                'reason': f"溢价区顶部@${range_high:.2f}+0.5%",
                                'priority': 3
                            })
            
            # 选择优先级最高的结构止损
            if candidates:
                candidates.sort(key=lambda x: (x['priority'], x['distance']))
                structure_stop = candidates[0]
                logger.info(f"🎯 找到 {len(candidates)} 个结构止损候选，选择：{structure_stop['reason']}")
        
        # ═════════════════════════════════════════
        # Step 3: 确定最终止损
        # ═════════════════════════════════════════
        
        if structure_stop:
            stop_pct = structure_stop['distance']
            stop_reason = f"结构止损（{structure_stop['reason']}）"
        else:
            stop_pct = base_stop_pct
            stop_reason = f"固定止损（{base_stop_pct*100:.1f}%）"
        
        # ═════════════════════════════════════════
        # Step 4: 严格限制范围（防止爆仓）
        # ═════════════════════════════════════════
        
        if leverage >= 20:
            MIN_STOP = 0.005  # 最小0.5%
            MAX_STOP = 0.012  # 最大1.2%
        elif leverage >= 15:
            MIN_STOP = 0.006
            MAX_STOP = 0.015
        else:
            MIN_STOP = 0.008
            MAX_STOP = 0.020
        
        original_stop_pct = stop_pct
        stop_pct = max(MIN_STOP, min(MAX_STOP, stop_pct))
        
        if stop_pct != original_stop_pct:
            logger.warning(f"⚠️ 止损超出范围，从 {original_stop_pct*100:.2f}% 调整为 {stop_pct*100:.2f}%")
        
        # ═════════════════════════════════════════
        # Step 5: 计算止损价
        # ═════════════════════════════════════════
        
        if action == 'short':
            stop_loss = entry_price * (1 + stop_pct)
        else:
            stop_loss = entry_price * (1 - stop_pct)
        
        logger.info(f"🛡️ {symbol} {action.upper()} 止损：${stop_loss:.6f} ({stop_pct*100:.2f}%) - {stop_reason}")
        
        return stop_loss, stop_pct, stop_reason
    
    def _calculate_smart_take_profit(
        self,
        entry_price: float,
        stop_loss: float,
        action: str,
        confidence: float,
        target_type: str = 'auto',
        layer1: dict = None,
        layer2: dict = None,
        layer3: dict = None,
        market_state: dict = None,
        pattern_data: dict = None,
        stop_pct: float = None,  # 新增止损百分比参数
        strategy_type: str = None  # 新增策略类型参数
    ) -> List[Dict]:
        """
        🔥 智能止盈计算（优先基于形态，确保盈亏比）
        
        核心原则：
        1. 优先使用基于形态的止盈（形态高度倍数）
        2. 确保至少1.5:1的盈亏比
        3. 结合结构目标作为参考（但不强制）
        4. 根据置信度和市场环境动态调整
        
        Args:
            target_type: 'auto'/'scalp'/'1R'/'2R'
            layer1: 第1层数据（Pivot Points）
            layer2: 第2层数据（OB、Premium/Discount）
            layer3: 第3层数据（K线编号）
            market_state: 市场状态（区间交易等）
            pattern_data: 图表形态数据（形态目标）
        
        Returns:
            [
                {'level': 'TP1', 'price': xxx, 'percentage': 50, 'ratio': 1.5, 'distance_pct': 1.2},
                ...
            ]
        """
        from src.short_term_strategy import ShortTermStrategy
        
        # 计算风险（R）
        risk = abs(entry_price - stop_loss)
        
        # 如果提供了止损百分比，使用它；否则计算
        if stop_pct is None:
            stop_pct = risk / entry_price
        
        # ═════════════════════════════════════════
        # Step 0: 🔥 优先尝试使用基于形态的止盈
        # ═════════════════════════════════════════
        
        if pattern_data:
            pattern_levels = self._calculate_pattern_based_levels(
                pattern_data=pattern_data,
                entry_price=entry_price,
                action=action,
                confidence=confidence
            )
            
            if pattern_levels.get('take_profits'):
                # 使用基于形态的止盈
                pattern_tps = pattern_levels['take_profits']
                
                # 确保至少1.5:1的盈亏比
                take_profits = []
                for i, tp in enumerate(pattern_tps[:3]):  # 最多3个止盈
                    # 验证盈亏比
                    tp_pct = tp['pct']
                    ratio = tp_pct / stop_pct if stop_pct > 0 else tp['ratio']
                    
                    # 设定最小盈亏比要求
                    min_ratio = 1.5 if i == 0 else 2.0 if i == 1 else 2.5
                    
                    if ratio >= min_ratio:
                        # 分配百分比
                        if i == 0:
                            percentage = 70 if target_type == 'scalp' else 50
                        elif i == 1:
                            percentage = 20 if target_type == 'scalp' else 30
                        else:
                            percentage = 10 if target_type == 'scalp' else 20
                        
                        take_profits.append({
                            'level': f'TP{i+1}',
                            'price': tp['price'],
                            'percentage': percentage,
                            'ratio': ratio,
                            'distance_pct': tp_pct * 100,
                            'reason': tp['reason']
                        })
                    else:
                        # 调整以达到最小盈亏比
                        new_tp_pct = stop_pct * min_ratio
                        if action == 'long':
                            new_price = entry_price * (1 + new_tp_pct)
                        else:
                            new_price = entry_price * (1 - new_tp_pct)
                        
                        percentage = 70 if i == 0 and target_type == 'scalp' else 50 if i == 0 else 30 if i == 1 else 20
                        
                        take_profits.append({
                            'level': f'TP{i+1}',
                            'price': new_price,
                            'percentage': percentage,
                            'ratio': min_ratio,
                            'distance_pct': new_tp_pct * 100,
                            'reason': f"调整至{min_ratio}R"
                        })
                
                if len(take_profits) >= 3:
                    logger.info(f"🎯 使用基于形态的止盈策略")
                    for tp in take_profits:
                        logger.info(f"   {tp['level']}: {tp['distance_pct']:.1f}% ({tp['ratio']:.1f}R) - {tp['reason']}")
                    return take_profits
        
        # ═════════════════════════════════════════
        # Step 1: 根据策略类型设置止盈目标
        # ═════════════════════════════════════════
        
        # 策略类型的最大止盈限制
        MAX_TP_BY_STRATEGY = {
            'RANGE_TRADING': 0.025,      # 区间交易最大2.5%
            'PATTERN_DOMINANT': 0.040,   # 形态交易最大4.0%
            'TREND_FOLLOWING': 0.050,    # 趋势跟随最大5.0%
        }
        
        max_tp_pct = MAX_TP_BY_STRATEGY.get(strategy_type, 0.035)
        
        # 根据策略类型和置信度决定止盈策略
        if strategy_type == 'RANGE_TRADING':
            # 区间交易：基于支撑阻力
            target_type = 'range_based'
            logger.info(f"📊 区间交易策略：使用支撑阻力止盈（最大{max_tp_pct*100:.1f}%）")
            
        elif strategy_type == 'PATTERN_DOMINANT':
            # 形态交易：基于形态目标
            target_type = 'pattern_based'
            logger.info(f"📊 形态交易策略：使用形态目标止盈（最大{max_tp_pct*100:.1f}%）")
            
        elif strategy_type == 'TREND_FOLLOWING':
            # 趋势跟随：基于R倍数
            if confidence >= 0.80:
                target_type = '2R'
            elif confidence >= 0.70:
                target_type = '1.5R'
            else:
                target_type = '1R'
            logger.info(f"📊 趋势跟随策略：使用{target_type}止盈（最大{max_tp_pct*100:.1f}%）")
            
        else:
            # 默认逻辑
            if target_type == 'auto':
                # 根据置信度自动决定
                if confidence >= 0.80:
                    target_type = '2R'  # 高置信度：2-4小时波段
                elif confidence >= 0.70:
                    target_type = '1R'  # 中置信度：1-2小时标准
                else:
                    target_type = 'scalp'  # 低置信度：快速止盈
                
                logger.info(f"📊 根据置信度{confidence:.0%}自动选择档次：{target_type}")
        
        # 区间交易的特殊止盈逻辑
        if target_type == 'range_based' and layer2:
            pd = layer2.get('premium_discount', {})
            range_high = pd.get('range_high', 0)
            range_low = pd.get('range_low', 0)
            equilibrium = pd.get('equilibrium', 0)
            
            take_profits = []
            
            if action == 'short':
                # 做空止盈目标
                targets = []
                if equilibrium < entry_price:
                    targets.append((equilibrium, "区间中轴"))
                if range_low < entry_price:
                    targets.append((range_low * 1.01, "区间下沿"))
                
                # 如果没有结构目标，使用固定百分比
                if not targets:
                    targets = [
                        (entry_price * 0.99, "1%固定"),
                        (entry_price * 0.98, "2%固定"),
                        (entry_price * 0.975, "2.5%固定")
                    ]
                
                # 创建止盈列表
                for i, (price, reason) in enumerate(targets[:3], 1):
                    if price < entry_price:  # 确保方向正确
                        tp_pct = abs(entry_price - price) / entry_price
                        if tp_pct <= max_tp_pct:  # 不超过最大限制
                            take_profits.append({
                                'level': f'TP{i}',
                                'price': price,
                                'percentage': [50, 30, 20][i-1] if i <= 3 else 10,
                                'ratio': tp_pct / stop_pct if stop_pct > 0 else 1.5,
                                'distance_pct': tp_pct * 100,
                                'reason': reason
                            })
            
            else:  # long
                # 做多止盈目标
                targets = []
                if equilibrium > entry_price:
                    targets.append((equilibrium, "区间中轴"))
                if range_high > entry_price:
                    targets.append((range_high * 0.99, "区间上沿"))
                
                # 如果没有结构目标，使用固定百分比
                if not targets:
                    targets = [
                        (entry_price * 1.01, "1%固定"),
                        (entry_price * 1.02, "2%固定"),
                        (entry_price * 1.025, "2.5%固定")
                    ]
                
                # 创建止盈列表
                for i, (price, reason) in enumerate(targets[:3], 1):
                    if price > entry_price:  # 确保方向正确
                        tp_pct = abs(price - entry_price) / entry_price
                        if tp_pct <= max_tp_pct:  # 不超过最大限制
                            take_profits.append({
                                'level': f'TP{i}',
                                'price': price,
                                'percentage': [50, 30, 20][i-1] if i <= 3 else 10,
                                'ratio': tp_pct / stop_pct if stop_pct > 0 else 1.5,
                                'distance_pct': tp_pct * 100,
                                'reason': reason
                            })
            
            # 确保至少有3个止盈点
            while len(take_profits) < 3:
                i = len(take_profits) + 1
                if action == 'short':
                    price = entry_price * (1 - 0.01 * i)
                else:
                    price = entry_price * (1 + 0.01 * i)
                
                tp_pct = abs(price - entry_price) / entry_price
                if tp_pct <= max_tp_pct:
                    take_profits.append({
                        'level': f'TP{i}',
                        'price': price,
                        'percentage': [50, 30, 20][i-1] if i <= 3 else 10,
                        'ratio': tp_pct / stop_pct if stop_pct > 0 else 1.5,
                        'distance_pct': tp_pct * 100,
                        'reason': f"{i}%固定"
                    })
                else:
                    break
            
            if take_profits:
                logger.info(f"🎯 区间交易止盈设置完成")
                return take_profits
        
        # 形态交易的止盈逻辑
        elif target_type == 'pattern_based' and pattern_data:
            # 先尝试使用形态目标
            pattern_levels = self._calculate_pattern_based_levels(
                pattern_data=pattern_data,
                entry_price=entry_price,
                action=action,
                confidence=confidence
            )
            
            if pattern_levels.get('take_profits'):
                take_profits = []
                for i, tp in enumerate(pattern_levels['take_profits'][:3]):
                    tp_pct = tp['pct']
                    
                    # 限制在最大范围内
                    if tp_pct > max_tp_pct:
                        tp_pct = max_tp_pct
                        if action == 'long':
                            tp['price'] = entry_price * (1 + tp_pct)
                        else:
                            tp['price'] = entry_price * (1 - tp_pct)
                    
                    take_profits.append({
                        'level': f'TP{i+1}',
                        'price': tp['price'],
                        'percentage': [50, 30, 20][i] if i < 3 else 10,
                        'ratio': tp_pct / stop_pct if stop_pct > 0 else tp.get('ratio', 1.5),
                        'distance_pct': tp_pct * 100,
                        'reason': tp.get('reason', '形态目标')
                    })
                
                if take_profits:
                    logger.info(f"🎯 形态交易止盈设置完成")
                    return take_profits
        
        # 选择对应的R倍数和比例（趋势跟随或默认）
        if target_type == 'scalp':
            ratios = ShortTermStrategy.SCALP_RATIOS
            percentages = ShortTermStrategy.SCALP_CLOSE_PCT
        elif target_type == '1R':
            ratios = ShortTermStrategy.R1_RATIOS
            percentages = ShortTermStrategy.R1_CLOSE_PCT
        elif target_type == '1.5R':
            ratios = [1.0, 1.5, 2.0]  # 自定义1.5R
            percentages = [0.5, 0.3, 0.2]
        else:  # '2R'
            ratios = ShortTermStrategy.R2_RATIOS
            percentages = ShortTermStrategy.R2_CLOSE_PCT
        
        # ═════════════════════════════════════════
        # Step 2: 根据confidence微调
        # ═════════════════════════════════════════
        
        if confidence >= 0.85:
            # 高置信度：可以拿更久
            ratios = [r * 1.2 for r in ratios]
            logger.info(f"✅ 高置信度{confidence:.0%}，R倍数提高20%")
        elif confidence < 0.65:
            # 低置信度：快速止盈
            ratios = [r * 0.8 for r in ratios]
            logger.info(f"⚠️ 低置信度{confidence:.0%}，R倍数降低20%")
        
        # ═════════════════════════════════════════
        # Step 3: 计算止盈价格
        # ═════════════════════════════════════════
        
        take_profits = []
        
        for i, (ratio, pct) in enumerate(zip(ratios, percentages), 1):
            if action == 'short':
                tp_price = entry_price - risk * ratio
            else:
                tp_price = entry_price + risk * ratio
            
            # 计算距离百分比
            distance_pct = abs(tp_price - entry_price) / entry_price
            
            take_profits.append({
                'level': f'TP{i}',
                'price': tp_price,
                'percentage': pct * 100,  # 转换为百分比
                'ratio': ratio,
                'distance_pct': distance_pct * 100
            })
        
        # ═════════════════════════════════════════
        # Step 4: 限制止盈范围（避免不现实）
        # ═════════════════════════════════════════
        
        # 30分钟-4小时，止盈最大3.5%
        MAX_TP_PCT = 0.035  # 3.5%
        
        for tp in take_profits:
            tp_distance = tp['distance_pct'] / 100
            if tp_distance > MAX_TP_PCT:
                # 超过限制，调整为最大值
                if action == 'short':
                    tp['price'] = entry_price * (1 - MAX_TP_PCT)
                else:
                    tp['price'] = entry_price * (1 + MAX_TP_PCT)
                tp['distance_pct'] = MAX_TP_PCT * 100
                logger.warning(f"⚠️ {tp['level']}超过最大止盈{MAX_TP_PCT*100:.1f}%，调整为最大值")
        
        # ═════════════════════════════════════════
        # Step 5: 🔥 根据结构目标调整（取更保守的）
        # ═════════════════════════════════════════
        
        structure_targets = []
        
        if action == 'long':
            # 做多止盈：找上方结构高点
            
            # 🔥 目标1：Swing High
            if layer3 and layer3.get('k_annotations'):
                recent_high = layer3['k_annotations'].get('recent_high')
                if recent_high and recent_high.get('price'):
                    swing_high = recent_high['price']
                    if swing_high > entry_price:
                        structure_targets.append({
                            'price': swing_high * 0.997,  # 高点下方0.3%
                            'reason': f"Swing High({recent_high.get('label', '')})"
                        })
            
            # 🔥 目标2：上方Bearish OB
            if layer2 and layer2.get('order_blocks'):
                for ob in layer2['order_blocks']:
                    if ob.get('type') == 'bearish' and ob.get('zone'):
                        ob_low = ob['zone'].get('low', 0)
                        if ob_low > entry_price:
                            structure_targets.append({
                                'price': ob_low * 0.997,
                                'reason': f"Bearish OB@${ob_low:.2f}"
                            })
                            break  # 只取最近的
            
            # 🔥 目标3：Premium区域
            if layer2 and layer2.get('premium_discount'):
                pd = layer2['premium_discount']
                equilibrium = pd.get('equilibrium', 0)
                range_high = pd.get('range_high', 0)
                if equilibrium > entry_price:
                    structure_targets.append({
                        'price': equilibrium,
                        'reason': "Equilibrium(50%)"
                    })
                if range_high > entry_price:
                    structure_targets.append({
                        'price': range_high * 0.99,  # 顶部下方1%
                        'reason': "Premium区顶部"
                    })
            
            # 🔥 目标4：Pivot Points（非传统支撑阻力）
            if layer1 and layer1.get('pivot_analysis'):
                pivot = layer1['pivot_analysis']
                today_pivot = pivot.get('today_pivot', {})
                r1 = today_pivot.get('R1', 0)
                r2 = today_pivot.get('R2', 0)
                if r1 > entry_price:
                    structure_targets.append({'price': r1 * 0.998, 'reason': "Pivot R1"})
                if r2 > entry_price:
                    structure_targets.append({'price': r2 * 0.998, 'reason': "Pivot R2"})
        
        else:  # action == 'short'
            # 做空止盈：找下方结构低点
            
            # 🔥 目标1：Swing Low
            if layer3 and layer3.get('k_annotations'):
                recent_low = layer3['k_annotations'].get('recent_low')
                if recent_low and recent_low.get('price'):
                    swing_low = recent_low['price']
                    if swing_low < entry_price:
                        structure_targets.append({
                            'price': swing_low * 1.003,
                            'reason': f"Swing Low({recent_low.get('label', '')})"
                        })
            
            # 🔥 目标2：下方Bullish OB
            if layer2 and layer2.get('order_blocks'):
                for ob in layer2['order_blocks']:
                    if ob.get('type') == 'bullish' and ob.get('zone'):
                        ob_high = ob['zone'].get('high', 0)
                        if ob_high < entry_price:
                            structure_targets.append({
                                'price': ob_high * 1.003,
                                'reason': f"Bullish OB@${ob_high:.2f}"
                            })
                            break
            
            # 🔥 目标3：Discount区域
            if layer2 and layer2.get('premium_discount'):
                pd = layer2['premium_discount']
                equilibrium = pd.get('equilibrium', 0)
                range_low = pd.get('range_low', 0)
                if equilibrium < entry_price:
                    structure_targets.append({
                        'price': equilibrium,
                        'reason': "Equilibrium(50%)"
                    })
                if range_low < entry_price:
                    structure_targets.append({
                        'price': range_low * 1.01,
                        'reason': "Discount区底部"
                    })
            
            # 🔥 目标4：Pivot Points
            if layer1 and layer1.get('pivot_analysis'):
                pivot = layer1['pivot_analysis']
                today_pivot = pivot.get('today_pivot', {})
                s1 = today_pivot.get('S1', 0)
                s2 = today_pivot.get('S2', 0)
                if s1 < entry_price:
                    structure_targets.append({'price': s1 * 1.002, 'reason': "Pivot S1"})
                if s2 < entry_price:
                    structure_targets.append({'price': s2 * 1.002, 'reason': "Pivot S2"})
        
        # 🔥 调整止盈：与结构目标对比，取更保守的
        MIN_TP_DISTANCE = 0.003  # 🔥 最小止盈距离0.3%
        
        if structure_targets:
            logger.info(f"🎯 找到 {len(structure_targets)} 个结构目标")
            
            for tp in take_profits:
                original_price = tp['price']
                
                # 找到最接近的结构目标
                if action == 'long':
                    # 🔥 做多：目标必须高于入场价至少MIN_TP_DISTANCE
                    min_tp_price = entry_price * (1 + MIN_TP_DISTANCE)
                    # 找在原止盈价之前且高于最小止盈的最近高点
                    valid_targets = [t for t in structure_targets 
                                   if min_tp_price < t['price'] <= original_price]
                    if valid_targets:
                        closest = min(valid_targets, key=lambda t: abs(t['price'] - original_price))
                        tp['price'] = closest['price']
                        tp['distance_pct'] = abs(tp['price'] - entry_price) / entry_price * 100
                        logger.info(f"📉 {tp['level']} 调整：${original_price:.6f} -> ${tp['price']:.6f}（{closest['reason']}）")
                else:
                    # 🔥 做空：目标必须低于入场价至少MIN_TP_DISTANCE  
                    max_tp_price = entry_price * (1 - MIN_TP_DISTANCE)
                    # 🔥🔥🔥 修复：做空时，找在原止盈价之前（更低）且不超过最大止盈的最近低点
                    valid_targets = [t for t in structure_targets 
                                   if original_price >= t['price'] > max_tp_price]  # 🔥 修正条件：目标要低于原价但高于最低限制
                    if valid_targets:
                        closest = max(valid_targets, key=lambda t: t['price'])  # 🔥 选最高的（最保守的）
                        tp['price'] = closest['price']
                        tp['distance_pct'] = abs(tp['price'] - entry_price) / entry_price * 100
                        logger.info(f"📉 {tp['level']} 调整：${original_price:.6f} -> ${tp['price']:.6f}（{closest['reason']}）")
        
        # 🔥 最终验证：确保所有止盈都是盈利的
        for tp in take_profits:
            if action == 'short':
                max_tp = entry_price * (1 - MIN_TP_DISTANCE)
                if tp['price'] >= max_tp:
                    logger.warning(f"⚠️ {tp['level']} 止盈{tp['price']:.6f}不够低，强制调整为{max_tp:.6f}")
                    tp['price'] = max_tp
                    tp['distance_pct'] = MIN_TP_DISTANCE * 100
            else:  # long
                min_tp = entry_price * (1 + MIN_TP_DISTANCE)
                if tp['price'] <= min_tp:
                    logger.warning(f"⚠️ {tp['level']} 止盈{tp['price']:.6f}不够高，强制调整为{min_tp:.6f}")
                    tp['price'] = min_tp
                    tp['distance_pct'] = MIN_TP_DISTANCE * 100
        
        logger.info(f"📊 最终止盈（{target_type}）：TP1={take_profits[0]['distance_pct']:.1f}%（{take_profits[0]['percentage']:.0f}%仓）, TP2={take_profits[1]['distance_pct']:.1f}%（{take_profits[1]['percentage']:.0f}%仓）, TP3={take_profits[2]['distance_pct']:.1f}%（{take_profits[2]['percentage']:.0f}%仓）")
        
        return take_profits
    
    def _calculate_reverse_confidence(
        self,
        symbol: str,
        reverse_action: str,
        reverse_reason: str,
        reverse_regime: str,
        layer1: Dict[str, Any],
        layer2: Dict[str, Any],
        layer3: Dict[str, Any],
        volume_analysis: Dict[str, Any],
        chart_patterns: Dict[str, Any],
        current_price: float
    ) -> Optional[Dict[str, Any]]:
        """
        🔥🔥🔥 专门的反向置信度计算
        根据强制的反向action重新评估所有市场因素
        """
        try:
            # 🔍 调试：打印接收到的数据结构
            logger.info(f"【反向调试】layer1 keys: {layer1.keys() if layer1 else 'None'}")
            logger.info(f"【反向调试】layer2 keys: {layer2.keys() if layer2 else 'None'}")
            logger.info(f"【反向调试】layer3 keys: {layer3.keys() if layer3 else 'None'}")
            logger.info(f"【反向调试】chart_patterns keys: {chart_patterns.keys() if chart_patterns else 'None'}")
            logger.info(f"【反向调试】volume_analysis summary: {volume_analysis.get('summary', 'None') if volume_analysis else 'None'}")
            
            # 🔥 降低基础置信度（反向需要更强的证据）
            base_confidence = 0.35  # 从0.45降低到0.35
            confidence_adjustments = []
            
            # 🔥 新增：反转信号计数器
            reversal_signals = 0
            reversal_evidence = []
            
            # ═══════════════════════════════════════
            # 1. 趋势评估（逆势要扣分）
            # ═══════════════════════════════════════
            
            # 正确获取4h趋势数据
            trend_4h = layer1.get('tf_4h', {})
            trend_1h = layer1.get('tf_1h', {})
            
            # 尝试多个字段获取趋势方向
            trend_dir = trend_4h.get('direction', 0) or trend_4h.get('trend_direction', 0)
            if trend_dir == 0 and 'change_pct' in trend_4h:
                # 如果没有direction字段，根据涨跌幅判断
                change_pct = trend_4h.get('change_pct', 0)
                if change_pct > 2:
                    trend_dir = 1.0
                elif change_pct < -2:
                    trend_dir = -1.0
            
            logger.info(f"【反向调试】trend_4h: {trend_4h}")
            logger.info(f"【反向调试】trend_dir最终: {trend_dir}")
            
            if reverse_action == 'long':
                if trend_dir > 0.5:  # 上升趋势做多
                    base_confidence += 0.15
                    confidence_adjustments.append("顺势做多 +15%")
                elif trend_dir < -0.5:  # 下降趋势做多（逆势）
                    # 🔥 加强逆势惩罚
                    penalty = -0.30 if abs(trend_dir) > 0.8 else -0.25
                    base_confidence += penalty
                    confidence_adjustments.append(f"逆势做多 {penalty*100:.0f}%")
                    # 🔥 强趋势逆向需要更多证据
                    if abs(trend_dir) > 0.8:
                        logger.warning(f"⚠️ {reverse_regime} - 强趋势逆向，需要至少3个反转信号")
            else:  # short
                if trend_dir < -0.5:  # 下降趋势做空
                    base_confidence += 0.15
                    confidence_adjustments.append("顺势做空 +15%")
                elif trend_dir > 0.5:  # 上升趋势做空（逆势）
                    # 🔥 加强逆势惩罚
                    penalty = -0.30 if abs(trend_dir) > 0.8 else -0.25
                    base_confidence += penalty
                    confidence_adjustments.append(f"逆势做空 {penalty*100:.0f}%")
            
            # ═══════════════════════════════════════
            # 2. 形态评估（根据反向action重新判断）
            # ═══════════════════════════════════════
            
            if chart_patterns:
                # 从多个可能的位置获取形态数据
                high_quality_patterns = chart_patterns.get('high_quality_patterns', [])
                short_term_patterns = chart_patterns.get('short_term_patterns', {})
                
                logger.info(f"【反向调试】high_quality_patterns原始: {high_quality_patterns}")
                logger.info(f"【反向调试】short_term_patterns: {short_term_patterns}")
                
                # 如果high_quality_patterns为空，尝试从short_term_patterns提取
                if not high_quality_patterns and short_term_patterns:
                    bullish = short_term_patterns.get('bullish_patterns', [])
                    bearish = short_term_patterns.get('bearish_patterns', [])
                    for p in bullish + bearish:
                        if isinstance(p, dict):
                            quality = p.get('quality', 'F')
                            if quality in ['A', 'A+', 'S']:
                                pattern_name = p.get('type', '')
                                if pattern_name:
                                    high_quality_patterns.append(f"{pattern_name}({quality})")
                
                logger.info(f"【反向调试】处理后high_quality_patterns: {high_quality_patterns}")
                
                # 处理高质量形态
                for pattern_str in high_quality_patterns:
                    pattern_name = pattern_str.split('(')[0] if '(' in pattern_str else pattern_str
                    
                    # 判断形态方向
                    is_bullish_pattern = False
                    is_bearish_pattern = False
                    
                    # 明确的看涨形态
                    bullish_keywords = ['ascending', 'double_bottom', 'triple_bottom', 
                                      'inverse_head_shoulders', 'cup_handle', 'bullish']
                    # 明确的看跌形态
                    bearish_keywords = ['descending', 'double_top', 'triple_top',
                                      'head_shoulders', 'bearish']
                    
                    pattern_lower = pattern_name.lower()
                    for kw in bullish_keywords:
                        if kw in pattern_lower:
                            is_bullish_pattern = True
                            break
                    
                    for kw in bearish_keywords:
                        if kw in pattern_lower:
                            is_bearish_pattern = True
                            break
                    
                    # 根据反向action判断
                    if reverse_action == 'long':
                        if is_bullish_pattern:
                            base_confidence += 0.15
                            confidence_adjustments.append(f"{pattern_name}支持做多 +15%")
                            # 🔥 反转形态计数
                            if pattern_name.lower() in ['double_bottom', 'triple_bottom', 'inverse_head_shoulders']:
                                reversal_signals += 1
                                reversal_evidence.append(f"{pattern_name}反转形态")
                        elif is_bearish_pattern:
                            base_confidence -= 0.15
                            confidence_adjustments.append(f"{pattern_name}反对做多 -15%")
                    else:  # short
                        if is_bearish_pattern:
                            base_confidence += 0.15
                            confidence_adjustments.append(f"{pattern_name}支持做空 +15%")
                            # 🔥 反转形态计数
                            if pattern_name.lower() in ['double_top', 'triple_top', 'head_shoulders']:
                                reversal_signals += 1
                                reversal_evidence.append(f"{pattern_name}反转形态")
                        elif is_bullish_pattern:
                            base_confidence -= 0.15
                            confidence_adjustments.append(f"{pattern_name}反对做空 -15%")
            
            # ═══════════════════════════════════════
            # 3. 扫荡信号（重要的反向触发因素）
            # ═══════════════════════════════════════
            
            smc_structures = layer2.get('smc_structures', {})
            liquidity_sweep = smc_structures.get('liquidity_sweep')
            
            # 如果liquidity_sweep不在smc_structures中，尝试直接从layer2获取
            if not liquidity_sweep:
                liquidity_sweep = layer2.get('liquidity_sweep')
            
            # 或者从扫荡分析中获取
            if not liquidity_sweep and 'sweep_analysis' in layer2:
                sweep = layer2.get('sweep_analysis', {})
                if sweep.get('has_sweep'):
                    liquidity_sweep = {'type': sweep.get('sweep_type')}
            
            logger.info(f"【反向调试】liquidity_sweep: {liquidity_sweep}")
            
            if liquidity_sweep:
                sweep_type = liquidity_sweep.get('type')
                if sweep_type == 'bullish' and reverse_action == 'long':
                    base_confidence += 0.10
                    confidence_adjustments.append("看涨扫荡支持做多 +10%")
                    # 🔥 扫荡是重要的反转信号
                    reversal_signals += 1
                    reversal_evidence.append("看涨流动性扫荡")
                elif sweep_type == 'bearish' and reverse_action == 'short':
                    base_confidence += 0.10
                    confidence_adjustments.append("看跌扫荡支持做空 +10%")
                    # 🔥 扫荡是重要的反转信号
                    reversal_signals += 1
                    reversal_evidence.append("看跌流动性扫荡")
                elif sweep_type == 'bullish' and reverse_action == 'short':
                    base_confidence -= 0.10
                    confidence_adjustments.append("看涨扫荡反对做空 -10%")
                elif sweep_type == 'bearish' and reverse_action == 'long':
                    base_confidence -= 0.10
                    confidence_adjustments.append("看跌扫荡反对做多 -10%")
            
            # ═══════════════════════════════════════
            # 4. 成交量分析（爆量方向很重要）
            # ═══════════════════════════════════════
            
            if volume_analysis:
                summary = volume_analysis.get('summary', '')
                
                # 提取关键信息
                has_explosive = '爆量' in summary or '🔥' in summary
                
                # 检测成交量倍数
                volume_multiplier = 0
                import re
                vol_match = re.search(r'(\d+\.?\d*)x', summary)
                if vol_match:
                    volume_multiplier = float(vol_match.group(1))
                    if volume_multiplier > 2:
                        has_explosive = True
                
                # K线方向
                is_bullish_volume = 'bullish' in summary.lower() or '买盘' in summary
                is_bearish_volume = 'bearish' in summary.lower() or '卖盘' in summary
                
                # 买卖压力（多种格式）
                buy_pressure = 0
                sell_pressure = 0
                
                # 格式1: 买压93% vs 卖压7%
                pressure_match = re.search(r'买[压盘强]?\s*(\d+)%\s*vs\s*卖[压盘强]?\s*(\d+)%', summary)
                if pressure_match:
                    buy_pressure = int(pressure_match.group(1))
                    sell_pressure = int(pressure_match.group(2))
                else:
                    # 格式2: 买盘强势: 买压XX%
                    buy_match = re.search(r'买[压盘强势]*[:：]?\s*(\d+)%', summary)
                    sell_match = re.search(r'卖[压盘强势]*[:：]?\s*(\d+)%', summary)
                    if buy_match:
                        buy_pressure = int(buy_match.group(1))
                    if sell_match:
                        sell_pressure = int(sell_match.group(1))
                
                # 🔥 检查成交量背离（重要的反转信号）
                has_divergence = '背离' in summary
                if has_divergence:
                    if '底背离' in summary and reverse_action == 'long':
                        reversal_signals += 1
                        reversal_evidence.append("成交量底背离")
                        base_confidence += 0.10
                        confidence_adjustments.append("成交量底背离支持做多 +10%")
                    elif '顶背离' in summary and reverse_action == 'short':
                        reversal_signals += 1
                        reversal_evidence.append("成交量顶背离")
                        base_confidence += 0.10
                        confidence_adjustments.append("成交量顶背离支持做空 +10%")
                
                logger.info(f"【反向调试】成交量分析: 爆量={has_explosive}, 买压={buy_pressure}%, 卖压={sell_pressure}%, 背离={has_divergence}")
                
                if reverse_action == 'long':
                    if has_explosive and is_bullish_volume:
                        base_confidence += 0.10
                        confidence_adjustments.append("爆量bullish支持做多 +10%")
                    elif buy_pressure > 60:
                        base_confidence += 0.05
                        confidence_adjustments.append(f"买压{buy_pressure}%支持做多 +5%")
                    elif sell_pressure > 70:
                        base_confidence -= 0.10
                        confidence_adjustments.append(f"卖压{sell_pressure}%反对做多 -10%")
                else:  # short
                    if has_explosive and is_bearish_volume:
                        base_confidence += 0.10
                        confidence_adjustments.append("爆量bearish支持做空 +10%")
                    elif sell_pressure > 60:
                        base_confidence += 0.05
                        confidence_adjustments.append(f"卖压{sell_pressure}%支持做空 +5%")
                    elif buy_pressure > 70:
                        base_confidence -= 0.10
                        confidence_adjustments.append(f"买压{buy_pressure}%反对做空 -10%")
            
            # ═══════════════════════════════════════
            # 5. 位置评估（Premium/Discount）
            # ═══════════════════════════════════════
            
            premium_discount = layer2.get('premium_discount', {})
            position = premium_discount.get('current_position', 0.5)
            
            # 🔥 位置优势判断（只加分，不扣分，扣分已在趋势疲劳检测中处理）
            if reverse_action == 'long':
                if position < 0.30:  # 深度折扣区做多
                    base_confidence += 0.10
                    confidence_adjustments.append(f"折扣区{position*100:.0f}%适合做多 +10%")
                # 溢价区做多的扣分已在趋势疲劳检测中处理
            else:  # short
                if position > 0.70:  # 溢价区做空
                    base_confidence += 0.10
                    confidence_adjustments.append(f"溢价区{position*100:.0f}%适合做空 +10%")
                # 折扣区做空的扣分已在趋势疲劳检测中处理
            
            # ═══════════════════════════════════════
            # 6. Delta分析
            # ═══════════════════════════════════════
            
            delta = layer3.get('delta', 0)
            if abs(delta) > 1000:  # 只有较大Delta才考虑
                if reverse_action == 'long':
                    if delta > 1000:
                        base_confidence += 0.05
                        confidence_adjustments.append(f"Delta {delta}支持做多 +5%")
                    elif delta < -3000:
                        base_confidence -= 0.10
                        confidence_adjustments.append(f"Delta {delta}反对做多 -10%")
                else:  # short
                    if delta < -1000:
                        base_confidence += 0.05
                        confidence_adjustments.append(f"Delta {delta}支持做空 +5%")
                    elif delta > 3000:
                        base_confidence -= 0.10
                        confidence_adjustments.append(f"Delta {delta}反对做空 -10%")
            
            # ═══════════════════════════════════════
            # 7. PA信号（Pin Bar、Engulfing）
            # ═══════════════════════════════════════
            
            pa_analysis = layer3.get('price_action', {})
            if pa_analysis:
                pin_bar = pa_analysis.get('pin_bar', {})
                engulfing = pa_analysis.get('engulfing', {})
                
                if pin_bar.get('is_pin_bar'):
                    pin_type = pin_bar.get('type')
                    if (reverse_action == 'long' and pin_type == 'bullish') or \
                       (reverse_action == 'short' and pin_type == 'bearish'):
                        base_confidence += 0.10
                        confidence_adjustments.append(f"{pin_type} Pin Bar支持 +10%")
                        # 🔥 Pin Bar是反转信号
                        reversal_signals += 1
                        reversal_evidence.append(f"{pin_type} Pin Bar")
                    else:
                        base_confidence -= 0.10
                        confidence_adjustments.append(f"{pin_type} Pin Bar反对 -10%")
                
                if engulfing.get('is_engulfing'):
                    eng_type = engulfing.get('type')
                    if (reverse_action == 'long' and eng_type == 'bullish') or \
                       (reverse_action == 'short' and eng_type == 'bearish'):
                        base_confidence += 0.10
                        confidence_adjustments.append(f"{eng_type}吞没支持 +10%")
                        # 🔥 吞没形态是反转信号
                        reversal_signals += 1
                        reversal_evidence.append(f"{eng_type}吞没")
                    else:
                        base_confidence -= 0.10
                        confidence_adjustments.append(f"{eng_type}吞没反对 -10%")
            
            # ═══════════════════════════════════════
            # 8. 震荡区间位置惩罚
            # ═══════════════════════════════════════
            
            market_state = layer3.get('market_state', {})
            state_background = market_state.get('background', '')
            
            if '震荡区间中部' in state_background:
                base_confidence -= 0.10
                confidence_adjustments.append("震荡区间中部 -10%")
            elif '震荡区间顶部' in state_background and reverse_action == 'long':
                base_confidence -= 0.05
                confidence_adjustments.append("震荡顶部做多风险 -5%")
            elif '震荡区间底部' in state_background and reverse_action == 'short':
                base_confidence -= 0.05
                confidence_adjustments.append("震荡底部做空风险 -5%")
            
            # ═══════════════════════════════════════
            # 🔥 反转信号数量检查
            # ═══════════════════════════════════════
            
            logger.info(f"🔄 {symbol} - 反转信号数量：{reversal_signals}")
            if reversal_evidence:
                logger.info(f"   证据：{', '.join(reversal_evidence)}")
            
            # 🔥 强趋势逆向需要至少3个反转信号
            min_required_signals = 3 if (abs(trend_dir) > 0.8) else 2
            
            if reversal_signals < min_required_signals:
                logger.warning(f"❌ {symbol} - 反转信号不足（{reversal_signals} < {min_required_signals}），拒绝反向交易")
                return None
            
            # ═══════════════════════════════════════
            # 构建结果
            # ═══════════════════════════════════════
            
            final_confidence = max(0.0, min(1.0, base_confidence))
            
            logger.info(f"📊 {symbol} - 【反向】置信度计算：")
            for adj in confidence_adjustments:
                logger.info(f"   • {adj}")
            logger.info(f"   最终置信度：{final_confidence:.0%}")
            
            return {
                'action': reverse_action,
                'confidence': final_confidence,
                'reason': reverse_reason,
                'adjustments': confidence_adjustments
            }
            
        except Exception as e:
            logger.error(f"❌ {symbol} - 反向置信度计算失败：{e}")
            import traceback
            logger.error(traceback.format_exc())
            return None
    
    def _attempt_reverse_analysis(
        self,
        symbol: str,
        original_action: str,
        conflicts: List[str],
        market_data: Dict[str, Any],
        layer1: Dict[str, Any],
        layer2: Dict[str, Any],
        layer3: Dict[str, Any],
        volume_analysis: Dict[str, Any],
        chart_patterns: Dict[str, Any],
        current_price: float
    ) -> Optional[Any]:
        """
        🔥🔥🔥 二次反向分析 - 完整版
        当原方向因冲突被禁止时，使用完整流程分析反方向
        
        关键改进：
        1. 强制反向方向（不重新判断）
        2. 完整的否决检查
        3. 完整的冲突检查
        4. 更高的置信度要求
        """
        try:
            logger.info(f"🔄 {symbol} - 开始二次反向分析...")
            logger.info(f"   原方向: {original_action}, 冲突原因: {conflicts[:2]}")  # 只显示前2个冲突
            
            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            # 步骤1：判断是否值得尝试反向
            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            
            should_reverse = False
            reverse_action = 'short' if original_action == 'long' else 'long'
            reverse_reason = ""
            reverse_regime = 'TREND_FOLLOWING'  # 默认趋势模式
            
            # 分析冲突原因，判断是否有反向机会
            conflicts_str = ' '.join(conflicts).lower()
            
            # 1. 震荡区间顶部 → 做空机会（均值回归）
            if '震荡区间顶部' in conflicts_str and original_action == 'long':
                should_reverse = True
                reverse_reason = "震荡区间顶部，均值回归做空"
                reverse_regime = 'MEAN_REVERSION'
            
            # 2. 震荡区间底部 → 做多机会（均值回归）
            elif '震荡区间底部' in conflicts_str and original_action == 'short':
                should_reverse = True
                reverse_reason = "震荡区间底部，均值回归做多"
                reverse_regime = 'MEAN_REVERSION'
            
            # 3. 深度溢价区 → 做空机会
            elif ('深度溢价区' in conflicts_str or '溢价区' in conflicts_str) and original_action == 'long':
                premium_discount = layer2.get('premium_discount', {})
                position = premium_discount.get('current_position', 0.5)
                if position > 0.75:  # 超过75%才考虑做空
                    should_reverse = True
                    reverse_reason = f"深度溢价区({position*100:.0f}%)，适合做空"
            
            # 4. 深度折扣区 → 做多机会
            elif ('深度折扣区' in conflicts_str or '折扣区' in conflicts_str) and original_action == 'short':
                premium_discount = layer2.get('premium_discount', {})
                position = premium_discount.get('current_position', 0.5)
                if position < 0.25:  # 低于25%才考虑做多
                    should_reverse = True
                    reverse_reason = f"深度折扣区({position*100:.0f}%)，适合做多"
            
            # 5. 强买压 → 顺势做多
            elif '买压' in conflicts_str and '强势' in conflicts_str and original_action == 'short':
                should_reverse = True
                reverse_reason = "买压强势，顺势做多"
            
            # 6. 强卖压 → 顺势做空
            elif '卖压' in conflicts_str and '强势' in conflicts_str and original_action == 'long':
                should_reverse = True
                reverse_reason = "卖压强势，顺势做空"
            
            # 7. 扫荡信号（新增）
            elif '看涨扫荡' in conflicts_str and original_action == 'short':
                # 看涨扫荡后可能做多
                should_reverse = True
                reverse_reason = "看涨扫荡后反转做多"
            elif '看跌扫荡' in conflicts_str and original_action == 'long':
                # 看跌扫荡后可能做空
                should_reverse = True
                reverse_reason = "看跌扫荡后反转做空"
            
            if not should_reverse:
                logger.info(f"⚪ {symbol} - 冲突类型不适合反向交易")
                return None
            
            logger.info(f"🎯 {symbol} - 检测到反向机会：{reverse_reason}")
            
            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            # 步骤2：否决检查（使用现有函数）
            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            
            logger.info(f"📋 {symbol} - 【反向】执行否决检查...")
            
            # 构造reversal_info用于否决检查
            reversal_info = {
                'direction': reverse_action,
                'confidence': 0.6,  # 临时置信度
                'reason': reverse_reason
            }
            
            # 调用现有的硬性否决检查
            veto_result = self._check_hard_veto(
                breakout_analysis=None,  # 反向分析暂不考虑突破
                reversal_info=reversal_info,
                layer1=layer1,
                layer3=layer3,
                volume_analysis=volume_analysis,
                regime=reverse_regime,  # 使用反向的regime
                chart_patterns=chart_patterns
            )
            
            if veto_result.get('vetoed'):
                logger.error(f"❌ {symbol} - 【反向】被否决：{veto_result.get('reason')}")
                return None
            
            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            # 步骤3：计算反向置信度（专门逻辑）
            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            
            logger.info(f"🛤️ {symbol} - 【反向】计算专门的反向置信度")
            
            # 🔍 调试：检查数据传递
            logger.info(f"【反向分析】传递前layer1: {layer1.keys() if layer1 else 'None'}")
            logger.info(f"【反向分析】传递前layer2.smc_structures: {layer2.get('smc_structures', {}) if layer2 else 'None'}")
            logger.info(f"【反向分析】传递前volume_analysis: {volume_analysis.get('summary', 'None') if volume_analysis else 'None'}")
            
            # 使用专门的反向置信度计算
            route_result = self._calculate_reverse_confidence(
                symbol=symbol,
                reverse_action=reverse_action,
                reverse_reason=reverse_reason,
                reverse_regime=reverse_regime,
                layer1=layer1,
                layer2=layer2,
                layer3=layer3,
                volume_analysis=volume_analysis,
                chart_patterns=chart_patterns,
                current_price=current_price
            )
            
            if not route_result:
                logger.error(f"❌ {symbol} - 【反向】置信度计算失败")
                return None
            
            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            # 步骤4：冲突检查（完整检查）
            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            
            logger.info(f"⚔️ {symbol} - 【反向】执行冲突检查...")
            
            conflict_adjustments = self._resolve_all_conflicts(
                route_result=route_result,
                breakout_analysis=None,
                layer1=layer1,
                layer2=layer2,
                layer3=layer3,
                volume_analysis=volume_analysis
            )
            
            if conflict_adjustments.get('force_hold'):
                logger.error(f"❌ {symbol} - 【反向】也存在冲突：{conflict_adjustments.get('conflicts_log')}")
                return None
            
            # 应用冲突调整
            adjusted_confidence = route_result['confidence'] + conflict_adjustments.get('confidence_delta', 0)
            
            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            # 步骤5：反向交易的特殊要求
            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            
            # 反向交易需要更高的置信度
            MIN_REVERSE_CONFIDENCE = 0.65  # 反向需要65%（正向60%）
            
            if adjusted_confidence < MIN_REVERSE_CONFIDENCE:
                logger.warning(f"⚠️ {symbol} - 【反向】置信度{adjusted_confidence:.0%} < {MIN_REVERSE_CONFIDENCE:.0%}")
                return None
            
            logger.info(f"✅ {symbol} - 【反向】分析通过：{reverse_action} @ {adjusted_confidence:.0%}")
            
            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            # 步骤6：计算止损止盈（更严格）
            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            
            # 反向交易需要更好的风险回报比
            stop_loss_pct = 0.01  # 1%止损（更紧）
            take_profit_pct = 0.025  # 2.5%止盈（更高）
            
            if reverse_action == 'short':
                stop_loss = current_price * (1 + stop_loss_pct)
                take_profit = current_price * (1 - take_profit_pct)
            else:
                stop_loss = current_price * (1 - stop_loss_pct)
                take_profit = current_price * (1 + take_profit_pct)
            
            # 风险回报比检查
            risk_pct = abs(stop_loss - current_price) / current_price * 100
            reward_pct = abs(take_profit - current_price) / current_price * 100
            risk_reward_ratio = reward_pct / risk_pct if risk_pct > 0 else 0
            
            MIN_REVERSE_RR_RATIO = 2.0  # 反向需要2:1（正向1.5:1）
            if risk_reward_ratio < MIN_REVERSE_RR_RATIO:
                logger.warning(f"⚠️ {symbol} - 【反向】风险回报比{risk_reward_ratio:.1f}:1 < {MIN_REVERSE_RR_RATIO}:1")
                return None
            
            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            # 步骤7：构建决策
            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            
            decision = TradingDecision(
                symbol=symbol,
                action=reverse_action,
                confidence=adjusted_confidence,
                entry_price=current_price,
                stop_loss=stop_loss,
                take_profit=take_profit,
                position_size=0.08,  # 反向交易使用更小仓位（8%）
                leverage=5,  # 默认5倍杠杆
                reasoning=f"【二次反向分析】{reverse_action.upper()} @ {adjusted_confidence:.0%}\n"
                         f"原因：{reverse_reason}\n"
                         f"原方向{original_action}因[{', '.join(conflicts[:2])}]被禁止\n"
                         f"经过完整分析，反向信号通过所有检查\n"
                         f"风险回报比: {risk_reward_ratio:.1f}:1",
                timestamp=datetime.now(),
                trading_strategy='reverse_smc' if reverse_regime == 'MEAN_REVERSION' else 'reverse_trend',
                expected_duration='4h',  # 预期4小时持仓
                market_regime=reverse_regime.lower().replace('_', '-')
            )
            
            logger.info(f"🎯 {symbol} - 【反向】交易决策生成成功")
            return decision
            
        except Exception as e:
            logger.error(f"❌ {symbol} - 二次反向分析失败: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return None
    
    def _resolve_all_conflicts(
        self,
        route_result: Dict[str, Any],
        breakout_analysis: Optional[Any],
        layer1: Dict[str, Any],
        layer2: Dict[str, Any],
        layer3: Dict[str, Any],
        volume_analysis: Optional[Dict[str, Any]] = None  # 🔥 新增参数
    ) -> Dict[str, Any]:
        """
        🔥🔥🔥 简化冲突检测（6类→3类核心冲突）
        
        核心冲突：
        1. 趋势冲突（最重要）
        2. Premium/Discount位置冲突
        3. 买卖压力冲突
        
        Returns:
            {
                'force_hold': bool,
                'force_reverse': bool,
                'new_action': str,
                'confidence_delta': float,  # 置信度调整
                'conflicts_log': []  # 冲突记录
            }
        """
        try:
            adjustments = {
                'force_hold': False,
                'force_reverse': False,
                'confidence_delta': 0.0,
                'conflicts_log': []
            }
            
            action = route_result.get('action', 'hold')
            if action == 'hold':
                return adjustments  # 已经是HOLD，无需解决冲突
            
            # 🔥🔥🔥 新增：检查是否AI推荐（AI推荐给予更多信任）
            is_ai_recommended = hasattr(self, 'ai_recommendation') and self.ai_recommendation
            ai_confidence = self.ai_recommendation.get('confidence', 0) if is_ai_recommended else 0
            
            if is_ai_recommended:
                logger.info(f"🤖 检测到AI推荐决策（置信度{ai_confidence:.0%}），降低冲突检测严格度")
                # AI推荐的决策，冲突阈值更宽松
                buy_pressure_threshold = 80  # 从75提高到80
                position_threshold_premium = 0.85  # 从0.75提高到0.85
                position_threshold_discount = 0.20  # 从0.30降低到0.20
            else:
                # 传统量化决策，保持严格
                buy_pressure_threshold = 75
                position_threshold_premium = 0.75
                position_threshold_discount = 0.30
            
            # 🔥🔥🔥 简化后只保留3个核心冲突检测
            
            # ═════════════════════════════════════
            # 核心冲突1：趋势方向冲突（最重要）
            # ═════════════════════════════════════
            
            # 获取4h/1h趋势方向
            trend_direction = layer1.get('ai_suggestion', {}).get('preferred_direction', 'hold')
            trend_clarity = layer1.get('trend_clarity', 0)
            
            # 🔥 检查路线类型，避免重复扣分
            current_route = route_result.get('route', '')
            
            # 如果有明确趋势且与交易方向冲突
            if trend_direction != 'hold' and trend_clarity > 0.5:
                if action != trend_direction:
                    # 🔥 形态主导路线已经在内部处理过趋势冲突，这里跳过
                    if 'D - 形态主导' in current_route or 'PATTERN_DOMINANT' in current_route:
                        logger.info(f"📍 冲突1：形态主导路线已处理趋势冲突，跳过重复检查")
                    # 趋势冲突严重
                    elif trend_clarity > 0.7:
                        # 强趋势，直接拒绝
                        adjustments['force_hold'] = True
                        adjustments['conflicts_log'].append(f"强趋势冲突 → 禁止交易")
                        logger.error(f"❌ 冲突1：与强趋势({trend_direction})冲突 → HOLD")
                    else:
                        # 中等趋势，大幅扣分
                        adjustments['confidence_delta'] -= 0.30
                        adjustments['conflicts_log'].append(f"趋势冲突 → 扣30%")
                        logger.warning(f"⚔️ 冲突1：与趋势方向冲突，扣30%置信度")
            
            # ═════════════════════════════════════
            # 核心冲突2：Premium/Discount位置冲突
            # ═════════════════════════════════════
            
            premium_discount = layer2.get('premium_discount', {})
            position = premium_discount.get('current_position', 0.5)
            trend_clarity = layer1.get('trend_clarity', 0)
            
            # 🔥 提前获取market_state，因为多处需要使用
            market_state = layer3.get('market_state', {}) if layer3 else {}
            state_background = market_state.get('background', '')
            
            # 🔥🔥🔥 新增：检查是否是突破追踪模式
            current_route = route_result.get('route', '')
            is_breakthrough_tracking = '15m入场' in current_route or 'breakthrough_mode' in route_result.get('details', {})
            
            # 检查冲突
            # 🔥 修复：阈值从75%降到70%，与配置文件保持一致
            if action == 'long' and position > 0.70:  # 🔥 改为70%
                # 🔥🔥🔥 突破追踪模式的特殊处理
                if is_breakthrough_tracking and trend_clarity >= 0.7:
                    # 突破追踪模式下，允许溢价区追多，但要扣分
                    penalty = min(0.20, (position - 0.70) * 0.5)  # 超过70%的部分，每10%扣5%
                    adjustments['confidence_delta'] -= penalty
                    adjustments['conflicts_log'].append(f"突破追踪溢价区({position*100:.0f}%) → 扣{penalty*100:.0f}%风险溢价")
                    logger.warning(f"⚠️ 冲突2：突破追踪但溢价区({position*100:.0f}%)，扣{penalty*100:.0f}%风险溢价")
                # 做多但在深度溢价区（非突破追踪）
                elif position > position_threshold_premium:  # 🔥 使用动态阈值（AI推荐时更宽容）
                    if is_ai_recommended and ai_confidence >= 0.70:
                        # AI高置信度推荐，只扣分不强制HOLD
                        adjustments['confidence_delta'] -= 0.15
                        adjustments['conflicts_log'].append(f"深度溢价区({position*100:.0f}%)，但AI推荐 → 扣15%")
                        logger.warning(f"⚠️ 冲突2：深度溢价区({position*100:.0f}%)，但信任AI推荐，扣15%")
                    else:
                        # 非AI推荐或低置信度，强制HOLD
                        adjustments['force_hold'] = True
                        adjustments['conflicts_log'].append(f"深度溢价区({position*100:.0f}%) → 禁止做多")
                        logger.error(f"❌ 冲突2：深度溢价区({position*100:.0f}%)，禁止做多 → HOLD")
                elif trend_clarity < 0.4:
                    # 震荡市：严格遵守
                    adjustments['force_hold'] = True
                    adjustments['conflicts_log'].append(f"震荡市 + 溢价区({position*100:.0f}%) → 不做多")
                    logger.warning(f"⚔️ 冲突2：震荡市中，溢价区不做多 → HOLD")
                else:
                    # 🔥 趋势市场中的位置风险已在趋势疲劳检测中处理
                    adjustments['conflicts_log'].append(f"溢价区({position*100:.0f}%) [位置风险已在趋势疲劳检测中评估]")
                    logger.info(f"📍 冲突2：溢价区({position*100:.0f}%)，位置信息已记录")
            
            # 🔥 修复：阈值从25%改为30%，与配置文件保持一致
            elif action == 'short' and position < 0.30:  # 🔥 改为30%
                # 做空但在深度折扣区
                if trend_clarity < 0.4:
                    # 震荡市：严格遵守
                    adjustments['force_hold'] = True
                    adjustments['conflicts_log'].append(f"震荡市 + 折扣区({position*100:.0f}%) → 不做空")
                    logger.warning(f"⚔️ 冲突2：震荡市中，折扣区不做空 → HOLD")
                elif position < 0.15:
                    # 🔥 极端位置记录但不扣分，扣分已在趋势疲劳检测中处理
                    adjustments['conflicts_log'].append(f"极端折扣区({position*100:.0f}%) [位置风险已在趋势疲劳检测中评估]")
                    logger.info(f"📍 冲突2：极端折扣区({position*100:.0f}%)，位置信息已记录")
            
            # 🔥🔥🔥 新增：震荡区间底部/顶部的特殊处理
            # 35%-45%区间也视为接近底部，不应做空
            elif action == 'short' and 0.30 <= position <= 0.45:
                # 接近震荡底部做空是危险的
                if trend_clarity < 0.5:  # 震荡或弱趋势
                    adjustments['force_hold'] = True
                    adjustments['conflicts_log'].append(f"震荡区间底部区域({position*100:.0f}%) → 禁止做空")
                    logger.error(f"❌ 冲突2.1：震荡区间底部区域(35-45%)禁止做空 → HOLD")
                else:
                    # 🔥 趋势市场中的位置风险已在趋势疲劳检测中处理
                    adjustments['conflicts_log'].append(f"接近震荡底部({position*100:.0f}%) [位置风险已在趋势疲劳检测中评估]")
                    logger.info(f"📍 冲突2.1：接近震荡底部({position*100:.0f}%)，位置信息已记录")
            
            # 🔥 新增：检查市场状态中的震荡底部（更精确）
            elif action == 'short' and '震荡区间底部' in state_background:
                adjustments['force_hold'] = True
                adjustments['conflicts_log'].append(f"震荡区间底部 → 禁止做空")
                logger.error(f"❌ 冲突2.2：震荡区间底部禁止做空 → HOLD")
            
            # 55%-70%区间也视为接近顶部，不应做多
            elif action == 'long' and 0.55 <= position <= 0.70:
                # 接近震荡顶部做多是危险的
                if trend_clarity < 0.5:  # 震荡或弱趋势
                    # 🔥 震荡市场的位置风险评估保留，趋势市场已在趋势疲劳检测中处理
                    adjustments['confidence_delta'] -= 0.20
                    adjustments['conflicts_log'].append(f"震荡市接近顶部({position*100:.0f}%) → 扣20%")
                    logger.warning(f"⚔️ 冲突2.2：震荡市接近顶部，做多需谨慎，扣20%置信度")
            
            # ═════════════════════════════════════
            # 核心冲突3：买卖压力冲突
            # ═════════════════════════════════════
            # 🔥 从传入的volume_analysis参数中获取买卖压力
            if volume_analysis and isinstance(volume_analysis, dict):
                summary = volume_analysis.get('summary', '')
                
                # 从summary字符串中提取买卖压力
                if '买压' in summary and 'vs' in summary:
                    try:
                        # 提取买压百分比，例如："买压84% vs 卖压16%"
                        import re
                        match = re.search(r'买压[:\s]*(\d+)%', summary)
                        if match:
                            buy_pressure = float(match.group(1))
                            
                            # 🔥 区间交易模式下降低买卖压权重
                            # 从route_result中获取regime信息
                            current_regime = route_result.get('route', '').split(' - ')[0] if route_result else ''
                            is_range_trading = ('RANGE_TRADING' in current_regime or 'C - 区间交易' in current_regime)
                            
                            if action == 'short' and buy_pressure > 65:
                                # 买压强势但做空
                                if is_range_trading:
                                    # 区间内大K线没有太大意义，降低买卖压影响
                                    if buy_pressure > 75:  # 提高阈值
                                        adjustments['confidence_delta'] -= 0.15  # 降低惩罚
                                        adjustments['conflicts_log'].append(f"买压{buy_pressure:.0f}%(区间内降权) → 扣15%")
                                        logger.warning(f"⚔️ 冲突3：买压{buy_pressure:.0f}%偏强，但区间交易降低影响，扣15%置信度")
                                    else:
                                        logger.info(f"📦 区间交易：买压{buy_pressure:.0f}%，区间内大K线影响降低")
                                else:
                                    # 非区间交易，使用动态阈值
                                    if buy_pressure > buy_pressure_threshold:  # 🔥 使用动态阈值
                                        if is_ai_recommended and ai_confidence >= 0.70:
                                            # AI高置信度推荐，只扣分不强制HOLD
                                            adjustments['confidence_delta'] -= 0.20
                                            adjustments['conflicts_log'].append(f"买压{buy_pressure:.0f}%极强，但AI推荐 → 扣20%")
                                            logger.warning(f"⚠️ 冲突3：买压{buy_pressure:.0f}%极强，但信任AI推荐，扣20%")
                                        else:
                                            # 非AI推荐或低置信度，强制HOLD
                                            adjustments['force_hold'] = True
                                            adjustments['conflicts_log'].append(f"买压{buy_pressure:.0f}% → 禁止做空")
                                            logger.error(f"❌ 冲突3：买压{buy_pressure:.0f}%极度强势，禁止做空 → HOLD")
                                    else:
                                        adjustments['confidence_delta'] -= 0.25
                                        adjustments['conflicts_log'].append(f"买压{buy_pressure:.0f}% → 扣25%")
                                        logger.warning(f"⚔️ 冲突3：买压{buy_pressure:.0f}%偏强，做空风险高，扣25%置信度")
                            
                            elif action == 'long' and buy_pressure < 35:
                                # 卖压强势但做多
                                if is_range_trading:
                                    # 区间内大K线没有太大意义，降低买卖压影响
                                    if buy_pressure < 25:  # 提高阈值
                                        adjustments['confidence_delta'] -= 0.15  # 降低惩罚
                                        adjustments['conflicts_log'].append(f"卖压{100-buy_pressure:.0f}%(区间内降权) → 扣15%")
                                        logger.warning(f"⚔️ 冲突3：卖压{100-buy_pressure:.0f}%偏强，但区间交易降低影响，扣15%置信度")
                                    else:
                                        logger.info(f"📦 区间交易：卖压{100-buy_pressure:.0f}%，区间内大K线影响降低")
                                else:
                                    # 非区间交易，使用动态阈值
                                    sell_pressure_threshold = 100 - buy_pressure_threshold  # 对称阈值
                                    if buy_pressure < (100 - sell_pressure_threshold):  # 卖压极强
                                        if is_ai_recommended and ai_confidence >= 0.70:
                                            # AI高置信度推荐，只扣分不强制HOLD
                                            adjustments['confidence_delta'] -= 0.20
                                            adjustments['conflicts_log'].append(f"卖压{100-buy_pressure:.0f}%极强，但AI推荐 → 扣20%")
                                            logger.warning(f"⚠️ 冲突3：卖压{100-buy_pressure:.0f}%极强，但信任AI推荐，扣20%")
                                        else:
                                            # 非AI推荐或低置信度，强制HOLD
                                            adjustments['force_hold'] = True
                                            adjustments['conflicts_log'].append(f"卖压{100-buy_pressure:.0f}% → 禁止做多")
                                            logger.error(f"❌ 冲突3：卖压{100-buy_pressure:.0f}%极度强势，禁止做多 → HOLD")
                                    else:
                                        adjustments['confidence_delta'] -= 0.25
                                        adjustments['conflicts_log'].append(f"卖压{100-buy_pressure:.0f}% → 扣25%")
                                        logger.warning(f"⚔️ 冲突3：卖压{100-buy_pressure:.0f}%偏强，做多风险高，扣25%置信度")
                    except Exception as e:
                        logger.debug(f"解析买压失败: {e}")
            
            return adjustments
            
        except Exception as e:
            logger.error(f"❌ 冲突解决失败: {e}")
            return {
                'force_hold': False,
                'force_reverse': False,
                'confidence_delta': 0.0,
                'conflicts_log': []
            }


# 测试代码
async def main():
    """测试AI分析器"""
    from src.okx_adapter import OKXAdapter
    from src.data_collector import DataCollector
    
    # 创建必要的组件
    adapter = OKXAdapter()
    collector = DataCollector(adapter)
    analyzer = AIAnalyzer()
    
    try:
        # 采集市场数据
        market_data = await collector.collect_market_data('BTC/USDT')
        
        # 进行AI分析
        print("正在进行AI分析...")
        decision = await analyzer.analyze(market_data)
        
        # 打印决策
        print(f"\n=== AI交易决策 ===")
        print(f"操作: {decision.action}")
        print(f"交易对: {decision.symbol}")
        print(f"入场价: ${decision.entry_price:.8f}")
        print(f"止损价: ${decision.stop_loss:.8f}")
        print(f"止盈价: ${decision.take_profit:.8f}")
        print(f"仓位大小: {decision.position_size*100:.1f}%")
        print(f"杠杆: {decision.leverage}x")
        print(f"置信度: {decision.confidence*100:.1f}%")
        print(f"\n分析理由: {decision.reasoning}")
        
        # 获取统计信息
        stats = analyzer.get_decision_stats()
        print(f"\n决策统计: {json.dumps(stats, indent=2)}")
        
    finally:
        await adapter.close()


if __name__ == "__main__":
    # 注意：运行此测试需要配置有效的AI API密钥
    asyncio.run(main())
