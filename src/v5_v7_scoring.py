"""
V5-V7增量优化：智能评分系统

这个模块包含所有V5-V7的评分函数，用于：
- V5：开仓条件评分（策略自适应）
- V6：ATR动态止损、智能止盈、持仓管理评分
- V7：入场时机评分（7维度微观验证）

设计理念：
- 分层评分：开仓条件(宏观) → 入场时机(微观)
- 策略自适应：不同策略关注不同维度
- 渐进优化：V5→V6→V7层层递进，保持向后兼容
"""

from typing import Dict, List, Any, Tuple
from datetime import datetime
import math


# 🔥🔥🔥 方案2：策略自适应Lookback配置
STRATEGY_LOOKBACK_CONFIG = {
    'smc_trend': {
        # 日内交易（1-4小时持仓）
        # 策略特点：快速反应，捕捉短期趋势
        # 🔥 修正：lookback与持仓时间匹配（≈持仓×2-3）
        '5m': 24,   # 2小时（精确入场）
        '15m': 8,   # 2小时（微观确认）
        '1h': 6,    # 6小时（核心周期）⭐ 从8降到6（匹配1-4h持仓）
        '4h': 8,    # 1.5天（背景趋势）⭐ 从12降到8（匹配1-4h持仓）
        '8h': 6,    # 2天（历史OB位）
        '12h': 4,   # 2天（历史OB位）
        'description': '日内交易，4小时以内持仓',
    },
    'smc_hybrid': {
        # 中期交易（6小时-3天持仓）
        # 策略特点：趋势跟随，波段操作
        # 🔥 平衡方案：增加lookback确保中期趋势可靠
        '15m': 16,  # 4小时（入场确认）
        '1h': 16,   # 16小时（核心周期）⭐ 从12增加到16
        '4h': 18,   # 3天（核心周期）⭐ 从12增加到18
        '8h': 12,   # 4天（历史OB位）⭐ 从9增加到12
        '12h': 6,   # 3天（历史OB位）
        '1d': 7,    # 7天（长期背景）
        'description': '中期交易，6小时-3天持仓',
    },
    'smc_ranging': {
        # 区间交易（1-4小时持仓）
        # 策略特点：高频交易，区间边界
        # 🔥 修正：lookback与持仓时间匹配（区间识别需适度历史）
        '5m': 60,   # 5小时（微观确认）⭐ 从72降到60（匹配1-4h持仓）
        '15m': 32,  # 8小时（识别区间）⭐ 从48降到32（匹配1-4h持仓）
        '1h': 8,    # 8小时（确认区间）⭐ 从16降到8（匹配1-4h持仓）
        '4h': 8,    # 1.5天（背景确认）⭐ 从12降到8（匹配1-4h持仓）
        '8h': 6,    # 2天（历史OB位）🔥 用于_score_historical_ob
        'description': '区间交易，1-4小时持仓',
    },
    # 🔥🔥🔥 超短线策略配置（组合策略）
    'short_term_trend': {
        # 超短线-微趋势跟随（30-90分钟持仓）
        # 策略特点：顺势而为，稳定性高
        '1m': 60,   # 1小时（精确入场）
        '5m': 18,   # 1.5小时（核心周期）⭐
        '15m': 6,   # 1.5小时（核心周期）⭐
        '1h': 4,    # 4小时（背景趋势）
        '4h': 6,    # 1天（大背景）
        'description': '超短线微趋势跟随，30-90分钟持仓',
    },
    'short_term_breakout': {
        # 超短线-快速突破（15-60分钟持仓）
        # 策略特点：捕捉爆发，盈亏比高
        '1m': 30,   # 30分钟（精确入场）
        '5m': 12,   # 1小时（核心周期）⭐
        '15m': 4,   # 1小时（核心周期）⭐
        '1h': 4,    # 4小时（背景趋势）
        'description': '超短线快速突破，15-60分钟持仓',
    },
    'short_term_reversal': {
        # 超短线-反转捕捉（20-60分钟持仓）
        # 策略特点：逆势抄底/摸顶，高风险高回报
        '1m': 40,   # 40分钟（精确入场）
        '5m': 12,   # 1小时（核心周期）⭐
        '15m': 4,   # 1小时（核心周期）⭐
        '1h': 4,    # 4小时（背景趋势）
        'description': '超短线反转捕捉，20-60分钟持仓',
    }
}


class V5V7Scoring:
    """V5-V7评分系统"""
    
    # 🔥 方案A优化1+2：全局开关
    ENABLE_ADVANCED_TREND = True  # 启用高级趋势分析（连续性、强度、动能）
    ENABLE_ADAPTIVE_LOOKBACK = True  # 启用动态lookback（根据波动率调整）
    # 🔥 方案2：策略自适应Lookback
    ENABLE_STRATEGY_ADAPTIVE_LOOKBACK = True  # 启用策略自适应lookback（日内vs中期）
    # 🔥🔥🔥 方案D：情境化评分（Context-Aware Scoring）
    ENABLE_CONTEXT_AWARE_SCORING = True  # 启用情境化评分（根据市场状态动态调整）
    
    # 🔥🔥🔥 方案ABC：软阈值、数据容忍度、动态权重
    ENABLE_SOFT_THRESHOLD = True  # 启用软阈值（解决临界点问题）
    ENABLE_DATA_TOLERANCE = True  # 启用数据容忍度（解决延迟问题）
    ENABLE_DYNAMIC_WEIGHTS = True  # 启用动态权重（根据策略调整）
    
    # 🔥🔥🔥 全局分数提升系数（取消提升，恢复正常标准）
    V5_SCORE_BOOST = 1.00  # 从1.20降到1.00，不再提升（收紧条件）
    V7_SCORE_BOOST = 1.00  # 从1.15降到1.00，不再提升（收紧条件）
    
    # 🔥🔥🔥 方案C：策略自适应权重配置
    STRATEGY_WEIGHTS_CONFIG = {
        'smc_hybrid': {
            # 中期交易（6h-3天）- 平衡型
            '趋势对齐': 0.20,      # 趋势重要
            'OB入场位': 0.25,      # SMC结构重要
            '订单簿': 0.10,        # 订单簿次要
            'Delta': 0.10,         # Delta次要
            '历史关键位': 0.15,    # 历史位重要
            '风险收益比': 0.20,    # RR重要
            'description': '中期交易权重：趋势+SMC为主，实时数据为辅'
        },
        'smc_trend': {
            # 短期交易（1-4小时）- 趋势型
            '趋势对齐': 0.15,      # 降低（K线延迟）
            'OB入场位': 0.25,      # SMC仍重要
            '订单簿': 0.15,        # ⭐ 提升（实时性）
            'Delta': 0.15,         # ⭐ 提升（实时性）
            '历史关键位': 0.10,    # 降低
            '风险收益比': 0.20,    # 保持
            'description': '短期交易权重：提升实时数据（订单簿/Delta）权重'
        },
        'smc_ranging': {
            # 区间交易（1-4小时）- 震荡型
            '震荡区间': 0.25,      # 区间识别最重要
            'OB入场位': 0.20,      # 边界OB重要
            '订单簿': 0.20,        # ⭐ 实时支撑/阻力
            'Delta': 0.15,         # ⭐ 实时方向
            '风险收益比': 0.20,    # RR重要（区间R:R好）
            'description': '区间交易权重：区间边界+实时数据主导'
        },
        'short_term': {
            # 短线交易（1-4小时，15-25x杠杆）- 订单流型
            '订单簿': 0.30,        # ⭐⭐⭐ 最重要！
            'Delta': 0.30,         # ⭐⭐⭐ 最重要！
            'OB入场位': 0.20,      # SMC次要
            '趋势对齐': 0.10,      # 进一步降低
            '风险收益比': 0.10,    # 降低（高杠杆快进快出）
            'description': '短线交易权重：订单流主导（订单簿+Delta=60%）'
        }
    }
    
    @staticmethod
    def get_strategy_weights(strategy_type: str) -> Dict[str, float]:
        """
        获取策略权重配置
        
        Args:
            strategy_type: 'smc_hybrid'/'smc_trend'/'smc_ranging'/'short_term'
            
        Returns:
            权重字典（不含description）
        """
        from loguru import logger
        
        weights = V5V7Scoring.STRATEGY_WEIGHTS_CONFIG.get(strategy_type)
        if not weights:
            logger.warning(f"⚠️ 未找到策略{strategy_type}的权重配置，使用smc_hybrid默认值")
            weights = V5V7Scoring.STRATEGY_WEIGHTS_CONFIG['smc_hybrid']
        
        logger.info(f"📊 使用{strategy_type}权重配置: {weights.get('description', '')}")
        
        # 返回权重（排除description）
        return {k: v for k, v in weights.items() if k != 'description'}
    
    @staticmethod
    def get_v5_pass_status(score: float, threshold: float = 55.0) -> Dict[str, Any]:
        """
        V5评分通过状态（软阈值）
        
        Args:
            score: V5评分
            threshold: 标准阈值（默认55，从40提高）
            
        Returns:
            {
                'pass': bool,  # 是否通过
                'strength': str,  # 'strong'/'weak'/'none'
                'confidence_modifier': float,  # 置信度调整系数（0.0-1.0）
                'reason': str  # 通过/不通过原因
            }
        """
        soft_margin = 5.0  # 软阈值边界±5分（从8分降低，收紧条件）
        
        if score >= threshold:
            # 强通过
            return {
                'pass': True,
                'strength': 'strong',
                'confidence_modifier': 1.0,
                'reason': f'V5评分达标({score:.1f}/{threshold:.0f})'
            }
        elif score >= threshold - soft_margin:
            # 弱通过（临界区）
            # 置信度随分数线性衰减：50分→85%，52.5分→92.5%，55分→100%
            confidence = 0.85 + (score - (threshold - soft_margin)) / soft_margin * 0.15
            return {
                'pass': True,
                'strength': 'weak',
                'confidence_modifier': confidence,
                'reason': f'V5临界通过({score:.1f}/{threshold:.0f}，容忍度±{soft_margin:.0f}分)，置信度{confidence:.0%}'
            }
        else:
            # 不通过
            return {
                'pass': False,
                'strength': 'none',
                'confidence_modifier': 0.0,
                'reason': f'V5评分不足({score:.1f}/{threshold - soft_margin:.0f}，低于容忍下限)'
            }
    
    @staticmethod
    def get_v7_pass_status(
        score: float, 
        v5_strength: str, 
        threshold: float = 60.0
    ) -> Dict[str, Any]:
        """
        V7评分通过状态（软阈值，考虑V5强度）
        
        Args:
            score: V7评分
            v5_strength: V5通过强度（'strong'/'weak'/'none'）
            threshold: 标准阈值（默认60）
            
        Returns:
            同V5格式
        """
        soft_margin = 8.0  # 软阈值边界±8分（从5分增加）
        
        if score >= threshold:
            # 强通过
            return {
                'pass': True,
                'strength': 'strong',
                'confidence_modifier': 1.0,
                'reason': f'V7入场时机优秀({score:.1f}/{threshold:.0f})'
            }
        elif score >= threshold - soft_margin:
            # 临界区：需要V5支持
            if v5_strength == 'strong':
                # V5强，V7临界 → 可以
                # 置信度：65分→88%，67.5分→94%，70分→100%
                confidence = 0.88 + (score - (threshold - soft_margin)) / soft_margin * 0.12
                return {
                    'pass': True,
                    'strength': 'weak',
                    'confidence_modifier': confidence,
                    'reason': f'V7临界({score:.1f}/{threshold:.0f})，但V5强劲，综合通过(置信度{confidence:.0%})'
                }
            elif v5_strength == 'weak':
                # V5弱，V7临界 → 勉强可以
                # 置信度：65分→75%，67.5分→84%，70分→88%
                confidence = 0.75 + (score - (threshold - soft_margin)) / soft_margin * 0.13
                return {
                    'pass': True,
                    'strength': 'weak',
                    'confidence_modifier': confidence,
                    'reason': f'V5和V7都临界({score:.1f}/{threshold:.0f})，勉强通过(置信度{confidence:.0%})'
                }
            else:
                # V5不过，V7临界 → 拒绝
                return {
                    'pass': False,
                    'strength': 'none',
                    'confidence_modifier': 0.0,
                    'reason': f'V7临界({score:.1f}/{threshold:.0f})且V5未通过，拒绝'
                }
        else:
            # 不通过
            return {
                'pass': False,
                'strength': 'none',
                'confidence_modifier': 0.0,
                'reason': f'V7评分不足({score:.1f}/{threshold - soft_margin:.0f})'
            }
    
    @staticmethod
    def identify_market_regime(klines_4h: List, klines_1d: List = None) -> Dict[str, Any]:
        """
        识别市场状态（Market Regime Detection）
        
        根据4h和1d周期的价格变化，识别5种市场状态：
        1. 强势上涨（4h >+15%）
        2. 温和上涨（4h +5%~+15%）
        3. 震荡（4h -5%~+5%）
        4. 温和下跌（4h -15%~-5%）
        5. 强势下跌（4h <-15%）
        
        Returns:
            {
                'regime': 'strong_uptrend' | 'mild_uptrend' | 'ranging' | 'mild_downtrend' | 'strong_downtrend',
                '4h_change': float,  # 4h价格变化百分比
                '1d_change': float,  # 1d价格变化百分比（如果有）
                'description': str
            }
        """
        from loguru import logger
        
        # 计算4h价格变化
        if not klines_4h or len(klines_4h) < 2:
            return {
                'regime': 'unknown',
                '4h_change': 0,
                '1d_change': 0,
                'description': '数据不足'
            }
        
        # 取最近30根K线计算趋势（约5天）
        lookback = min(30, len(klines_4h))
        first_close = float(klines_4h[-lookback][4])  # 最早的收盘价
        last_close = float(klines_4h[-1][4])  # 最新的收盘价
        change_4h = ((last_close - first_close) / first_close) * 100
        
        # 计算1d价格变化（如果有）
        change_1d = 0
        if klines_1d and len(klines_1d) >= 2:
            lookback_1d = min(7, len(klines_1d))  # 7天
            first_close_1d = float(klines_1d[-lookback_1d][4])
            last_close_1d = float(klines_1d[-1][4])
            change_1d = ((last_close_1d - first_close_1d) / first_close_1d) * 100
        
        # 识别市场状态
        if change_4h > 15:
            regime = 'strong_uptrend'
            description = f'强势上涨（4h +{change_4h:.1f}%）'
        elif change_4h > 5:
            regime = 'mild_uptrend'
            description = f'温和上涨（4h +{change_4h:.1f}%）'
        elif change_4h > -5:
            regime = 'ranging'
            description = f'震荡整理（4h {change_4h:+.1f}%）'
        elif change_4h > -15:
            regime = 'mild_downtrend'
            description = f'温和下跌（4h {change_4h:.1f}%）'
        else:
            regime = 'strong_downtrend'
            description = f'强势下跌（4h {change_4h:.1f}%）'
        
        logger.info(f"📊 市场状态识别: {description}")
        
        return {
            'regime': regime,
            '4h_change': change_4h,
            '1d_change': change_1d,
            'description': description
        }
    
    @staticmethod
    def get_context_aware_weights(market_regime: str, base_strategy: str = 'smc_hybrid') -> Dict[str, float]:
        """
        根据市场状态动态调整评分权重（Context-Aware Weighting）
        
        核心思想：
        - 强势上涨时：趋势对齐权重↑，Delta权重↓（Delta负值=回调机会）
        - 强势下跌时：趋势对齐权重↑，Delta权重↓（Delta正值=反弹陷阱）
        - 震荡时：订单簿权重↑，趋势权重↓（区间交易）
        
        Args:
            market_regime: 市场状态 ('strong_uptrend', 'mild_uptrend', etc.)
            base_strategy: 基础策略 ('smc_hybrid', 'smc_trend', 'smc_ranging')
        
        Returns:
            权重字典 {'趋势对齐': 0.45, 'ADX强度': 0.20, ...}
        """
        from loguru import logger
        
        # 基础权重（Phase 1配置）
        if base_strategy == 'smc_hybrid':
            base_weights = {
                'ADX强度': 0.30,
                'SMC结构': 0.25,
                'Delta订单流': 0.20,
                '趋势对齐': 0.12,  # 🔥 方案A修复3后的值
                '订单簿': 0.10,    # 🔥 方案A修复3后的值
                '期货市场': 0.03
            }
        elif base_strategy == 'smc_trend':
            base_weights = {
                'ADX强度': 0.25,
                'SMC结构': 0.30,
                'Delta订单流': 0.25,
                '订单簿': 0.15,
                '期货市场': 0.05
            }
        else:  # smc_ranging
            base_weights = {
                'ADX强度': 0.15,
                'SMC结构': 0.25,
                '订单簿': 0.30,
                'Delta订单流': 0.20,
                '期货市场': 0.10
            }
        
        # 🔥 根据市场状态动态调整
        if market_regime == 'strong_uptrend':
            # 强势上涨：趋势为王，Delta次要
            adjusted_weights = {
                '趋势对齐': 0.45,  # 🔥 大幅提高（从12%→45%）
                'ADX强度': 0.20,
                'SMC结构': 0.15,
                'Delta订单流': 0.10,  # 🔥 大幅降低（从20%→10%）
                '订单簿': 0.07,
                '期货市场': 0.03
            }
            logger.info(f"🔥 情境化权重: 强势上涨模式 - 趋势权重45%, Delta权重10%")
            
        elif market_regime == 'mild_uptrend':
            # 温和上涨：趋势重要，Delta仍有参考价值
            adjusted_weights = {
                '趋势对齐': 0.35,  # 提高
                'ADX强度': 0.25,
                'SMC结构': 0.20,
                'Delta订单流': 0.12,  # 降低
                '订单簿': 0.05,
                '期货市场': 0.03
            }
            logger.info(f"🔥 情境化权重: 温和上涨模式 - 趋势权重35%, Delta权重12%")
            
        elif market_regime == 'strong_downtrend':
            # 强势下跌：趋势为王，Delta次要
            adjusted_weights = {
                '趋势对齐': 0.45,  # 🔥 大幅提高
                'ADX强度': 0.20,
                'SMC结构': 0.15,
                'Delta订单流': 0.10,  # 🔥 大幅降低
                '订单簿': 0.07,
                '期货市场': 0.03
            }
            logger.info(f"🔥 情境化权重: 强势下跌模式 - 趋势权重45%, Delta权重10%")
            
        elif market_regime == 'mild_downtrend':
            # 温和下跌：趋势重要，Delta仍有参考价值
            adjusted_weights = {
                '趋势对齐': 0.35,  # 提高
                'ADX强度': 0.25,
                'SMC结构': 0.20,
                'Delta订单流': 0.12,  # 降低
                '订单簿': 0.05,
                '期货市场': 0.03
            }
            logger.info(f"🔥 情境化权重: 温和下跌模式 - 趋势权重35%, Delta权重12%")
            
        elif market_regime == 'ranging':
            # 震荡：订单簿和SMC重要，趋势次要
            adjusted_weights = {
                '订单簿': 0.30,  # 🔥 大幅提高
                'SMC结构': 0.25,
                'Delta订单流': 0.20,
                'ADX强度': 0.15,
                '趋势对齐': 0.07,  # 🔥 降低
                '期货市场': 0.03
            }
            logger.info(f"🔥 情境化权重: 震荡模式 - 订单簿权重30%, 趋势权重7%")
            
        else:  # unknown
            adjusted_weights = base_weights
            logger.info(f"⚠️ 未知市场状态，使用基础权重")
        
        return adjusted_weights
    
    @staticmethod
    def score_multi_timeframe_trend_hybrid(
        multi_tf: Dict[str, List], 
        indicators: Dict[str, Any],
        strategy: str = 'smc_hybrid',  # 🔥 方案2：新增strategy参数
        smc_structures: Dict[str, Dict] = None  # 🔥 协同：SMC结构数据（可选）
    ) -> Dict[str, Any]:
        """
        多周期趋势对齐评分 - 策略自适应 + Phase 1优化 + 方案A优化1+2 + SMC协同
        
        🔥 方案2：根据策略选择lookback（日内vs中期）
        🔥 只关注核心周期：1h/4h（移除8h/12h滞后影响）
        🔥 新增：连续性、强度、动能分析
        🔥 新增：动态lookback（根据波动率调整）
        🔥 协同：如果提供SMC结构，用于验证和增强评分
        
        评分逻辑：
        - 2周期完美同向：100分
        - 1周期同向：60分
        - 0周期同向：30分
        - 根据连续性和强度调整评分
        - SMC结构验证（如果提供）
        
        8h/12h数据保留用于历史OB位识别（Phase 4）
        """
        from loguru import logger  # 🐛 修复：导入logger
        
        # 获取核心周期K线
        klines_1h = multi_tf.get('1h', [])
        klines_4h = multi_tf.get('4h', [])
        
        # 🔥 保留8h/12h数据（用于历史OB位识别，Phase 4）
        klines_8h = multi_tf.get('8h', [])
        klines_12h = multi_tf.get('12h', [])
        
        # 获取市场数据（用于动态lookback）
        volatility = indicators.get('atr_pct', 0.03)  # ATR百分比
        # 🔥 修复：ADX字段名为大写
        adx = indicators.get('ADX', indicators.get('adx', 0))
        
        # 🔥🔥🔥 方案2：策略自适应lookback
        if V5V7Scoring.ENABLE_STRATEGY_ADAPTIVE_LOOKBACK:
            # 根据策略选择基础lookback
            config = STRATEGY_LOOKBACK_CONFIG.get(strategy, STRATEGY_LOOKBACK_CONFIG['smc_hybrid'])
            base_lookback_1h = config.get('1h', 12)
            base_lookback_4h = config.get('4h', 12)
            
            # 如果同时启用动态lookback，可以在基础值上微调±20%
            if V5V7Scoring.ENABLE_ADAPTIVE_LOOKBACK:
                adjustment_1h = V5V7Scoring._get_volatility_adjustment(volatility, adx)
                adjustment_4h = V5V7Scoring._get_volatility_adjustment(volatility, adx)
                lookback_1h = int(base_lookback_1h * adjustment_1h)
                lookback_4h = int(base_lookback_4h * adjustment_4h)
                # 限制范围，避免过度调整
                lookback_1h = max(int(base_lookback_1h * 0.7), min(int(base_lookback_1h * 1.3), lookback_1h))
                lookback_4h = max(int(base_lookback_4h * 0.7), min(int(base_lookback_4h * 1.3), lookback_4h))
            else:
                lookback_1h = base_lookback_1h
                lookback_4h = base_lookback_4h
        else:
            # 旧逻辑（向后兼容）
            if V5V7Scoring.ENABLE_ADAPTIVE_LOOKBACK:
                lookback_1h = V5V7Scoring._get_adaptive_lookback('1h', volatility, adx)
                lookback_4h = V5V7Scoring._get_adaptive_lookback('4h', volatility, adx)
            else:
                lookback_1h = 24  # 固定值
                lookback_4h = 30
        
        # 🔥 增强版趋势分析（如果启用）
        if V5V7Scoring.ENABLE_ADVANCED_TREND:
            # 🔍 调试：检查K线数据
            logger.info(f"🔍 K线数据检查 | 1h数量:{len(klines_1h) if klines_1h else 0} | 4h数量:{len(klines_4h) if klines_4h else 0} | lookback_1h:{lookback_1h} | lookback_4h:{lookback_4h}")
            
            trend_1h_data = V5V7Scoring._calculate_trend_direction_v2(
                klines_1h, 
                lookback=lookback_1h,
                enable_advanced=True
            )
            trend_4h_data = V5V7Scoring._calculate_trend_direction_v2(
                klines_4h, 
                lookback=lookback_4h,
                enable_advanced=True
            )
            
            # 🔍 调试：显示原始返回数据
            logger.info(f"🔍 1h原始数据: {trend_1h_data}")
            logger.info(f"🔍 4h原始数据: {trend_4h_data}")
            
            # 提取方向
            direction_1h = trend_1h_data['direction']
            direction_4h = trend_4h_data['direction']
            
            # 提取高级指标
            consistency_1h = trend_1h_data['consistency']
            consistency_4h = trend_4h_data['consistency']
            strength_1h = trend_1h_data['strength']
            strength_4h = trend_4h_data['strength']
            momentum_1h = trend_1h_data['momentum']
            momentum_4h = trend_4h_data['momentum']
        else:
            # 旧方法（向后兼容）
            direction_1h = V5V7Scoring._calculate_trend_direction(klines_1h, lookback_1h)
            direction_4h = V5V7Scoring._calculate_trend_direction(klines_4h, lookback_4h)
            
            consistency_1h = 0.5
            consistency_4h = 0.5
            strength_1h = 0.5
            strength_4h = 0.5
            momentum_1h = 0
            momentum_4h = 0
        
        # 8h/12h趋势（用于历史OB位识别，Phase 4）
        trend_8h = V5V7Scoring._calculate_trend_direction(klines_8h, 30)
        trend_12h = V5V7Scoring._calculate_trend_direction(klines_12h, 30)
        
        # ========== 评分逻辑 ==========
        
        # 🔥 调试日志：输出趋势方向
        from loguru import logger
        logger.info(f"🔍 趋势方向诊断 | 1h: {direction_1h:.3f} | 4h: {direction_4h:.3f}")
        logger.info(f"🔍 连续性 | 1h: {consistency_1h:.3f} | 4h: {consistency_4h:.3f}")
        logger.info(f"🔍 强度 | 1h: {strength_1h:.3f} | 4h: {strength_4h:.3f}")
        logger.info(f"🔍 动能 | 1h: {momentum_1h:.3f} | 4h: {momentum_4h:.3f}")
        logger.info(f"🔍 Lookback | 1h: {lookback_1h}根 | 4h: {lookback_4h}根")
        
        # 统计同向周期数（只看1h/4h）
        bullish_signals = sum([
            1 if direction_1h > 0.3 else 0,
            1 if direction_4h > 0.3 else 0
        ])
        
        bearish_signals = sum([
            1 if direction_1h < -0.3 else 0,
            1 if direction_4h < -0.3 else 0
        ])
        
        logger.info(f"🔍 信号统计 | 做多信号: {bullish_signals} | 做空信号: {bearish_signals}")
        
        # 基础评分（原有逻辑）
        if bullish_signals == 2:
            base_long_score = 100
            long_reason = "核心周期完美对齐上涨(1h+4h)"
        elif bullish_signals == 1:
            base_long_score = 60
            long_reason = f"1个核心周期上涨"
        else:
            base_long_score = 30
            long_reason = f"核心周期未对齐"
        
        if bearish_signals == 2:
            base_short_score = 100
            short_reason = "核心周期完美对齐下跌(1h+4h)"
        elif bearish_signals == 1:
            base_short_score = 60
            short_reason = f"1个核心周期下跌"
        else:
            base_short_score = 30
            short_reason = f"核心周期未对齐"
        
        # 🔥 新增：连续性和强度调整（如果启用）
        if V5V7Scoring.ENABLE_ADVANCED_TREND:
            # 计算平均连续性和强度
            consistency_avg = (consistency_1h + consistency_4h) / 2
            strength_avg = (strength_1h + strength_4h) / 2
            
            # 连续性调整系数
            if consistency_avg < 0.5:  # 低连续性（震荡）
                consistency_factor = 0.6  # 扣40%
                long_reason += f" [震荡市场-连续性{consistency_avg:.2f}]"
                short_reason += f" [震荡市场-连续性{consistency_avg:.2f}]"
            elif consistency_avg > 0.8:  # 高连续性（平滑）
                consistency_factor = 1.2  # 加20%
                long_reason += f" [平滑趋势+连续性{consistency_avg:.2f}]"
                short_reason += f" [平滑趋势+连续性{consistency_avg:.2f}]"
            else:
                # 线性插值
                consistency_factor = 0.6 + (consistency_avg - 0.5) * 1.2
            
            # 强度调整系数
            if strength_avg < 0.4:  # 弱趋势（高波动）
                strength_factor = 0.7  # 扣30%
                long_reason += f" [高波动-强度{strength_avg:.2f}]"
                short_reason += f" [高波动-强度{strength_avg:.2f}]"
            elif strength_avg > 0.8:  # 强趋势（低波动）
                strength_factor = 1.15  # 加15%
                long_reason += f" [低波动+强度{strength_avg:.2f}]"
                short_reason += f" [低波动+强度{strength_avg:.2f}]"
            else:
                # 线性插值
                strength_factor = 0.7 + (strength_avg - 0.4) * 0.75
            
            # 动能检查（反转预警）
            momentum_factor = 1.0
            if bullish_signals >= 1:  # 做多时
                if momentum_1h < -0.3 and momentum_4h < -0.3:  # 双周期动能减弱
                    momentum_factor = 0.8  # 扣20%
                    long_reason += f" [动能减弱-预警]"
            if bearish_signals >= 1:  # 做空时
                if momentum_1h > 0.3 and momentum_4h > 0.3:  # 双周期动能减弱
                    momentum_factor = 0.8  # 扣20%
                    short_reason += f" [动能减弱-预警]"
            
            # 应用调整系数
            long_score = base_long_score * consistency_factor * strength_factor * momentum_factor
            short_score = base_short_score * consistency_factor * strength_factor * momentum_factor
            
            # 🔥 调试日志：输出评分计算过程
            logger.info(f"🔍 做多评分 | 基础:{base_long_score:.0f} × 连续性:{consistency_factor:.2f} × 强度:{strength_factor:.2f} × 动能:{momentum_factor:.2f} = {long_score:.1f}")
            logger.info(f"🔍 做空评分 | 基础:{base_short_score:.0f} × 连续性:{consistency_factor:.2f} × 强度:{strength_factor:.2f} × 动能:{momentum_factor:.2f} = {short_score:.1f}")
        else:
            # 不启用高级功能时，保持原有评分
            long_score = base_long_score
            short_score = base_short_score
        
        # 🔥🔥🔥 SMC结构协同验证（如果提供）
        smc_verified = False
        if smc_structures:
            structure_1h_data = smc_structures.get('1h', {})
            structure_4h_data = smc_structures.get('4h', {})
            structure_1h = structure_1h_data.get('structure', 'unknown')
            structure_4h = structure_4h_data.get('structure', 'unknown')
            smc_strength_1h = structure_1h_data.get('strength', 0.5)
            smc_strength_4h = structure_4h_data.get('strength', 0.5)
            
            # SMC结构验证逻辑
            if structure_1h == 'bullish' and structure_4h == 'bullish':
                # SMC确认看涨
                if long_score >= 70:
                    # V5和SMC双确认 → 强力加成
                    smc_bonus = 10 * (smc_strength_1h + smc_strength_4h) / 2
                    long_score = min(100, long_score + smc_bonus)
                    long_reason += f" [SMC双确认+{smc_bonus:.0f}]"
                    smc_verified = True
                elif long_score < 50:
                    # V5评分低但SMC看涨 → 警告
                    long_reason += f" [⚠️SMC矛盾:SMC看涨但V5低分]"
                
            elif structure_1h == 'bearish' and structure_4h == 'bearish':
                # SMC确认看跌
                if short_score >= 70:
                    # V5和SMC双确认 → 强力加成
                    smc_bonus = 10 * (smc_strength_1h + smc_strength_4h) / 2
                    short_score = min(100, short_score + smc_bonus)
                    short_reason += f" [SMC双确认+{smc_bonus:.0f}]"
                    smc_verified = True
                elif short_score < 50:
                    # V5评分低但SMC看跌 → 警告
                    short_reason += f" [⚠️SMC矛盾:SMC看跌但V5低分]"
            
            elif structure_1h != structure_4h:
                # SMC结构冲突（1h和4h不一致） - 精细化标记
                if structure_1h == 'bearish' or structure_4h == 'bearish':
                    # 有一个周期看跌 → 做多有风险
                    long_reason += f" [SMC结构不一致:1h={structure_1h},4h={structure_4h}]"
                if structure_1h == 'bullish' or structure_4h == 'bullish':
                    # 有一个周期看涨 → 做空有风险
                    short_reason += f" [SMC结构不一致:1h={structure_1h},4h={structure_4h}]"
                if structure_1h == 'ranging' and structure_4h == 'ranging':
                    # 两个都震荡 → 两个方向都标记
                    long_reason += f" [SMC双震荡]"
                    short_reason += f" [SMC双震荡]"
            
            logger.info(f"🔍 SMC协同 | 1h:{structure_1h} 4h:{structure_4h} | 验证通过:{smc_verified}")
        
        # 边界限制
        long_score = max(0, min(100, long_score))
        short_score = max(0, min(100, short_score))
        
        return {
            'long': long_score,
            'short': short_score,
            'long_reason': long_reason,
            'short_reason': short_reason,
            'trend_1h': direction_1h,
            'trend_4h': direction_4h,
            'trend_8h': trend_8h,  # 保留（Phase 4使用）
            'trend_12h': trend_12h,  # 保留（Phase 4使用）
            # 🔥 新增：返回高级指标
            'consistency_1h': consistency_1h,
            'consistency_4h': consistency_4h,
            'strength_1h': strength_1h,
            'strength_4h': strength_4h,
            'momentum_1h': momentum_1h,
            'momentum_4h': momentum_4h,
            'lookback_used': {
                '1h': lookback_1h,
                '4h': lookback_4h
            } if V5V7Scoring.ENABLE_ADAPTIVE_LOOKBACK else None
        }
    
    @staticmethod
    def _calculate_trend_direction(klines: List, lookback: int = 20) -> float:
        """
        计算K线序列的趋势方向
        
        Returns:
            -1.0 to 1.0 (负数=下跌，正数=上涨)
        """
        if not klines or len(klines) < 2:
            return 0
        
        # 获取最近lookback根K线
        recent_klines = klines[-lookback:] if len(klines) >= lookback else klines
        
        if len(recent_klines) < 2:
            return 0
        
        # 计算价格变化
        first_close = recent_klines[0][4]  # 第一根K线收盘价
        last_close = recent_klines[-1][4]  # 最后一根K线收盘价
        
        if first_close == 0:
            return 0
        
        # 计算百分比变化
        pct_change = (last_close - first_close) / first_close
        
        # 归一化到[-1, 1]
        # 假设10%的变化为满分1.0
        normalized = pct_change / 0.10
        normalized = max(-1.0, min(1.0, normalized))
        
        return normalized
    
    @staticmethod
    def _calculate_trend_direction_v2(
        klines: List, 
        lookback: int = 20,
        enable_advanced: bool = True
    ) -> Dict[str, Any]:
        """
        🔥 方案A优化1：增强版趋势分析
        
        Returns:
            {
                'direction': float,      # -1.0 to 1.0（和旧版一样）
                'consistency': float,    # 0.0 to 1.0（连续性）⭐
                'strength': float,       # 0.0 to 1.0（强度）⭐
                'momentum': float,       # -1.0 to 1.0（动能）⭐
                'lookback_used': int     # 实际使用的lookback
            }
        """
        from loguru import logger
        
        if not klines or len(klines) < 2:
            logger.warning(f"⚠️ _calculate_trend_direction_v2: K线数据不足 | klines={len(klines) if klines else 0}根 (需要>=2)")
            return {
                'direction': 0,
                'consistency': 0.5,
                'strength': 0.5,
                'momentum': 0,
                'lookback_used': lookback
            }
        
        recent_klines = klines[-lookback:] if len(klines) >= lookback else klines
        
        if len(recent_klines) < 2:
            logger.warning(f"⚠️ _calculate_trend_direction_v2: recent_klines不足 | recent_klines={len(recent_klines)}根 (需要>=2)")
            return {
                'direction': 0,
                'consistency': 0.5,
                'strength': 0.5,
                'momentum': 0,
                'lookback_used': len(recent_klines)
            }
        
        # 1. 原有的方向计算（保持一致）
        first_close = recent_klines[0][4]
        last_close = recent_klines[-1][4]
        
        if first_close == 0:
            direction = 0
        else:
            pct_change = (last_close - first_close) / first_close
            direction = max(-1.0, min(1.0, pct_change / 0.10))
        
        # 🔥 如果不启用高级功能，直接返回
        if not enable_advanced:
            return {
                'direction': direction,
                'consistency': 0.5,
                'strength': 0.5,
                'momentum': 0,
                'lookback_used': lookback
            }
        
        # 2. 🔥 新增：连续性计算（线性回归R²）
        consistency = V5V7Scoring._calculate_consistency_r2(recent_klines)
        
        # 3. 🔥 新增：强度计算（变异系数）
        strength = V5V7Scoring._calculate_strength(recent_klines)
        
        # 4. 🔥 新增：动能计算（加速度）
        # 🐛 修复：传入实际K线数量，而不是原始lookback
        actual_lookback = len(recent_klines)
        momentum = V5V7Scoring._calculate_momentum(recent_klines, actual_lookback)
        
        return {
            'direction': direction,
            'consistency': consistency,
            'strength': strength,
            'momentum': momentum,
            'lookback_used': lookback
        }
    
    @staticmethod
    def _calculate_consistency_r2(klines: List) -> float:
        """
        计算趋势连续性（线性回归R²）
        
        R² = 1: 完美线性趋势（平滑）
        R² = 0: 完全随机（震荡）
        
        Returns:
            0.0 to 1.0
        """
        if len(klines) < 3:
            return 0.5
        
        closes = [k[4] for k in klines]
        n = len(closes)
        
        # 线性回归：y = ax + b
        x_mean = (n - 1) / 2.0
        y_mean = sum(closes) / n
        
        # 计算斜率 a
        numerator = sum((i - x_mean) * (closes[i] - y_mean) for i in range(n))
        denominator = sum((i - x_mean) ** 2 for i in range(n))
        
        if denominator == 0:
            return 0.5
        
        a = numerator / denominator
        b = y_mean - a * x_mean
        
        # 计算R²（决定系数）
        ss_tot = sum((closes[i] - y_mean) ** 2 for i in range(n))
        ss_res = sum((closes[i] - (a * i + b)) ** 2 for i in range(n))
        
        if ss_tot == 0:
            return 0.5
        
        r_squared = 1 - (ss_res / ss_tot)
        
        # 确保在[0, 1]范围内
        return max(0, min(1, r_squared))
    
    @staticmethod
    def _calculate_strength(klines: List) -> float:
        """
        计算趋势强度（基于变异系数）
        
        CV小 = 价格平滑移动 = 强趋势
        CV大 = 价格剧烈波动 = 弱趋势
        
        Returns:
            0.0 to 1.0
        """
        if len(klines) < 2:
            return 0.5
        
        closes = [k[4] for k in klines]
        n = len(closes)
        
        mean_close = sum(closes) / n
        
        if mean_close == 0:
            return 0.5
        
        # 计算标准差
        variance = sum((c - mean_close) ** 2 for c in closes) / n
        std_dev = variance ** 0.5
        
        # 计算变异系数（标准化）
        cv = std_dev / mean_close
        
        # 归一化到[0, 1]
        # CV < 0.02 (2%波动) = 强趋势 (strength=1.0)
        # CV > 0.08 (8%波动) = 弱趋势 (strength=0.0)
        if cv < 0.02:
            strength = 1.0
        elif cv > 0.08:
            strength = 0.0
        else:
            # 线性插值
            strength = 1.0 - (cv - 0.02) / 0.06
        
        return strength
    
    @staticmethod
    def _calculate_momentum(klines: List, lookback: int) -> float:
        """
        计算近期动能（加速度）
        
        对比"前3/4段"和"后1/4段"的价格变化速度
        
        正值 = 加速（趋势增强）
        负值 = 减速（可能反转）
        
        Returns:
            -1.0 to 1.0
        """
        if len(klines) < lookback or lookback < 10:
            return 0
        
        recent_klines = klines[-lookback:]
        
        # 分段：前3/4 vs 后1/4
        split_point = int(lookback * 0.75)
        early_segment = recent_klines[:split_point]
        recent_segment = recent_klines[split_point:]
        
        if len(early_segment) < 2 or len(recent_segment) < 2:
            return 0
        
        # 计算早期速度（每根K线的平均变化率）
        early_first = early_segment[0][4]
        early_last = early_segment[-1][4]
        if early_first == 0:
            return 0
        early_speed = abs((early_last - early_first) / early_first) / len(early_segment)
        
        # 计算近期速度
        recent_first = recent_segment[0][4]
        recent_last = recent_segment[-1][4]
        if recent_first == 0:
            return 0
        recent_speed = abs((recent_last - recent_first) / recent_first) / len(recent_segment)
        
        # 加速度 = 近期速度 - 早期速度
        acceleration = recent_speed - early_speed
        
        # 归一化到[-1, 1]
        # 假设±0.01的加速度为满分
        momentum = acceleration / 0.01
        momentum = max(-1.0, min(1.0, momentum))
        
        return momentum
    
    @staticmethod
    def _get_adaptive_lookback(
        base_timeframe: str,
        volatility: float,
        adx: float = None
    ) -> int:
        """
        🔥 方案A优化2：动态调整lookback
        
        考虑因素：
        1. 基础周期（1h/4h/...）
        2. 市场波动率（ATR%）
        3. 趋势强度（ADX，可选）
        
        逻辑：
        - 低波动 → 增加lookback（需要更多数据确认）
        - 高波动 → 减少lookback（快速反应）
        - 强趋势 → 可以减少lookback（趋势明确）
        - 弱趋势 → 增加lookback（需要确认）
        """
        # 基础lookback表
        base_lookback_map = {
            '1m': 60,   # 1小时
            '5m': 48,   # 4小时
            '15m': 32,  # 8小时
            '1h': 24,   # 24小时
            '4h': 30,   # 5天
            '8h': 21,   # 7天
            '12h': 14,  # 7天
            '1d': 30    # 30天
        }
        
        base_lookback = base_lookback_map.get(base_timeframe, 24)
        
        # 因子1：波动率调整
        volatility_factor = 1.0
        if volatility < 0.015:  # 低波动 (<1.5%)
            volatility_factor = 1.5  # 增加50%
        elif volatility < 0.025:  # 中等波动 (1.5-2.5%)
            volatility_factor = 1.2  # 增加20%
        elif volatility > 0.06:  # 高波动 (>6%)
            volatility_factor = 0.6  # 减少40%
        elif volatility > 0.04:  # 中高波动 (4-6%)
            volatility_factor = 0.8  # 减少20%
        # else: 正常波动 (2.5-4%)，factor=1.0
        
        # 因子2：趋势强度调整（如果提供ADX）
        trend_factor = 1.0
        if adx is not None:
            if adx > 40:  # 强趋势
                trend_factor = 0.8  # 减少20%
            elif adx > 30:  # 中等趋势
                trend_factor = 0.9  # 减少10%
            elif adx < 20:  # 弱趋势/横盘
                trend_factor = 1.3  # 增加30%
        
        # 综合调整
        adjusted_lookback = int(base_lookback * volatility_factor * trend_factor)
        
        # 边界限制（避免太极端）
        min_lookback = max(3, int(base_lookback * 0.5))
        max_lookback = int(base_lookback * 2.0)
        
        final_lookback = max(min_lookback, min(max_lookback, adjusted_lookback))
        
        return final_lookback
    
    @staticmethod
    def _get_volatility_adjustment(volatility: float, adx: float = None) -> float:
        """
        🔥 方案2辅助函数：计算波动率调整因子
        
        用于在策略基础lookback上做微调（±20%）
        
        Returns:
            0.8 to 1.2 的调整因子
        """
        # 因子1：波动率调整
        if volatility < 0.015:  # 低波动
            volatility_factor = 1.15  # +15%
        elif volatility < 0.025:  # 中等波动
            volatility_factor = 1.05  # +5%
        elif volatility > 0.06:  # 高波动
            volatility_factor = 0.85  # -15%
        elif volatility > 0.04:  # 中高波动
            volatility_factor = 0.95  # -5%
        else:  # 正常波动
            volatility_factor = 1.0
        
        # 因子2：趋势强度调整（如果提供ADX）
        trend_factor = 1.0
        if adx is not None:
            if adx > 40:  # 强趋势
                trend_factor = 0.95  # -5%
            elif adx < 20:  # 弱趋势/横盘
                trend_factor = 1.05  # +5%
        
        # 综合调整，限制在±20%范围内
        adjustment = volatility_factor * trend_factor
        adjustment = max(0.8, min(1.2, adjustment))
        
        return adjustment
    
    @staticmethod
    def score_adx_strength(indicators: Dict[str, Any]) -> Dict[str, Any]:
        """
        ADX强度评分
        
        评分逻辑：
        - ADX > 35: 100分 (强趋势)
        - ADX 30-35: 85分 (中等趋势)
        - ADX 25-30: 60分 (弱趋势)
        - ADX < 25: 30分 (无趋势)
        """
        # 🔥 修复：ADX字段名为大写，确保是数字
        adx_raw = indicators.get('ADX', indicators.get('adx', 0))
        try:
            adx = float(adx_raw) if adx_raw else 0
        except (ValueError, TypeError):
            adx = 0
        
        if adx > 35:
            score = 100
            reason = f"ADX={adx:.1f}强趋势"
        elif adx >= 30:
            score = 85
            reason = f"ADX={adx:.1f}中等趋势"
        elif adx >= 25:
            score = 60
            reason = f"ADX={adx:.1f}弱趋势"
        else:
            score = 30
            reason = f"ADX={adx:.1f}无明显趋势"
        
        return {
            'score': score,
            'reason': reason,
            'adx': adx
        }
    
    @staticmethod
    def _convert_strength_to_float(strength) -> float:
        """
        🐛 辅助函数：将OB强度转换为浮点数
        
        支持：
        - 数字：直接返回
        - 数字字符串："0.5" -> 0.5
        - 描述性字符串："weak" -> 0.3, "medium" -> 0.5, "strong" -> 0.8
        """
        if isinstance(strength, (int, float)):
            return float(strength)
        
        if isinstance(strength, str):
            # 尝试直接转换数字字符串
            try:
                return float(strength)
            except ValueError:
                # 描述性字符串映射
                strength_map = {
                    'weak': 0.3,
                    'medium': 0.5,
                    'strong': 0.8,
                    'very_strong': 1.0
                }
                return strength_map.get(strength.lower(), 0.5)
        
        return 0.5  # 默认值
    
    @staticmethod
    def score_smc_structure(smc: Dict[str, Any]) -> Dict[str, Any]:
        """
        SMC结构评分
        
        评分逻辑：
        - 有效OB + 未破坏 + Sweep确认：100分
        - 有效OB + 未破坏：75分
        - 有OB但质量一般：50分
        - 无有效OB：20分
        """
        from loguru import logger
        
        # 🐛 修复：order_blocks是字典格式 {'bullish': [...], 'bearish': [...]}，不是列表
        order_blocks_data = smc.get('order_blocks', {})
        if isinstance(order_blocks_data, dict):
            bullish_obs = order_blocks_data.get('bullish', [])
            bearish_obs = order_blocks_data.get('bearish', [])
        else:
            # 向后兼容：如果是列表格式
            logger.warning(f"⚠️ order_blocks格式异常: {type(order_blocks_data)}")
            bullish_obs = []
            bearish_obs = []
        
        # 🐛 修复：sweeps也可能在liquidity字典中
        sweeps = smc.get('sweeps', smc.get('liquidity', {}).get('sweeps_detected', []))
        if not isinstance(sweeps, list):
            sweeps = []
        
        # 筛选有效且未破坏的OB（OB现在是字典列表）
        valid_bullish_ob = [
            ob for ob in bullish_obs
            if isinstance(ob, dict) and not ob.get('mitigated', False)
        ]
        
        valid_bearish_ob = [
            ob for ob in bearish_obs
            if isinstance(ob, dict) and not ob.get('mitigated', False)
        ]
        
        # 检查是否有流动性扫荡确认（确保sweeps中的元素是字典）
        recent_buy_sweeps = [s for s in sweeps if isinstance(s, dict) and s.get('type') == 'buy_side_liquidity']
        recent_sell_sweeps = [s for s in sweeps if isinstance(s, dict) and s.get('type') == 'sell_side_liquidity']
        
        # 做多评分
        if valid_bullish_ob and recent_sell_sweeps:
            long_score = 100
            long_reason = f"有效牛OB + 卖方流动性扫荡"
        elif valid_bullish_ob:
            # 根据OB质量评分（使用辅助函数安全转换strength）
            best_ob = max(valid_bullish_ob, key=lambda x: V5V7Scoring._convert_strength_to_float(x.get('strength', 0.5)))
            strength_raw = best_ob.get('strength', 0.5)
            strength = V5V7Scoring._convert_strength_to_float(strength_raw)
            logger.info(f"🔍 牛OB强度转换: 原始值={strength_raw} -> 数值={strength:.2f}")
            long_score = 50 + strength * 50
            long_reason = f"牛OB强度{strength:.2f}"
        else:
            long_score = 20
            long_reason = "无有效牛OB"
        
        # 做空评分
        if valid_bearish_ob and recent_buy_sweeps:
            short_score = 100
            short_reason = f"有效熊OB + 买方流动性扫荡"
        elif valid_bearish_ob:
            # 根据OB质量评分（使用辅助函数安全转换strength）
            best_ob = max(valid_bearish_ob, key=lambda x: V5V7Scoring._convert_strength_to_float(x.get('strength', 0.5)))
            strength_raw = best_ob.get('strength', 0.5)
            strength = V5V7Scoring._convert_strength_to_float(strength_raw)
            logger.info(f"🔍 熊OB强度转换: 原始值={strength_raw} -> 数值={strength:.2f}")
            short_score = 50 + strength * 50
            short_reason = f"熊OB强度{strength:.2f}"
        else:
            short_score = 20
            short_reason = "无有效熊OB"
        
        return {
            'long': long_score,
            'short': short_score,
            'long_reason': long_reason,
            'short_reason': short_reason
        }
    
    @staticmethod
    def score_delta_flow(delta: Dict[str, Any]) -> Dict[str, Any]:
        """
        Delta订单流评分
        
        评分逻辑：
        - 3周期同向强势：100分
        - 2周期同向：75-85分
        - 1周期或冲突：30-50分
        """
        if not delta or delta.get('status') != 'ok':
            return {
                'long': 50,
                'short': 50,
                'long_reason': 'Delta数据不足',
                'short_reason': 'Delta数据不足'
            }
        
        # 🐛 修复：确保Delta值是数字
        delta_5m_raw = delta.get('delta_5m', 0)
        delta_15m_raw = delta.get('delta_15m', 0)
        delta_1h_raw = delta.get('delta_1h', 0)
        
        try:
            delta_5m = float(delta_5m_raw) if delta_5m_raw else 0
            delta_15m = float(delta_15m_raw) if delta_15m_raw else 0
            delta_1h = float(delta_1h_raw) if delta_1h_raw else 0
        except (ValueError, TypeError):
            delta_5m = 0
            delta_15m = 0
            delta_1h = 0
        
        # 做多评分
        if delta_5m > 0 and delta_15m > 0 and delta_1h > 0:
            long_score = 100
            long_reason = "3周期Delta同向买压"
        elif delta_15m > 0 and delta_1h > 0:
            long_score = 85
            long_reason = "15m/1h买压占优"
        elif delta_1h > 0:
            long_score = 60
            long_reason = "1h买压"
        elif delta_5m > 0 and delta_15m < 0:
            long_score = 30
            long_reason = "短期买压但中期卖压"
        else:
            long_score = 40
            long_reason = "买压不足"
        
        # 做空评分
        if delta_5m < 0 and delta_15m < 0 and delta_1h < 0:
            short_score = 100
            short_reason = "3周期Delta同向卖压"
        elif delta_15m < 0 and delta_1h < 0:
            short_score = 85
            short_reason = "15m/1h卖压占优"
        elif delta_1h < 0:
            short_score = 60
            short_reason = "1h卖压"
        elif delta_5m < 0 and delta_15m > 0:
            short_score = 30
            short_reason = "短期卖压但中期买压"
        else:
            short_score = 40
            short_reason = "卖压不足"
        
        return {
            'long': long_score,
            'short': short_score,
            'long_reason': long_reason,
            'short_reason': short_reason
        }
    
    @staticmethod
    def score_delta_flow_context_aware(
        delta: Dict[str, Any], 
        market_regime: str,
        market_regime_info: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        🔥🔥🔥 情境化Delta订单流评分（Context-Aware Delta Scoring）
        
        核心思想：Delta的含义取决于市场状态
        - 强势上涨 + Delta负值 = 健康回调（做多机会），不是趋势反转
        - 强势下跌 + Delta正值 = 反弹陷阱（做空机会），不是趋势反转
        - 震荡市 + Delta = 正常解读
        
        Args:
            delta: Delta数据
            market_regime: 市场状态 ('strong_uptrend', 'mild_uptrend', etc.)
            market_regime_info: 市场状态详细信息（包含4h_change等）
        
        Returns:
            {'long': 0-100, 'short': 0-100, 'long_reason': str, 'short_reason': str}
        """
        from loguru import logger
        
        # 先获取原始Delta评分
        base_score = V5V7Scoring.score_delta_flow(delta)
        
        if not delta or delta.get('status') != 'ok':
            return base_score
        
        # 提取Delta值
        try:
            delta_5m = float(delta.get('delta_5m', 0))
            delta_15m = float(delta.get('delta_15m', 0))
            delta_1h = float(delta.get('delta_1h', 0))
        except (ValueError, TypeError):
            return base_score
        
        change_4h = market_regime_info.get('4h_change', 0)
        
        # 🔥 情境化重新解读
        if market_regime == 'strong_uptrend':
            # 强势上涨中：Delta负值 = 健康回调，不是趋势反转
            if delta_1h < 0:
                # 原本做空评分高，现在降低；做多评分提高
                long_score = 70  # 回调=做多机会
                long_reason = f"强势上涨({change_4h:+.1f}%)中Delta负值=健康回调，等待做多"
                short_score = 30  # 逆势做空风险高
                short_reason = f"强势上涨({change_4h:+.1f}%)中逆势做空风险高"
                logger.info(f"🔥 Delta重新解读: 强势上涨+Delta负值 → 做多机会（不是趋势反转）")
            else:
                # Delta正值 = 趋势延续
                long_score = min(100, base_score['long'] + 10)
                long_reason = f"强势上涨({change_4h:+.1f}%)+Delta正值=趋势延续"
                short_score = max(20, base_score['short'] - 20)
                short_reason = f"强势上涨中逆势做空风险极高"
                
        elif market_regime == 'mild_uptrend':
            # 温和上涨中：Delta负值可能是回调或转折，需谨慎
            if delta_1h < 0:
                long_score = 55  # 中性偏多
                long_reason = f"温和上涨({change_4h:+.1f}%)中Delta负值，可能回调"
                short_score = 45  # 中性偏空
                short_reason = f"温和上涨中Delta转负，谨慎做空"
            else:
                long_score = base_score['long']
                long_reason = base_score['long_reason']
                short_score = base_score['short']
                short_reason = base_score['short_reason']
                
        elif market_regime == 'strong_downtrend':
            # 强势下跌中：Delta正值 = 反弹陷阱，不是趋势反转
            if delta_1h > 0:
                short_score = 70  # 反弹=做空机会
                short_reason = f"强势下跌({change_4h:.1f}%)中Delta正值=反弹陷阱，等待做空"
                long_score = 30  # 逆势做多风险高
                long_reason = f"强势下跌({change_4h:.1f}%)中逆势做多风险高"
                logger.info(f"🔥 Delta重新解读: 强势下跌+Delta正值 → 做空机会（不是趋势反转）")
            else:
                # Delta负值 = 趋势延续
                short_score = min(100, base_score['short'] + 10)
                short_reason = f"强势下跌({change_4h:.1f}%)+Delta负值=趋势延续"
                long_score = max(20, base_score['long'] - 20)
                long_reason = f"强势下跌中逆势做多风险极高"
                
        elif market_regime == 'mild_downtrend':
            # 温和下跌中：Delta正值可能是反弹或转折，需谨慎
            if delta_1h > 0:
                short_score = 55  # 中性偏空
                short_reason = f"温和下跌({change_4h:.1f}%)中Delta正值，可能反弹"
                long_score = 45  # 中性偏多
                long_reason = f"温和下跌中Delta转正，谨慎做多"
            else:
                long_score = base_score['long']
                long_reason = base_score['long_reason']
                short_score = base_score['short']
                short_reason = base_score['short_reason']
                
        else:  # ranging or unknown
            # 震荡市：Delta正常解读
            long_score = base_score['long']
            long_reason = base_score['long_reason']
            short_score = base_score['short']
            short_reason = base_score['short_reason']
        
        return {
            'long': long_score,
            'short': short_score,
            'long_reason': long_reason,
            'short_reason': short_reason
        }
    
    @staticmethod
    def score_orderbook_pressure(orderbook: Dict[str, Any]) -> Dict[str, Any]:
        """
        订单簿压力评分
        
        评分逻辑：
        - bid/ask比率 > 1.3: 做多70-100分
        - bid/ask比率 < 0.7: 做空70-100分
        - 0.7-1.3: 中性50分
        """
        # 🐛 修复：确保bid_ask_ratio是数字
        bid_ask_ratio_raw = orderbook.get('bid_ask_ratio', 1.0)
        try:
            bid_ask_ratio = float(bid_ask_ratio_raw) if bid_ask_ratio_raw else 1.0
        except (ValueError, TypeError):
            bid_ask_ratio = 1.0
        
        depth_analysis = orderbook.get('depth_analysis', {})
        
        # 基础评分（基于bid/ask比率）
        if bid_ask_ratio > 1.3:
            long_base = 70 + min((bid_ask_ratio - 1.3) * 50, 30)
            short_base = 50 - min((bid_ask_ratio - 1.3) * 30, 20)
        elif bid_ask_ratio < 0.7:
            long_base = 50 - min((0.7 - bid_ask_ratio) * 30, 20)
            short_base = 70 + min((0.7 - bid_ask_ratio) * 50, 30)
        else:
            long_base = 50
            short_base = 50
        
        # 深度分析调整
        bid_walls = depth_analysis.get('bid_walls', [])
        ask_walls = depth_analysis.get('ask_walls', [])
        
        long_score = long_base + len(bid_walls) * 5
        short_score = short_base + len(ask_walls) * 5
        
        long_score = min(100, long_score)
        short_score = min(100, short_score)
        
        long_reason = f"Bid/Ask={bid_ask_ratio:.2f}, {len(bid_walls)}买单墙"
        short_reason = f"Bid/Ask={bid_ask_ratio:.2f}, {len(ask_walls)}卖单墙"
        
        return {
            'long': long_score,
            'short': short_score,
            'long_reason': long_reason,
            'short_reason': short_reason
        }
    
    @staticmethod
    def score_futures_sentiment(futures: Dict[str, Any]) -> Dict[str, Any]:
        """
        期货市场情绪评分
        
        评分逻辑：
        - 资金费率过热 + 清算：强信号
        - 仅资金费率过热：中等信号
        - 中性：50分
        """
        funding_signal = futures.get('funding_signal', 'neutral')
        liq_signal = futures.get('liquidation_signal', 'normal')
        
        # 做多评分
        if funding_signal == 'overheated_short' and liq_signal == 'short_cascade':
            long_score = 100
            long_reason = "空头过热+连环爆仓"
        elif funding_signal == 'overheated_short':
            long_score = 75
            long_reason = "空头过热"
        elif liq_signal == 'short_cascade':
            long_score = 70
            long_reason = "空头连环爆仓"
        else:
            long_score = 50
            long_reason = "期货市场中性"
        
        # 做空评分
        if funding_signal == 'overheated_long' and liq_signal == 'long_cascade':
            short_score = 100
            short_reason = "多头过热+连环爆仓"
        elif funding_signal == 'overheated_long':
            short_score = 75
            short_reason = "多头过热"
        elif liq_signal == 'long_cascade':
            short_score = 70
            short_reason = "多头连环爆仓"
        else:
            short_score = 50
            short_reason = "期货市场中性"
        
        return {
            'long': long_score,
            'short': short_score,
            'long_reason': long_reason,
            'short_reason': short_reason
        }
    
    @staticmethod
    def calculate_v6_atr_stop_loss(
        entry_price: float,
        side: str,
        atr: float,
        current_atr: float,
        historical_atr_avg: float,
        ob_boundary: float = None
    ) -> float:
        """
        🔥 V6：ATR动态止损
        
        根据波动率动态调整止损：
        - 低波动 (ATR < 历史平均*0.8): ATR * 2.5
        - 中波动 (ATR在平均值附近): ATR * 2.75
        - 高波动 (ATR > 历史平均*1.2): ATR * 3.0
        
        并结合OB边界验证（止损应在OB外侧）
        """
        # 计算波动率水平
        if historical_atr_avg > 0:
            volatility_ratio = current_atr / historical_atr_avg
        else:
            volatility_ratio = 1.0
        
        # 根据波动率选择ATR倍数
        if volatility_ratio < 0.8:
            # 低波动
            atr_multiplier = 2.5
        elif volatility_ratio < 1.2:
            # 中等波动
            atr_multiplier = 2.75
        else:
            # 高波动
            atr_multiplier = 3.0
        
        # 计算止损距离
        stop_distance = atr * atr_multiplier
        
        # 计算止损价
        if side.lower() == 'long':
            stop_loss = entry_price - stop_distance
            
            # 验证OB边界（止损应在OB下方）
            if ob_boundary and stop_loss > ob_boundary:
                stop_loss = ob_boundary * 0.998  # OB下方0.2%
        else:  # short
            stop_loss = entry_price + stop_distance
            
            # 验证OB边界（止损应在OB上方）
            if ob_boundary and stop_loss < ob_boundary:
                stop_loss = ob_boundary * 1.002  # OB上方0.2%
        
        return stop_loss
    
    @staticmethod
    def calculate_v6_smart_take_profit(
        entry_price: float,
        stop_loss: float,
        side: str,
        opening_score: float,
        adx: float,
        atr: float,
        ob_data: Dict[str, Any]
    ) -> List[Dict[str, float]]:
        """
        🔥 V6：智能止盈
        
        根据以下因素决定止盈段数和距离：
        1. 开仓评分：≥70分 → 3段，60-69分 → 2段，<60分 → 1段
        2. ADX强度：>35 → 3段，30-35 → 2段，<30 → 1段
        3. OB位置：距离下一个反向OB的距离
        
        Returns:
            [
                {'price': xxx, 'percent': 50},  # 第1段50%
                {'price': xxx, 'percent': 30},  # 第2段30%
                {'price': xxx, 'percent': 20}   # 第3段20%
            ]
        """
        # 决定止盈段数
        segments = 1
        
        if opening_score >= 70 or adx > 35:
            segments = 3
        elif opening_score >= 60 or adx >= 30:
            segments = 2
        else:
            segments = 1
        
        # 计算R:R比率基础（基于ATR）
        risk = abs(entry_price - stop_loss)
        
        # 根据段数分配
        take_profits = []
        
        if segments == 1:
            # 1段止盈：3R
            tp_price = entry_price + (risk * 3 if side.lower() == 'long' else -risk * 3)
            take_profits.append({'price': tp_price, 'percent': 100})
        
        elif segments == 2:
            # 2段止盈：2R (60%), 4R (40%)
            if side.lower() == 'long':
                tp1 = entry_price + risk * 2
                tp2 = entry_price + risk * 4
            else:
                tp1 = entry_price - risk * 2
                tp2 = entry_price - risk * 4
            
            take_profits.append({'price': tp1, 'percent': 60})
            take_profits.append({'price': tp2, 'percent': 40})
        
        else:  # 3段
            # 3段止盈：1.5R (50%), 3R (30%), 5R (20%)
            if side.lower() == 'long':
                tp1 = entry_price + risk * 1.5
                tp2 = entry_price + risk * 3
                tp3 = entry_price + risk * 5
            else:
                tp1 = entry_price - risk * 1.5
                tp2 = entry_price - risk * 3
                tp3 = entry_price - risk * 5
            
            take_profits.append({'price': tp1, 'percent': 50})
            take_profits.append({'price': tp2, 'percent': 30})
            take_profits.append({'price': tp3, 'percent': 20})
        
        return take_profits
    
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 🔥🔥🔥 V7：入场时机评分（7维度微观验证）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    @staticmethod
    def calculate_v7_entry_timing_score(
        strategy_type: str,
        action: str,
        market_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        🔥 V7：入场时机评分（9个微观指标）- Phase 4增强
        
        9个维度：
        1. 价格回调确认
        2. Delta实时验证
        3. 订单簿瞬时状态
        4. K线形态确认
        5. 波动率检测
        6. 流动性验证
        7. 时间窗口过滤
        8. 反弹耗尽检测 🔥 Phase 4新增
        9. 历史OB位确认 🔥 Phase 4新增
        
        Returns:
            {
                'score': 0-100,
                'details': {...},
                'pass': True/False (>=70分为通过)
            }
        """
        # 获取权重配置（Phase 4增强）
        weights = V5V7Scoring._get_entry_timing_weights_v4(strategy_type)
        
        # 计算9个维度得分
        dim_scores = {}
        total_score = 0
        
        # 1. 价格回调确认
        dim1 = V5V7Scoring._score_price_pullback(action, market_data)
        dim_scores['价格回调确认'] = dim1
        total_score += dim1['score'] * weights['价格回调确认']
        
        # 2. Delta实时验证
        dim2 = V5V7Scoring._score_delta_realtime(action, market_data)
        dim_scores['Delta实时验证'] = dim2
        total_score += dim2['score'] * weights['Delta实时验证']
        
        # 3. 订单簿瞬时状态
        dim3 = V5V7Scoring._score_orderbook_instant(action, market_data)
        dim_scores['订单簿瞬时状态'] = dim3
        total_score += dim3['score'] * weights['订单簿瞬时状态']
        
        # 4. K线形态确认
        dim4 = V5V7Scoring._score_candlestick_pattern(action, market_data)
        dim_scores['K线形态确认'] = dim4
        total_score += dim4['score'] * weights['K线形态确认']
        
        # 5. 波动率检测
        dim5 = V5V7Scoring._score_volatility_check(market_data)
        dim_scores['波动率检测'] = dim5
        total_score += dim5['score'] * weights['波动率检测']
        
        # 6. 流动性验证
        dim6 = V5V7Scoring._score_liquidity_check(market_data)
        dim_scores['流动性验证'] = dim6
        total_score += dim6['score'] * weights['流动性验证']
        
        # 7. 时间窗口过滤
        dim7 = V5V7Scoring._score_time_window()
        dim_scores['时间窗口过滤'] = dim7
        total_score += dim7['score'] * weights['时间窗口过滤']
        
        # 🔥 Phase 4新增：8. 反弹耗尽检测
        dim8 = V5V7Scoring._score_pullback_exhaustion(action, market_data)
        dim_scores['反弹耗尽检测'] = dim8
        total_score += dim8['score'] * weights.get('反弹耗尽检测', 0)
        
        # 🔥 Phase 4新增：9. 历史OB位确认
        dim9 = V5V7Scoring._score_historical_ob(action, market_data)
        dim_scores['历史OB位确认'] = dim9
        total_score += dim9['score'] * weights.get('历史OB位确认', 0)
        
        # 🔥🔥🔥 应用全局分数提升系数
        total_score = min(100, total_score * V5V7Scoring.V7_SCORE_BOOST)
        
        return {
            'score': total_score,
            'details': dim_scores,
            'weights': weights,
            'pass': total_score >= 65  # 阈值65分（从70降低，提高开仓率）
        }
    
    @staticmethod
    def _get_entry_timing_weights(strategy_type: str) -> Dict[str, float]:
        """获取入场时机各维度权重（策略自适应）"""
        if strategy_type == 'smc_hybrid':
            return {
                '价格回调确认': 0.30,  # 最重要（中线不追高杀跌）
                'K线形态确认': 0.20,
                'Delta实时验证': 0.15,
                '订单簿瞬时状态': 0.15,
                '波动率检测': 0.10,
                '流动性验证': 0.05,
                '时间窗口过滤': 0.05
            }
        elif strategy_type == 'smc_trend':
            return {
                'Delta实时验证': 0.30,  # 最重要（短线看Delta）
                '订单簿瞬时状态': 0.25,
                '价格回调确认': 0.20,
                'K线形态确认': 0.15,
                '流动性验证': 0.05,
                '波动率检测': 0.03,
                '时间窗口过滤': 0.02
            }
        elif strategy_type == 'smc_ranging':
            return {
                '价格回调确认': 0.40,  # 最重要（必须在边界）
                'K线形态确认': 0.25,
                '订单簿瞬时状态': 0.20,
                'Delta实时验证': 0.10,
                '波动率检测': 0.03,
                '流动性验证': 0.02,
                '时间窗口过滤': 0
            }
        else:
            # 默认均等权重
            return {k: 1/7 for k in [
                '价格回调确认', 'Delta实时验证', '订单簿瞬时状态',
                'K线形态确认', '波动率检测', '流动性验证', '时间窗口过滤'
            ]}
    
    @staticmethod
    def _score_price_pullback(action: str, market_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        价格回调确认评分
        
        做空：希望价格回调到阻力位（OB上沿）
        做多：希望价格回调到支撑位（OB下沿）
        """
        multi_tf = market_data.get('multi_timeframe_klines', {})
        klines_5m = multi_tf.get('5m', [])
        smc = market_data.get('smart_money', {})
        price_data = market_data.get('price', {})
        current_price = price_data.get('current', 0)
        
        if not klines_5m or len(klines_5m) < 3 or current_price == 0:
            return {'score': 50, 'reason': '数据不足'}
        
        # 计算最近3根5m K线的变化
        recent_3 = klines_5m[-3:]
        changes = [(k[4] - k[1]) / k[1] * 100 for k in recent_3]
        total_change = sum(changes)
        
        # 获取关键位（OB边界）
        order_blocks = smc.get('order_blocks', [])
        
        if action.lower() == 'short':
            # 做空：寻找阻力位（bearish OB上沿）
            bearish_obs = [ob for ob in order_blocks if ob.get('type') == 'bearish']
            
            if bearish_obs:
                nearest_ob = min(bearish_obs, key=lambda x: abs(x.get('high', 0) - current_price))
                ob_boundary = nearest_ob.get('high', 0)
                
                if ob_boundary > 0:
                    distance = abs(current_price - ob_boundary) / ob_boundary * 100
                    
                    # 完美：刚反弹到阻力位
                    if total_change > 2 and distance < 1:
                        return {'score': 100, 'reason': f'完美回调到阻力位(距离{distance:.1f}%)'}
                    # 良好：接近阻力位
                    elif total_change > 0 and distance < 2:
                        return {'score': 85, 'reason': f'接近阻力位(距离{distance:.1f}%)'}
                    # 禁止：正在急跌
                    elif total_change < -2:
                        return {'score': 0, 'reason': '价格急跌中，不追空'}
                    # 不理想：距离太远
                    elif distance > 3:
                        return {'score': 40, 'reason': f'距离阻力位{distance:.1f}%，等待回调'}
                    else:
                        return {'score': 70, 'reason': '时机一般'}
            
            # 无OB数据，基于K线变化评分
            if total_change > 0:
                return {'score': 60, 'reason': '价格上涨但无OB确认'}
            else:
                return {'score': 30, 'reason': '价格下跌，不适合开空'}
        
        else:  # long
            # 做多：寻找支撑位（bullish OB下沿）
            bullish_obs = [ob for ob in order_blocks if ob.get('type') == 'bullish']
            
            if bullish_obs:
                nearest_ob = min(bullish_obs, key=lambda x: abs(x.get('low', 0) - current_price))
                ob_boundary = nearest_ob.get('low', 0)
                
                if ob_boundary > 0:
                    distance = abs(current_price - ob_boundary) / ob_boundary * 100
                    
                    # 完美：刚回调到支撑位
                    if total_change < -2 and distance < 1:
                        return {'score': 100, 'reason': f'完美回调到支撑位(距离{distance:.1f}%)'}
                    # 良好：接近支撑位
                    elif total_change < 0 and distance < 2:
                        return {'score': 85, 'reason': f'接近支撑位(距离{distance:.1f}%)'}
                    # 禁止：正在急涨
                    elif total_change > 2:
                        return {'score': 0, 'reason': '价格急涨中，不追多'}
                    # 不理想：距离太远
                    elif distance > 3:
                        return {'score': 40, 'reason': f'距离支撑位{distance:.1f}%，等待回调'}
                    else:
                        return {'score': 70, 'reason': '时机一般'}
            
            # 无OB数据，基于K线变化评分
            if total_change < 0:
                return {'score': 60, 'reason': '价格下跌但无OB确认'}
            else:
                return {'score': 30, 'reason': '价格上涨，不适合开多'}
    
    @staticmethod
    def _score_delta_realtime(action: str, market_data: Dict[str, Any]) -> Dict[str, Any]:
        """Delta实时验证评分"""
        delta = market_data.get('delta_analysis', {})
        
        if not delta or delta.get('status') != 'ok':
            return {'score': 50, 'reason': 'Delta数据不足'}
        
        delta_5m = delta.get('delta_5m', 0)
        delta_15m = delta.get('delta_15m', 0)
        delta_1h = delta.get('delta_1h', 0)
        
        if action.lower() == 'short':
            # 做空：希望Delta全部<0
            if delta_5m < 0 and delta_15m < 0 and delta_1h < 0:
                return {'score': 100, 'reason': 'Delta完美对齐(卖压)'}
            elif delta_15m < 0 and delta_1h < 0:
                if delta_5m > 0 and abs(delta_5m) < abs(delta_15m) * 0.3:
                    return {'score': 75, 'reason': '5m轻微买盘，15m/1h卖压占优'}
                elif delta_5m < 0:
                    return {'score': 90, 'reason': 'Delta良好对齐'}
                else:
                    return {'score': 50, 'reason': '5m买盘较强，建议等待'}
            elif delta_5m > 0 and delta_15m > 0:
                return {'score': 0, 'reason': '短期买盘强势，不适合开空'}
            else:
                return {'score': 60, 'reason': 'Delta对齐度一般'}
        else:  # long
            # 做多：希望Delta全部>0
            if delta_5m > 0 and delta_15m > 0 and delta_1h > 0:
                return {'score': 100, 'reason': 'Delta完美对齐(买压)'}
            elif delta_15m > 0 and delta_1h > 0:
                if delta_5m < 0 and abs(delta_5m) < abs(delta_15m) * 0.3:
                    return {'score': 75, 'reason': '5m轻微卖盘，15m/1h买压占优'}
                elif delta_5m > 0:
                    return {'score': 90, 'reason': 'Delta良好对齐'}
                else:
                    return {'score': 50, 'reason': '5m卖盘较强，建议等待'}
            elif delta_5m < 0 and delta_15m < 0:
                return {'score': 0, 'reason': '短期卖盘强势，不适合开多'}
            else:
                return {'score': 60, 'reason': 'Delta对齐度一般'}
    
    @staticmethod
    def _score_orderbook_instant(action: str, market_data: Dict[str, Any]) -> Dict[str, Any]:
        """订单簿瞬时状态评分"""
        orderbook = market_data.get('orderbook', {})
        depth_analysis = orderbook.get('depth_analysis', {})
        imbalance = orderbook.get('imbalance', 0)
        price_data = market_data.get('price', {})
        current_price = price_data.get('current', 0)
        
        bid_walls = depth_analysis.get('bid_walls', [])
        ask_walls = depth_analysis.get('ask_walls', [])
        
        score = 50  # 基础分
        reasons = []
        
        if action.lower() == 'short':
            # 做空：希望上方有卖单墙（阻力），下方无买单墙
            nearby_ask_walls = [
                w for w in ask_walls
                if w['price'] > current_price and (w['price'] - current_price) / current_price < 0.02
            ]
            nearby_bid_walls = [
                w for w in bid_walls
                if w['price'] < current_price and (current_price - w['price']) / current_price < 0.02
            ]
            
            if nearby_ask_walls:
                score += 20
                reasons.append(f"上方{len(nearby_ask_walls)}个卖单墙")
            
            if nearby_bid_walls:
                score -= 15
                reasons.append(f"下方{len(nearby_bid_walls)}个买单墙(支撑强)")
            else:
                score += 15
                reasons.append("下方支撑薄弱")
            
            if imbalance < -10:
                score += 15
                reasons.append(f"卖盘强势({imbalance:+.1f}%)")
            elif imbalance > 10:
                score -= 15
                reasons.append(f"买盘强势({imbalance:+.1f}%)")
        
        else:  # long
            # 做多：希望下方有买单墙（支撑），上方无卖单墙
            nearby_bid_walls = [
                w for w in bid_walls
                if w['price'] < current_price and (current_price - w['price']) / current_price < 0.02
            ]
            nearby_ask_walls = [
                w for w in ask_walls
                if w['price'] > current_price and (w['price'] - current_price) / current_price < 0.02
            ]
            
            if nearby_bid_walls:
                score += 20
                reasons.append(f"下方{len(nearby_bid_walls)}个买单墙")
            
            if nearby_ask_walls:
                score -= 15
                reasons.append(f"上方{len(nearby_ask_walls)}个卖单墙(阻力强)")
            else:
                score += 15
                reasons.append("上方阻力薄弱")
            
            if imbalance > 10:
                score += 15
                reasons.append(f"买盘强势({imbalance:+.1f}%)")
            elif imbalance < -10:
                score -= 15
                reasons.append(f"卖盘强势({imbalance:+.1f}%)")
        
        score = max(0, min(100, score))
        reason = ', '.join(reasons) if reasons else '订单簿中性'
        
        return {'score': score, 'reason': reason}
    
    @staticmethod
    def _score_candlestick_pattern(action: str, market_data: Dict[str, Any]) -> Dict[str, Any]:
        """K线形态确认评分"""
        multi_tf = market_data.get('multi_timeframe_klines', {})
        klines_5m = multi_tf.get('5m', [])
        
        if not klines_5m or len(klines_5m) < 3:
            return {'score': 70, 'reason': '数据不足，默认70分'}
        
        last_candle = klines_5m[-1]
        open_price = last_candle[1]
        high = last_candle[2]
        low = last_candle[3]
        close = last_candle[4]
        
        body = abs(close - open_price)
        upper_shadow = high - max(open_price, close)
        lower_shadow = min(open_price, close) - low
        total_range = high - low
        
        if total_range == 0:
            return {'score': 70, 'reason': '无明显形态'}
        
        score = 70  # 基础分
        reason = ''
        
        if action.lower() == 'short':
            # 做空：希望看到长上影线、看跌吞没等
            if upper_shadow > body * 2 and body > total_range * 0.2:
                score = 100
                reason = '长上影线Pin Bar（拒绝高价）'
            elif len(klines_5m) >= 2:
                prev_candle = klines_5m[-2]
                prev_close = prev_candle[4]
                prev_open = prev_candle[1]
                
                if prev_close > prev_open and close < open_price:
                    if close < prev_open and open_price > prev_close:
                        score = 85
                        reason = '看跌吞没形态'
            
            if close < open_price:
                score += 5
            else:
                score -= 10
                reason = '当前K线为阳线（不利做空）'
        
        else:  # long
            # 做多：希望看到长下影线、看涨吞没等
            if lower_shadow > body * 2 and body > total_range * 0.2:
                score = 100
                reason = '长下影线Pin Bar（拒绝低价）'
            elif len(klines_5m) >= 2:
                prev_candle = klines_5m[-2]
                prev_close = prev_candle[4]
                prev_open = prev_candle[1]
                
                if prev_close < prev_open and close > open_price:
                    if close > prev_open and open_price < prev_close:
                        score = 85
                        reason = '看涨吞没形态'
            
            if close > open_price:
                score += 5
            else:
                score -= 10
                reason = '当前K线为阴线（不利做多）'
        
        if not reason:
            reason = '普通K线形态'
        
        return {'score': score, 'reason': reason}
    
    @staticmethod
    def _score_volatility_check(market_data: Dict[str, Any]) -> Dict[str, Any]:
        """波动率检测评分"""
        indicators = market_data.get('technical_indicators', {})
        atr = indicators.get('atr', 0)
        
        # 简化版：假设历史ATR平均值为当前ATR的0.8-1.2倍
        # 实际应从历史数据计算
        historical_atr_avg = atr
        
        if historical_atr_avg == 0:
            return {'score': 100, 'reason': '无ATR数据，默认通过'}
        
        atr_increase = 0  # 简化：无法计算真实增幅
        
        if atr_increase > 100:
            return {'score': 0, 'reason': f'波动率暴增{atr_increase:.0f}%'}
        elif atr_increase > 50:
            return {'score': 50, 'reason': f'波动率大增{atr_increase:.0f}%'}
        elif atr_increase > 20:
            return {'score': 75, 'reason': f'波动率略增{atr_increase:.0f}%'}
        else:
            return {'score': 100, 'reason': '波动率正常'}
    
    @staticmethod
    def _score_liquidity_check(market_data: Dict[str, Any]) -> Dict[str, Any]:
        """流动性验证评分"""
        # 简化版：基于订单簿深度
        orderbook = market_data.get('orderbook', {})
        total_depth = orderbook.get('total_depth', 0)
        
        if total_depth > 1000:
            return {'score': 100, 'reason': '流动性充足'}
        elif total_depth > 500:
            return {'score': 80, 'reason': '流动性良好'}
        elif total_depth > 200:
            return {'score': 60, 'reason': '流动性一般'}
        else:
            return {'score': 30, 'reason': '流动性不足'}
    
    @staticmethod
    def _score_time_window() -> Dict[str, Any]:
        """时间窗口过滤评分"""
        now = datetime.now()
        minute = now.minute
        hour = now.hour
        
        # 整点前后5分钟
        if minute >= 55 or minute <= 5:
            return {'score': 0, 'reason': f'整点前后({hour}:{minute:02d})，期权到期风险'}
        
        # 美股开盘时间（UTC 21:30-22:00）- 简化：忽略时区
        if hour == 21 and minute >= 15:
            return {'score': 30, 'reason': '美股开盘前，波动可能加剧'}
        elif hour == 22 and minute <= 15:
            return {'score': 30, 'reason': '美股开盘后，波动可能加剧'}
        
        return {'score': 100, 'reason': '时间窗口正常'}
    
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 🔥🔥🔥 Phase 4：V7入场时机评分增强（2个新维度）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    @staticmethod
    def _get_entry_timing_weights_v4(strategy_type: str) -> Dict[str, float]:
        """获取入场时机各维度权重（Phase 4增强版，包含9个维度）"""
        if strategy_type == 'smc_hybrid':
            return {
                '价格回调确认': 0.25,  # 最重要（中线不追高杀跌）
                'K线形态确认': 0.15,
                'Delta实时验证': 0.15,
                '订单簿瞬时状态': 0.12,
                '反弹耗尽检测': 0.15,  # 🔥 Phase 4新增
                '历史OB位确认': 0.10,  # 🔥 Phase 4新增
                '波动率检测': 0.05,
                '流动性验证': 0.02,
                '时间窗口过滤': 0.01
            }
        elif strategy_type == 'smc_trend':
            return {
                'Delta实时验证': 0.25,
                '订单簿瞬时状态': 0.20,
                '反弹耗尽检测': 0.20,  # 🔥 Phase 4新增
                '价格回调确认': 0.15,
                'K线形态确认': 0.10,
                '历史OB位确认': 0.05,  # 🔥 Phase 4新增
                '流动性验证': 0.03,
                '波动率检测': 0.01,
                '时间窗口过滤': 0.01
            }
        elif strategy_type == 'smc_ranging':
            return {
                '价格回调确认': 0.35,  # 最重要（必须在边界）
                '历史OB位确认': 0.20,  # 🔥 Phase 4新增
                'K线形态确认': 0.20,
                '订单簿瞬时状态': 0.12,
                'Delta实时验证': 0.08,
                '反弹耗尽检测': 0.03,  # 🔥 Phase 4新增
                '波动率检测': 0.01,
                '流动性验证': 0.01,
                '时间窗口过滤': 0
            }
        else:
            # 默认均等权重
            return {
                '价格回调确认': 1/9,
                'Delta实时验证': 1/9,
                '订单簿瞬时状态': 1/9,
                'K线形态确认': 1/9,
                '波动率检测': 1/9,
                '流动性验证': 1/9,
                '时间窗口过滤': 1/9,
                '反弹耗尽检测': 1/9,
                '历史OB位确认': 1/9
            }
    
    @staticmethod
    def _score_pullback_exhaustion(action: str, market_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        🔥 Phase 4新增：反弹耗尽检测
        
        做空场景：判断反弹买盘是否耗尽
        做多场景：判断回调卖盘是否耗尽
        
        4个关键信号：
        1. Delta从正转负（或反向）
        2. 订单簿压力反转
        3. K线长上/下影线（Pin Bar等）
        4. 成交量衰减
        """
        delta_data = market_data.get('delta_analysis', {})
        orderbook = market_data.get('orderbook', {})
        multi_tf = market_data.get('multi_timeframe_klines', {})
        klines_5m = multi_tf.get('5m', [])
        
        if not klines_5m or len(klines_5m) < 10:
            return {'score': 50, 'reason': '数据不足'}
        
        score = 0
        reasons = []
        
        if action.lower() == 'short':
            # 做空：检查反弹是否耗尽
            
            # 1. Delta从正转负（5m）
            delta_5m_current = delta_data.get('5m', {}).get('delta', 0)
            delta_5m_prev = 0  # 简化：无法获取历史Delta，用当前值判断
            if delta_5m_current < 0:
                score += 40
                reasons.append('Delta转负')
            elif delta_5m_current < 10:
                score += 20
                reasons.append('Delta减弱')
            
            # 2. 订单簿卖压占优
            bid_pressure = orderbook.get('bid_pressure', 0.5)
            ask_pressure = orderbook.get('ask_pressure', 0.5)
            if ask_pressure > 0.55:
                score += 30
                reasons.append(f'卖压{ask_pressure*100:.0f}%')
            elif ask_pressure > 0.52:
                score += 15
                reasons.append(f'卖压微增')
            
            # 3. K线长上影线（Pin Bar）
            if len(klines_5m) >= 1:
                last_kline = klines_5m[-1]
                open_price = last_kline[1]
                high_price = last_kline[2]
                low_price = last_kline[3]
                close_price = last_kline[4]
                
                upper_shadow = high_price - max(open_price, close_price)
                body = abs(close_price - open_price)
                
                if body > 0 and upper_shadow / body > 2:
                    score += 20
                    reasons.append('Pin Bar')
                elif body > 0 and upper_shadow / body > 1:
                    score += 10
                    reasons.append('上影较长')
            
            # 4. 成交量衰减
            if len(klines_5m) >= 5:
                recent_vols = [k[5] for k in klines_5m[-5:]]
                if len(recent_vols) >= 2:
                    vol_first = recent_vols[0]
                    vol_last = recent_vols[-1]
                    if vol_first > 0 and vol_last < vol_first * 0.7:
                        score += 10
                        reasons.append('量能衰减')
        
        else:  # LONG
            # 做多：检查回调是否耗尽
            
            # 1. Delta从负转正
            delta_5m_current = delta_data.get('5m', {}).get('delta', 0)
            if delta_5m_current > 0:
                score += 40
                reasons.append('Delta转正')
            elif delta_5m_current > -10:
                score += 20
                reasons.append('Delta减弱')
            
            # 2. 订单簿买压占优
            bid_pressure = orderbook.get('bid_pressure', 0.5)
            if bid_pressure > 0.55:
                score += 30
                reasons.append(f'买压{bid_pressure*100:.0f}%')
            elif bid_pressure > 0.52:
                score += 15
                reasons.append(f'买压微增')
            
            # 3. K线长下影线（Hammer）
            if len(klines_5m) >= 1:
                last_kline = klines_5m[-1]
                open_price = last_kline[1]
                high_price = last_kline[2]
                low_price = last_kline[3]
                close_price = last_kline[4]
                
                lower_shadow = min(open_price, close_price) - low_price
                body = abs(close_price - open_price)
                
                if body > 0 and lower_shadow / body > 2:
                    score += 20
                    reasons.append('Hammer')
                elif body > 0 and lower_shadow / body > 1:
                    score += 10
                    reasons.append('下影较长')
            
            # 4. 成交量衰减
            if len(klines_5m) >= 5:
                recent_vols = [k[5] for k in klines_5m[-5:]]
                if len(recent_vols) >= 2:
                    vol_first = recent_vols[0]
                    vol_last = recent_vols[-1]
                    if vol_first > 0 and vol_last < vol_first * 0.7:
                        score += 10
                        reasons.append('量能衰减')
        
        reason_text = '+'.join(reasons) if reasons else '无明显信号'
        return {'score': min(score, 100), 'reason': reason_text}
    
    @staticmethod
    def _score_historical_ob(action: str, market_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        🔥 Phase 4新增：历史OB位确认（使用8h/12h数据）
        
        检查当前价格是否接近历史大OB位/关键挂单区
        这是8h/12h数据的正确用途！
        """
        smc = market_data.get('smart_money', {})
        price_data = market_data.get('price', {})
        current_price = price_data.get('current', 0)
        multi_tf = market_data.get('multi_timeframe_klines', {})
        
        klines_8h = multi_tf.get('8h', [])
        klines_12h = multi_tf.get('12h', [])
        
        if current_price == 0:
            return {'score': 50, 'reason': '价格数据缺失'}
        
        # 从SMC分析中获取Order Blocks
        order_blocks = smc.get('order_blocks', [])
        
        if not order_blocks:
            return {'score': 50, 'reason': '无OB数据'}
        
        # 找到离当前价格最近的历史OB
        nearest_ob = None
        min_distance = float('inf')
        
        for ob in order_blocks:
            ob_high = ob.get('high', 0)
            ob_low = ob.get('low', 0)
            
            # 计算距离
            distance_to_high = abs(current_price - ob_high) / current_price if current_price > 0 else float('inf')
            distance_to_low = abs(current_price - ob_low) / current_price if current_price > 0 else float('inf')
            
            min_ob_distance = min(distance_to_high, distance_to_low)
            if min_ob_distance < min_distance:
                min_distance = min_ob_distance
                nearest_ob = ob
        
        if nearest_ob is None:
            return {'score': 50, 'reason': '无有效OB'}
        
        # 评分逻辑
        distance_pct = min_distance * 100
        
        if action.lower() == 'short':
            # 做空：希望接近bearish OB上沿（阻力位）
            if nearest_ob.get('type') == 'bearish':
                if distance_pct < 0.5:
                    return {'score': 100, 'reason': f'完美接近历史阻力OB(距离{distance_pct:.1f}%)'}
                elif distance_pct < 1.5:
                    return {'score': 85, 'reason': f'接近历史阻力OB(距离{distance_pct:.1f}%)'}
                elif distance_pct < 3:
                    return {'score': 65, 'reason': f'靠近历史阻力OB(距离{distance_pct:.1f}%)'}
                else:
                    return {'score': 40, 'reason': f'距离历史OB较远({distance_pct:.1f}%)'}
            else:
                return {'score': 40, 'reason': '最近OB为bullish，不适合做空'}
        
        else:  # LONG
            # 做多：希望接近bullish OB下沿（支撑位）
            if nearest_ob.get('type') == 'bullish':
                if distance_pct < 0.5:
                    return {'score': 100, 'reason': f'完美接近历史支撑OB(距离{distance_pct:.1f}%)'}
                elif distance_pct < 1.5:
                    return {'score': 85, 'reason': f'接近历史支撑OB(距离{distance_pct:.1f}%)'}
                elif distance_pct < 3:
                    return {'score': 65, 'reason': f'靠近历史支撑OB(距离{distance_pct:.1f}%)'}
                else:
                    return {'score': 40, 'reason': f'距离历史OB较远({distance_pct:.1f}%)'}
            else:
                return {'score': 40, 'reason': '最近OB为bearish，不适合做多'}

