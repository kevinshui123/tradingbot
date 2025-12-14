# -*- coding: utf-8 -*-
"""
短线交易策略 V2.0（三层量化 + AI决策 + 反转识别）

持仓时间：1-4小时（目标2小时）
核心周期：4h/1h（趋势）→ 15m（SMC）→ 5m（入场）

设计理念：
1. 量化系统只负责"测量"，不做硬性决策
2. AI负责综合判断，有充分决策权
3. 集成反转检测，防止逆新趋势开仓
4. 完全独立，不影响主策略（smc_hybrid/smc_trend/smc_ranging）
"""

from typing import Dict, List, Any, Optional
from loguru import logger
import numpy as np

# 🔥 新增：AI趋势分析器
try:
    from src.ai_trend_analyzer import AITrendAnalyzer
    AI_TREND_AVAILABLE = True
    logger.info("✅ AI趋势分析器模块导入成功")
except ImportError as e:
    logger.warning(f"⚠️ AI趋势分析器导入失败: {e}")
    import traceback
    logger.warning(f"详细错误:\n{traceback.format_exc()}")
    AI_TREND_AVAILABLE = False
except Exception as e:
    logger.error(f"❌ AI趋势分析器导入异常: {e}")
    import traceback
    logger.error(f"详细错误:\n{traceback.format_exc()}")
    AI_TREND_AVAILABLE = False


class ShortTermStrategy:
    """
    短线策略（1-4小时持仓）

    核心架构：三层量化 + AI决策 + 反转识别

    第1层：大周期趋势过滤（4h/1h）- 40%权重
    第2层：中周期SMC定位（15m）- 30%权重
    第3层：小周期入场时机（5m）- 30%权重

    特点：
    - 量化系统提供数据 + 置信度 + 模糊度
    - AI基于"毕生所学"综合判断
    - 反转检测（5m/15m/1h短期冲突）
    - 独立评分体系，不与主策略混淆
    """

    # 配置参数
    ENABLED = True
    MIN_LEVERAGE = 15
    MAX_LEVERAGE = 25
    DEFAULT_LEVERAGE = 20

    # 软阈值（仅供AI参考，不强制）
    TREND_CLARITY_REFERENCE = 0.5  # 趋势清晰度参考
    SMC_CONFIDENCE_REFERENCE = 0.6  # SMC置信度参考
    ENTRY_QUALITY_REFERENCE = 0.5   # 入场质量参考

    # 频率控制（🔥 已禁用，不再限制信号产生频率）
    MAX_TRADES_PER_HOUR = 999999  # 🔥 移除限制
    MAX_TRADES_PER_DAY = 999999  # 🔥 移除限制
    
    # 🔥 新增：AI趋势分析器（类变量，全局共享）
    _ai_trend_analyzer = None
    _ai_trend_enabled = False
    
    @classmethod
    def _init_ai_trend_analyzer(cls):
        """初始化AI趋势分析器（只初始化一次）"""
        logger.info(f"🔧 开始初始化AI趋势分析器... AI_TREND_AVAILABLE={AI_TREND_AVAILABLE}")
        if cls._ai_trend_analyzer is None and AI_TREND_AVAILABLE:
            try:
                logger.info("📦 正在创建AITrendAnalyzer实例...")
                cls._ai_trend_analyzer = AITrendAnalyzer()
                cls._ai_trend_enabled = cls._ai_trend_analyzer.enabled
                if cls._ai_trend_enabled:
                    logger.info("✅ AI趋势分析已启用")
                else:
                    logger.info("⚪ AI趋势分析未启用（缺少API key或依赖）")
            except Exception as e:
                logger.warning(f"⚠️ AI趋势分析器初始化失败: {e}")
                import traceback
                logger.warning(traceback.format_exc())
                cls._ai_trend_enabled = False
        elif not AI_TREND_AVAILABLE:
            logger.warning("⚠️ AI趋势分析器模块导入失败，无法初始化")
        elif cls._ai_trend_analyzer is not None:
            logger.info(f"ℹ️ AI趋势分析器已初始化过，enabled={cls._ai_trend_enabled}")
    MAX_TRADES_PER_SYMBOL_30MIN = 999999  # 🔥 移除限制
    
    # 🔥 止损范围（30分钟-4小时短波段，20x杠杆优化）
    MIN_STOP_LOSS = 0.005  # 最小止损0.5%
    MAX_STOP_LOSS = 0.012  # 最大止损1.2%（20x杠杆=24%亏损，防止爆仓）
    
    # 🔥 持仓管理参数（30分钟-4小时短波段）
    MIN_HOLDING_TIME = 30   # 最短持仓30分钟
    MAX_HOLDING_TIME = 240  # 最长持仓4小时
    
    # 🔥 分档止盈目标（根据置信度和时间档次）
    # 快速档（30-60分钟）：scalp
    SCALP_MIN_PROFIT = 0.009  # 0.9%（20x = 18%收益）
    SCALP_MAX_PROFIT = 0.018  # 1.8%（20x = 36%收益）
    
    # 标准档（1-2小时）：1R
    R1_MIN_PROFIT = 0.012  # 1.2%（20x = 24%收益）
    R1_MAX_PROFIT = 0.024  # 2.4%（20x = 48%收益）
    
    # 波段档（2-4小时）：2R
    R2_MIN_PROFIT = 0.020  # 2.0%（20x = 40%收益）
    R2_MAX_PROFIT = 0.035  # 3.5%（20x = 70%收益）
    
    TRAILING_STOP_ACTIVATION = 0.008  # 移动止损激活点 0.8%
    
    # 分批建仓（学习图表：第一笔→第二笔→第三笔）
    ENABLE_POSITION_SCALING = True
    BATCH_1_SIZE = 0.03  # 第一笔30%（试探）
    BATCH_2_SIZE = 0.04  # 第二笔40%（确认）
    BATCH_3_SIZE = 0.03  # 第三笔30%（追加）
    
    # 🔥 分批止盈（根据档次）
    ENABLE_SCALED_EXITS = True
    
    # Scalp档（30-60分钟）：快速止盈
    SCALP_RATIOS = [1.5, 2.0, 2.5]  # 1.5R, 2R, 2.5R
    SCALP_CLOSE_PCT = [0.70, 0.20, 0.10]  # 70%, 20%, 10%
    
    # 1R档（1-2小时）：标准止盈
    R1_RATIOS = [1.5, 2.0, 3.0]  # 1.5R, 2R, 3R
    R1_CLOSE_PCT = [0.50, 0.30, 0.20]  # 50%, 30%, 20%
    
    # 2R档（2-4小时）：波段止盈
    R2_RATIOS = [2.0, 2.5, 3.5]  # 2R, 2.5R, 3.5R
    R2_CLOSE_PCT = [0.40, 0.40, 0.20]  # 40%, 40%, 20%
    
    def __init__(self):
        logger.info("✅ ShortTermStrategy V2.5 initialized (30分钟-4小时短波段 + 情境路由决策)")
    
    @staticmethod
    def is_enabled(symbol: str = None) -> bool:
        """
        检查短线策略是否启用
        
        Args:
            symbol: 交易对（可选，暂未使用，预留给未来的币种白名单功能）
            
        Returns:
            bool: True表示启用，False表示禁用
        """
        return ShortTermStrategy.ENABLED

    # ═══════════════════════════════════════════════════════════
    # 第1层：大周期趋势量化（4h/1h）
    # ═══════════════════════════════════════════════════════════
    
    @staticmethod
    def quantify_macro_trend(symbol: str, market_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        第1层：量化大周期趋势（4h + 1h）

        目的：提供趋势方向、强度、清晰度的客观测量
        不做硬性决策，只提供数据 + AI建议

        返回：
        {
            '4h_direction': -1到+1,
            '4h_strength': 0-1,
            '4h_consistency': 0-1,
            '4h_change_pct': float,
            '1h_direction': -1到+1,
            '1h_strength': 0-1,
            '1h_consistency': 0-1,
            '1h_change_pct': float,
            'trend_clarity': 0-1,  # 🔥 关键：趋势清晰度
            'alignment': -1到+1,   # 🔥 周期对齐度
            'ai_suggestion': {
                'preferred_direction': 'long'/'short'/'hold',
                'confidence': 0-1,
                'fuzzy_level': 0-1,
                'notes': str
            }
        }
        """
        try:
            # 数据验证
            if not market_data or not isinstance(market_data, dict):
                logger.error("❌ market_data is None or not a dict")
                raise ValueError("Invalid market_data")

            multi_tf = market_data.get('multi_timeframe', {})
            if multi_tf is None:
                logger.warning("⚠️ multi_timeframe is None, using empty dict")
                multi_tf = {}

            if not isinstance(multi_tf, dict):
                logger.error(
                    f"❌ multi_timeframe is not dict, type={type(multi_tf)}")
                multi_tf = {}

            # 4小时趋势量化
            klines_4h = multi_tf.get('4h', [])
            if klines_4h is None:
                klines_4h = []
            
            # 1小时趋势量化
            klines_1h = multi_tf.get('1h', [])
            if klines_1h is None:
                klines_1h = []
            
            # 15分钟和5分钟K线
            klines_15m = multi_tf.get('15m', [])
            klines_5m = multi_tf.get('5m', [])
            
            # 🔥🔥🔥 新增：尝试使用AI分析趋势
            # 初始化AI分析器（只初始化一次）
            if ShortTermStrategy._ai_trend_analyzer is None:
                ShortTermStrategy._init_ai_trend_analyzer()
            
            # 获取当前价格和指标
            price_data = market_data.get('price', {})
            if price_data is None:
                price_data = {}
            current_price = float(price_data.get('current', 0))
            indicators = market_data.get('indicators', {})
            
            ai_trend_result = None
            if ShortTermStrategy._ai_trend_enabled and current_price > 0:
                try:
                    ai_trend_result = ShortTermStrategy._ai_trend_analyzer.analyze_trend(
                        symbol=symbol,  # 需要传入symbol参数
                        klines_5m=klines_5m,
                        klines_15m=klines_15m,
                        klines_1h=klines_1h,
                        klines_4h=klines_4h,
                        current_price=current_price,
                        indicators=indicators
                    )
                    
                    if ai_trend_result:
                        # 使用AI的结果
                        trend_4h = ai_trend_result['trend_4h']
                        trend_1h = ai_trend_result['trend_1h']
                        trend_clarity = ai_trend_result['clarity']
                        
                        logger.info(f"🤖 AI趋势分析: {ai_trend_result['market_phase']}")
                        logger.info(f"   清晰度={trend_clarity:.2f}, 建议={ai_trend_result['suggestion']}")
                        logger.info(f"   {ai_trend_result['key_observation']}")
                        
                        # 标记使用了AI分析
                        using_ai_trend = True
                    else:
                        # AI返回None，使用传统方法
                        using_ai_trend = False
                except Exception as e:
                    logger.warning(f"⚠️ AI趋势分析异常: {e}，回退到传统方法")
                    using_ai_trend = False
            else:
                using_ai_trend = False
            
            # 🔥 如果AI分析失败或未启用，使用传统方法
            if not ai_trend_result:
                if len(klines_4h) >= 18:
                    trend_4h = ShortTermStrategy._analyze_trend_advanced(
                        klines_4h, lookback=18)
                else:
                    logger.warning("⚠️ 4h K线不足，使用默认值")
                    trend_4h = {
                        'direction': 0,
                        'strength': 0,
                        'consistency': 0,
                        'change_pct': 0
                    }

                if len(klines_1h) >= 12:
                    trend_1h = ShortTermStrategy._analyze_trend_advanced(
                        klines_1h, lookback=12)
                else:
                    logger.warning("⚠️ 1h K线不足，使用默认值")
                    trend_1h = {
                        'direction': 0,
                        'strength': 0,
                        'consistency': 0,
                        'change_pct': 0
                    }

                # 计算趋势清晰度（关键指标）
                # 🔥 增强：考虑趋势新鲜度和小周期状态
                trend_clarity = ShortTermStrategy._calculate_trend_clarity_enhanced(
                    trend_4h, trend_1h, 
                    klines_15m=klines_15m,
                    klines_5m=klines_5m)
                
                using_ai_trend = False

            # 计算周期对齐度
            alignment = ShortTermStrategy._calculate_alignment(
                trend_4h, trend_1h)

            # 🔥 新增：Pivot Points 分析
            pivot_analysis = {}
            if len(klines_1h) >= 48 and current_price > 0:
                pivot_analysis = ShortTermStrategy.analyze_pivot_trend(
                    klines_1h, current_price)
                logger.info(f"🎯 Pivot分析: {pivot_analysis['notes']}")
            else:
                pivot_analysis = {
                    'trend': 'unknown',
                    'signal': 'neutral',
                    'notes': '数据不足'
                }

            # 生成AI建议（结合Pivot）
            # 🔥 如果有AI趋势分析结果，优先使用AI的建议
            if using_ai_trend and ai_trend_result and 'suggestion' in ai_trend_result:
                preferred_direction = ai_trend_result['suggestion']
                logger.info(f"📍 使用AI趋势建议: {preferred_direction}")
            else:
                # 降级使用传统方法
                preferred_direction = 'long' if trend_4h['direction'] > 0 else (
                    'short' if trend_4h['direction'] < 0 else 'hold')
                logger.info(f"📍 使用传统趋势判断: {preferred_direction}")

            # Pivot确认：如果Pivot信号与趋势一致，提高置信度
            pivot_boost = 0
            if pivot_analysis['signal'] == 'long' and preferred_direction == 'long':
                pivot_boost = 0.1
            elif pivot_analysis['signal'] == 'short' and preferred_direction == 'short':
                pivot_boost = 0.1

            confidence = trend_clarity * 0.6 + \
                max(0, alignment) * 0.3 + pivot_boost  # Pivot贡献10%
            confidence = min(1.0, confidence)  # 确保不超过1

            fuzzy_level = 1 - trend_clarity
            notes = ShortTermStrategy._generate_trend_notes(
                trend_4h, trend_1h, trend_clarity)

            # 添加Pivot信息到notes
            if pivot_analysis['signal'] in ['long', 'short']:
                notes += f" | Pivot{pivot_analysis['signal']}信号确认"

            logger.info(
                f"📊 第1层（4h/1h）: 清晰度={trend_clarity:.2f}, 对齐度={alignment:.2f}, 建议={preferred_direction}, 置信度={confidence:.2f}")

            return {
                '4h_direction': trend_4h['direction'],
                '4h_strength': trend_4h['strength'],
                '4h_consistency': trend_4h['consistency'],
                '4h_change_pct': trend_4h['change_pct'],

                '1h_direction': trend_1h['direction'],
                '1h_strength': trend_1h['strength'],
                '1h_consistency': trend_1h['consistency'],
                '1h_change_pct': trend_1h['change_pct'],

                'trend_clarity': trend_clarity,
                'alignment': alignment,

                # 🔥 新增：Pivot Points数据
                'pivot_analysis': pivot_analysis,
                
                # 🔥 新增：AI市场阶段判断
                'ai_market_phase': ai_trend_result.get('market_phase') if ai_trend_result else None,
                'ai_is_ranging': ai_trend_result.get('is_ranging', False) if ai_trend_result else False,

                'ai_suggestion': {
                    'preferred_direction': preferred_direction,
                    'confidence': confidence,
                    'fuzzy_level': fuzzy_level,
                    'notes': notes
                }
            }

        except Exception as e:
            import traceback
            logger.error(f"❌ 第1层量化失败: {e}")
            logger.error(f"详细错误: {traceback.format_exc()}")
            return {
                '4h_direction': 0, '4h_strength': 0, '4h_consistency': 0, '4h_change_pct': 0,
                '1h_direction': 0, '1h_strength': 0, '1h_consistency': 0, '1h_change_pct': 0,
                'trend_clarity': 0, 'alignment': 0,
                'ai_suggestion': {
                    'preferred_direction': 'hold',
                    'confidence': 0,
                    'fuzzy_level': 1,
                    'notes': '数据不足或计算错误'
                }
            }

    @staticmethod
    def _analyze_trend_advanced(klines: List, lookback: int) -> Dict[str, Any]:
        """
        高级趋势分析

        返回：direction, strength, consistency, change_pct
        """
        if not klines or len(klines) < lookback:
            return {
                'direction': 0,
                'strength': 0,
                'consistency': 0,
                'change_pct': 0
            }

        recent = klines[-lookback:]

        # 提取收盘价
        closes = []
        for k in recent:
            if isinstance(k, dict):
                closes.append(float(k.get('close', 0)))
            elif isinstance(k, (list, tuple)) and len(k) > 4:
                closes.append(float(k[4]))
            else:
                closes.append(0)

        closes = np.array(closes)

        if len(closes) < 3 or closes[-1] == 0 or closes[0] == 0:
            return {
                'direction': 0,
                'strength': 0,
                'consistency': 0,
                'change_pct': 0
            }

        # 1. 方向（价格变化百分比）
        change_pct = (closes[-1] - closes[0]) / closes[0]
        direction = max(-1, min(1, change_pct * 50))  # 缩放到-1到+1

        # 2. 一致性（方向一致的K线占比）
        price_changes = np.diff(closes)
        if len(price_changes) > 0:
            if change_pct > 0:
                consistency = np.sum(price_changes > 0) / len(price_changes)
            elif change_pct < 0:
                consistency = np.sum(price_changes < 0) / len(price_changes)
            else:
                consistency = 0
        else:
            consistency = 0

        # 3. 强度（价格波动幅度）
        if len(closes) > 1:
            volatility = np.std(closes) / \
                                np.mean(closes) if np.mean(closes) > 0 else 0
            strength = min(1.0, volatility * 20)  # 归一化
        else:
            strength = 0

        return {
            'direction': float(direction),
            'strength': float(strength),
            'consistency': float(consistency),
            'change_pct': float(change_pct)
        }
    
    @staticmethod
    def _calculate_trend_clarity(trend_4h: Dict, trend_1h: Dict) -> float:
        """
        计算趋势清晰度（0-1）
        
        🔥 30分钟-4小时短波段：1h主导60%，4h背景40%

        清晰：1h/4h方向一致 + 强度高 + consistency高
        模糊：方向冲突 或 强度低 或 consistency低
        """
        # 方向一致性
        if trend_4h['direction'] * trend_1h['direction'] > 0:
            direction_agreement = 1.0  # 同向
        elif abs(trend_4h['direction']) < 0.3 or abs(trend_1h['direction']) < 0.3:
            direction_agreement = 0.5  # 有一个接近横盘
        else:
            direction_agreement = 0  # 反向

        # 🔥 加权强度（1h主导60%，4h背景40%）
        weighted_strength = (trend_1h['strength'] * 0.6 + trend_4h['strength'] * 0.4)

        # 🔥 加权consistency（1h主导60%，4h背景40%）
        weighted_consistency = (trend_1h['consistency'] * 0.6 + trend_4h['consistency'] * 0.4)

        # 综合（无硬性阈值）
        clarity = (
            direction_agreement * 0.5 +
            weighted_strength * 0.3 +
            weighted_consistency * 0.2
        )

        return float(min(1.0, max(0.0, clarity)))
    
    @staticmethod
    def _calculate_trend_clarity_enhanced(
        trend_4h: Dict, trend_1h: Dict, 
        klines_15m: List = None, klines_5m: List = None
    ) -> float:
        """
        增强版趋势清晰度计算 - 考虑趋势新鲜度和小周期状态
        
        核心改进：
        1. 动态时间权重（根据趋势新鲜度调整）
        2. 检查小周期是否已经横盘
        3. 趋势疲劳检测
        """
        # ═══════════════════════════════════════
        # Step 1: 检测趋势新鲜度
        # ═══════════════════════════════════════
        
        # 4h趋势新鲜度（最近几根K线是否还在创新高/新低）
        trend_4h_fresh = True
        if trend_4h.get('change_pct', 0) != 0:  # 有趋势
            # 如果4h变化很大但1h变化很小，说明4h趋势可能是历史的
            if abs(trend_4h.get('change_pct', 0)) > 0.05 and abs(trend_1h.get('change_pct', 0)) < 0.01:
                trend_4h_fresh = False
                logger.info(f"⚠️ 4h趋势不新鲜：4h变化{trend_4h['change_pct']:.2%} vs 1h变化{trend_1h.get('change_pct', 0):.2%}")
        
        # ═══════════════════════════════════════
        # Step 2: 检查小周期是否已经横盘
        # ═══════════════════════════════════════
        
        is_15m_ranging = False
        is_5m_ranging = False
        
        # 检查15m是否在震荡
        if klines_15m and len(klines_15m) >= 20:
            closes_15m = [float(k[4]) for k in klines_15m[-20:]]
            high_15m = max(closes_15m)
            low_15m = min(closes_15m)
            range_15m = (high_15m - low_15m) / low_15m if low_15m > 0 else 0
            
            # 如果15m在2%范围内震荡，说明已经横盘
            if range_15m < 0.02:
                is_15m_ranging = True
                logger.info(f"📦 15m已经横盘（范围{range_15m:.1%}）")
        
        # 检查5m是否在震荡
        if klines_5m and len(klines_5m) >= 30:
            closes_5m = [float(k[4]) for k in klines_5m[-30:]]
            high_5m = max(closes_5m)
            low_5m = min(closes_5m)
            range_5m = (high_5m - low_5m) / low_5m if low_5m > 0 else 0
            
            # 如果5m在1.5%范围内震荡，说明已经横盘
            if range_5m < 0.015:
                is_5m_ranging = True
                logger.info(f"📦 5m已经横盘（范围{range_5m:.1%}）")
        
        # ═══════════════════════════════════════
        # Step 3: 动态调整权重
        # ═══════════════════════════════════════
        
        # 基础权重
        weight_4h = 0.4  # 降低4h权重
        weight_1h = 0.6  # 提升1h权重
        
        # 如果4h趋势不新鲜，降低其权重
        if not trend_4h_fresh:
            weight_4h *= 0.5  # 权重减半
            weight_1h = 1 - weight_4h  # 提升1h权重
            logger.info(f"🔄 调整权重：4h={weight_4h:.1f}, 1h={weight_1h:.1f}（4h趋势不新鲜）")
        
        # 如果小周期已经横盘，大幅降低趋势清晰度
        ranging_penalty = 1.0
        if is_15m_ranging and is_5m_ranging:
            ranging_penalty = 0.3  # 严重惩罚
            logger.info(f"⚠️ 15m和5m都在横盘，趋势清晰度大幅降低")
        elif is_15m_ranging:
            ranging_penalty = 0.5  # 中等惩罚
            logger.info(f"⚠️ 15m横盘，趋势清晰度降低")
        elif is_5m_ranging:
            ranging_penalty = 0.7  # 轻微惩罚
        
        # ═══════════════════════════════════════
        # Step 4: 计算最终清晰度
        # ═══════════════════════════════════════
        
        # 方向一致性
        direction_agreement = 0
        if trend_4h['direction'] * trend_1h['direction'] > 0:
            direction_agreement = 1.0  # 同向
        elif abs(trend_4h['direction']) < 0.3 or abs(trend_1h['direction']) < 0.3:
            direction_agreement = 0.5  # 有一个接近横盘
        else:
            direction_agreement = 0  # 反向
        
        # 加权趋势强度
        weighted_strength = (
            trend_4h['strength'] * weight_4h + 
            trend_1h['strength'] * weight_1h
        )
        
        # 加权一致性
        weighted_consistency = (
            trend_4h['consistency'] * weight_4h + 
            trend_1h['consistency'] * weight_1h
        )
        
        # 基础清晰度
        base_clarity = (
            direction_agreement * 0.5 +
            weighted_strength * 0.3 +
            weighted_consistency * 0.2
        )
        
        # 应用横盘惩罚
        final_clarity = base_clarity * ranging_penalty
        
        # 额外检查：如果1h变化极小，进一步降低清晰度
        if abs(trend_1h.get('change_pct', 0)) < 0.005:  # 1h变化不到0.5%
            final_clarity *= 0.8
            logger.info(f"📉 1h变化极小({trend_1h.get('change_pct', 0):.2%})，清晰度再降20%")
        
        logger.info(f"📊 趋势清晰度计算：基础{base_clarity:.2f} × 横盘惩罚{ranging_penalty:.1f} = {final_clarity:.2f}")
        
        return float(min(1.0, max(0.0, final_clarity)))

    @staticmethod
    def _calculate_alignment(trend_4h: Dict, trend_1h: Dict) -> float:
        """
        计算周期对齐度（-1到+1）

        +1：完全一致
        0：无关
        -1：完全相反
        """
        # direction的乘积
        alignment = trend_4h['direction'] * trend_1h['direction']

        # 考虑consistency的影响
        avg_consistency = (
            trend_4h['consistency'] + trend_1h['consistency']) / 2
        alignment *= avg_consistency

        return float(max(-1.0, min(1.0, alignment)))

    @staticmethod
    def _generate_trend_notes(
        trend_4h: Dict,
        trend_1h: Dict,
        clarity: float) -> str:
        """生成给AI的趋势说明"""
        notes = []

        # 4h描述
        if trend_4h['direction'] > 0.5:
            notes.append(
                f"4h明显上升（dir={trend_4h['direction']:.2f}, str={trend_4h['strength']:.2f}, chg={trend_4h['change_pct']:.2%}）")
        elif trend_4h['direction'] < -0.5:
            notes.append(
                f"4h明显下降（dir={trend_4h['direction']:.2f}, str={trend_4h['strength']:.2f}, chg={trend_4h['change_pct']:.2%}）")
        else:
            notes.append(
                f"4h震荡/不明（dir={trend_4h['direction']:.2f}, chg={trend_4h['change_pct']:.2%}）")

        # 1h描述
        if trend_1h['direction'] > 0.3:
            notes.append(
                f"1h短期上涨（dir={trend_1h['direction']:.2f}, chg={trend_1h['change_pct']:.2%}）")
        elif trend_1h['direction'] < -0.3:
            notes.append(
                f"1h短期下跌（dir={trend_1h['direction']:.2f}, chg={trend_1h['change_pct']:.2%}）")
        else:
            notes.append(
                f"1h横盘（dir={trend_1h['direction']:.2f}, chg={trend_1h['change_pct']:.2%}）")

        # 清晰度
        if clarity > 0.7:
            notes.append("✅ 趋势清晰")
        elif clarity > 0.4:
            notes.append("⚠️ 趋势较清晰")
        else:
            notes.append("❌ 趋势模糊")

        return " | ".join(notes)

    # ═══════════════════════════════════════════════════════════
    # 第2层：SMC结构量化（15m主）
    # ═══════════════════════════════════════════════════════════

    @staticmethod
    def quantify_smc_structure(
        market_data: Dict[str, Any], current_price: float) -> Dict[str, Any]:
        """
        第2层：量化SMC结构（15m主，5m辅）

        精确定义Order Block（不是简单的支撑阻力）
        检测流动性扫荡

        🔥 修复：短线策略自己计算OB，不依赖market_data['smc_analysis']

        返回：
        {
            'order_blocks': [...],
            'closest_ob': {...},
            'liquidity_sweep': {...},
            'ai_suggestion': {...}
        }
        """
        try:
            # 🔥 修复1：自己计算OB，不从market_data读取
            from src.smart_money_analyzer import OrderBlockAnalyzer

            # 获取15m和5m K线数据
            multi_tf = market_data.get('multi_timeframe', {})
            if multi_tf is None:
                multi_tf = {}
                logger.error("❌ multi_timeframe is None")

            klines_15m = multi_tf.get('15m', [])
            if klines_15m is None:
                klines_15m = []
                logger.error("❌ 15m klines is None")

            klines_5m = multi_tf.get('5m', [])
            if klines_5m is None:
                klines_5m = []
                logger.error("❌ 5m klines is None")

            logger.info(
                f"📊 短线策略数据检查: multi_tf有{len(multi_tf)}个周期, 15m有{len(klines_15m)}根, 5m有{len(klines_5m)}根")

            if len(klines_15m) < 10:
                logger.warning(
                    f"⚠️ 短线策略：15m K线数据不足（{len(klines_15m)}根），需要至少10根，无法识别OB")
                return {
                    'order_blocks': [],
                    'closest_ob': None,
                    'liquidity_sweep': {'detected': False, 'type': None, 'strength': 0},
                    'premium_discount': {'current_position': 0.5, 'in_premium': False, 'in_discount': False, 'zone_strength': 0, 'notes': '数据不足'},
                    'ai_suggestion': {
                        'has_valid_setup': False,
                        'best_ob': None,
                        'confidence': 0.0,
                        'notes': '❌ 15m数据不足，无法分析'
                    },
                    'fvgs': {'bullish': [], 'bearish': []},
                    's_grade_fvgs': {'bullish': [], 'bearish': []}
                }

            # 🔥 初始化OB分析器（短线专用参数：更敏感）
            ob_analyzer = OrderBlockAnalyzer(
                min_subsequent_candles=2,     # 只需2根强力K线（短线更敏感）
                min_move_pct=0.25,            # 🔥 修复：0.25%阈值（之前错误地设为0.0025%）
                strength_thresholds=(0.5, 1.0)  # 🔥 修复：medium>0.5%, strong>1.0%
            )

            # 识别15m OB（主要）
            obs_result_15m = ob_analyzer.identify_order_blocks(klines_15m)
            bullish_obs_15m = obs_result_15m.get('bullish_obs', [])
            bearish_obs_15m = obs_result_15m.get('bearish_obs', [])

            # 识别5m OB（辅助）
            obs_result_5m = {}
            bullish_obs_5m = []
            bearish_obs_5m = []
            if len(klines_5m) >= 10:
                obs_result_5m = ob_analyzer.identify_order_blocks(klines_5m)
                bullish_obs_5m = obs_result_5m.get('bullish_obs', [])
                bearish_obs_5m = obs_result_5m.get('bearish_obs', [])

            logger.info(
                f"📊 短线OB识别: 15m({len(bullish_obs_15m)}多/{len(bearish_obs_15m)}空), 5m({len(bullish_obs_5m)}多/{len(bearish_obs_5m)}空)")

            # 🔥 合并所有OB并标准化格式
            valid_obs = []

            # 处理15m看涨OB
            for ob in bullish_obs_15m:
                ob_high = float(ob.get('price_high', 0))
                ob_low = float(ob.get('price_low', 0))
                ob_strength = ob.get('strength', 'weak')

                if ob_high == 0 or ob_low == 0 or ob_high <= ob_low:
                    continue

                # 计算距离和位置
                distance_pct = 0
                position = 'unknown'

                if current_price > ob_high:
                    distance_pct = (
                        current_price - ob_high) / current_price * 100
                    position = 'above'
                elif current_price < ob_low:
                    distance_pct = (ob_low - current_price) / \
                        current_price * 100
                    position = 'below'
                else:
                    distance_pct = 0
                    position = 'inside'

                # 强度评分
                strength_map = {'strong': 0.9, 'medium': 0.7, 'weak': 0.4}
                strength_score = strength_map.get(ob_strength, 0.4)

                valid_obs.append({
                    'timeframe': '15m',
                    'type': 'bullish',
                    'zone': {'high': ob_high, 'low': ob_low},
                    'strength_score': strength_score,
                    'distance': abs(distance_pct),
                    'position': position,
                    'is_near': abs(distance_pct) < 0.5,
                    'notes': f"bullish OB ({ob_strength}) at ${ob_low:.2f}-${ob_high:.2f}",
                    'quality': ob.get('quality', 'unknown')
                })

            # 处理15m看跌OB
            for ob in bearish_obs_15m:
                ob_high = float(ob.get('price_high', 0))
                ob_low = float(ob.get('price_low', 0))
                ob_strength = ob.get('strength', 'weak')

                if ob_high == 0 or ob_low == 0 or ob_high <= ob_low:
                    continue

                distance_pct = 0
                position = 'unknown'

                if current_price > ob_high:
                    distance_pct = (
    current_price - ob_high) / current_price * 100
                    position = 'above'
                elif current_price < ob_low:
                    distance_pct = (ob_low - current_price) / \
                                    current_price * 100
                    position = 'below'
                else:
                    distance_pct = 0
                    position = 'inside'

                strength_map = {'strong': 0.9, 'medium': 0.7, 'weak': 0.4}
                strength_score = strength_map.get(ob_strength, 0.4)

                valid_obs.append({
                    'timeframe': '15m',
                    'type': 'bearish',
                    'zone': {'high': ob_high, 'low': ob_low},
                    'strength_score': strength_score,
                    'distance': abs(distance_pct),
                    'position': position,
                    'is_near': abs(distance_pct) < 0.5,
                    'notes': f"bearish OB ({ob_strength}) at ${ob_low:.2f}-${ob_high:.2f}",
                    'quality': ob.get('quality', 'unknown')
                })

            # 🔥 同样处理5m OB（权重稍低）
            for ob in bullish_obs_5m[:3]:  # 只取最近3个
                ob_high = float(ob.get('price_high', 0))
                ob_low = float(ob.get('price_low', 0))
                ob_strength = ob.get('strength', 'weak')

                if ob_high == 0 or ob_low == 0 or ob_high <= ob_low:
                    continue

                distance_pct = 0
                position = 'unknown'

                if current_price > ob_high:
                    distance_pct = (
    current_price - ob_high) / current_price * 100
                    position = 'above'
                elif current_price < ob_low:
                    distance_pct = (ob_low - current_price) / \
                                    current_price * 100
                    position = 'below'
                else:
                    distance_pct = 0
                    position = 'inside'

                strength_map = {
    'strong': 0.8,
    'medium': 0.6,
     'weak': 0.3}  # 5m权重稍低
                strength_score = strength_map.get(ob_strength, 0.3)

                valid_obs.append({
                    'timeframe': '5m',
                    'type': 'bullish',
                    'zone': {'high': ob_high, 'low': ob_low},
                    'strength_score': strength_score,
                    'distance': abs(distance_pct),
                    'position': position,
                    'is_near': abs(distance_pct) < 0.5,
                    'notes': f"bullish OB ({ob_strength}) at ${ob_low:.2f}-${ob_high:.2f}",
                    'quality': ob.get('quality', 'unknown')
                })

            for ob in bearish_obs_5m[:3]:  # 只取最近3个
                ob_high = float(ob.get('price_high', 0))
                ob_low = float(ob.get('price_low', 0))
                ob_strength = ob.get('strength', 'weak')

                if ob_high == 0 or ob_low == 0 or ob_high <= ob_low:
                    continue

                distance_pct = 0
                position = 'unknown'

                if current_price > ob_high:
                    distance_pct = (
    current_price - ob_high) / current_price * 100
                    position = 'above'
                elif current_price < ob_low:
                    distance_pct = (ob_low - current_price) / \
                                    current_price * 100
                    position = 'below'
                else:
                    distance_pct = 0
                    position = 'inside'

                strength_map = {'strong': 0.8, 'medium': 0.6, 'weak': 0.3}
                strength_score = strength_map.get(ob_strength, 0.3)

                valid_obs.append({
                    'timeframe': '5m',
                    'type': 'bearish',
                    'zone': {'high': ob_high, 'low': ob_low},
                    'strength_score': strength_score,
                    'distance': abs(distance_pct),
                    'position': position,
                    'is_near': abs(distance_pct) < 0.5,
                    'notes': f"bearish OB ({ob_strength}) at ${ob_low:.2f}-${ob_high:.2f}",
                    'quality': ob.get('quality', 'unknown')
                })

            # 找最近的OB
            closest_ob = ShortTermStrategy._find_closest_ob(
                valid_obs, current_price)

            # 检测流动性扫荡
            liquidity_sweep = ShortTermStrategy._detect_liquidity_sweep(
                market_data, valid_obs, current_price)

            # 🔥 新增：FVG识别（Fair Value Gaps）
            from src.smart_money_analyzer import FVGAnalyzer
            fvg_analyzer = FVGAnalyzer()

            # 识别15m FVG
            fvg_result_15m = fvg_analyzer.identify_fvg(klines_15m, '15m')
            bullish_fvgs_15m = fvg_result_15m.get('bullish_fvgs', [])
            bearish_fvgs_15m = fvg_result_15m.get('bearish_fvgs', [])

            # 识别5m FVG（辅助）
            bullish_fvgs_5m = []
            bearish_fvgs_5m = []
            if len(klines_5m) >= 10:
                fvg_result_5m = fvg_analyzer.identify_fvg(klines_5m, '5m')
                bullish_fvgs_5m = fvg_result_5m.get('bullish_fvgs', [])
                bearish_fvgs_5m = fvg_result_5m.get('bearish_fvgs', [])

            # 合并FVG并按grade分类
            all_fvgs = {
                'bullish': bullish_fvgs_15m + bullish_fvgs_5m,
                'bearish': bearish_fvgs_15m + bearish_fvgs_5m
            }

            # 统计S级FVG（最重要的）
            s_grade_bullish = [
    f for f in all_fvgs['bullish'] if f.get('grade') == 'S']
            s_grade_bearish = [
    f for f in all_fvgs['bearish'] if f.get('grade') == 'S']

            logger.info(
                f"📊 短线FVG识别: 15m({len(bullish_fvgs_15m)}多/{len(bearish_fvgs_15m)}空), 5m({len(bullish_fvgs_5m)}多/{len(bearish_fvgs_5m)}空), S级({len(s_grade_bullish)}多/{len(s_grade_bearish)}空)")

            # 🔥 新增：Premium/Discount Zones分析（15m）
            premium_discount = {}
            if len(klines_15m) >= 50:
                # 准备市场上下文（用于动态调整）
                market_context = {
                    'v_reversal': ShortTermStrategy.detect_v_reversal(market_data),
                    'trend': {
                        'is_strong_trend': False,  # 可以从market_data中提取
                        'direction': 0
                    }
                }
                premium_discount = ShortTermStrategy.calculate_premium_discount_zones(
                    klines_15m, lookback=50, market_context=market_context)
                logger.info(f"💰 Premium/Discount: {premium_discount['notes']}")
            else:
                premium_discount = {
                    'current_position': 0.5,
                    'in_premium': False,
                    'in_discount': False,
                    'zone_strength': 0,
                    'adjustment_type': 'insufficient_data',
                    'notes': '15m数据不足'
                }

            # 计算SMC置信度（结合Premium/Discount + FVG）
            smc_confidence = ShortTermStrategy._calculate_smc_confidence(
                valid_obs, liquidity_sweep, current_price)

            # FVG增强置信度：有S级FVG且方向一致，提高置信度
            if closest_ob:
                if closest_ob['type'] == 'bullish' and len(
                    s_grade_bullish) > 0:
                    smc_confidence = min(
    1.0, smc_confidence + 0.05)  # 看涨OB + 看涨FVG → +5%
                elif closest_ob['type'] == 'bearish' and len(s_grade_bearish) > 0:
                    smc_confidence = min(
    1.0, smc_confidence + 0.05)  # 看跌OB + 看跌FVG → +5%

            # Premium/Discount影响：在折扣区做多、溢价区做空，提高置信度
            if closest_ob:
                if closest_ob['type'] == 'bullish' and premium_discount.get(
                    'in_discount'):
                    smc_confidence = min(
    1.0, smc_confidence + 0.1)  # 看涨OB + 折扣区 → +10%
                elif closest_ob['type'] == 'bearish' and premium_discount.get('in_premium'):
                    smc_confidence = min(
    1.0, smc_confidence + 0.1)  # 看跌OB + 溢价区 → +10%

            # 生成说明
            notes = ShortTermStrategy._generate_smc_notes(
    valid_obs, liquidity_sweep, closest_ob, current_price)

            # 添加Premium/Discount信息到notes
            if premium_discount.get('zone_strength', 0) > 0.5:
                notes += f" | {premium_discount['notes']}"

            logger.info(
                f"🎯 第2层（15m SMC）: OB数量={len(valid_obs)}, FVG数量={len(all_fvgs['bullish'])}多/{len(all_fvgs['bearish'])}空, 扫荡={'是' if liquidity_sweep['detected'] else '否'}, 置信度={smc_confidence:.2f}")
        
            return {
                'order_blocks': valid_obs,
                'closest_ob': closest_ob,
                'liquidity_sweep': liquidity_sweep,

                # 🔥 新增：FVG数据
                'fvgs': all_fvgs,
                's_grade_fvgs': {
                    'bullish': s_grade_bullish,
                    'bearish': s_grade_bearish
                },

                # 🔥 新增：Premium/Discount数据
                'premium_discount': premium_discount,

                'ai_suggestion': {
                    'has_valid_setup': len(valid_obs) > 0 and (closest_ob is not None),
                    'best_ob': closest_ob,
                    'confidence': smc_confidence,
                    'notes': notes,
                    'fvg_count': len(all_fvgs['bullish']) + len(all_fvgs['bearish']),
                    's_grade_fvg_count': len(s_grade_bullish) + len(s_grade_bearish)
                }
            }

        except Exception as e:
            logger.error(f"❌ 第2层量化失败: {e}")
            import traceback
            logger.error(f"详细错误: {traceback.format_exc()}")
            return {
                'order_blocks': [],
                'closest_ob': None,
                'liquidity_sweep': {'detected': False, 'strength': 0},
                'fvgs': {'bullish': [], 'bearish': []},
                's_grade_fvgs': {'bullish': [], 'bearish': []},
                'premium_discount': {'current_position': 0.5, 'in_premium': False, 'in_discount': False, 'zone_strength': 0, 'notes': '分析失败'},
                'ai_suggestion': {
                    'has_valid_setup': False,
                    'best_ob': None,
                    'confidence': 0,
                    'notes': f'SMC分析失败: {str(e)}',
                    'fvg_count': 0,
                    's_grade_fvg_count': 0
                }
        }
    
    @staticmethod
    def _find_closest_ob(
    valid_obs: List[Dict],
     current_price: float) -> Optional[Dict]:
        """找到最近的OB"""
        if not valid_obs:
            return None

        # 按距离排序
        sorted_obs = sorted(valid_obs, key=lambda x: x['distance'])

        # 优先返回"inside"或"is_near"的OB
        for ob in sorted_obs:
            if ob['position'] == 'inside' or ob['is_near']:
                return ob

        # 否则返回最近的
        return sorted_obs[0] if sorted_obs else None

    @staticmethod
    def _detect_liquidity_sweep(
        market_data: Dict[str, Any], order_blocks: List[Dict], current_price: float) -> Dict[str, Any]:
        """
        检测流动性扫荡

        定义：价格快速突破OB边界 → 立即回撤 → 扫荡完成
        """
        try:
            multi_tf = market_data.get('multi_timeframe', {})
            klines_5m = multi_tf.get('5m', [])

            if len(klines_5m) < 5:
                return {
    'detected': False,
    'strength': 0,
    'type': None,
     'notes': '5m数据不足'}

            recent_5m = klines_5m[-5:]

            # 提取最低价和最高价
            lows = []
            highs = []
            for k in recent_5m:
                if isinstance(k, dict):
                    lows.append(float(k.get('low', 0)))
                    highs.append(float(k.get('high', 0)))
                elif isinstance(k, (list, tuple)) and len(k) > 3:
                    highs.append(float(k[2]))
                    lows.append(float(k[3]))

            if not lows or not highs:
                return {
    'detected': False,
    'strength': 0,
    'type': None,
     'notes': '无法提取价格'}

            lowest_low = min(lows)
            highest_high = max(highs)

            # 检查每个OB是否被扫荡
            for ob in order_blocks:
                if ob['type'] == 'bullish':
                    # 检查向下扫荡
                    ob_low = ob['zone']['low']
                    if lowest_low < ob_low * 0.998:  # 突破下沿0.2%
                        if current_price > ob_low:  # 价格已回到OB上方
                            sweep_depth = (ob_low - lowest_low) / ob_low
                            return {
                                'detected': True,
                                'strength': min(1.0, sweep_depth / 0.005),
                                'type': 'bullish_sweep',
                                'ob': ob,
                                'notes': f"✅ 看涨扫荡：插针${lowest_low:.2f}后回撤"
                            }

                elif ob['type'] == 'bearish':
                    # 检查向上扫荡
                    ob_high = ob['zone']['high']
                    if highest_high > ob_high * 1.002:  # 突破上沿0.2%
                        if current_price < ob_high:  # 价格已回到OB下方
                            sweep_depth = (highest_high - ob_high) / ob_high
                            return {
                                'detected': True,
                                'strength': min(1.0, sweep_depth / 0.005),
                                'type': 'bearish_sweep',
                                'ob': ob,
                                'notes': f"✅ 看跌扫荡：插针${highest_high:.2f}后回撤"
                            }

            return {
                'detected': False,
                'strength': 0,
                'type': None,
                'notes': '未检测到扫荡'
            }

        except Exception as e:
            logger.error(f"❌ 流动性扫荡检测失败: {e}")
            return {
                'detected': False,
                'strength': 0,
                'type': None,
                'notes': f'检测失败: {e}'
            }

    @staticmethod
    def _calculate_smc_confidence(
    valid_obs: List[Dict],
    liquidity_sweep: Dict,
     current_price: float) -> float:
        """计算SMC置信度（0-1）"""
        confidence = 0

        # 有有效OB
        if valid_obs:
            confidence += 0.3

            # 价格在OB内部或附近
            for ob in valid_obs:
                if ob['position'] == 'inside':
                    confidence += 0.3
                    break
                elif ob['is_near']:
                    confidence += 0.2
                    break

        # 检测到流动性扫荡
        if liquidity_sweep['detected']:
            confidence += 0.4 * liquidity_sweep['strength']

        return float(min(1.0, confidence))

    @staticmethod
    def _generate_smc_notes(
    valid_obs: List[Dict],
    liquidity_sweep: Dict,
    closest_ob: Optional[Dict],
     current_price: float) -> str:
        """生成SMC说明"""
        notes = []

        if not valid_obs:
            notes.append("❌ 无有效Order Block")
        else:
            notes.append(f"OB数量={len(valid_obs)}")

            if closest_ob:
                notes.append(
                    f"最近OB: {closest_ob['notes']}, 距离{closest_ob['distance']:.2f}%, 位置={closest_ob['position']}")

        # 流动性扫荡
        if liquidity_sweep['detected']:
            notes.append(liquidity_sweep['notes'])
        else:
            notes.append("⚪ 无扫荡")

        return " | ".join(notes)

    # ═══════════════════════════════════════════════════════════
    # 第3层：微观入场量化（5m）
    # ═══════════════════════════════════════════════════════════

    @staticmethod
    def quantify_entry_timing(market_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        第3层：量化5m入场时机

        🔥 新增：整合Price Action分析（Rayner Teo）
        - Pin Bar检测
        - Engulfing检测
        - 20MA回调分析

        返回：
        {
            'metrics': {...},
            'price_action': {...},  # 🔥 新增
            'ai_suggestion': {...}
        }
        """
        try:
            multi_tf = market_data.get('multi_timeframe', {})
            klines_5m = multi_tf.get('5m', [])
            klines_1h = multi_tf.get('1h', [])

            if len(klines_5m) < 3:
                return {
                    'metrics': {},
                    'ai_suggestion': {
                        'entry_quality': 0,
                        'confidence': 0,
                        'notes': '5m数据不足'
                    }
                }

            recent_3 = klines_5m[-3:]
            current = klines_5m[-1]

            # 提取价格
            def extract_ohlc(k):
                if isinstance(k, dict):
                    return {
                        'open': float(k.get('open', 0)),
                        'high': float(k.get('high', 0)),
                        'low': float(k.get('low', 0)),
                        'close': float(k.get('close', 0))
                    }
                elif isinstance(k, (list, tuple)) and len(k) > 4:
                    return {
                        'open': float(k[1]),
                        'high': float(k[2]),
                        'low': float(k[3]),
                        'close': float(k[4])
                    }
                return {'open': 0, 'high': 0, 'low': 0, 'close': 0}

            closes = [extract_ohlc(k)['close'] for k in recent_3]
            current_ohlc = extract_ohlc(current)

            if closes[0] == 0 or closes[-1] == 0:
                return {
                    'metrics': {},
                    'ai_suggestion': {'entry_quality': 0, 'confidence': 0, 'notes': '价格数据无效'}
                }

            # 量化指标
            metrics = {}

            # 1. 动量（3根K线）
            metrics['momentum_3candles'] = (closes[-1] - closes[0]) / closes[0]

            # 2. K线实体大小
            body_size = abs(current_ohlc['close'] - current_ohlc['open']) / \
                            current_ohlc['open'] if current_ohlc['open'] > 0 else 0
            metrics['body_size'] = body_size

            # 3. 影线比例
            range_size = current_ohlc['high'] - current_ohlc['low']
            if range_size > 0:
                upper_wick = (
                    current_ohlc['high'] - max(current_ohlc['open'], current_ohlc['close'])) / range_size
                lower_wick = (min(
                    current_ohlc['open'], current_ohlc['close']) - current_ohlc['low']) / range_size
            else:
                upper_wick = 0
                lower_wick = 0

            metrics['upper_wick_ratio'] = upper_wick
            metrics['lower_wick_ratio'] = lower_wick

            # 4. Delta
            delta = market_data.get('delta_analysis', {})
            metrics['delta_5m'] = delta.get('delta_5m', 0)

            # 5. 反转信号量化（简单）
            reversal_score = 0

            # 锤子线特征
            if lower_wick > 0.6 and body_size < 0.3 and current_ohlc['close'] > current_ohlc['open']:
                reversal_score += 0.7

            # 吞没特征
            if len(recent_3) >= 2:
                prev_ohlc = extract_ohlc(recent_3[-2])
                if body_size > 0.5:
                    if current_ohlc['close'] > current_ohlc['open'] and current_ohlc[
                        'close'] > prev_ohlc['close'] and current_ohlc['open'] < prev_ohlc['open']:
                        reversal_score += 0.8

            metrics['reversal_score'] = min(1.0, reversal_score)
            
            # 🔥 新增：Price Action综合分析（Rayner Teo + 图表策略）
            from src.price_action_analyzer import PriceActionAnalyzer
            
            # 获取当前价格
            price_data = market_data.get('price', {})
            current_price = float(price_data.get('current', 0)) if price_data else 0
            
            # 🔥 提前获取15m K线数据（避免变量冲突）
            klines_15m = multi_tf.get('15m', [])
            
            # 🔥 市场状态识别（图表策略核心）
            from src.market_state_reader import MarketStateReader
            market_state = {'state': 'unclear', 'background': '数据不足', 'strategy': '观望', 'bias': 'neutral'}
            if current_price > 0 and len(klines_1h) >= 24:
                try:
                    market_state = MarketStateReader.read_current_state(market_data)
                    logger.info(f"📖 市场状态: {market_state.get('background', '未知')} → {market_state.get('strategy', '观望')}")
                except Exception as e:
                    logger.warning(f"⚠️ 市场状态识别失败: {e}")
                    import traceback
                    logger.warning(traceback.format_exc())
            
            # 🔥 PA综合分析（改为5m周期，短波段需要更快响应）
            pa_analysis = {'pa_score': 0, 'pa_confidence_modifier': 0, 'summary': '未分析'}
            if len(klines_5m) >= 2 and len(klines_1h) >= 20 and current_price > 0:
                try:
                    pa_analysis = PriceActionAnalyzer.comprehensive_analysis(
                        klines_5m=klines_5m,  # 🔥 改为5m（30分钟-4小时持仓需要更快响应）
                        klines_1h=klines_1h,
                        current_price=current_price,
                        trend_direction=None
                    )
                    logger.info(f"🎯 PA分析(5m): {pa_analysis['summary']}")
                except Exception as e:
                    logger.warning(f"⚠️ PA分析失败: {e}")
            
            # 🔥 Wedge检测（图表策略高频使用）
            wedge_analysis = {'has_wedge': False, 'score_boost': 0}
            k_annotations = {'recent_high': None, 'recent_low': None, 'summary': '数据不足'}
            
            if len(klines_15m) >= 15:
                try:
                    wedge_analysis = PriceActionAnalyzer.detect_wedge(klines_15m)
                    if wedge_analysis['has_wedge']:
                        logger.info(f"📐 Wedge: {wedge_analysis['notes']}")
                except Exception as e:
                    logger.warning(f"⚠️ Wedge检测失败: {e}")
                
                # 🔥 K线编号（图表策略精确止损）
                try:
                    k_annotations = ShortTermStrategy.annotate_key_candles(klines_15m, '15m')
                    if k_annotations['summary'] != '数据不足':
                        logger.info(f"📍 K线标注: {k_annotations['summary']}")
                except Exception as e:
                    logger.warning(f"⚠️ K线标注失败: {e}")
            
            # 🔥 20MA回调分析（改为5m，更快响应）
            ma20_analysis = {'is_pullback': False, 'score_boost': 0}
            if len(klines_5m) >= 20 and current_price > 0:
                try:
                    ma20_analysis = PriceActionAnalyzer.analyze_20ma_pullback(
                        klines_5m, current_price, '5m')  # 🔥 改为5m
                    if ma20_analysis['is_pullback']:
                        logger.info(f"📊 20MA回调(5m): {ma20_analysis['notes']}")
                except Exception as e:
                    logger.warning(f"⚠️ 20MA分析失败: {e}")

            # 计算入场质量（整合PA + Wedge）
            entry_quality = ShortTermStrategy._calculate_entry_quality(metrics)
            
            # 🔥 PA加成
            entry_quality = min(1.0, max(0.0, entry_quality + pa_analysis['pa_confidence_modifier']))
            
            # 🔥 Wedge加成（图表策略核心）
            if wedge_analysis.get('has_wedge') and wedge_analysis.get('breakout'):
                wedge_boost = wedge_analysis['score_boost'] / 200.0  # 30分=+0.15
                entry_quality = min(1.0, entry_quality + wedge_boost)

            # 生成说明（简洁化）
            notes = ShortTermStrategy._generate_entry_notes(metrics)
            
            # PA和Wedge信息
            pa_notes = []
            if pa_analysis.get('summary') and pa_analysis['summary'] not in ['未分析', '无Price Action信号']:
                pa_notes.append(pa_analysis['summary'])
            if wedge_analysis.get('has_wedge') and wedge_analysis.get('breakout'):
                pa_notes.append(f"{wedge_analysis['notes']}(+{wedge_analysis['score_boost']}分)")
            if ma20_analysis.get('is_pullback'):
                pa_notes.append(f"20MA回调(+{ma20_analysis['score_boost']}分)")
            
            if pa_notes:
                notes += " | " + " | ".join(pa_notes)

            logger.info(
                f"⏱️ 第3层（5m入场）: 质量={entry_quality:.2f}, Delta={metrics['delta_5m']:.0f}, PA(5m)={pa_analysis['pa_confidence_modifier']:+.2f}, Wedge={wedge_analysis['score_boost']}")
        
            return {
                'metrics': metrics,
                'market_state': market_state,  # 🔥 市场状态
                'price_action': pa_analysis,   # PA分析
                'wedge': wedge_analysis,       # 🔥 Wedge分析
                'k_annotations': k_annotations,  # 🔥 K线编号
                'ma20_pullback': ma20_analysis,
                'ai_suggestion': {
                    'entry_quality': entry_quality,
                    'confidence': entry_quality,
                    'notes': notes
                }
            }

        except Exception as e:
            logger.error(f"❌ 第3层量化失败: {e}")
            return {
                'metrics': {},
                'ai_suggestion': {'entry_quality': 0, 'confidence': 0, 'notes': f'分析失败: {e}'}
            }

    # ═══════════════════════════════════════════════════════════
    # 关键价位识别（新增）
    # ═══════════════════════════════════════════════════════════
    
    @staticmethod
    def identify_key_levels(market_data: Dict[str, Any], lookback: int = 120) -> Dict[str, Any]:
        """
        识别关键支撑/阻力位
        
        方法：
        1. 前期密集成交区（Volume Profile）
        2. 重要整数关口
        3. 历史多次触及的价位
        4. 前期高低点
        
        Args:
            market_data: 市场数据
            lookback: 回看K线数（默认120根1h）
        
        Returns:
            {
                'support_levels': [{'price': float, 'strength': 0-100, 'type': str}],
                'resistance_levels': [{'price': float, 'strength': 0-100, 'type': str}],
                'nearest_support': float,
                'nearest_resistance': float,
                'current_position': str,  # 'near_support', 'near_resistance', 'neutral'
                'notes': str
            }
        """
        try:
            multi_tf = market_data.get('multi_timeframe', {})
            klines_1h = multi_tf.get('1h', [])
            current_price = float(market_data.get('price', {}).get('current', 0))
            
            if len(klines_1h) < 20 or current_price == 0:
                return {
                    'support_levels': [],
                    'resistance_levels': [],
                    'nearest_support': 0,
                    'nearest_resistance': 0,
                    'current_position': 'neutral',
                    'notes': '数据不足'
                }
            
            # 限制回看长度
            klines = klines_1h[-lookback:] if len(klines_1h) > lookback else klines_1h
            
            support_levels = []
            resistance_levels = []
            
            # 1. 提取价格和成交量数据
            price_volume_data = []
            for k in klines:
                if isinstance(k, dict):
                    price_volume_data.append({
                        'high': float(k.get('high', 0)),
                        'low': float(k.get('low', 0)),
                        'close': float(k.get('close', 0)),
                        'volume': float(k.get('volume', 0))
                    })
                elif isinstance(k, (list, tuple)) and len(k) > 5:
                    price_volume_data.append({
                        'high': float(k[2]),
                        'low': float(k[3]),
                        'close': float(k[4]),
                        'volume': float(k[5])
                    })
            
            if not price_volume_data:
                return {
                    'support_levels': [],
                    'resistance_levels': [],
                    'nearest_support': 0,
                    'nearest_resistance': 0,
                    'current_position': 'neutral',
                    'notes': '无法提取数据'
                }
            
            # 2. 识别密集成交区（简化的Volume Profile）
            price_bins = {}
            bin_size = current_price * 0.002  # 0.2%的价格区间
            
            for data in price_volume_data:
                # 将价格分配到对应的bin
                avg_price = (data['high'] + data['low']) / 2
                bin_price = round(avg_price / bin_size) * bin_size
                
                if bin_price not in price_bins:
                    price_bins[bin_price] = {
                        'volume': 0,
                        'touches': 0
                    }
                
                price_bins[bin_price]['volume'] += data['volume']
                price_bins[bin_price]['touches'] += 1
            
            # 找出高成交量区域
            sorted_bins = sorted(price_bins.items(), key=lambda x: x[1]['volume'], reverse=True)
            top_volume_levels = sorted_bins[:5]  # 前5个高成交量区
            
            # 3. 识别历史高低点
            swing_highs = []
            swing_lows = []
            
            for i in range(2, len(price_volume_data) - 2):
                # Swing High
                if (price_volume_data[i]['high'] > price_volume_data[i-1]['high'] and
                    price_volume_data[i]['high'] > price_volume_data[i-2]['high'] and
                    price_volume_data[i]['high'] > price_volume_data[i+1]['high'] and
                    price_volume_data[i]['high'] > price_volume_data[i+2]['high']):
                    swing_highs.append(price_volume_data[i]['high'])
                
                # Swing Low
                if (price_volume_data[i]['low'] < price_volume_data[i-1]['low'] and
                    price_volume_data[i]['low'] < price_volume_data[i-2]['low'] and
                    price_volume_data[i]['low'] < price_volume_data[i+1]['low'] and
                    price_volume_data[i]['low'] < price_volume_data[i+2]['low']):
                    swing_lows.append(price_volume_data[i]['low'])
            
            # 4. 整数关口
            round_numbers = []
            if current_price > 1000:
                # 大数值，100的整数倍
                base = 100
            elif current_price > 100:
                # 中等数值，10的整数倍
                base = 10
            elif current_price > 10:
                # 小数值，1的整数倍
                base = 1
            else:
                # 极小数值，0.1的整数倍
                base = 0.1
            
            # 生成附近的整数关口
            start = int((current_price * 0.95) / base) * base
            end = int((current_price * 1.05) / base) * base + base
            level = start
            while level <= end:
                round_numbers.append(level)
                level += base
            
            # 5. 整合所有价位并分类
            all_levels = []
            
            # 添加密集成交区
            for price, data in top_volume_levels:
                strength = min(100, data['touches'] * 10 + 20)  # 基础20分 + 触及次数
                all_levels.append({
                    'price': price,
                    'strength': strength,
                    'type': 'volume_cluster'
                })
            
            # 添加摆动高低点
            for high in swing_highs[-3:]:  # 最近3个高点
                all_levels.append({
                    'price': high,
                    'strength': 60,
                    'type': 'swing_high'
                })
            
            for low in swing_lows[-3:]:  # 最近3个低点
                all_levels.append({
                    'price': low,
                    'strength': 60,
                    'type': 'swing_low'
                })
            
            # 添加整数关口
            for level in round_numbers:
                all_levels.append({
                    'price': level,
                    'strength': 40,
                    'type': 'round_number'
                })
            
            # 去重和合并相近的价位
            merged_levels = []
            tolerance = current_price * 0.003  # 0.3%容差
            
            for level in all_levels:
                merged = False
                for existing in merged_levels:
                    if abs(level['price'] - existing['price']) < tolerance:
                        # 合并，取更高的强度
                        existing['strength'] = max(existing['strength'], level['strength'])
                        if level['type'] not in existing['type']:
                            existing['type'] += f"+{level['type']}"
                        merged = True
                        break
                
                if not merged:
                    merged_levels.append(level)
            
            # 分类为支撑和阻力
            for level in merged_levels:
                if level['price'] < current_price:
                    support_levels.append(level)
                else:
                    resistance_levels.append(level)
            
            # 排序
            support_levels.sort(key=lambda x: x['price'], reverse=True)  # 从高到低
            resistance_levels.sort(key=lambda x: x['price'])  # 从低到高
            
            # 找最近的支撑和阻力
            nearest_support = support_levels[0]['price'] if support_levels else 0
            nearest_resistance = resistance_levels[0]['price'] if resistance_levels else 0
            
            # 判断当前位置
            if nearest_support and (current_price - nearest_support) / current_price < 0.01:
                current_position = 'near_support'
            elif nearest_resistance and (nearest_resistance - current_price) / current_price < 0.01:
                current_position = 'near_resistance'
            else:
                current_position = 'neutral'
            
            # 生成说明
            notes_parts = []
            if nearest_support:
                notes_parts.append(f"最近支撑${nearest_support:.2f}")
            if nearest_resistance:
                notes_parts.append(f"最近阻力${nearest_resistance:.2f}")
            notes_parts.append(f"位置:{current_position}")
            
            return {
                'support_levels': support_levels[:5],  # 最多返回5个
                'resistance_levels': resistance_levels[:5],
                'nearest_support': nearest_support,
                'nearest_resistance': nearest_resistance,
                'current_position': current_position,
                'notes': ' | '.join(notes_parts)
            }
            
        except Exception as e:
            logger.error(f"❌ 关键价位识别失败: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return {
                'support_levels': [],
                'resistance_levels': [],
                'nearest_support': 0,
                'nearest_resistance': 0,
                'current_position': 'neutral',
                'notes': f'识别失败: {e}'
            }
    
    # ═══════════════════════════════════════════════════════════
    # 反弹质量评估（新增）
    # ═══════════════════════════════════════════════════════════
    
    @staticmethod
    def evaluate_bounce_quality(market_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        评估反弹/回调的质量
        
        评估维度：
        1. 反弹速度（每根K线平均涨幅）
        2. 回调深度（最大回调%）
        3. 连续同向K线数量
        4. 成交量变化
        5. 是否突破前高/前低
        
        Returns:
            {
                'is_bouncing': bool,  # 是否在反弹
                'bounce_type': 'strong' / 'normal' / 'weak' / None,
                'speed': float,  # 平均每根K线涨跌幅
                'consistency': float,  # 连续性（0-1）
                'max_pullback': float,  # 最大回调
                'volume_trend': 'increasing' / 'decreasing' / 'stable',
                'breakout': bool,  # 是否突破前高
                'quality_score': 0-100,
                'can_chase': bool,  # 是否可以追单
                'notes': str
            }
        """
        try:
            multi_tf = market_data.get('multi_timeframe', {})
            klines_15m = multi_tf.get('15m', [])
            klines_5m = multi_tf.get('5m', [])
            
            if len(klines_15m) < 10:
                return {
                    'is_bouncing': False,
                    'bounce_type': None,
                    'quality_score': 0,
                    'can_chase': False,
                    'notes': '数据不足'
                }
            
            # 使用15分钟数据评估中期反弹
            recent_15m = klines_15m[-10:]
            
            # 提取数据
            closes = []
            volumes = []
            highs = []
            lows = []
            
            for k in recent_15m:
                if isinstance(k, dict):
                    closes.append(float(k.get('close', 0)))
                    volumes.append(float(k.get('volume', 0)))
                    highs.append(float(k.get('high', 0)))
                    lows.append(float(k.get('low', 0)))
                elif isinstance(k, (list, tuple)) and len(k) > 5:
                    closes.append(float(k[4]))
                    volumes.append(float(k[5]))
                    highs.append(float(k[2]))
                    lows.append(float(k[3]))
            
            if not closes or closes[0] == 0:
                return {
                    'is_bouncing': False,
                    'bounce_type': None,
                    'quality_score': 0,
                    'can_chase': False,
                    'notes': '价格数据无效'
                }
            
            # 1. 判断是否在反弹
            total_change = (closes[-1] - closes[0]) / closes[0]
            is_bouncing = total_change > 0.005  # >0.5%算反弹
            is_falling = total_change < -0.005  # <-0.5%算回调
            
            if not is_bouncing and not is_falling:
                return {
                    'is_bouncing': False,
                    'bounce_type': 'sideways',
                    'quality_score': 0,
                    'can_chase': False,
                    'notes': '横盘整理'
                }
            
            # 2. 计算反弹速度
            num_candles = len(closes) - 1
            avg_speed = total_change / num_candles if num_candles > 0 else 0
            
            # 3. 计算连续性（同向K线占比）
            same_direction = 0
            for i in range(1, len(closes)):
                if is_bouncing and closes[i] > closes[i-1]:
                    same_direction += 1
                elif is_falling and closes[i] < closes[i-1]:
                    same_direction += 1
            
            consistency = same_direction / num_candles if num_candles > 0 else 0
            
            # 4. 计算最大回调（对于反弹）或最大反弹（对于回调）
            if is_bouncing:
                peak = closes[0]
                max_pullback = 0
                for close in closes[1:]:
                    peak = max(peak, close)
                    pullback = (peak - close) / peak
                    max_pullback = max(max_pullback, pullback)
            else:
                trough = closes[0]
                max_bounce = 0
                for close in closes[1:]:
                    trough = min(trough, close)
                    bounce = (close - trough) / trough
                    max_bounce = max(max_bounce, bounce)
                max_pullback = max_bounce
            
            # 5. 成交量趋势
            vol_changes = []
            for i in range(1, len(volumes)):
                if volumes[i-1] > 0:
                    vol_changes.append((volumes[i] - volumes[i-1]) / volumes[i-1])
            
            avg_vol_change = np.mean(vol_changes) if vol_changes else 0
            if avg_vol_change > 0.1:
                volume_trend = 'increasing'
            elif avg_vol_change < -0.1:
                volume_trend = 'decreasing'
            else:
                volume_trend = 'stable'
            
            # 6. 是否突破前高/前低
            if len(klines_15m) > 20:
                prev_highs = []
                prev_lows = []
                for k in klines_15m[-20:-10]:  # 前10根
                    if isinstance(k, dict):
                        prev_highs.append(float(k.get('high', 0)))
                        prev_lows.append(float(k.get('low', 0)))
                    elif isinstance(k, (list, tuple)) and len(k) > 3:
                        prev_highs.append(float(k[2]))
                        prev_lows.append(float(k[3]))
                
                if prev_highs and prev_lows:
                    prev_high = max(prev_highs)
                    prev_low = min(prev_lows)
                    current_high = max(highs)
                    current_low = min(lows)
                    
                    breakout_up = current_high > prev_high * 1.002  # 突破0.2%
                    breakdown_down = current_low < prev_low * 0.998
                    breakout = breakout_up if is_bouncing else breakdown_down
                else:
                    breakout = False
            else:
                breakout = False
            
            # 7. 计算质量分数
            quality_score = 0
            
            if is_bouncing:
                # 反弹质量评分
                quality_score += min(30, abs(avg_speed) * 3000)  # 速度贡献（最高30分）
                quality_score += consistency * 30  # 连续性贡献（最高30分）
                quality_score += max(0, (0.01 - max_pullback) * 2000)  # 回调越小越好（最高20分）
                if volume_trend == 'increasing':
                    quality_score += 10  # 放量加分
                if breakout:
                    quality_score += 10  # 突破加分
            else:
                # 回调质量评分（逻辑相反）
                quality_score += min(30, abs(avg_speed) * 3000)
                quality_score += consistency * 30
                quality_score += max(0, (0.01 - max_pullback) * 2000)
                if volume_trend == 'decreasing':
                    quality_score += 10  # 缩量回调是好的
                if breakout:
                    quality_score += 10
            
            quality_score = int(min(100, quality_score))
            
            # 8. 判断反弹类型
            if quality_score >= 70:
                bounce_type = 'strong'
            elif quality_score >= 40:
                bounce_type = 'normal'
            else:
                bounce_type = 'weak'
            
            # 9. 是否可以追单
            can_chase = (
                quality_score >= 60 and
                consistency >= 0.6 and
                max_pullback < 0.01 and
                (volume_trend == 'increasing' if is_bouncing else True)
            )
            
            # 10. 生成说明
            action = "反弹" if is_bouncing else "回调"
            notes = f"{bounce_type}{action}：速度{avg_speed:.3f}/根，连续性{consistency:.1%}，最大回撤{max_pullback:.1%}"
            if breakout:
                notes += "，已突破前高" if is_bouncing else "，已跌破前低"
            
            return {
                'is_bouncing': is_bouncing,
                'bounce_type': bounce_type,
                'speed': avg_speed,
                'consistency': consistency,
                'max_pullback': max_pullback,
                'volume_trend': volume_trend,
                'breakout': breakout,
                'quality_score': quality_score,
                'can_chase': can_chase,
                'total_change': total_change,
                'notes': notes
            }
            
        except Exception as e:
            logger.error(f"❌ 反弹质量评估失败: {e}")
            return {
                'is_bouncing': False,
                'bounce_type': None,
                'quality_score': 0,
                'can_chase': False,
                'notes': f'评估失败: {e}'
            }
    
    # ═══════════════════════════════════════════════════════════
    # Premium/Discount Zones（溢价/折扣区域）
    # ═══════════════════════════════════════════════════════════

    @staticmethod
    def calculate_premium_discount_zones(
        klines: List, lookback: int = 50, market_context: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        计算Premium/Discount区域（动态版本）
        
        核心概念（来自Smart Money）：
        - 机构只在折扣区买入（0-50%）
        - 机构只在溢价区卖出（50-100%）
        - 50%是平衡点（Equilibrium）
        
        🔥 动态调整：
        - V型反转后：使用新的区间（反转低点到当前高点）
        - 强趋势中：使用趋势区间（最近的推动波）
        - 震荡市场：使用传统区间（完整的lookback）
        
        Args:
            klines: K线数据
            lookback: 回看周期（默认50根）
            market_context: 市场上下文信息（包含V型反转、趋势等）
        
        Returns:
            {
                'range_high': 区间高点,
                'range_low': 区间低点,
                'equilibrium': 平衡点（50%）,
                'current_position': 当前价格在区间的位置（0-1）,
                'in_premium': 是否在溢价区（>50%）,
                'in_discount': 是否在折扣区（<50%）,
                'zone_strength': 区域强度（0-1），越接近极端越强,
                'adjustment_type': 区间调整类型,
                'notes': 说明
            }
        """
        try:
            if len(klines) < lookback:
                lookback = len(klines)

            if lookback < 10:
                return {
                    'range_high': 0, 'range_low': 0, 'equilibrium': 0,
                    'current_position': 0.5, 'in_premium': False, 'in_discount': False,
                    'zone_strength': 0, 'notes': 'K线不足'
                }

            # 提取收盘价
            def get_close(k):
                if isinstance(k, dict):
                    return float(k.get('close', 0))
                elif isinstance(k, (list, tuple)) and len(k) > 4:
                    return float(k[4])
                return 0

            closes = [get_close(k) for k in klines[-lookback:]]
            closes = [c for c in closes if c > 0]
            
            if not closes:
                return {
                    'range_high': 0, 'range_low': 0, 'equilibrium': 0,
                    'current_position': 0.5, 'in_premium': False, 'in_discount': False,
                    'zone_strength': 0, 'notes': '价格数据无效'
                }
            
            current_price = closes[-1]
            adjustment_type = 'traditional'
            
            # 🔥 增强的动态区间调整逻辑
            reference_points = []
            
            if market_context:
                # 1. V型反转调整（优先级最高）
                v_reversal = market_context.get('v_reversal', {})
                if v_reversal.get('detected', False):
                    v_age = v_reversal.get('v_age_hours', 0)
                    v_strength = v_reversal.get('v_strength', 'weak')
                    
                    if v_reversal.get('type') == 'bullish_v':
                        # V型底部反转：使用反转低点到当前的区间
                        v_bottom = v_reversal.get('bottom_price', min(closes))
                        range_low = v_bottom
                        
                        # 根据V型年龄和强度动态调整高点
                        if v_age < 3 and v_strength in ['strong', 'medium']:
                            # 新鲜且强势的V型，使用激进的高点
                            range_high = current_price * 1.02  # 当前价格上方2%
                        else:
                            # 找V型后的实际高点
                            v_window_start = max(0, len(closes) - int(v_age * 4))  # 15分钟K线
                            range_high = max(closes[v_window_start:])
                        
                        adjustment_type = f'v_reversal_bullish_{v_strength}'
                        reference_points.append({
                            'type': 'v_bottom',
                            'price': v_bottom,
                            'strength': 1.0,
                            'description': f'V型底({v_strength})'
                        })
                        
                    elif v_reversal.get('type') == 'bearish_v':
                        # 倒V型顶部反转
                        v_top = v_reversal.get('top_price', max(closes))
                        range_high = v_top
                        
                        if v_age < 3 and v_strength in ['strong', 'medium']:
                            range_low = current_price * 0.98
                        else:
                            v_window_start = max(0, len(closes) - int(v_age * 4))
                            range_low = min(closes[v_window_start:])
                            
                        adjustment_type = f'v_reversal_bearish_{v_strength}'
                        reference_points.append({
                            'type': 'v_top',
                            'price': v_top,
                            'strength': 1.0,
                            'description': f'V型顶({v_strength})'
                        })
                
                # 2. 关键支撑阻力识别
                key_levels = market_context.get('key_levels', [])
                if key_levels and not v_reversal.get('detected'):
                    # 如果没有V型，使用关键支撑阻力作为参考
                    support_levels = [lvl for lvl in key_levels if lvl['type'] == 'support']
                    resistance_levels = [lvl for lvl in key_levels if lvl['type'] == 'resistance']
                    
                    if support_levels and resistance_levels:
                        # 使用最近的支撑和阻力
                        nearest_support = min(support_levels, 
                                            key=lambda x: abs(current_price - x['price']))
                        nearest_resistance = min(resistance_levels, 
                                               key=lambda x: abs(current_price - x['price']))
                        
                        if nearest_support['price'] < current_price < nearest_resistance['price']:
                            range_low = nearest_support['price']
                            range_high = nearest_resistance['price']
                            adjustment_type = 'key_levels'
                            reference_points.extend([nearest_support, nearest_resistance])
                
                # 3. 突破点调整
                if adjustment_type == 'traditional':
                    breakout_info = market_context.get('breakout', {})
                    if breakout_info.get('detected'):
                        if breakout_info.get('direction') == 'up':
                            # 向上突破：原阻力变支撑
                            breakout_level = breakout_info.get('level', 0)
                            if breakout_level > 0:
                                range_low = breakout_level * 0.995  # 略低于突破点
                                range_high = current_price * 1.01
                                adjustment_type = 'breakout_up'
                                reference_points.append({
                                    'type': 'breakout_support',
                                    'price': breakout_level,
                                    'strength': 0.8,
                                    'description': '突破点支撑'
                                })
                        elif breakout_info.get('direction') == 'down':
                            # 向下突破：原支撑变阻力
                            breakout_level = breakout_info.get('level', 0)
                            if breakout_level > 0:
                                range_high = breakout_level * 1.005
                                range_low = current_price * 0.99
                                adjustment_type = 'breakout_down'
                                reference_points.append({
                                    'type': 'breakout_resistance',
                                    'price': breakout_level,
                                    'strength': 0.8,
                                    'description': '突破点阻力'
                                })
                
                # 4. 动量驱动调整（最后的备选方案）
                if adjustment_type == 'traditional':
                    # 计算短期动量
                    if len(closes) >= 10:
                        momentum_10 = (closes[-1] - closes[-10]) / closes[-10]
                        
                        if abs(momentum_10) > 0.03:  # 3%以上的动量
                            if momentum_10 > 0:
                                # 强势上涨：使用动态上升区间
                                swing_low_idx = None
                                for i in range(len(closes) - 1, max(len(closes) - 20, 0), -1):
                                    if i > 0 and closes[i] < closes[i-1] and closes[i] < closes[i+1]:
                                        swing_low_idx = i
                                        break
                                
                                if swing_low_idx:
                                    range_low = closes[swing_low_idx]
                                    range_high = current_price
                                    adjustment_type = 'momentum_up'
                            else:
                                # 强势下跌：使用动态下降区间
                                swing_high_idx = None
                                for i in range(len(closes) - 1, max(len(closes) - 20, 0), -1):
                                    if i > 0 and closes[i] > closes[i-1] and closes[i] > closes[i+1]:
                                        swing_high_idx = i
                                        break
                                
                                if swing_high_idx:
                                    range_high = closes[swing_high_idx]
                                    range_low = current_price
                                    adjustment_type = 'momentum_down'
            
            # 如果没有特殊调整，使用传统方法
            if adjustment_type == 'traditional':
                range_high_raw = max(closes)
                range_low_raw = min(closes)
                
                # 🔥🔥🔥 新增：突破检测和区间重置
                if range_high_raw > range_low_raw:
                    position_raw = (current_price - range_low_raw) / (range_high_raw - range_low_raw)
                    
                    # 🚀 向上突破检测（超过102%）
                    if position_raw > 1.02:
                        logger.warning(f"🚀 检测到向上突破：位置{position_raw*100:.0f}%，重新定义区间")
                        
                        # 策略1：找最近的Swing Low作为新支撑
                        swing_low_idx = None
                        for i in range(len(closes) - 2, max(len(closes) - 30, 0), -1):
                            # 寻找摆动低点（前后都更高）
                            if i > 0 and i < len(closes) - 1:
                                if closes[i] < closes[i-1] and closes[i] < closes[i+1]:
                                    # 找到一个低点，检查它是否显著（与当前价差>2%）
                                    if (current_price - closes[i]) / current_price > 0.02:
                                        swing_low_idx = i
                                        break
                        
                        if swing_low_idx:
                            range_low = closes[swing_low_idx]
                            range_high = current_price * 1.01  # 当前价格上方1%
                            adjustment_type = 'breakout_up_swing'
                            logger.info(f"📊 新区间：${range_low:.2f}-${range_high:.2f}（突破后重置，找到Swing Low）")
                        else:
                            # 没找到显著swing low，使用原阻力作为新支撑
                            range_low = range_high_raw * 0.98
                            range_high = current_price * 1.01
                            adjustment_type = 'breakout_up_resistance_flip'
                            logger.info(f"📊 新区间：${range_low:.2f}-${range_high:.2f}（阻力翻转支撑）")
                    
                    # 📉 向下突破检测（低于-2%）
                    elif position_raw < -0.02:
                        logger.warning(f"📉 检测到向下突破：位置{position_raw*100:.0f}%，重新定义区间")
                        
                        # 策略：找最近的Swing High作为新阻力
                        swing_high_idx = None
                        for i in range(len(closes) - 2, max(len(closes) - 30, 0), -1):
                            if i > 0 and i < len(closes) - 1:
                                if closes[i] > closes[i-1] and closes[i] > closes[i+1]:
                                    if (closes[i] - current_price) / closes[i] > 0.02:
                                        swing_high_idx = i
                                        break
                        
                        if swing_high_idx:
                            range_high = closes[swing_high_idx]
                            range_low = current_price * 0.99
                            adjustment_type = 'breakout_down_swing'
                            logger.info(f"📊 新区间：${range_low:.2f}-${range_high:.2f}（突破后重置，找到Swing High）")
                        else:
                            range_high = range_low_raw * 1.02
                            range_low = current_price * 0.99
                            adjustment_type = 'breakout_down_support_flip'
                            logger.info(f"📊 新区间：${range_low:.2f}-${range_high:.2f}（支撑翻转阻力）")
                    
                    else:
                        # 正常范围内，使用原区间
                        range_high = range_high_raw
                        range_low = range_low_raw
                else:
                    range_high = range_high_raw
                    range_low = range_low_raw
            
            equilibrium = (range_high + range_low) / 2

            # 计算当前位置（0-1）
            if range_high == range_low:
                position = 0.5
                is_valid = False
            else:
                position = (current_price - range_low) / (range_high - range_low)
                # 🔥 新增：区间有效性判断（允许5%的溢出）
                is_valid = -0.05 < position < 1.05

            # 🔥 新增：突破检测标志
            breakout_detected = position > 1.02 or position < -0.02
            if breakout_detected:
                breakout_direction = 'up' if position > 1.02 else 'down'
            else:
                breakout_direction = None

            # 区域强度：越接近极端（0或1）越强
            zone_strength = abs(position - 0.5) * 2  # 0-1

            # 判断区域
            in_premium = position > 0.5
            in_discount = position < 0.5

            # 生成说明（Premium/Discount基于Swing High/Low，非RSI）
            if position > 0.75:
                zone_desc = f"深度溢价区(P/D位置{position*100:.1f}%)，适合卖出"
            elif position > 0.5:
                zone_desc = f"溢价区(P/D位置{position*100:.1f}%)，偏向卖出"
            elif position > 0.25:
                zone_desc = f"折扣区(P/D位置{position*100:.1f}%)，偏向买入"
            else:
                zone_desc = f"深度折扣区(P/D位置{position*100:.1f}%)，适合买入"
            
            # 添加调整类型说明
            if adjustment_type != 'traditional':
                zone_desc += f" (动态调整: {adjustment_type})"
            
            # 添加有效性警告
            if not is_valid:
                zone_desc += " ⚠️区间可能失效"
            
            return {
                'range_high': range_high,
                'range_low': range_low,
                'equilibrium': equilibrium,
                'current_position': position,
                'in_premium': in_premium,
                'in_discount': in_discount,
                'zone_strength': zone_strength,
                'adjustment_type': adjustment_type,
                'notes': zone_desc,
                'is_valid': is_valid,  # 🔥 新增
                'breakout_detected': breakout_detected,  # 🔥 新增
                'breakout_direction': breakout_direction  # 🔥 新增
            }
        
        except Exception as e:
            logger.error(f"❌ Premium/Discount计算失败: {e}")
            return {
                'range_high': 0, 'range_low': 0, 'equilibrium': 0,
                'current_position': 0.5, 'in_premium': False, 'in_discount': False,
                'zone_strength': 0, 'adjustment_type': 'error',
                'notes': f'计算失败: {e}'
            }
    
    
    # ═══════════════════════════════════════════════════════════
    # Pivot Points（枢轴点）
    # ═══════════════════════════════════════════════════════════
    
    @staticmethod
    def calculate_pivot_points(high: float, low: float, close: float) -> Dict[str, float]:
        """
        计算标准枢轴点
        
        公式：
        P = (H + L + C) / 3
        R1 = 2P - L
        S1 = 2P - H
        R2 = P + (H - L)
        S2 = P - (H - L)
        
        Args:
            high: 周期高点
            low: 周期低点
            close: 周期收盘价
        
        Returns:
            {'P': 枢轴点, 'R1': 阻力1, 'S1': 支撑1, 'R2': 阻力2, 'S2': 支撑2}
        """
        P = (high + low + close) / 3
        R1 = 2 * P - low
        S1 = 2 * P - high
        R2 = P + (high - low)
        S2 = P - (high - low)
        
        return {
            'P': P,
            'R1': R1,
            'S1': S1,
            'R2': R2,
            'S2': S2
        }
    
    
    @staticmethod
    def analyze_pivot_trend(klines_1h: List, current_price: float) -> Dict[str, Any]:
        """
        分析枢轴点趋势（基于1h K线）
        
        规则：
        - 如果P点和S1连续上升 → 上升趋势 → 价格回到P点时做多
        - 如果P点和R1连续下降 → 下降趋势 → 价格回到P点时做空
        
        Args:
            klines_1h: 1小时K线（至少48根）
            current_price: 当前价格
        
        Returns:
            {
                'trend': 'uptrend'/'downtrend'/'sideways',
                'signal': 'long'/'short'/'neutral',
                'today_pivot': {...},
                'yesterday_pivot': {...},
                'distance_to_P': 距P点距离（%）,
                'near_P': 是否接近P点（<0.5%）,
                'notes': 说明
            }
        """
        try:
            if len(klines_1h) < 48:
                return {
                    'trend': 'unknown',
                    'signal': 'neutral',
                    'today_pivot': {},
                    'yesterday_pivot': {},
                    'distance_to_P': 0,
                    'near_P': False,
                    'notes': '1h K线不足（需48根）'
                }
            
            # 提取OHLC
            def extract_ohlc(k):
                if isinstance(k, dict):
                    return {
                        'high': float(k.get('high', 0)),
                        'low': float(k.get('low', 0)),
                        'close': float(k.get('close', 0))
                    }
                elif isinstance(k, (list, tuple)) and len(k) > 4:
                    return {
                        'high': float(k[2]),
                        'low': float(k[3]),
                        'close': float(k[4])
                    }
                return {'high': 0, 'low': 0, 'close': 0}
            
            # 今日（最近24h）
            today_klines = klines_1h[-24:]
            today_data = [extract_ohlc(k) for k in today_klines]
            today_high = max([d['high'] for d in today_data])
            today_low = min([d['low'] for d in today_data])
            today_close = today_data[-1]['close']
            
            today_pivot = ShortTermStrategy.calculate_pivot_points(today_high, today_low, today_close)
            
            # 昨日（前24h）
            yesterday_klines = klines_1h[-48:-24]
            yesterday_data = [extract_ohlc(k) for k in yesterday_klines]
            yesterday_high = max([d['high'] for d in yesterday_data])
            yesterday_low = min([d['low'] for d in yesterday_data])
            yesterday_close = yesterday_data[-1]['close']
            
            yesterday_pivot = ShortTermStrategy.calculate_pivot_points(yesterday_high, yesterday_low, yesterday_close)
            
            # 判断趋势
            P_rising = today_pivot['P'] > yesterday_pivot['P']
            S1_rising = today_pivot['S1'] > yesterday_pivot['S1']
            R1_falling = today_pivot['R1'] < yesterday_pivot['R1']
            
            if P_rising and S1_rising:
                trend = 'uptrend'
                signal_base = 'long'
            elif not P_rising and R1_falling:
                trend = 'downtrend'
                signal_base = 'short'
            else:
                trend = 'sideways'
                signal_base = 'neutral'
            
            # 判断是否接近P点
            distance_to_P = abs(current_price - today_pivot['P']) / today_pivot['P']
            near_P = distance_to_P < 0.005  # 0.5%以内
            
            # 生成信号
            if trend == 'uptrend' and near_P and current_price <= today_pivot['P']:
                signal = 'long'
                notes = f"✅ 上升趋势 + 价格回到P点(${today_pivot['P']:.2f})，可做多"
            elif trend == 'downtrend' and near_P and current_price >= today_pivot['P']:
                signal = 'short'
                notes = f"✅ 下降趋势 + 价格回到P点(${today_pivot['P']:.2f})，可做空"
            elif trend == 'uptrend':
                signal = 'wait_for_P'
                notes = f"⏳ 上升趋势，等待价格回到P点(${today_pivot['P']:.2f})"
            elif trend == 'downtrend':
                signal = 'wait_for_P'
                notes = f"⏳ 下降趋势，等待价格回到P点(${today_pivot['P']:.2f})"
            else:
                signal = 'neutral'
                notes = f"⚪ 横盘趋势，P点=${today_pivot['P']:.2f}"
            
            return {
                'trend': trend,
                'signal': signal,
                'today_pivot': today_pivot,
                'yesterday_pivot': yesterday_pivot,
                'distance_to_P': distance_to_P,
                'near_P': near_P,
                'notes': notes
            }
        
        except Exception as e:
            logger.error(f"❌ Pivot趋势分析失败: {e}")
            return {
                'trend': 'unknown',
                'signal': 'neutral',
                'today_pivot': {},
                'yesterday_pivot': {},
                'distance_to_P': 0,
                'near_P': False,
                'notes': f'分析失败: {e}'
            }
    
    
    @staticmethod
    def _calculate_entry_quality(metrics: Dict) -> float:
        """
        计算入场质量（0-1）
        
        🔥 改进：不完全依赖Delta，给基础分
        学习图表策略：震荡市也能交易
        """
        quality = 0
        
        # 🔥 基础分（即使指标弱也给0.2）
        quality += 0.2
        
        # Delta支持（降低阈值，从1000→500）
        delta_5m = abs(metrics.get('delta_5m', 0))
        if delta_5m > 500:
            quality += 0.25 * min(1.0, delta_5m / 5000)
        elif delta_5m > 100:
            quality += 0.1  # Delta虽小但不是0，给一点分
        
        # 反转信号
        quality += 0.35 * metrics.get('reversal_score', 0)
        
        # 动量（降低阈值，从0.002→0.001）
        if abs(metrics.get('momentum_3candles', 0)) > 0.001:
            quality += 0.2
        elif abs(metrics.get('momentum_3candles', 0)) > 0.0005:
            quality += 0.1  # 即使动量很小，也给点分
        
        return float(min(1.0, quality))
    
    @staticmethod
    def annotate_key_candles(klines: List, timeframe: str = '15m') -> Dict[str, Any]:
        """
        标注关键K线编号（学习图表策略）
        
        用途：
        - 精确止损："止损k12高点"
        - 清晰目标："目标k22"
        - 便于复盘
        
        Returns:
            {
                'swing_highs': [{'k': 12, 'price': 100.5}, ...],
                'swing_lows': [{'k': 8, 'price': 99.2}, ...],
                'recent_high': {'k': 12, 'label': 'k12', 'price': 100.5},
                'recent_low': {'k': 8, 'label': 'k8', 'price': 99.2},
                'summary': '高点k12@$100.5, 低点k8@$99.2'
            }
        """
        if len(klines) < 10:
            return {
                'swing_highs': [],
                'swing_lows': [],
                'recent_high': None,
                'recent_low': None,
                'summary': '数据不足'
            }
        
        # 找摆动高点（局部最高）
        swing_highs = []
        for i in range(3, len(klines) - 2):
            try:
                if isinstance(klines[i], dict):
                    h_prev = float(klines[i-1].get('high', 0))
                    h_curr = float(klines[i].get('high', 0))
                    h_next = float(klines[i+1].get('high', 0))
                elif isinstance(klines[i], (list, tuple)) and len(klines[i]) > 2:
                    h_prev = float(klines[i-1][2])
                    h_curr = float(klines[i][2])
                    h_next = float(klines[i+1][2])
                else:
                    continue
                
                if h_curr > h_prev and h_curr > h_next and h_curr > 0:
                    swing_highs.append({
                        'k': i,
                        'label': f'k{i}',
                        'price': h_curr
                    })
            except:
                continue
        
        # 找摆动低点（局部最低）
        swing_lows = []
        for i in range(3, len(klines) - 2):
            try:
                if isinstance(klines[i], dict):
                    l_prev = float(klines[i-1].get('low', 0))
                    l_curr = float(klines[i].get('low', 0))
                    l_next = float(klines[i+1].get('low', 0))
                elif isinstance(klines[i], (list, tuple)) and len(klines[i]) > 3:
                    l_prev = float(klines[i-1][3])
                    l_curr = float(klines[i][3])
                    l_next = float(klines[i+1][3])
                else:
                    continue
                
                if l_curr < l_prev and l_curr < l_next and l_curr > 0:
                    swing_lows.append({
                        'k': i,
                        'label': f'k{i}',
                        'price': l_curr
                    })
            except:
                continue
        
        # 取最近的3个
        recent_highs = swing_highs[-3:] if len(swing_highs) >= 3 else swing_highs
        recent_lows = swing_lows[-3:] if len(swing_lows) >= 3 else swing_lows
        
        # 最近的高低点
        recent_high = recent_highs[-1] if recent_highs else None
        recent_low = recent_lows[-1] if recent_lows else None
        
        # 生成摘要
        summary = ""
        if recent_high:
            summary += f"{timeframe}高点{recent_high['label']}@${recent_high['price']:.2f}"
        if recent_low:
            if summary:
                summary += ", "
            summary += f"低点{recent_low['label']}@${recent_low['price']:.2f}"
        
        if not summary:
            summary = "无明显摆动点"
        
        return {
            'swing_highs': recent_highs,
            'swing_lows': recent_lows,
            'recent_high': recent_high,
            'recent_low': recent_low,
            'summary': summary
        }
    
    
    @staticmethod
    def _generate_entry_notes(metrics: Dict) -> str:
        """生成入场时机说明"""
        notes = []
        
        # Delta
        delta_5m = metrics.get('delta_5m', 0)
        if delta_5m > 1000:
            notes.append(f"✅ Delta看涨({delta_5m:.0f})")
        elif delta_5m < -1000:
            notes.append(f"❌ Delta看跌({delta_5m:.0f})")
        else:
            notes.append(f"⚪ Delta中性({delta_5m:.0f})")
        
        # 反转信号
        reversal = metrics.get('reversal_score', 0)
        if reversal > 0.6:
            notes.append(f"✅ K线反转强(score={reversal:.2f})")
        elif reversal > 0.3:
            notes.append(f"⚠️ K线有反转(score={reversal:.2f})")
        else:
            notes.append("⚪ 无反转信号")
        
        # 动量
        momentum = metrics.get('momentum_3candles', 0)
        if abs(momentum) > 0.005:
            direction = "上涨" if momentum > 0 else "下跌"
            notes.append(f"动量{direction}({momentum:.2%})")
        
        return " | ".join(notes)
    
    
    # ═══════════════════════════════════════════════════════════
    # V型反转检测（新增）
    # ═══════════════════════════════════════════════════════════
    
    @staticmethod
    def detect_v_reversal(market_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        检测V型反转模式（增强版：滑动窗口检测）
        
        V型反转特征：
        1. 急速下跌（>3%在短时间内）
        2. 形成尖底（单根或双根K线）
        3. 急速反弹（反弹速度≥下跌速度）
        4. 反弹过程回调极小（<1%）
        5. 成交量在底部明显放大
        
        增强功能：
        - 滑动窗口检测：检查过去N小时内的所有V型结构
        - 多时间框架验证：15m主框架，5m辅助验证
        - V型强度分级：weak/medium/strong
        
        Returns:
            {
                'detected': bool,
                'type': 'bullish_v' / 'bearish_v' / None,
                'confidence': 0-100,
                'bottom_price': float,
                'top_price': float,
                'bounce_quality': 0-100,
                'volume_surge': bool,
                'key_level': bool,
                'v_age_hours': float,  # V型形成距今多久
                'v_strength': 'weak'/'medium'/'strong',
                'notes': str
            }
        """
        try:
            multi_tf = market_data.get('multi_timeframe', {})
            klines_15m = multi_tf.get('15m', [])
            klines_5m = multi_tf.get('5m', [])
            
            # 需要更多历史数据来做滑动窗口检测
            min_klines_needed = 48  # 12小时的15分钟K线
            if len(klines_15m) < min_klines_needed or len(klines_5m) < min_klines_needed * 3:
                return {
                    'detected': False,
                    'type': None,
                    'confidence': 0,
                    'notes': '数据不足'
                }
            
            # 滑动窗口参数
            window_size = 20  # 每个窗口20根K线（5小时）
            slide_step = 5    # 每次滑动5根K线
            max_lookback = min(48, len(klines_15m) - window_size)  # 最多回看12小时
            
            best_v_reversal = None
            
            # 滑动窗口检测
            for start_idx in range(len(klines_15m) - window_size, max(0, len(klines_15m) - max_lookback - window_size), -slide_step):
                window_klines = klines_15m[start_idx:start_idx + window_size]
                
                # 提取窗口内的价格和成交量
                prices = []
                volumes = []
                for k in window_klines:
                    if isinstance(k, dict):
                        prices.append({
                            'high': float(k.get('high', 0)),
                            'low': float(k.get('low', 0)),
                            'close': float(k.get('close', 0)),
                            'open': float(k.get('open', 0))
                        })
                        volumes.append(float(k.get('volume', 0)))
                    elif isinstance(k, (list, tuple)) and len(k) > 5:
                        prices.append({
                            'open': float(k[1]),
                            'high': float(k[2]),
                            'low': float(k[3]),
                            'close': float(k[4])
                        })
                        volumes.append(float(k[5]) if len(k) > 5 else 0)
                
                if not prices or not volumes:
                    continue
                
                # 检测该窗口内的V型结构
                v_result = ShortTermStrategy._detect_v_in_window(prices, volumes, window_size, start_idx, len(klines_15m))
                
                # 保留最佳的V型反转（置信度最高的）
                if v_result and v_result['detected']:
                    if best_v_reversal is None or v_result['confidence'] > best_v_reversal['confidence']:
                        best_v_reversal = v_result
            
            if best_v_reversal:
                return best_v_reversal
            else:
                return {
                    'detected': False,
                    'type': None,
                    'confidence': 0,
                    'notes': '未检测到V型反转'
                }
            
        except Exception as e:
            logger.error(f"❌ V型反转检测失败: {e}")
            return {
                'detected': False,
                'type': None,
                'confidence': 0,
                'notes': f'检测失败: {e}'
            }
    
    @staticmethod
    def _detect_v_in_window(prices: List[Dict], volumes: List[float], window_size: int, 
                           start_idx: int, total_klines: int) -> Dict[str, Any]:
        """
        在指定窗口内检测V型反转
        
        Args:
            prices: 价格数据列表
            volumes: 成交量列表
            window_size: 窗口大小
            start_idx: 窗口在整体数据中的起始位置
            total_klines: K线总数
            
        Returns:
            V型反转检测结果
        """
        if not prices or not volumes:
            return None
            
        # 提取价格数据
        lows = [p['low'] for p in prices]
        highs = [p['high'] for p in prices]
        closes = [p['close'] for p in prices]
        
        # 找到窗口内的最低点
        min_idx = lows.index(min(lows))
        
        # V型反转的最低点应该在窗口的中部区域（不能太靠近边缘）
        if min_idx < 3 or min_idx > window_size - 5:
            return None
            
        # 1. 检查下跌幅度（从min_idx往前看）
        pre_high_idx = max(0, min_idx - 8)
        pre_high = max(highs[pre_high_idx:min_idx]) if min_idx > 0 else highs[0]
        bottom = lows[min_idx]
        drop_pct = (pre_high - bottom) / pre_high if pre_high > 0 else 0
        
        # 2. 检查反弹幅度（从min_idx往后看）
        post_high = max(highs[min_idx:])
        bounce_pct = (post_high - bottom) / bottom if bottom > 0 else 0
        
        # 3. 检查反弹质量（回调深度）
        max_drawdown = 0
        peak = bottom
        for i in range(min_idx + 1, len(prices)):
            peak = max(peak, highs[i])
            drawdown = (peak - lows[i]) / peak if peak > 0 else 0
            max_drawdown = max(max_drawdown, drawdown)
        
        # 4. 检查成交量（底部是否放量）
        avg_volume = np.mean(volumes[:min_idx]) if min_idx > 0 else np.mean(volumes)
        bottom_volume = volumes[min_idx]
        volume_ratio = bottom_volume / avg_volume if avg_volume > 0 else 1
        
        # 5. 判断是否形成V型反转（使用动态阈值）
        # 根据V型年龄调整阈值（越老的V型需要更强的特征）
        v_age_hours = (total_klines - start_idx - min_idx) * 0.25  # 每根15分钟K线=0.25小时
        age_factor = min(1.0, v_age_hours / 6)  # 6小时内的权重为1，之后递减
        
        min_drop_threshold = 0.025 + 0.01 * age_factor  # 2.5%-3.5%
        min_bounce_ratio = 0.5 - 0.1 * (1 - age_factor)  # 40%-50%
        max_drawdown_threshold = 0.015 - 0.005 * (1 - age_factor)  # 1%-1.5%
        
        is_v_reversal = (
            drop_pct >= min_drop_threshold and
            bounce_pct >= drop_pct * min_bounce_ratio and
            max_drawdown < max_drawdown_threshold and
            volume_ratio > 1.3  # 放宽成交量要求
        )
        
        if is_v_reversal:
            # 计算置信度
            confidence = 0
            confidence += min(25, drop_pct * 800)  # 下跌幅度贡献
            confidence += min(25, bounce_pct * 800)  # 反弹幅度贡献
            confidence += min(20, (2 - max_drawdown * 100) * 10)  # 回调贡献
            confidence += min(20, (volume_ratio - 1) * 30)  # 成交量贡献
            confidence += (1 - age_factor) * 10  # 时间新鲜度贡献
            
            # 检查是否在关键位置
            key_level = ShortTermStrategy._is_key_level(bottom, prices)
            if key_level:
                confidence += 10
            
            # V型强度分级
            if drop_pct >= 0.05 and bounce_pct >= drop_pct * 0.8 and max_drawdown < 0.005:
                v_strength = 'strong'
            elif drop_pct >= 0.035 and bounce_pct >= drop_pct * 0.6:
                v_strength = 'medium'
            else:
                v_strength = 'weak'
            
            return {
                'detected': True,
                'type': 'bullish_v',
                'confidence': min(100, int(confidence)),
                'bottom_price': bottom,
                'top_price': post_high,
                'bounce_quality': int((1 - max_drawdown) * 100),
                'volume_surge': volume_ratio > 2,
                'key_level': key_level,
                'v_age_hours': round(v_age_hours, 1),
                'v_strength': v_strength,
                'drop_pct': drop_pct,
                'bounce_pct': bounce_pct,
                'max_drawdown': max_drawdown,
                'window_start_idx': start_idx,
                'bottom_idx_in_window': min_idx,
                'notes': f"V型反转({v_strength})：跌{drop_pct:.1%}→弹{bounce_pct:.1%}，{v_age_hours:.1f}h前，量比{volume_ratio:.1f}x"
            }
        
        return None
    
    @staticmethod
    def _is_key_level(price: float, klines: List, tolerance: float = 0.005) -> bool:
        """
        判断价格是否在关键位置
        
        Args:
            price: 要检查的价格
            klines: K线数据
            tolerance: 容差（0.5%）
        
        Returns:
            bool: 是否是关键位置
        """
        # 1. 检查整数关口
        if price > 100:
            # 大价格看10的整数倍
            if abs(price - round(price, -1)) / price < tolerance:
                return True
        elif price > 10:
            # 中等价格看1的整数倍
            if abs(price - round(price)) / price < tolerance:
                return True
        
        # 2. 检查历史支撑/阻力（简化版本）
        # 统计价格在该区域出现的频率
        price_range = (price * (1 - tolerance), price * (1 + tolerance))
        touches = 0
        
        for k in klines[:-5]:  # 不看最近5根
            if isinstance(k, dict):
                low = float(k.get('low', 0))
                high = float(k.get('high', 0))
            elif isinstance(k, (list, tuple)) and len(k) > 3:
                high = float(k[2])
                low = float(k[3])
            else:
                continue
            
            if (price_range[0] <= low <= price_range[1] or 
                price_range[0] <= high <= price_range[1]):
                touches += 1
        
        return touches >= 3  # 至少3次触及
    
    # ═══════════════════════════════════════════════════════════
    # 反转检测（短线优化版）
    # ═══════════════════════════════════════════════════════════
    
    @staticmethod
    def detect_short_term_reversal(market_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        短线反转检测（针对1-4小时持仓优化）
        
        与主策略的detect_trend_reversal类似，但：
        - 使用更短的时间周期（5m/15m/1h而非5m/1h/4h）
        - 更敏感的阈值
        - 专注于短期反转
        
        返回：
        {
            'is_reversal': bool,
            'new_direction': 'long'/'short'/None,
            'confidence': 0-100,
            'reason': str,
            'signals': [...]
        }
        """
        try:
            multi_tf = market_data.get('multi_timeframe', {})
            
            # 提取K线
            klines_5m = multi_tf.get('5m', [])
            klines_15m = multi_tf.get('15m', [])
            klines_1h = multi_tf.get('1h', [])
            
            # 数据检查
            if len(klines_5m) < 12 or len(klines_15m) < 8 or len(klines_1h) < 6:
                return {
                    'is_reversal': False,
                    'new_direction': None,
                    'confidence': 0,
                    'reason': '数据不足，无法检测反转',
                    'signals': []
                }
            
            # 提取收盘价
            def extract_closes(klines):
                closes = []
                for k in klines:
                    if isinstance(k, dict):
                        closes.append(float(k.get('close', 0)))
                    elif isinstance(k, (list, tuple)) and len(k) > 4:
                        closes.append(float(k[4]))
                return closes
            
            close_5m = extract_closes(klines_5m)
            close_15m = extract_closes(klines_15m)
            close_1h = extract_closes(klines_1h)
            
            if not close_5m or not close_15m or not close_1h:
                return {'is_reversal': False, 'new_direction': None, 'confidence': 0, 'reason': '无法提取价格', 'signals': []}
            
            # 短期趋势（最近30分钟，6根5m）
            short_trend = (close_5m[-1] - close_5m[-6]) / close_5m[-6] if len(close_5m) >= 6 else 0
            
            # 中期趋势（最近2小时，8根15m）
            mid_trend = (close_15m[-1] - close_15m[-8]) / close_15m[-8] if len(close_15m) >= 8 else 0
            
            # 长期趋势（最近6小时，6根1h）
            long_trend = (close_1h[-1] - close_1h[-6]) / close_1h[-6] if len(close_1h) >= 6 else 0
            
            # 反转信号
            reversal_signals = []
            reversal_confidence = 0
            
            # 信号1：短期与中长期趋势冲突（阈值更敏感）
            if abs(short_trend) > 0.01 and abs(mid_trend) > 0.015:  # 短线用更小阈值
                if short_trend * mid_trend < 0:  # 方向相反
                    reversal_signals.append(f"5m与15m冲突（5m={short_trend:.2%}, 15m={mid_trend:.2%}）")
                    reversal_confidence += 20
            
            if abs(short_trend) > 0.01 and abs(long_trend) > 0.02:
                if short_trend * long_trend < 0:
                    reversal_signals.append(f"5m与1h冲突（5m={short_trend:.2%}, 1h={long_trend:.2%}）")
                    reversal_confidence += 25
            
            # 信号2：突破Order Block（短线更关注15m的OB）
            smc_analysis = market_data.get('smc_analysis', {})
            obs_15m = smc_analysis.get('15m', {}).get('order_blocks', [])
            
            current_price = float(market_data.get('price', {}).get('current', 0))
            
            if isinstance(obs_15m, list) and current_price > 0:
                for ob in obs_15m:
                    if not isinstance(ob, dict):
                        continue
                    
                    try:
                        ob_high = float(ob.get('high', 0))
                        ob_low = float(ob.get('low', 0))
                        ob_strength = ob.get('strength', 'weak')
                        ob_type = ob.get('type', '')
                        
                        # 向上突破熊OB
                        if ob_type == 'bearish' and ob_strength in ['strong', 'medium']:
                            if ob_high > 0 and current_price > ob_high * 1.003:  # 0.3%（更敏感）
                                reversal_signals.append(f"突破15m熊OB（{ob_strength}）")
                                reversal_confidence += 20
                                break
                        
                        # 向下突破牛OB
                        if ob_type == 'bullish' and ob_strength in ['strong', 'medium']:
                            if ob_low > 0 and current_price < ob_low * 0.997:
                                reversal_signals.append(f"突破15m牛OB（{ob_strength}）")
                                reversal_confidence += 20
                                break
                    except:
                        continue
            
            # 信号3：Delta冲突（短期）
            delta = market_data.get('delta_analysis', {})
            delta_5m = delta.get('delta_5m', 0)
            delta_15m = delta.get('delta_15m', 0)
            
            if abs(delta_5m) > 2000 and abs(delta_15m) > 5000:  # 短线用更小阈值
                if delta_5m * delta_15m < 0:
                    reversal_signals.append(f"Delta冲突（5m={delta_5m:.0f}, 15m={delta_15m:.0f}）")
                    reversal_confidence += 15
            
            # 判断反转方向
            new_direction = None
            if reversal_confidence > 35:  # 短线用更低阈值
                if short_trend > 0:
                    new_direction = 'long'
                elif short_trend < 0:
                    new_direction = 'short'
            
            is_reversal = reversal_confidence > 35 and new_direction is not None
            
            if is_reversal:
                reason = f"检测到短线反转（置信度{reversal_confidence}%）: {', '.join(reversal_signals)}"
                logger.warning(f"⚠️ {reason}")
            else:
                reason = "无明显短线反转"
            
            return {
                'is_reversal': is_reversal,
                'new_direction': new_direction,
                'confidence': reversal_confidence,
                'reason': reason,
                'signals': reversal_signals
            }
        
        except Exception as e:
            logger.error(f"❌ 短线反转检测失败: {e}")
            return {
                'is_reversal': False,
                'new_direction': None,
                'confidence': 0,
                'reason': f'反转检测失败: {e}',
                'signals': []
            }
