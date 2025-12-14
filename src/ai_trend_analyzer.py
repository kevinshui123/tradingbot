# -*- coding: utf-8 -*-
"""
AI趋势分析器 - 使用 Qwen-VL-Max（OpenAI兼容接口）分析K线图和量化数据
用于替换短线策略中的复杂趋势判断逻辑
"""

import os
import time
import base64
import json
from io import BytesIO
from typing import Dict, List, Optional, Any
from loguru import logger

from src.overbought_oversold_analyzer import OverboughtOversoldAnalyzer

# 尝试导入numpy
try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    logger.warning("⚠️ numpy未安装，AI趋势分析将被禁用")
    NUMPY_AVAILABLE = False

# 尝试导入matplotlib
try:
    import matplotlib
    matplotlib.use('Agg')  # 使用非交互式后端
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    logger.warning("⚠️ matplotlib未安装，AI趋势分析将被禁用")
    MATPLOTLIB_AVAILABLE = False

# 使用OpenAI兼容SDK
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    logger.warning("⚠️ openai package not installed, AI trend analysis will be disabled")
    OPENAI_AVAILABLE = False


class AITrendAnalyzer:
    """
    AI趋势分析器
    
    功能：使用AI视觉分析K线图 + 量化数据来判断市场趋势
    替换short_term_strategy中的复杂趋势判断逻辑
    """
    
    def __init__(self):
        """初始化AI趋势分析器"""
        self.client = None
        self._model_name = None  # 🔥 Gemini模型名称
        self.enabled = False
        self.cache = {}  # 缓存5分钟
        
        # 🔥 新增：AI记忆系统
        from config import config
        self.memory_enabled = config.SHORT_TERM_AI_MEMORY_ENABLED
        self.memory_file = config.SHORT_TERM_MEMORY_FILE
        self.memory_data = {}  # 内存中的记忆数据
        if self.memory_enabled:
            try:
                self._load_memory()
            except Exception as e:
                logger.warning(f"⚠️ 加载AI记忆失败: {e}")
                self.memory_data = {}
        
        # 检查所有依赖
        if not NUMPY_AVAILABLE:
            logger.warning("⚠️ numpy未安装，AI趋势分析已禁用")
            return
        
        if not MATPLOTLIB_AVAILABLE:
            logger.warning("⚠️ matplotlib未安装，AI趋势分析已禁用")
            return
        
        if not OPENAI_AVAILABLE:
            logger.warning("⚠️ openai包未安装，AI趋势分析已禁用")
            return
        
        # 检查API key（优先使用环境变量，如果没有则使用用户提供的）
        api_key = os.getenv("GEMINI_API_KEY") or "sk-pL4uscrrf5Ox0ATD5SXiDsCnaI23i1euw7Bwu4oXclwTQ44n"
        if not api_key:
            logger.warning("⚠️ GEMINI_API_KEY未配置，AI趋势分析已禁用")
            return
        
        try:
            # 🔥 使用OpenAI兼容接口调用Gemini API（Probex官方端点）
            # API域名：https://api.probex.top/v1
            self.client = OpenAI(
                api_key=api_key,
                base_url="https://api.probex.top/v1",
                timeout=120.0,
                max_retries=2
            )
            
            self._api_key = api_key  # 保存用于诊断（日志中将进行脱敏）
            
            # 默认改用 Qwen-VL-Max（OpenAI兼容名称）
            self._model_name = "Qwen-VL-Max"
            
            self.enabled = True
            logger.info("✅ AI趋势分析器初始化成功（Gemini via Probex OpenAI接口）")
            logger.info(f"   使用模型: {self._model_name}")
            logger.info("   API地址: https://api.probex.top/v1")
            
            # 测试API连接（可选，跳过测试以加快启动速度）
            # 注意：timeout已在客户端初始化时设置，不需要在create()中再次设置
        except Exception as e:
            logger.error(f"❌ AI趋势分析器初始化失败: {e}")
            self.enabled = False
    
    def analyze_trend(
        self,
        symbol: str,
        klines_5m: List,
        klines_15m: List,
        klines_1h: List,
        klines_4h: List,
        current_price: float,
        indicators: Dict = None,
        range_info: Dict = None,
        chart_patterns: Dict = None,
        volume_analysis: Dict = None,
        klines_1d: List = None  # 🔥 新增：日线数据
    ) -> Dict:
        """
        分析市场趋势（AI视觉 + 量化数据）
        
        Args:
            symbol: 交易对，如"BTC/USDT"
            klines_5m/15m/1h/4h: K线数据
            current_price: 当前价格
            indicators: 现有的量化指标数据
        
        Returns:
            {
                'clarity': float,  # 趋势清晰度 0-1
                'trend_4h': {
                    'direction': float,  # -1到1
                    'strength': float,   # 0-1
                    'change_pct': float  # 价格变化百分比（小数）
                },
                'trend_1h': {...},
                'suggestion': str,  # 'long'/'short'/'hold'
                'confidence': float,  # AI置信度 0-1
                'market_phase': str,  # 市场阶段描述
                'ai_analysis': str,  # AI的详细分析文字
                'is_ranging': bool,  # 是否在震荡
                'ranging_level': str,  # 震荡级别
            }
        """
        if not self.enabled:
            # AI未启用，返回None让调用者使用传统方法
            return None
        
        # 检查缓存（5分钟）
        cache_key = f"{symbol}_{int(time.time() / 300)}"
        if cache_key in self.cache:
            logger.info(f"🔄 使用缓存的AI趋势分析: {symbol}")
            return self.cache[cache_key]
        
        try:
            # 1. 计算量化指标
            quant_data = self._calculate_quant_indicators(
                klines_5m, klines_15m, klines_1h, klines_4h, current_price, indicators
            )
            
            # 🔥 1.5. 识别15M的Swing点（用于图表标注和AI分析）
            swing_data_15m = self._identify_swing_points(klines_15m[-96:] if klines_15m else [])
            
            # 🔥 1.6. 检测Price Action模式（Inside Bar, Outside Bar, Fakey Pattern）
            from src.price_action_analyzer import PriceActionAnalyzer
            price_action_patterns = {}
            
            # 检测15M的Price Action模式（使用最近96根，与图表一致）
            if klines_15m and len(klines_15m) >= 3:
                klines_15m_recent = klines_15m[-96:] if len(klines_15m) >= 96 else klines_15m
                inside_bar_15m = PriceActionAnalyzer.detect_inside_bar(klines_15m_recent[-20:])
                outside_bar_15m = PriceActionAnalyzer.detect_outside_bar(klines_15m_recent[-5:])
                fakey_15m = PriceActionAnalyzer.detect_fakey_pattern(klines_15m_recent[-15:])
                
                # 调整索引：由于检测使用的是klines_15m_recent[-20:]，索引需要加上偏移
                if inside_bar_15m and inside_bar_15m.get('is_inside_bar'):
                    offset = len(klines_15m_recent) - 20
                    inside_bar_15m['mother_index'] = inside_bar_15m['mother_index'] + offset
                    inside_bar_15m['inside_bars'] = [idx + offset for idx in inside_bar_15m['inside_bars']]
                
                if outside_bar_15m and outside_bar_15m.get('is_outside_bar'):
                    offset = len(klines_15m_recent) - 5
                    outside_bar_15m['mother_index'] = outside_bar_15m['mother_index'] + offset
                    outside_bar_15m['child_index'] = outside_bar_15m['child_index'] + offset
                
                price_action_patterns['15m'] = {
                    'inside_bar': inside_bar_15m,
                    'outside_bar': outside_bar_15m,
                    'fakey': fakey_15m
                }
            
            # 检测5M的Price Action模式（使用最近60根，与图表一致）
            if klines_5m and len(klines_5m) >= 3:
                klines_5m_recent = klines_5m[-60:] if len(klines_5m) >= 60 else klines_5m
                inside_bar_5m = PriceActionAnalyzer.detect_inside_bar(klines_5m_recent[-15:])
                outside_bar_5m = PriceActionAnalyzer.detect_outside_bar(klines_5m_recent[-5:])
                fakey_5m = PriceActionAnalyzer.detect_fakey_pattern(klines_5m_recent[-10:])
                
                # 调整索引
                if inside_bar_5m and inside_bar_5m.get('is_inside_bar'):
                    offset = len(klines_5m_recent) - 15
                    inside_bar_5m['mother_index'] = inside_bar_5m['mother_index'] + offset
                    inside_bar_5m['inside_bars'] = [idx + offset for idx in inside_bar_5m['inside_bars']]
                
                if outside_bar_5m and outside_bar_5m.get('is_outside_bar'):
                    offset = len(klines_5m_recent) - 5
                    outside_bar_5m['mother_index'] = outside_bar_5m['mother_index'] + offset
                    outside_bar_5m['child_index'] = outside_bar_5m['child_index'] + offset
                
                price_action_patterns['5m'] = {
                    'inside_bar': inside_bar_5m,
                    'outside_bar': outside_bar_5m,
                    'fakey': fakey_5m
                }
            
            # 🔥 1.7. 计算收盘时间信息
            from datetime import datetime, timedelta
            current_time = datetime.now()
            candle_time_info = {}
            
            # 计算各周期的收盘时间
            for tf_name, tf_klines, tf_minutes in [
                ('5m', klines_5m, 5),
                ('15m', klines_15m, 15),
                ('1h', klines_1h, 60),
                ('4h', klines_4h, 240)
            ]:
                if tf_klines and len(tf_klines) > 0:
                    # 获取最后一根K线的时间戳
                    last_kline = tf_klines[-1]
                    if isinstance(last_kline, (list, tuple)) and len(last_kline) > 0:
                        # 假设k[0]是timestamp
                        if hasattr(last_kline[0], 'timestamp'):
                            kline_time = last_kline[0]
                        elif isinstance(last_kline[0], (int, float)):
                            kline_time = datetime.fromtimestamp(last_kline[0] / 1000 if last_kline[0] > 1e10 else last_kline[0])
                        else:
                            try:
                                import pandas as pd
                                kline_time = pd.to_datetime(last_kline[0])
                            except:
                                kline_time = current_time
                    else:
                        kline_time = current_time
                    
                    # 计算下一根K线的收盘时间
                    if isinstance(kline_time, datetime):
                        next_close_time = kline_time + timedelta(minutes=tf_minutes)
                        time_to_close = (next_close_time - current_time).total_seconds() / 60  # 分钟
                        
                        candle_time_info[tf_name] = {
                            'current_kline_start': kline_time.isoformat() if hasattr(kline_time, 'isoformat') else str(kline_time),
                            'next_close_time': next_close_time.isoformat(),
                            'minutes_to_close': max(0, time_to_close),
                            'is_near_close': time_to_close < tf_minutes * 0.3  # 最后30%时间
                        }
            
            # 🔥 1.8. 超买超卖共振分析（为AI提供辅助信息）
            overbought_oversold_context = OverboughtOversoldAnalyzer.analyze(
                klines_15m, klines_5m, quant_data, volume_analysis
            )
            
            # 🔥 1.9. 日线级别分析（关键位置、趋势、动能）
            daily_analysis = None
            if klines_1d and len(klines_1d) >= 20:
                daily_analysis = self._analyze_daily_chart(klines_1d, current_price)
            
            # 2. 生成K线图（🔥 传递chart_patterns和price_action_patterns用于形态标注，包含日线）
            chart_image = self._generate_multi_tf_chart(
                klines_5m, klines_15m, klines_1h, klines_4h, current_price,
                chart_patterns,  # 🔥 传递形态信息
                price_action_patterns,  # 🔥 新增：传递Price Action模式
                overbought_oversold_context,
                klines_1d=klines_1d,  # 🔥 新增：传递日线数据
                daily_analysis=daily_analysis  # 🔥 新增：传递日线分析结果
            )
            
            # 3. 调用AI分析（🔥传入额外信息，包括Swing点数据、Price Action模式、收盘时间、日线分析）
            ai_response = self._call_deepseek_api(
                symbol, chart_image, current_price, quant_data,
                range_info, chart_patterns, volume_analysis,
                swing_data_15m if swing_data_15m else {},  # 🔥 传递Swing点信息
                price_action_patterns,  # 🔥 新增：传递Price Action模式
                candle_time_info,  # 🔥 新增：传递收盘时间信息
                overbought_oversold_context,  # 🔥 新增：超买超卖共振分析
                daily_analysis=daily_analysis  # 🔥 新增：传递日线分析结果
            )
            
            # 4. 转换为short_term_strategy需要的格式
            result = self._convert_to_strategy_format(
                ai_response, quant_data, current_price, overbought_oversold_context
            )
            
            # 5. 保存分析记忆
            if self.memory_enabled:
                self._save_analysis_memory(symbol, ai_response)
            
            # 6. 缓存结果
            self.cache[cache_key] = result
            
            # 🔥 增强日志输出
            logger.info(f"✅ AI趋势分析完成: {symbol} → {result['market_phase']}")
            logger.info(f"   清晰度={result['clarity']:.2f}, 建议={result['suggestion']}, 置信度={result['confidence']:.0%}")
            
            # 价格位置评估日志
            price_assess = result.get('price_position_assessment', {})
            if price_assess:
                is_tradable = price_assess.get('is_tradable', True)
                if is_tradable:
                    logger.info(f"   💹 价格位置: {price_assess.get('position_quality', 'N/A')} (距入场点{price_assess.get('distance_to_entry', 0):.1f}%)")
                else:
                    logger.warning(f"   ⚪ 价格位置不佳: {price_assess.get('reasoning', 'N/A')[:60]}...")
            
            # 🔥 Al Brooks分析框架日志
            if result.get('market_cycle') and result.get('market_cycle') != 'unknown':
                logger.info(f"   📚 Al Brooks分析:")
                logger.info(f"      ├─ 市场周期: {result.get('market_cycle', 'N/A')}")
                logger.info(f"      ├─ 始终方向: {result.get('always_in_direction', 'N/A')}")
                logger.info(f"      ├─ K线架构: {result.get('bar_count_setup', 'N/A')}")
                logger.info(f"      ├─ 信号质量: {result.get('signal_bar_quality', 'N/A')}")
                logger.info(f"      ├─ 价格位置: {result.get('price_position_in_leg', 'N/A')}")
                logger.info(f"      └─ 80%法则: {result.get('eighty_percent_rule', 'N/A')[:50]}...")
            
            # 🔥 形态逻辑验证日志
            logic_val = result.get('pattern_logic_validation', {})
            if logic_val and logic_val.get('overall_assessment'):
                logger.info(f"   🧠 形态逻辑验证:")
                logger.info(f"      ├─ 综合评估: {logic_val.get('overall_assessment', 'N/A')}")
                logger.info(f"      ├─ 主导因素: {logic_val.get('dominant_factor', 'N/A')[:50]}...")
                logger.info(f"      └─ 逻辑结论: {'✅ 应该交易' if logic_val.get('should_trade_by_logic') else '❌ 不应交易'}")
            
            # 策略推荐日志
            if result.get('recommended_strategy') != 'HOLD':
                logger.info(f"   📈 推荐策略: {result['recommended_strategy']}")
                if result.get('sub_strategy'):
                    logger.info(f"      └─ 子策略: {result['sub_strategy']}")
                trade_setup = result.get('trade_setup', {})
                if trade_setup.get('entry_timing'):
                    logger.info(f"      └─ 入场时机: {trade_setup['entry_timing']}")
            
            logger.info(f"   🎯 {result.get('key_observation', '')}")
            
            return result
            
        except Exception as e:
            logger.error(f"❌ AI趋势分析失败: {e}，将使用传统方法")
            return None
    
    def _format_overbought_section(self, context: Dict[str, Any]) -> str:
        """Format overbought/oversold context into prompt-friendly text."""
        try:
            lines: List[str] = ["\n**📊 超买超卖共振（辅助参考，勿机械套用）：**\n\n"]
            dpo = context.get('dpo', {})
            current_dpo = dpo.get('current_value')
            extremes = dpo.get('recent_extremes', {})
            if current_dpo is not None:
                lines.append(f"- 当前DPO值: {current_dpo:.2f}\n")
            if extremes:
                lines.append(
                    f"- 近期范围: {extremes.get('min', 'N/A')} → {extremes.get('max', 'N/A')} "
                    f"(均值{extremes.get('mean', 'N/A')}, 波动{extremes.get('std', 'N/A')})\n"
                )

            current_zone = context.get('current_zone', {})
            zone_type = current_zone.get('zone_type')
            zone = current_zone.get('zone', {}) or {}
            if zone_type:
                zone_range = f"{zone.get('zone_min', 'N/A')} ~ {zone.get('zone_max', 'N/A')}"
                distance = current_zone.get('distance_to_zone')
                lines.append(
                    f"- 当前状态: 接近{'超卖' if zone_type == 'oversold' else '超买'}共振区域 {zone_range}"
                    f"（距离{distance}）\n"
                )
            else:
                lines.append("- 当前不在历史共振区域附近\n")

            focus_plan = context.get('focus_plan', {}) or {}
            focus_side = focus_plan.get('focus_side')
            watch_status = focus_plan.get('watch_status')
            watch_zone = focus_plan.get('watch_zone') or {}
            status_map = {
                'in_zone': '已进入重点共振区',
                'approaching': '正在逼近重点共振区',
                'far': '远离重点共振区',
                'none': '暂无历史共振样本',
                'neutral': '趋势震荡/转换期，双向谨慎',
            }
            if focus_side:
                zone_range = (
                    f"{watch_zone.get('zone_min', 'N/A')} ~ {watch_zone.get('zone_max', 'N/A')}"
                    if watch_zone else "N/A"
                )
                lines.append(
                    f"- 趋势聚焦: 当前趋势={focus_plan.get('trend', 'N/A')} → 只跟踪"
                    f"{'超卖' if focus_side == 'oversold' else '超买'}共振区"
                    f"（{status_map.get(watch_status, watch_status)}，距离{focus_plan.get('distance', 'N/A')}）\n"
                )
                if watch_zone:
                    lines.append(
                        f"  · 历史共振区: {zone_range}（触碰{watch_zone.get('touch_count', '?')}次，平均价"
                        f"{watch_zone.get('avg_price', 'N/A')}）\n"
                    )
            elif watch_status:
                lines.append(f"- 趋势聚焦: {status_map.get(watch_status, watch_status)}\n")

            trend_context = context.get('trend_context', {})
            market_filter = context.get('market_state_filter', {})
            if trend_context:
                lines.append(
                    f"- 趋势感知: {trend_context.get('current_trend', 'unknown')}（DPO偏置 {trend_context.get('dpo_bias')}）\n"
                )
            if market_filter:
                lines.append(f"- 策略指引: {market_filter.get('guidance', 'N/A')}\n")

            reversal = context.get('reversal_signals', {}) or {}
            reversal_status = reversal.get('status')
            if reversal_status == 'confirmed':
                direction = reversal.get('signal_direction', 'unknown')
                confirmations = reversal.get('confirmations', {})
                lines.append(
                    f"- 拐点信号: {direction}（{len(confirmations)}个维度提示，已在共振区内，需要结合形态/成交量确认）\n"
                )
            elif reversal_status == 'watch':
                direction = reversal.get('signal_direction', 'unknown')
                lines.append(
                    f"- 拐点观察: {direction} 信号出现，但尚未进入共振区，保持耐心等待价格触达重点区域\n"
                )
            elif reversal_status == 'conflict':
                lines.append("- 拐点冲突: 当前信号与趋势过滤不一致，暂不执行\n")
            else:
                lines.append("- 暂无明确拐点信号（等待进入重点共振区）\n")

            lines.append("\n**⚠️ 使用指引：**\n")
            lines.append("1. 这些数据仅供参考，不要机械套用“触碰次数”或“连续K线”规则。\n")
            lines.append("2. 上升趋势只关注做多机会（超卖共振），下降趋势只关注做空机会（超买共振）。\n")
            lines.append("3. 如果共振区域形成于另一段趋势，可能提示趋势转换，需结合成交量、Price Action等验证。\n")
            lines.append("4. 拐点信号是多维度提示，不要求全部成立，请结合Always In方向、价格位置、形态逻辑综合判断。\n")
            return "".join(lines)
        except Exception as exc:  # pragma: no cover
            logger.debug(f"⚠️ 格式化超买超卖信息失败: {exc}")
            return ""

    def _log_overbought_summary(self, context: Dict[str, Any]) -> None:
        """Log concise overbought/oversold information for debugging."""
        try:
            dpo = context.get('dpo', {}) or {}
            current_zone = context.get('current_zone', {}) or {}
            zone = current_zone.get('zone') or {}
            market_filter = context.get('market_state_filter', {}) or {}
            reversal = context.get('reversal_signals', {}) or {}
            focus_plan = context.get('focus_plan', {}) or {}

            dpo_val = dpo.get('current_value')
            zone_type = current_zone.get('zone_type')
            zone_range = (
                f"{zone.get('zone_min')}~{zone.get('zone_max')}"
                if zone and zone.get('zone_min') is not None
                else "N/A"
            )
            guidance = market_filter.get('guidance', 'N/A')
            focus_side = focus_plan.get('focus_side') or 'none'
            focus_status = focus_plan.get('watch_status')
            focus_distance = focus_plan.get('distance')
            reversal_dir = reversal.get('signal_direction', 'none')
            reversal_flags = ", ".join(reversal.get('confirmations', {}).keys()) or "无"

            logger.info("   🔍 超买超卖: "
                        f"DPO={dpo_val if dpo_val is not None else 'N/A'}, "
                        f"区域={zone_type or '无'}({zone_range}), "
                        f"距离={current_zone.get('distance_to_zone')}")
            logger.info(f"      - 趋势指引: {guidance}")
            logger.info(f"      - 重点共振: {focus_side}/{focus_status} (距{focus_distance})")
            logger.info(f"      - 拐点信号: {reversal_dir}（确认:{reversal_flags}）")
        except Exception as exc:  # pragma: no cover
            logger.debug(f"超买超卖日志输出失败: {exc}")

    def _calculate_quant_indicators(
        self,
        klines_5m: List,
        klines_15m: List,
        klines_1h: List,
        klines_4h: List,
        current_price: float,
        indicators: Dict = None
    ) -> Dict:
        """
        计算关键量化指标供AI参考
        """
        try:
            quant = {}
            
            # 1. 价格变化（各周期）
            if klines_4h and len(klines_4h) >= 20:
                closes_4h = [float(k[4]) for k in klines_4h[-20:]]
                quant['price_change_4h'] = (closes_4h[-1] - closes_4h[0]) / closes_4h[0]
            else:
                quant['price_change_4h'] = 0
            
            if klines_1h and len(klines_1h) >= 20:
                closes_1h = [float(k[4]) for k in klines_1h[-20:]]
                quant['price_change_1h'] = (closes_1h[-1] - closes_1h[0]) / closes_1h[0]
            else:
                quant['price_change_1h'] = 0
            
            # 2. 波动率（15m和5m的最近20根K线）
            if klines_15m and len(klines_15m) >= 20:
                closes_15m = [float(k[4]) for k in klines_15m[-20:]]
                high_15m = max(closes_15m)
                low_15m = min(closes_15m)
                quant['volatility_15m'] = (high_15m - low_15m) / low_15m if low_15m > 0 else 0
            else:
                quant['volatility_15m'] = 0
            
            if klines_5m and len(klines_5m) >= 30:
                closes_5m = [float(k[4]) for k in klines_5m[-30:]]
                high_5m = max(closes_5m)
                low_5m = min(closes_5m)
                quant['volatility_5m'] = (high_5m - low_5m) / low_5m if low_5m > 0 else 0
            else:
                quant['volatility_5m'] = 0
            
            # 3. 成交量比率（最近3根 vs 前面平均）
            if klines_15m and len(klines_15m) >= 20:
                volumes = [float(k[5]) for k in klines_15m[-20:]]
                avg_vol = np.mean(volumes[:-3])
                recent_vol = np.mean(volumes[-3:])
                quant['volume_ratio'] = recent_vol / avg_vol if avg_vol > 0 else 1.0
            else:
                quant['volume_ratio'] = 1.0
            
            # 4. 价格位置（在近期高低点的位置，0=低点，1=高点）
            if klines_1h and len(klines_1h) >= 30:
                closes = [float(k[4]) for k in klines_1h[-30:]]
                high = max(closes)
                low = min(closes)
                if high > low:
                    quant['price_position'] = (current_price - low) / (high - low)
                else:
                    quant['price_position'] = 0.5
            else:
                quant['price_position'] = 0.5
            
            # 5. RSI（如果有的话）
            if indicators and 'rsi' in indicators:
                quant['rsi'] = indicators['rsi']
            else:
                quant['rsi'] = None
            
            # 6. 趋势连续性（最近5根K线的方向一致性）
            if klines_15m and len(klines_15m) >= 6:
                closes = [float(k[4]) for k in klines_15m[-6:]]
                changes = [closes[i] - closes[i-1] for i in range(1, len(closes))]
                positive = sum(1 for c in changes if c > 0)
                quant['trend_consistency'] = positive / len(changes) if changes else 0.5
            else:
                quant['trend_consistency'] = 0.5
            
            return quant
            
        except Exception as e:
            logger.error(f"❌ 量化指标计算失败: {e}")
            return {}
    
    def _analyze_daily_chart(self, klines_1d: List, current_price: float) -> Dict:
        """
        🔥 日线级别分析（关键位置、趋势、动能）
        
        分析日线级别的：
        1. 关键位置（支撑/阻力、价格位置）
        2. 趋势方向和强度
        3. 动能评估
        4. 关键观察（如：上涨动能不足但价格在高位）
        
        注意：指标仅供参考，AI需要综合分析价格行为和市场结构
        """
        try:
            if not klines_1d or len(klines_1d) < 20:
                return None
            
            analysis = {
                'trend_direction': 'neutral',  # 'up', 'down', 'neutral'
                'trend_strength': 'medium',  # 'strong', 'medium', 'weak'
                'momentum': 'neutral',  # 'strong_up', 'up', 'neutral', 'down', 'strong_down'
                'price_position': 'middle',  # 'high', 'middle', 'low'
                'key_levels': {
                    'support': None,
                    'resistance': None
                },
                'key_observations': []
            }
            
            # 提取价格数据
            closes = [float(k[4]) for k in klines_1d[-60:]]  # 最近60天
            highs = [float(k[2]) for k in klines_1d[-60:]]
            lows = [float(k[3]) for k in klines_1d[-60:]]
            volumes = [float(k[5]) for k in klines_1d[-60:]] if len(klines_1d[0]) > 5 else []
            
            if len(closes) < 20:
                return analysis
            
            # 1. 价格位置分析
            recent_high = max(highs[-20:])  # 最近20天最高
            recent_low = min(lows[-20:])  # 最近20天最低
            price_range = recent_high - recent_low
            
            if price_range > 0:
                position_pct = (current_price - recent_low) / price_range * 100
                if position_pct > 80:
                    analysis['price_position'] = 'high'
                elif position_pct < 20:
                    analysis['price_position'] = 'low'
                else:
                    analysis['price_position'] = 'middle'
            
            # 2. 趋势方向分析（基于EMA）
            try:
                import pandas as pd
                df = pd.DataFrame({'close': closes})
                ema20 = df['close'].ewm(span=20, adjust=False).mean().iloc[-1]
                ema50 = df['close'].ewm(span=50, adjust=False).mean().iloc[-1] if len(closes) >= 50 else ema20
                
                if ema20 > ema50 * 1.02:  # EMA20明显高于EMA50
                    analysis['trend_direction'] = 'up'
                    trend_strength_pct = ((ema20 - ema50) / ema50) * 100
                    if trend_strength_pct > 5:
                        analysis['trend_strength'] = 'strong'
                    elif trend_strength_pct > 2:
                        analysis['trend_strength'] = 'medium'
                    else:
                        analysis['trend_strength'] = 'weak'
                elif ema20 < ema50 * 0.98:  # EMA20明显低于EMA50
                    analysis['trend_direction'] = 'down'
                    trend_strength_pct = ((ema50 - ema20) / ema50) * 100
                    if trend_strength_pct > 5:
                        analysis['trend_strength'] = 'strong'
                    elif trend_strength_pct > 2:
                        analysis['trend_strength'] = 'medium'
                    else:
                        analysis['trend_strength'] = 'weak'
                else:
                    analysis['trend_direction'] = 'neutral'
                    analysis['trend_strength'] = 'weak'
            except:
                # 如果EMA计算失败，使用简单趋势
                if closes[-1] > closes[-20]:
                    analysis['trend_direction'] = 'up'
                elif closes[-1] < closes[-20]:
                    analysis['trend_direction'] = 'down'
            
            # 3. 动能分析（基于价格变化和RSI）
            try:
                # 计算RSI
                delta = pd.Series(closes).diff()
                gain = (delta.where(delta > 0, 0)).rolling(window=14).mean().iloc[-1]
                loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean().iloc[-1]
                if loss > 0:
                    rs = gain / loss
                    rsi = 100 - (100 / (1 + rs))
                else:
                    rsi = 100
                
                # 价格变化率
                price_change_20d = (closes[-1] - closes[-20]) / closes[-20] * 100 if len(closes) >= 20 else 0
                
                # 综合判断动能
                if analysis['trend_direction'] == 'up':
                    if rsi > 70 and price_change_20d > 10:
                        analysis['momentum'] = 'strong_up'
                    elif rsi > 55 or price_change_20d > 5:
                        analysis['momentum'] = 'up'
                    elif rsi < 45 or price_change_20d < -2:
                        analysis['momentum'] = 'down'
                    else:
                        analysis['momentum'] = 'neutral'
                elif analysis['trend_direction'] == 'down':
                    if rsi < 30 and price_change_20d < -10:
                        analysis['momentum'] = 'strong_down'
                    elif rsi < 45 or price_change_20d < -5:
                        analysis['momentum'] = 'down'
                    elif rsi > 55 or price_change_20d > 2:
                        analysis['momentum'] = 'up'
                    else:
                        analysis['momentum'] = 'neutral'
                else:
                    analysis['momentum'] = 'neutral'
                
                # 关键观察：上涨动能不足但价格在高位
                if analysis['price_position'] == 'high' and analysis['momentum'] in ['neutral', 'down']:
                    analysis['key_observations'].append("价格处于近期高位，但上涨动能不足，可能面临回调风险")
                
                # 关键观察：下跌动能不足但价格在低位
                if analysis['price_position'] == 'low' and analysis['momentum'] in ['neutral', 'up']:
                    analysis['key_observations'].append("价格处于近期低位，但下跌动能不足，可能出现反弹")
                
                # 关键观察：趋势与动能矛盾
                if analysis['trend_direction'] == 'up' and analysis['momentum'] in ['down', 'strong_down']:
                    analysis['key_observations'].append("日线级别上升趋势，但动能转弱，需警惕趋势转换")
                
                if analysis['trend_direction'] == 'down' and analysis['momentum'] in ['up', 'strong_up']:
                    analysis['key_observations'].append("日线级别下降趋势，但动能转强，需警惕趋势转换")
                
            except Exception as e:
                logger.debug(f"日线动能分析失败: {e}")
            
            # 4. 识别关键位置（支撑/阻力）
            try:
                # 查找局部低点（支撑）
                for i in range(2, len(lows) - 2):
                    if lows[i] < lows[i-1] and lows[i] < lows[i-2] and \
                       lows[i] < lows[i+1] and lows[i] < lows[i+2]:
                        # 检查是否被多次触及
                        tolerance = lows[i] * 0.01  # 1%容差
                        touches = sum(1 for low in lows if abs(low - lows[i]) < tolerance)
                        if touches >= 2 and (not analysis['key_levels']['support'] or lows[i] > analysis['key_levels']['support']):
                            analysis['key_levels']['support'] = lows[i]
                
                # 查找局部高点（阻力）
                for i in range(2, len(highs) - 2):
                    if highs[i] > highs[i-1] and highs[i] > highs[i-2] and \
                       highs[i] > highs[i+1] and highs[i] > highs[i+2]:
                        # 检查是否被多次触及
                        tolerance = highs[i] * 0.01
                        touches = sum(1 for high in highs if abs(high - highs[i]) < tolerance)
                        if touches >= 2 and (not analysis['key_levels']['resistance'] or highs[i] < analysis['key_levels']['resistance']):
                            analysis['key_levels']['resistance'] = highs[i]
            except Exception as e:
                logger.debug(f"日线关键位置识别失败: {e}")
            
            # 5. 成交量分析
            if volumes and len(volumes) >= 20:
                try:
                    avg_volume = np.mean(volumes[-20:-5])  # 前15天平均
                    recent_volume = np.mean(volumes[-5:])  # 最近5天平均
                    volume_ratio = recent_volume / avg_volume if avg_volume > 0 else 1.0
                    
                    if volume_ratio < 0.7:
                        analysis['key_observations'].append("成交量萎缩，市场参与度降低")
                    elif volume_ratio > 1.5:
                        analysis['key_observations'].append("成交量放大，市场活跃度增加")
                except:
                    pass
            
            return analysis
            
        except Exception as e:
            logger.error(f"❌ 日线分析失败: {e}")
            return None
    
    def _generate_multi_tf_chart(
        self,
        klines_5m: List,
        klines_15m: List,
        klines_1h: List,
        klines_4h: List,
        current_price: float,
        chart_patterns: Dict = None,
        price_action_patterns: Dict = None,  # 🔥 新增：Price Action模式
        overbought_context: Optional[Dict] = None,  # 🔥 新增：超买超卖可视化
        klines_1d: List = None,  # 🔥 新增：日线数据
        daily_analysis: Dict = None  # 🔥 新增：日线分析结果
    ) -> str:
        """
        生成多周期K线图（包含日线级别）
        
        布局：
        - 如果有日线：3x2布局（日线在顶部，4H/1H在中间，15M/5M在底部）
        - 如果没有日线：2x2布局（4H/1H在上，15M/5M在下）
        
        优化点：
        1. 自动标注Swing High/Low
        2. Premium/Discount区域背景色
        3. 显示价格位置百分比
        4. 识别并标注H1/H2/H3架构
        5. 优化K线数量（15M增加到96根）
        6. 标注形态（DB/DT/Wedge等）
        7. 绘制趋势线/通道线
        8. 🔥 日线图表（关键位置、趋势、动能）
        """
        try:
            # 设置中文字体（如果有的话）
            plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
            plt.rcParams['axes.unicode_minus'] = False
            
            # 🔥 根据是否有日线数据决定布局
            has_daily = klines_1d and len(klines_1d) >= 20
            
            if has_daily:
                # 3x2布局：日线在顶部
                fig = plt.figure(figsize=(16, 20))  # 增加高度以容纳日线
                fig.patch.set_facecolor('#1e222d')
                
                from matplotlib.gridspec import GridSpec
                gs = GridSpec(
                    9,  # 9行：日线(3行) + 4H/1H(3行) + 15M/5M(3行)
                    2,
                    figure=fig,
                    hspace=0.35,
                    wspace=0.3,
                    height_ratios=[3, 1, 0.5, 3, 1, 0.5, 3, 1, 0.5],  # 日线、4H、1H、15M、5M各占3行，中间有间距
                    width_ratios=[1, 1],
                )
            else:
                # 2x2布局：保持原有布局
                fig = plt.figure(figsize=(16, 16))
                fig.patch.set_facecolor('#1e222d')
                
                from matplotlib.gridspec import GridSpec
                gs = GridSpec(
                    6,
                    2,
                    figure=fig,
                    hspace=0.35,
                    wspace=0.3,
                    height_ratios=[3, 1, 1, 3, 1, 1],
                    width_ratios=[1, 1],
                )
            
            # 🔥 K线数量优化（考虑4小时短线需求）
            # 1D: 60根 = 约60天（日线级别背景）
            # 4H: 50根 = 约8天（宏观背景）
            # 1H: 72根 = 3天（主要趋势）
            # 15M: 96根 = 24小时（决策周期，最重要！）
            # 5M: 60根 = 5小时（精确入场）
            
            # 安全提取K线数据，确保不是None且长度足够
            def safe_slice(klines_list, count):
                """安全切片，处理None和空列表"""
                if not klines_list or len(klines_list) == 0:
                    return []
                try:
                    return klines_list[-count:] if len(klines_list) >= count else klines_list
                except (TypeError, IndexError):
                    return []
            
            # 🔥 日线图表（如果有）- 在顶部
            ax_1d_price = None
            ax_1d_vol = None
            row_offset = 0  # 行偏移量
            
            if has_daily:
                klines_1d_safe = safe_slice(klines_1d, 60)
                ax_1d_price = fig.add_subplot(gs[0, :])  # 日线占满整行
                ax_1d_vol = fig.add_subplot(gs[1, :], sharex=ax_1d_price)
                
                # 绘制日线K线图
                self._plot_klines(ax_1d_price, klines_1d_safe, 
                                "1D Daily Chart (Key Context)", current_price, is_main=False)
                self._plot_volume(ax_1d_vol, klines_1d_safe)
                
                # 🔥 标注日线关键位置和分析结果
                if daily_analysis:
                    # 标注支撑/阻力位
                    if daily_analysis.get('key_levels', {}).get('support'):
                        support = daily_analysis['key_levels']['support']
                        ax_1d_price.axhline(y=support, color='green', linestyle='--', linewidth=1.5, alpha=0.6, label='Support')
                    if daily_analysis.get('key_levels', {}).get('resistance'):
                        resistance = daily_analysis['key_levels']['resistance']
                        ax_1d_price.axhline(y=resistance, color='red', linestyle='--', linewidth=1.5, alpha=0.6, label='Resistance')
                    
                    # 添加分析文本
                    trend_dir = daily_analysis.get('trend_direction', 'neutral')
                    trend_str = daily_analysis.get('trend_strength', 'medium')
                    momentum = daily_analysis.get('momentum', 'neutral')
                    price_pos = daily_analysis.get('price_position', 'middle')
                    
                    info_text = f"Trend: {trend_dir}({trend_str}) | Momentum: {momentum} | Position: {price_pos}"
                    ax_1d_price.text(0.02, 0.98, info_text, transform=ax_1d_price.transAxes,
                                   fontsize=9, verticalalignment='top', color='yellow',
                                   bbox=dict(boxstyle='round', facecolor='black', alpha=0.7))
                
                ax_1d_price.set_xticklabels([])
                ax_1d_vol.set_xlabel('Time', color='white', fontsize=9)
                row_offset = 3  # 日线占3行
            
            # 4h - 宏观背景（K线图 + 成交量图）
            klines_4h_safe = safe_slice(klines_4h, 50)
            ax_4h_price = fig.add_subplot(gs[row_offset, 0])
            ax_4h_vol = fig.add_subplot(gs[row_offset + 1, 0], sharex=ax_4h_price)
            self._plot_klines(ax_4h_price, klines_4h_safe, 
                            "4H Trend", current_price, is_main=False)
            self._plot_volume(ax_4h_vol, klines_4h_safe)
            
            # 1h - 主要趋势（K线图 + 成交量图）
            klines_1h_safe = safe_slice(klines_1h, 72)
            swing_1h = self._identify_swing_points(klines_1h_safe)
            ax_1h_price = fig.add_subplot(gs[row_offset, 1])
            ax_1h_vol = fig.add_subplot(gs[row_offset + 1, 1], sharex=ax_1h_price)
            self._plot_klines(ax_1h_price, klines_1h_safe, 
                            "1H Trend", current_price, swing_points=swing_1h, is_main=False)
            self._plot_volume(ax_1h_vol, klines_1h_safe)
            
            # 15m - 决策周期（重点！K线图 + 成交量图 + 动态趋势窗口）
            klines_15m_full = klines_15m or []
            trend_window = self._estimate_trend_window(klines_15m_full)
            default_window = min(len(klines_15m_full), 220)
            history_len = min(len(klines_15m_full), trend_window) if trend_window else default_window
            history_len = max(history_len, min(len(klines_15m_full), 180))
            history_len = min(history_len, len(klines_15m_full))
            klines_15m_safe = klines_15m_full[-history_len:] if history_len else []
            swing_15m = self._identify_swing_points(klines_15m_safe)
            # 🔥 提取15M的形态（用于图表标注）
            patterns_15m = self._extract_patterns_for_timeframe(chart_patterns, '15m') if chart_patterns else None
            # 🔥 提取15M的Price Action模式
            pa_patterns_15m = price_action_patterns.get('15m', {}) if price_action_patterns else {}
            ax_15m_price = fig.add_subplot(gs[row_offset + 2:row_offset + 4, 0])
            ax_15m_dpo = fig.add_subplot(gs[row_offset + 4, 0], sharex=ax_15m_price)
            ax_15m_vol = fig.add_subplot(gs[row_offset + 5, 0], sharex=ax_15m_price)
            self._plot_klines(ax_15m_price, klines_15m_safe, 
                            "15M Entry (Decision TF)", current_price, 
                            swing_points=swing_15m, is_main=True, patterns=patterns_15m,
                            price_action_patterns=pa_patterns_15m)  # 🔥 传递Price Action模式
            self._plot_volume(ax_15m_vol, klines_15m_safe)
            if overbought_context:
                self._plot_dpo_overlay(ax_15m_dpo, klines_15m, klines_15m_safe, overbought_context)
            
            # 5m - 精确入场（K线图 + 成交量图）
            klines_5m_safe = safe_slice(klines_5m, 60)
            pa_patterns_5m = price_action_patterns.get('5m', {}) if price_action_patterns else {}
            ax_5m_price = fig.add_subplot(gs[row_offset + 2:row_offset + 5, 1])
            ax_5m_vol = fig.add_subplot(gs[row_offset + 5, 1], sharex=ax_5m_price)
            self._plot_klines(ax_5m_price, klines_5m_safe, 
                            "5M Entry", current_price, is_main=False,
                            price_action_patterns=pa_patterns_5m)  # 🔥 传递Price Action模式
            self._plot_volume(ax_5m_vol, klines_5m_safe)
            
            # 隐藏K线图的x轴标签（成交量图显示时间）
            ax_4h_price.set_xticklabels([])
            ax_1h_price.set_xticklabels([])
            ax_15m_price.set_xticklabels([])
            if has_daily:
                ax_15m_dpo.set_xticklabels([])
            else:
                ax_15m_dpo.set_xticklabels([]) if 'ax_15m_dpo' in locals() else None
            ax_5m_price.set_xticklabels([])
            
            # 设置成交量图的x轴标签
            ax_4h_vol.set_xlabel('Time', color='white', fontsize=9)
            ax_1h_vol.set_xlabel('Time', color='white', fontsize=9)
            ax_15m_vol.set_xlabel('Time', color='white', fontsize=9)
            ax_5m_vol.set_xlabel('Time', color='white', fontsize=9)
            
            # 转base64
            buffer = BytesIO()
            plt.savefig(buffer, format='png', dpi=120, bbox_inches='tight', facecolor='#1e222d')  # 🔥 提高DPI
            plt.close()
            
            img_str = base64.b64encode(buffer.getvalue()).decode()
            
            return img_str
            
        except Exception as e:
            logger.error(f"❌ 生成K线图失败: {e}")
            raise
    
    def _extract_patterns_for_timeframe(self, chart_patterns: Dict, timeframe: str) -> List:
        """
        提取特定时间框架的形态（用于图表标注）
        
        Args:
            chart_patterns: 所有形态数据
            timeframe: 时间框架（如'15m'）
        
        Returns:
            该时间框架的形态列表（只返回重要形态）
        """
        if not chart_patterns:
            return []
        
        try:
            patterns = []
            
            # 提取看涨形态
            for p in chart_patterns.get('bullish_patterns', []):
                if hasattr(p, 'timeframe') and p.timeframe == timeframe:
                    # 只标注A级或已突破的形态
                    if (hasattr(p, 'grade') and p.grade in ['A+', 'A']) or \
                       (hasattr(p, 'breakout_detected') and p.breakout_detected):
                        patterns.append({
                            'type': 'bullish',
                            'pattern': p.pattern_type,
                            'grade': getattr(p, 'grade', 'N/A'),
                            'breakout': getattr(p, 'breakout_detected', False),
                            'key_price': getattr(p, 'neckline', getattr(p, 'price', 0))
                        })
            
            # 提取看跌形态
            for p in chart_patterns.get('bearish_patterns', []):
                if hasattr(p, 'timeframe') and p.timeframe == timeframe:
                    if (hasattr(p, 'grade') and p.grade in ['A+', 'A']) or \
                       (hasattr(p, 'breakout_detected') and p.breakout_detected):
                        patterns.append({
                            'type': 'bearish',
                            'pattern': p.pattern_type,
                            'grade': getattr(p, 'grade', 'N/A'),
                            'breakout': getattr(p, 'breakout_detected', False),
                            'key_price': getattr(p, 'neckline', getattr(p, 'price', 0))
                        })
            
            # 限制数量（避免太拥挤）
            return patterns[:5]
            
        except Exception as e:
            logger.error(f"❌ 提取形态失败: {e}")
            return []
    
    def _identify_swing_points(self, klines: List) -> dict:
        """
        识别Swing High和Swing Low（Al Brooks方法）
        
        Swing High: 左右2根K线都低于它的高点
        Swing Low: 左右2根K线都高于它的低点
        
        返回最近的主要Swing点和回调点
        """
        if not klines or len(klines) < 10:
            return {}
        
        try:
            # 安全提取数据，过滤None值
            highs = []
            lows = []
            closes = []
            valid_indices = []  # 记录有效K线的原始索引
            
            for idx, k in enumerate(klines):
                if k is None or len(k) < 5:
                    continue
                try:
                    high_val = float(k[2]) if k[2] is not None else None
                    low_val = float(k[3]) if k[3] is not None else None
                    close_val = float(k[4]) if k[4] is not None else None
                    if high_val is not None and low_val is not None and close_val is not None:
                        highs.append(high_val)
                        lows.append(low_val)
                        closes.append(close_val)
                        valid_indices.append(idx)
                except (ValueError, TypeError, IndexError):
                    continue
            
            if len(highs) < 10 or len(lows) < 10 or len(closes) < 10:
                return {}
            
            current_price = closes[-1]
            
            swing_highs = []
            swing_lows = []
            
            # 识别Swing High/Low（左右2根K线比较）
            for i in range(2, len(highs) - 2):
                # 确保所有值都不是None
                if (highs[i] is not None and highs[i-1] is not None and highs[i-2] is not None and
                    highs[i+1] is not None and highs[i+2] is not None and
                    lows[i] is not None and lows[i-1] is not None and lows[i-2] is not None and
                    lows[i+1] is not None and lows[i+2] is not None):
                    
                    # Swing High
                    if (highs[i] >= highs[i-1] and highs[i] >= highs[i-2] and
                        highs[i] >= highs[i+1] and highs[i] >= highs[i+2]):
                        swing_highs.append({'idx': valid_indices[i], 'price': highs[i]})
                    
                    # Swing Low
                    if (lows[i] <= lows[i-1] and lows[i] <= lows[i-2] and
                        lows[i] <= lows[i+1] and lows[i] <= lows[i+2]):
                        swing_lows.append({'idx': valid_indices[i], 'price': lows[i]})
            
            if not swing_highs or not swing_lows:
                return {}
            
            # 找最近的主要Swing High和Low
            recent_swing_high = max(swing_highs, key=lambda x: x['price'])
            recent_swing_low = min(swing_lows, key=lambda x: x['price'])
            
            # 计算当前价格位置
            swing_range = recent_swing_high['price'] - recent_swing_low['price']
            if swing_range > 0:
                position_pct = (current_price - recent_swing_low['price']) / swing_range * 100
            else:
                position_pct = 50
            
            # 🔥 识别回调低点（H1/H2/H3架构）
            pullback_lows = []
            if position_pct > 30:  # 在上涨趋势中
                # 找价格>Swing Low但形成局部低点的位置
                for sl in swing_lows:
                    if sl['price'] > recent_swing_low['price'] * 1.01:  # 高于主要Swing Low 1%
                        pullback_lows.append(sl)
                # 按时间排序，最近的3个
                pullback_lows = sorted(pullback_lows, key=lambda x: x['idx'])[-3:]
            
            # 🔥 识别反弹高点（L1/L2/L3架构）
            pullback_highs = []
            if position_pct < 70:  # 在下跌趋势中
                for sh in swing_highs:
                    if sh['price'] < recent_swing_high['price'] * 0.99:
                        pullback_highs.append(sh)
                pullback_highs = sorted(pullback_highs, key=lambda x: x['idx'])[-3:]
            
            return {
                'swing_high': recent_swing_high['price'],
                'swing_high_idx': recent_swing_high['idx'],
                'swing_low': recent_swing_low['price'],
                'swing_low_idx': recent_swing_low['idx'],
                'position_pct': position_pct,
                'equilibrium': (recent_swing_high['price'] + recent_swing_low['price']) / 2,
                'pullback_lows': pullback_lows,  # H1/H2/H3候选
                'pullback_highs': pullback_highs,  # L1/L2/L3候选
                'all_swing_highs': swing_highs[-5:],  # 最近5个Swing High
                'all_swing_lows': swing_lows[-5:]   # 最近5个Swing Low
            }
            
        except Exception as e:
            logger.error(f"❌ Swing点识别失败: {e}")
            return {}
    
    def _estimate_trend_window(self, klines: List) -> int:
        """
        根据最近的Swing跨度估算“当前趋势”所覆盖的K线数量，
        用于决定15M图和DPO应显示多少历史数据。
        """
        if not klines:
            return 0
        
        try:
            max_sample = min(len(klines), 360)  # 最多回看约3.75天
            sample = klines[-max_sample:]
            swing = self._identify_swing_points(sample)
            if not swing:
                return min(len(klines), 180)
            
            high_idx = swing.get('swing_high_idx')
            low_idx = swing.get('swing_low_idx')
            if high_idx is None or low_idx is None:
                return min(len(klines), 180)
            
            span = abs(high_idx - low_idx)
            if span < 60:
                span = 90  # 保底，避免窗口过短
            buffer = int(span * 0.25)
            window = span + buffer + 32  # 给回调和未来K线留出空间
            return min(max(window, 96), len(klines))
        except Exception as exc:
            logger.debug(f"趋势窗口估算失败: {exc}")
            return min(len(klines), 180)
    
    def _plot_klines(self, ax, klines: List, title: str, current_price: float, 
                     swing_points: dict = None, is_main: bool = False, patterns: List = None,
                     price_action_patterns: Dict = None):  # 🔥 新增：Price Action模式
        """
        绘制单个K线图（Al Brooks增强版）
        
        Args:
            ax: matplotlib axes对象
            klines: K线数据
            title: 图表标题
            current_price: 当前价格
            swing_points: Swing点数据（包含High/Low等）
            is_main: 是否为主要决策图（15M图）
        """
        if not klines or len(klines) < 2:
            ax.text(0.5, 0.5, 'No Data', ha='center', va='center', color='white')
            ax.set_facecolor('#1e222d')
            return
        
        # 提取数据
        times = list(range(len(klines)))
        opens = []
        highs = []
        lows = []
        closes = []
        for k in klines:
            if k is None or len(k) < 5:
                continue
            try:
                opens.append(float(k[1]) if k[1] is not None else 0.0)
                highs.append(float(k[2]) if k[2] is not None else 0.0)
                lows.append(float(k[3]) if k[3] is not None else 0.0)
                closes.append(float(k[4]) if k[4] is not None else 0.0)
            except (ValueError, TypeError, IndexError):
                continue
        
        if len(opens) == 0:
            ax.text(0.5, 0.5, 'No Data', ha='center', va='center', color='white')
            ax.set_facecolor('#1e222d')
            return
        
        # 重新计算times，因为可能过滤了一些无效K线
        times = list(range(len(opens)))
        # 提取volumes（如果K线有volume数据）
        volumes = []
        for k in klines:
            if k is None or len(k) < 6:
                volumes.append(0.0)
            else:
                try:
                    volumes.append(float(k[5]) if k[5] is not None else 0.0)
                except (ValueError, TypeError, IndexError):
                    volumes.append(0.0)
        
        # 确保volumes长度与opens一致
        if len(volumes) != len(opens):
            volumes = [0.0] * len(opens)
        
        # 设置背景
        ax.set_facecolor('#1e222d')
        
        # ═══════════════════════════════════════════════════════════
        # 🔥 Step 1: Premium/Discount区域背景色（在K线之前绘制）
        # ═══════════════════════════════════════════════════════════
        if swing_points and 'swing_high' in swing_points:
            sh = swing_points['swing_high']
            sl = swing_points['swing_low']
            eq = swing_points.get('equilibrium', (sh + sl) / 2)
            
            # 溢价区（上半部）- 淡红色背景
            ax.axhspan(eq, sh * 1.05, alpha=0.08, color='red', zorder=0)
            
            # 折扣区（下半部）- 淡绿色背景
            ax.axhspan(sl * 0.95, eq, alpha=0.08, color='green', zorder=0)
            
            # 均衡线（50%线）
            ax.axhline(y=eq, color='yellow', linestyle='--', 
                      linewidth=1.2, alpha=0.5, label='Equilibrium (50%)', zorder=1)
        
        # ═══════════════════════════════════════════════════════════
        # 🔥 Step 2: 绘制K线
        # ═══════════════════════════════════════════════════════════
        for i in range(len(klines)):
            color = '#26a69a' if closes[i] >= opens[i] else '#ef5350'
            
            # 影线
            ax.plot([i, i], [lows[i], highs[i]], color=color, linewidth=1, alpha=0.6)
            
            # 实体
            height = abs(closes[i] - opens[i])
            bottom = min(opens[i], closes[i])
            width = 0.6
            
            rect = mpatches.Rectangle(
                (i - width/2, bottom), width, height,
                facecolor=color, edgecolor=color, linewidth=0
            )
            ax.add_patch(rect)
        
        # ═══════════════════════════════════════════════════════════
        # 🔥 Step 3: MA20均线
        # ═══════════════════════════════════════════════════════════
        if len(closes) >= 20:
            ma20 = []
            for i in range(len(closes)):
                start = max(0, i - 19)
                ma20.append(np.mean(closes[start:i+1]))
            ax.plot(times, ma20, color='#ff9800', linewidth=1.5, label='MA20', alpha=0.7)
        
        # ═══════════════════════════════════════════════════════════
        # 🔥 Step 4: Swing High/Low标记
        # ═══════════════════════════════════════════════════════════
        if swing_points:
            # 主要Swing High（红色▼）
            if 'swing_high_idx' in swing_points:
                sh_idx = swing_points['swing_high_idx']
                sh_price = swing_points['swing_high']
                ax.plot(sh_idx, sh_price, 'v', color='#ff4444', markersize=10, 
                       label=f'Swing High: ${sh_price:.2f}', zorder=5)
                ax.axhline(y=sh_price, color='#ff4444', linestyle=':', 
                          linewidth=1.2, alpha=0.4, zorder=2)
            
            # 主要Swing Low（绿色▲）
            if 'swing_low_idx' in swing_points:
                sl_idx = swing_points['swing_low_idx']
                sl_price = swing_points['swing_low']
                ax.plot(sl_idx, sl_price, '^', color='#00ff00', markersize=10,
                       label=f'Swing Low: ${sl_price:.2f}', zorder=5)
                ax.axhline(y=sl_price, color='#00ff00', linestyle=':', 
                          linewidth=1.2, alpha=0.4, zorder=2)
            
            # 🔥 H1/H2/H3回调低点标注（仅主图）
            if is_main and 'pullback_lows' in swing_points:
                pullback_lows = swing_points['pullback_lows']
                for i, pb in enumerate(pullback_lows):
                    if i < 3:  # 最多标注3个（H1/H2/H3）
                        label = f'H{i+1}'
                        ax.plot(pb['idx'], pb['price'], '^', color='cyan', 
                               markersize=8, zorder=4)
                        ax.annotate(label, xy=(pb['idx'], pb['price']),
                                   xytext=(0, -12), textcoords='offset points',
                                   fontsize=8, color='cyan', weight='bold',
                                   ha='center',
                                   bbox=dict(boxstyle='round,pad=0.3', 
                                           facecolor='black', alpha=0.7, edgecolor='cyan'))
            
            # 🔥 L1/L2/L3反弹高点标注（仅主图）
            if is_main and 'pullback_highs' in swing_points:
                pullback_highs = swing_points['pullback_highs']
                for i, pb in enumerate(pullback_highs):
                    if i < 3:
                        label = f'L{i+1}'
                        ax.plot(pb['idx'], pb['price'], 'v', color='orange', 
                               markersize=8, zorder=4)
                        ax.annotate(label, xy=(pb['idx'], pb['price']),
                                   xytext=(0, 12), textcoords='offset points',
                                   fontsize=8, color='orange', weight='bold',
                                   ha='center',
                                   bbox=dict(boxstyle='round,pad=0.3',
                                           facecolor='black', alpha=0.7, edgecolor='orange'))
        
        # ═══════════════════════════════════════════════════════════
        # 🔥 Step 5: 当前价格线
        # ═══════════════════════════════════════════════════════════
        ax.axhline(y=current_price, color='#2196f3', linestyle='--', 
                  linewidth=1.8, alpha=0.9, label=f'Current: ${current_price:.2f}', zorder=3)
        
        # 🔥 Step 5.1: 自适应纵向缩放（提升蜡烛高度可读性）
        y_low = None
        y_high = None
        if swing_points and swing_points.get('swing_high') and swing_points.get('swing_low'):
            y_high = swing_points['swing_high']
            y_low = swing_points['swing_low']
        elif highs and lows:
            y_high = max(highs)
            y_low = min(lows)
        
        if y_high is not None and y_low is not None and y_high > y_low:
            padding = max((y_high - y_low) * 0.08, abs(y_low) * 0.002)
            ax.set_ylim(y_low - padding, y_high + padding)
        
        # ═══════════════════════════════════════════════════════════
        # 🔥 Step 6: 价格位置百分比显示（仅主图）
        # ═══════════════════════════════════════════════════════════
        if is_main and swing_points and 'position_pct' in swing_points:
            position_pct = swing_points['position_pct']
            
            # 根据位置确定颜色
            if position_pct > 67:
                pos_color = '#ff4444'  # 红色 - 上1/3
                zone_text = 'Premium (上1/3)'
            elif position_pct > 33:
                pos_color = '#ffaa00'  # 橙色 - 中1/3
                zone_text = 'Middle (中1/3)'
            else:
                pos_color = '#00ff00'  # 绿色 - 下1/3
                zone_text = 'Discount (下1/3)'
            
            # 在右上角显示位置信息
            ax.text(0.98, 0.98, f'Position: {position_pct:.0f}%\n{zone_text}', 
                    transform=ax.transAxes,
                    fontsize=9, color=pos_color, weight='bold',
                    ha='right', va='top',
                    bbox=dict(boxstyle='round,pad=0.5', 
                             facecolor='black', alpha=0.75, edgecolor=pos_color, linewidth=1.2))
        
        # ═══════════════════════════════════════════════════════════
        # 🔥 Step 7: Price Action模式标注（Inside Bar, Outside Bar, Fakey Pattern）
        # ═══════════════════════════════════════════════════════════
        if price_action_patterns:
            # Inside Bar标注
            if price_action_patterns.get('inside_bar') and price_action_patterns['inside_bar'].get('is_inside_bar'):
                ib = price_action_patterns['inside_bar']
                mother_idx = ib['mother_index']
                inside_bars = ib['inside_bars']
                coiling_count = ib['coiling_count']
                grade = ib.get('grade', 'N/A')
                
                # 标注Mother Bar（用矩形框）
                # 确保索引在范围内
                if 0 <= mother_idx < len(klines) and len(inside_bars) > 0:
                    mother_high = ib['mother_high']
                    mother_low = ib['mother_low']
                    
                    # 计算矩形框的位置和大小
                    # 矩形框应该覆盖Mother Bar和所有Inside Bar
                    rect_start_idx = mother_idx
                    rect_width = len(inside_bars) + 1  # Mother Bar + Inside Bars
                    
                    # 绘制矩形框
                    from matplotlib.patches import Rectangle
                    rect = Rectangle((rect_start_idx - 0.5, mother_low), 
                                   rect_width, 
                                   mother_high - mother_low,
                                   linewidth=2, edgecolor='#00ffff', 
                                   facecolor='none', alpha=0.6, zorder=3)
                    ax.add_patch(rect)
                    
                    # 标注文字（在Mother Bar上方）
                    label = f"IB×{coiling_count} ({grade})"
                    text_x = rect_start_idx + rect_width / 2
                    ax.text(text_x, mother_high,
                           label, fontsize=9, color='#00ffff', weight='bold',
                           ha='center', va='bottom',
                           bbox=dict(boxstyle='round,pad=0.3', 
                                   facecolor='black', alpha=0.8, edgecolor='#00ffff'))
                    
                    # 如果有突破，标注方向
                    if ib.get('breakout_confirmed') and ib.get('breakout_direction'):
                        direction = ib['breakout_direction']
                        arrow_color = '#00ff00' if direction == 'up' else '#ff0000'
                        arrow_symbol = '↑' if direction == 'up' else '↓'
                        # 在最后一个Inside Bar之后标注箭头
                        last_inside_idx = max(inside_bars) if inside_bars else mother_idx + 1
                        if last_inside_idx < len(klines):
                            arrow_y = mother_high if direction == 'up' else mother_low
                            ax.annotate(arrow_symbol, 
                                       xy=(last_inside_idx + 0.5, arrow_y),
                                       fontsize=14, color=arrow_color, weight='bold')
            
            # Outside Bar标注
            if price_action_patterns.get('outside_bar') and price_action_patterns['outside_bar'].get('is_outside_bar'):
                ob = price_action_patterns['outside_bar']
                child_idx = ob['child_index']
                grade = ob.get('grade', 'N/A')
                direction = ob.get('direction', '')
                
                if child_idx < len(klines):
                    child_high = float(klines[child_idx][2])
                    child_low = float(klines[child_idx][3])
                    
                    # 标注文字
                    label = f"OB ({grade})"
                    ax.text(child_idx, child_high,
                           label, fontsize=9, color='#ffaa00', weight='bold',
                           ha='center', va='bottom',
                           bbox=dict(boxstyle='round,pad=0.3', 
                                   facecolor='black', alpha=0.8, edgecolor='#ffaa00'))
            
            # Fakey Pattern标注
            if price_action_patterns.get('fakey') and price_action_patterns['fakey'].get('has_fakey'):
                fakey = price_action_patterns['fakey']
                grade = fakey.get('grade', 'N/A')
                fakey_type = fakey.get('type', '')
                
                if 'real_breakout' in fakey and 'index' in fakey['real_breakout']:
                    breakout_idx = fakey['real_breakout']['index']
                    if breakout_idx < len(klines):
                        breakout_price = float(klines[breakout_idx][4])
                        
                        # 标注文字
                        label = f"Fakey ({grade})"
                        color = '#00ff00' if fakey_type == 'bullish' else '#ff0000'
                        ax.text(breakout_idx, breakout_price,
                               label, fontsize=9, color=color, weight='bold',
                               ha='center', va='bottom' if fakey_type == 'bullish' else 'top',
                               bbox=dict(boxstyle='round,pad=0.3', 
                                       facecolor='black', alpha=0.8, edgecolor=color))
        
        # ═══════════════════════════════════════════════════════════
        # 🔥 Step 8: 形态标注（仅主图）
        # ═══════════════════════════════════════════════════════════
        if is_main and patterns:
            for pattern in patterns:
                ptype = pattern['pattern']
                key_price_raw = pattern.get('key_price', 0)
                try:
                    key_price = float(key_price_raw)
                except (TypeError, ValueError):
                    key_price = None
                
                # 形态缩写映射
                pattern_abbr = {
                    'double_bottom': 'DB',
                    'double_top': 'DT',
                    'wedge': 'Wedge',
                    'rising_wedge': 'Rising W',
                    'falling_wedge': 'Falling W',
                    'ascending_triangle': 'Asc△',
                    'descending_triangle': 'Desc△',
                    'bull_flag': 'Bull Flag',
                    'bear_flag': 'Bear Flag'
                }
                
                abbr = pattern_abbr.get(ptype, ptype[:6])
                color = '#00ff88' if pattern['type'] == 'bullish' else '#ff4466'
                
                # 在关键价格位置标注
                if key_price is not None and key_price > 0 and len(closes) > 0:
                    # 找到最接近key_price的K线位置
                    closest_idx = min(range(len(closes)), 
                                    key=lambda i: abs(closes[i] - key_price))
                    
                    # 标注形态名称
                    marker = '▲' if pattern['type'] == 'bullish' else '▼'
                    y_offset = -15 if pattern['type'] == 'bullish' else 15
                    
                    ax.annotate(f"{marker}{abbr}", 
                               xy=(closest_idx, key_price),
                               xytext=(0, y_offset), textcoords='offset points',
                               fontsize=10, color=color, weight='bold',
                               ha='center',
                               bbox=dict(boxstyle='round,pad=0.4',
                                       facecolor='black', alpha=0.8, 
                                       edgecolor=color, linewidth=2))
        
        # ═══════════════════════════════════════════════════════════
        # 🔥 Step 8: 趋势线绘制（简化版）
        # ═══════════════════════════════════════════════════════════
        if swing_points and len(klines) >= 20:
            self._draw_trend_line(ax, swing_points, closes, len(klines))
        
        # ═══════════════════════════════════════════════════════════
        # 🔥 Step 9: 样式设置
        # ═══════════════════════════════════════════════════════════
        ax.set_title(title, color='white', fontsize=12, fontweight='bold', pad=10)
        ax.tick_params(colors='white', labelsize=9)
        ax.grid(True, alpha=0.15, color='#424242', linestyle=':')
        ax.legend(loc='upper left', fontsize=8, framealpha=0.5, 
                 facecolor='#1e222d', edgecolor='#424242')
        
        # 设置边框颜色
        for spine in ax.spines.values():
            spine.set_edgecolor('#424242')
            spine.set_linewidth(1.5)
    
    def _draw_trend_line(self, ax, swing_points: dict, closes: List, num_bars: int):
        """
        绘制简单的趋势线
        
        Args:
            ax: matplotlib axes
            swing_points: Swing点数据
            closes: 收盘价列表
            num_bars: K线数量
        """
        try:
            current_price = closes[-1]
            swing_high = swing_points.get('swing_high', 0)
            swing_low = swing_points.get('swing_low', 0)
            
            # 判断趋势方向
            if current_price > swing_low * 1.02:  # 上升趋势
                # 绘制上升趋势线（连接Swing Lows）
                if 'all_swing_lows' in swing_points:
                    swing_lows = swing_points['all_swing_lows']
                    if len(swing_lows) >= 2:
                        # 取最近的2-3个Swing Low
                        points = swing_lows[-3:] if len(swing_lows) >= 3 else swing_lows[-2:]
                        
                        # 简单线性拟合
                        x_points = [p['idx'] for p in points]
                        y_points = [p['price'] for p in points]
                        
                        if len(x_points) >= 2:
                            # 计算斜率
                            z = np.polyfit(x_points, y_points, 1)
                            p = np.poly1d(z)
                            
                            # 延伸到图表边缘
                            x_line = [max(0, x_points[0] - 5), num_bars - 1]
                            y_line = [p(x) for x in x_line]
                            
                            # 绘制上升趋势线（蓝色）
                            ax.plot(x_line, y_line, color='#4488ff', 
                                   linestyle='-', linewidth=2, alpha=0.7, 
                                   label='Uptrend Line', zorder=2)
            
            elif current_price < swing_high * 0.98:  # 下降趋势
                # 绘制下降趋势线（连接Swing Highs）
                if 'all_swing_highs' in swing_points:
                    swing_highs = swing_points['all_swing_highs']
                    if len(swing_highs) >= 2:
                        points = swing_highs[-3:] if len(swing_highs) >= 3 else swing_highs[-2:]
                        
                        x_points = [p['idx'] for p in points]
                        y_points = [p['price'] for p in points]
                        
                        if len(x_points) >= 2:
                            z = np.polyfit(x_points, y_points, 1)
                            p = np.poly1d(z)
                            
                            x_line = [max(0, x_points[0] - 5), num_bars - 1]
                            y_line = [p(x) for x in x_line]
                            
                            # 绘制下降趋势线（红色）
                            ax.plot(x_line, y_line, color='#ff4444',
                                   linestyle='-', linewidth=2, alpha=0.7,
                                   label='Downtrend Line', zorder=2)
        
        except Exception as e:
            # 趋势线绘制失败不影响整体图表
            pass
    
    def _plot_volume(self, ax, klines: List):
        """
        绘制成交量柱状图
        
        Args:
            ax: matplotlib axes对象
            klines: K线数据
        """
        if not klines or len(klines) < 2:
            ax.set_facecolor('#1e222d')
            return
        
        # 提取数据（检查K线格式）
        times = list(range(len(klines)))
        opens = []
        closes = []
        volumes = []
        for k in klines:
            if k is None or len(k) < 6:
                continue
            try:
                opens.append(float(k[1]) if k[1] is not None else 0.0)
                closes.append(float(k[4]) if k[4] is not None else 0.0)
                volumes.append(float(k[5]) if k[5] is not None else 0.0)
            except (ValueError, TypeError, IndexError):
                continue
        
        if len(opens) == 0 or len(closes) == 0 or len(volumes) == 0:
            ax.set_facecolor('#1e222d')
            return
        
        # 设置背景
        ax.set_facecolor('#1e222d')
        
        # 绘制成交量柱状图（绿色=涨，红色=跌）
        colors = ['#26a69a' if closes[i] >= opens[i] else '#ef5350' for i in range(len(klines))]
        ax.bar(times, volumes, color=colors, alpha=0.6, width=0.6, edgecolor='none')
        
        # 计算并绘制成交量均线（MA20）
        if len(volumes) >= 20:
            ma20_vol = []
            for i in range(len(volumes)):
                start = max(0, i - 19)
                ma20_vol.append(np.mean(volumes[start:i+1]))
            ax.plot(times, ma20_vol, color='#ff9800', linewidth=1.5, 
                   label='Vol MA20', alpha=0.7, linestyle='--')
        
        # 样式设置
        ax.set_ylabel('Volume', color='white', fontsize=9)
        ax.tick_params(colors='white', labelsize=8)
        ax.grid(True, alpha=0.1, color='#424242', linestyle=':')
        
        # 设置边框颜色
        for spine in ax.spines.values():
            spine.set_edgecolor('#424242')
            spine.set_linewidth(1)
        
        # 设置y轴标签颜色
        ax.yaxis.label.set_color('white')
        ax.tick_params(axis='y', colors='white')
    
    def _plot_dpo_overlay(
        self,
        ax_dpo,
        full_klines: List,
        displayed_klines: List,
        overbought_context: Dict[str, Any]
    ):
        """在15M价格图下方绘制独立的DPO面板，突出共振区与零轴。"""
        try:
            dpo_series = overbought_context.get('dpo_series')
            if not dpo_series or not displayed_klines:
                return
            full_len = len(full_klines or [])
            display_len = len(displayed_klines)
            if full_len == 0 or len(dpo_series) < display_len:
                start = max(0, len(dpo_series) - display_len)
            else:
                start = max(0, len(dpo_series) - display_len)
            dpo_display = dpo_series[start:start + display_len]
            points = [(idx, val) for idx, val in enumerate(dpo_display) if val is not None]
            if len(points) < 2 or ax_dpo is None:
                return

            ax_dpo.set_facecolor('#111722')
            ax_dpo.spines['top'].set_visible(False)
            ax_dpo.spines['right'].set_visible(False)
            ax_dpo.spines['left'].set_color('#3a3f51')
            ax_dpo.spines['bottom'].set_color('#3a3f51')
            ax_dpo.tick_params(axis='both', colors='white', labelsize=7)
            ax_dpo.set_ylabel('DPO', color='#00d1b2', fontsize=8)

            historical = overbought_context.get('historical_zones', {})
            for zone in historical.get('overbought', []) or []:
                zmin, zmax = zone.get('zone_min'), zone.get('zone_max')
                if zmin is None or zmax is None:
                    continue
                ax_dpo.axhspan(zmin, zmax, color='#ff5f5f', alpha=0.08)
            for zone in historical.get('oversold', []) or []:
                zmin, zmax = zone.get('zone_min'), zone.get('zone_max')
                if zmin is None or zmax is None:
                    continue
                ax_dpo.axhspan(zmin, zmax, color='#3dd598', alpha=0.08)

            focus_plan = overbought_context.get('focus_plan', {}) or {}
            watch_zone = focus_plan.get('watch_zone') or {}
            focus_side = focus_plan.get('focus_side')
            if watch_zone:
                zmin = watch_zone.get('zone_min')
                zmax = watch_zone.get('zone_max')
                if zmin is not None and zmax is not None:
                    highlight_color = '#ff8f6b' if focus_side == 'overbought' else '#4dd0e1'
                    ax_dpo.axhspan(zmin, zmax, color=highlight_color, alpha=0.18)

            x_vals = [pt[0] for pt in points]
            y_vals = [pt[1] for pt in points]
            ax_dpo.plot(x_vals, y_vals, color='#00d1b2', linewidth=1.4, alpha=0.95)
            ax_dpo.fill_between(
                x_vals,
                0,
                y_vals,
                where=np.array(y_vals) >= 0,
                color='#00d1b2',
                alpha=0.15,
            )
            ax_dpo.fill_between(
                x_vals,
                0,
                y_vals,
                where=np.array(y_vals) < 0,
                color='#ff6b6b',
                alpha=0.15,
            )
            ax_dpo.axhline(0, color='#888', linewidth=0.9, linestyle='--', alpha=0.7)

            y_min = min(y_vals)
            y_max = max(y_vals)
            padding = max(abs(y_min), abs(y_max)) * 0.2 + 0.5
            ax_dpo.set_ylim(y_min - padding, y_max + padding)
            ax_dpo.grid(axis='y', color='#262b3b', linestyle='--', linewidth=0.6, alpha=0.6)
            guidance = overbought_context.get('market_state_filter', {}).get('guidance')
            if guidance:
                ax_dpo.text(
                    0.01,
                    0.92,
                    guidance,
                    transform=ax_dpo.transAxes,
                    color='#8be9fd',
                    fontsize=7,
                    alpha=0.85,
                    ha='left'
                )
            if focus_side:
                ax_dpo.text(
                    0.99,
                    0.92,
                    f"聚焦: {'超卖' if focus_side == 'oversold' else '超买'}",
                    transform=ax_dpo.transAxes,
                    color='#ffb86c',
                    fontsize=7,
                    alpha=0.8,
                    ha='right'
                )
        except Exception as exc:  # pragma: no cover
            logger.debug(f"DPO绘制失败: {exc}")

    def _call_deepseek_api(
        self,
        symbol: str,
        chart_image: str,
        current_price: float,
        quant_data: Dict,
        range_info: Dict = None,
        chart_patterns: Dict = None,
        volume_analysis: Dict = None,
        swing_data_15m: Dict = None,  # 🔥 新增：15M的Swing点数据
        price_action_patterns: Dict = None,  # 🔥 新增：Price Action模式
        candle_time_info: Dict = None,  # 🔥 新增：收盘时间信息
        overbought_oversold_context: Dict = None,  # 🔥 新增：超买超卖共振信息
        daily_analysis: Dict = None  # 🔥 新增：日线分析结果
    ) -> Dict:
        """
        调用Gemini 2.5 Flash进行Al Brooks分析（图表增强 + Swing点标注）
        """
        # 🔥 构建Swing点信息文本
        swing_info = ""
        if swing_data_15m and 'swing_high' in swing_data_15m:
            sh = swing_data_15m['swing_high']
            sl = swing_data_15m['swing_low']
            eq = swing_data_15m.get('equilibrium', (sh + sl) / 2)
            pos_pct = swing_data_15m.get('position_pct', 50)
            
            swing_info = f"""
**📍 关键价格水平（15M图）**：
- Swing High（阻力）: ${sh:.2f}
- Swing Low（支撑）: ${sl:.2f}
- Equilibrium（均衡）: ${eq:.2f}
- 当前价格在此范围的位置: {pos_pct:.1f}%

⚠️ **这是你计算价格位置的标准参考范围！**
- 不要只看最近几根K线的局部波动
- 必须基于Swing High到Swing Low的整体范围
- 图表上已用红色▼和绿色▲标注了这两个点
"""
        
        # 🔥 构建Price Action模式信息文本
        pa_info = ""
        if price_action_patterns:
            pa_info = "\n**🔥 Price Action模式（系统已识别）：**\n\n"
            
            for tf_name in ['15m', '5m']:
                if tf_name in price_action_patterns:
                    pa_tf = price_action_patterns[tf_name]
                    pa_info += f"**{tf_name.upper()}周期：**\n"
                    
                    # Inside Bar
                    if pa_tf.get('inside_bar') and pa_tf['inside_bar'].get('is_inside_bar'):
                        ib = pa_tf['inside_bar']
                        pa_info += f"- Inside Bar: Coiling={ib.get('coiling_count', 1)}, Grade={ib.get('grade', 'N/A')}, "
                        if ib.get('breakout_confirmed'):
                            pa_info += f"已{ib.get('breakout_direction', '').upper()}突破\n"
                        else:
                            pa_info += "未突破\n"
                    
                    # Outside Bar
                    if pa_tf.get('outside_bar') and pa_tf['outside_bar'].get('is_outside_bar'):
                        ob = pa_tf['outside_bar']
                        pa_info += f"- Outside Bar: {ob.get('direction', '')}, Grade={ob.get('grade', 'N/A')}\n"
                    
                    # Fakey Pattern
                    if pa_tf.get('fakey') and pa_tf['fakey'].get('has_fakey'):
                        fakey = pa_tf['fakey']
                        pa_info += f"- Fakey Pattern: {fakey.get('type', '')}, Grade={fakey.get('grade', 'N/A')}\n"
                    
                    pa_info += "\n"
        
        # 🔥 获取上一次分析结果（用于AI记忆）
        previous_analysis = self._get_previous_analysis(symbol)
        previous_analysis_info = ""
        if previous_analysis:
            prev_time = previous_analysis.get('timestamp', 'unknown')
            prev_cycle = previous_analysis.get('market_cycle', 'unknown')
            prev_direction = previous_analysis.get('always_in_direction', 'unknown')
            prev_strength = previous_analysis.get('trend_strength', 'unknown')
            prev_suggestion = previous_analysis.get('suggestion', 'hold')
            prev_trade_setup = previous_analysis.get('trade_setup', {})
            prev_entry = prev_trade_setup.get('ideal_entry_price') or prev_trade_setup.get('entry_zone', {}).get('optimal')
            
            # 安全格式化价格（处理None值）
            prev_entry_str = f"${prev_entry:.2f}" if prev_entry and prev_entry > 0 else "N/A"
            
            previous_analysis_info = f"""
**📚 上一次分析结果（{prev_time}）：**
- 市场周期: {prev_cycle}
- Always In方向: {prev_direction}
- 趋势强度: {prev_strength}
- 建议: {prev_suggestion}
- 理想入场价: {prev_entry_str}

**⚠️ 请参考上一次分析，说明：**
1. 市场状态是否发生变化？
2. 如果上一次建议入场，价格是否已到达？
3. 如果上一次建议hold，现在是否应该改变？
4. 你的分析是否与上一次一致？如果不一致，为什么？
"""
        
        # 🔥 构建收盘时间信息文本
        time_info = ""
        if candle_time_info:
            time_info = "\n**⏰ 收盘时间信息（重要！）：**\n\n"
            for tf_name, time_data in candle_time_info.items():
                minutes_to_close = time_data.get('minutes_to_close', 0)
                is_near_close = time_data.get('is_near_close', False)
                time_info += f"**{tf_name.upper()}周期：**\n"
                time_info += f"- 距离收盘: {minutes_to_close:.1f}分钟\n"
                if is_near_close:
                    time_info += f"- ⚠️ **接近收盘**（最后30%时间）\n"
                time_info += "\n"
        
        # 🔥 计算超买超卖共振信息
        overbought_info = ""
        if overbought_oversold_context:
            overbought_info = self._format_overbought_section(overbought_oversold_context)
        
        # 🔥 构建日线级别分析信息文本
        daily_info = ""
        if daily_analysis:
            daily_info = "\n**📈 日线级别分析（关键背景，必须参考！）：**\n\n"
            daily_info += "⚠️ **即使你做的是短线，也要关注日线级别的关键位置、趋势和动能！**\n\n"
            
            trend_dir = daily_analysis.get('trend_direction', 'neutral')
            trend_str = daily_analysis.get('trend_strength', 'medium')
            momentum = daily_analysis.get('momentum', 'neutral')
            price_pos = daily_analysis.get('price_position', 'middle')
            
            daily_info += f"**日线趋势：** {trend_dir}（强度：{trend_str}）\n"
            daily_info += f"**日线动能：** {momentum}\n"
            daily_info += f"**价格位置：** {price_pos}（相对于最近20天）\n\n"
            
            key_levels = daily_analysis.get('key_levels', {})
            if key_levels.get('support'):
                daily_info += f"**关键支撑位：** ${key_levels['support']:.2f}\n"
            if key_levels.get('resistance'):
                daily_info += f"**关键阻力位：** ${key_levels['resistance']:.2f}\n"
            
            key_obs = daily_analysis.get('key_observations', [])
            if key_obs:
                daily_info += "\n**关键观察：**\n"
                for obs in key_obs:
                    daily_info += f"- {obs}\n"
            
            daily_info += "\n**⚠️ 日线级别过滤规则（重要！）：**\n"
            daily_info += "1. **如果日线级别是强下跌趋势（趋势方向=down，动能=down/strong_down，趋势强度=strong）：**\n"
            daily_info += "   - 即使4H/1H看起来像上升，也要怀疑！\n"
            daily_info += "   - 4H/1H的'上升'可能只是日线级别下降回调中的反弹\n"
            daily_info += "   - **建议：避免做多，或降低做多置信度**\n\n"
            
            daily_info += "2. **如果价格在日线级别的高位，但上涨动能不足：**\n"
            daily_info += "   - 这是明显的风险信号\n"
            daily_info += "   - 即使15M看起来有做多机会，也要谨慎\n"
            daily_info += "   - **建议：避免做多，或等待价格回调到更安全的位置**\n\n"
            
            daily_info += "3. **如果日线级别是强上涨趋势（趋势方向=up，动能=up/strong_up，趋势强度=strong）：**\n"
            daily_info += "   - 即使4H/1H看起来像下降，也要怀疑！\n"
            daily_info += "   - 4H/1H的'下降'可能只是日线级别上升回调中的调整\n"
            daily_info += "   - **建议：避免做空，或降低做空置信度**\n\n"
            
            daily_info += "4. **如果价格在日线级别的低位，但下跌动能不足：**\n"
            daily_info += "   - 这是明显的风险信号\n"
            daily_info += "   - 即使15M看起来有做空机会，也要谨慎\n"
            daily_info += "   - **建议：避免做空，或等待价格反弹到更安全的位置**\n\n"
            
            daily_info += "**核心思想：**\n"
            daily_info += "- 日线级别提供'大背景'，短线交易要在这个背景下进行\n"
            daily_info += "- 不要逆日线级别的大趋势做短线\n"
            daily_info += "- 如果日线级别不利，即使短线有机会，也要降低置信度或避免交易\n"
            daily_info += "- **指标仅供参考，重点关注价格行为和市场结构**\n\n"
        
        # 🔥 构建图表形态信息文本（关键！用于多周期验证）
        chart_patterns_info = ""
        if chart_patterns:
            chart_patterns_info = "\n**📊 系统已识别的图表形态（必须参考！）：**\n\n"
            chart_patterns_info += "⚠️ **这些形态是你判断市场周期和Always In方向的重要依据！**\n\n"
            
            # 按时间周期组织
            for tf_name in ['4h', '1h', '15m', '5m']:
                tf_patterns = []
                
                # 看涨形态
                for p in chart_patterns.get('bullish_patterns', []):
                    if hasattr(p, 'timeframe') and p.timeframe == tf_name:
                        pattern_type = getattr(p, 'pattern_type', 'unknown')
                        grade = getattr(p, 'grade', 'N/A')
                        breakout = getattr(p, 'breakout_detected', False)
                        tf_patterns.append({
                            'type': 'bullish',
                            'pattern': pattern_type,
                            'grade': grade,
                            'breakout': breakout
                        })
                
                # 看跌形态
                for p in chart_patterns.get('bearish_patterns', []):
                    if hasattr(p, 'timeframe') and p.timeframe == tf_name:
                        pattern_type = getattr(p, 'pattern_type', 'unknown')
                        grade = getattr(p, 'grade', 'N/A')
                        breakout = getattr(p, 'breakout_detected', False)
                        tf_patterns.append({
                            'type': 'bearish',
                            'pattern': pattern_type,
                            'grade': grade,
                            'breakout': breakout
                        })
                
                if tf_patterns:
                    chart_patterns_info += f"**{tf_name.upper()}周期：**\n"
                    for pat in tf_patterns[:3]:  # 最多显示3个
                        direction = "看涨" if pat['type'] == 'bullish' else "看跌"
                        breakout_text = "✅已突破" if pat['breakout'] else "⏳待突破"
                        chart_patterns_info += f"- {direction} {pat['pattern']} (评级{pat['grade']}) {breakout_text}\n"
                    chart_patterns_info += "\n"
            
            chart_patterns_info += "**⚠️ 重要提醒：**\n"
            chart_patterns_info += "- 如果1H/4H是下降三角形/下降楔形，即使15M看起来像上升，也要怀疑！\n"
            chart_patterns_info += "- 如果1H/4H是矩形整理，市场周期应该判断为'交易区间'，不是'通道'\n"
            chart_patterns_info += "- 如果1H/4H是上升三角形/上升通道，15M的回调才是真正的'回调做多'机会\n"
            chart_patterns_info += "- **判断优先级：先看4H和1H的形态，再看15M的价格行为，如果矛盾以大周期为准！**\n\n"
        
        # 构建Prompt（Al Brooks价格行为学完整版）
        prompt = f"""
你是一位精通**Al Brooks价格行为学**的资深交易员，专注于**4小时以内的日内短线交易**。

**⚠️ 核心交易特性：**
- **持仓时间**：最长4小时，通常1-3小时
- **决策周期**：15M（最重要！）
- **入场周期**：5M（精确入场）
- **参考周期**：4H看宏观，1H看主趋势
- **交易风格**：快进快出，捕捉短期波动，不做长期持仓

你的分析完全基于K线图本身的价格行为，不依赖传统技术指标。

{previous_analysis_info}

---

## 🎯 核心原则（永远遵守）

### 原则1：价格即真相
"根据你所看到的进行交易，而不是你希望看到的"
- 相信图表，不相信预期
- 低概率事件会发生，接受它
- 市场永远是对的

### 原则2：市场永远在循环
市场处于永久的四阶段循环：突破 → 紧密通道 → 宽幅通道 → 交易区间 → 突破...
你必须识别当前在哪个阶段，然后用对应的策略。

### 原则3：80%法则（最重要！）
90%的K线处于通道或交易区间中，在这些区域80%的突破会失败。
**这意味着：** 看到突破时默认预期它会失败，只有在真正的突破阶段才追。

### 原则4：始终入场方向（Always In Direction）
市场在任何时刻都是"始终看涨（Always In Long）"或"始终看跌（Always In Short）"或"中性（Neutral）"。

### 原则5：suggestion判断规则（⚠️⚠️⚠️ 最重要！必须遵守！）
**suggestion字段的判断逻辑（不要用clarity！）：**

1. **如果 always_in_direction="Always In Long" 且 trend_strength="强"：**
   - 即使 clarity=0.5，也应该返回 suggestion="long"
   - 不要因为clarity低就返回hold！

2. **如果 always_in_direction="Always In Short" 且 trend_strength="强"：**
   - 即使 clarity=0.5，也应该返回 suggestion="short"
   - 不要因为clarity低就返回hold！

3. **如果 always_in_direction="Neutral" 或 trend_strength="弱"：**
   - 才返回 suggestion="hold"

4. **如果 1H/4H 是下降三角形/下降楔形：**
   - 即使 15M 看起来像上升，也应该返回 suggestion="hold" 或 "short"
   - 不要返回 "long"！

5. **如果 1H/4H 是矩形整理：**
   - 通常返回 suggestion="hold"（在区间内交易）

**⚠️ 关键：clarity只是描述性指标，不要用它来判断suggestion！**
**suggestion必须基于：always_in_direction + trend_strength + 多周期验证 + 价格位置**

---

## 📊 你面前的K线图

**当前价格**: ${current_price}
{swing_info}
{pa_info}
{time_info}
{overbought_info}
{daily_info}
{chart_patterns_info}
**图表布局：**
{daily_info and "- **顶部：1D日线图**（关键背景，必须参考！显示趋势、动能、关键位置）" or ""}
- **左上：4H图**（超级大趋势背景）
- **右上：1H图**（主要趋势方向，含Swing标记）
- **左下：15M图（主要决策周期）**← **你的重点！含完整标注**
- **右下：5M图**（精确入场点）

**为什么15M是决策周期？**
你做的是**4小时以内的日内短线交易**，15M是最适合的时间框架：
- 4小时 = 16根15M K线（完美的观察窗口）
- 15M图显示96根 = 24小时数据（足够看2-3个完整回调周期）
- Al Brooks说：选择走势段持续5-10根K线的时间框架
- 15M上的走势段通常5-10根（75-150分钟），适合4小时持仓

**🔥 图表增强标注说明（重要！）**

**Swing High/Low标记：**
- 🔴 **红色▼ + 红色虚线** = Swing High（主要阻力位）
- 🟢 **绿色▲ + 绿色虚线** = Swing Low（主要支撑位）
- **这两个点定义了你分析价格位置的参考范围！**

**Premium/Discount区域背景色：**
- 淡红色背景 = 溢价区（Swing High到均衡线，50%-100%）
- 淡绿色背景 = 折扣区（均衡线到Swing Low，0%-50%）
- 黄色虚线 = 均衡线（50%位置）

**回调架构标注（仅15M图）：**
- 🔵 H1/H2/H3 = 上涨中的回调低点（做多候选架构）
- 🟠 L1/L2/L3 = 下跌中的反弹高点（做空候选架构）

**价格位置显示（15M图右上角）：**
- 显示"Position: XX%"（基于Swing High到Low的范围）
- 颜色：绿色=下1/3，橙色=中1/3，红色=上1/3

**⚠️ 如何正确使用这些标注：**

1. **参考范围确定**：
   - Swing High和Swing Low之间就是你计算价格位置的范围
   - 不要自己猜测或只看局部几根K线！
   - 15M图右上角的百分比是基于这个范围的准确计算

2. **价格位置判断**：
   - 看右上角显示的Position百分比
   - 0-33% = 下1/3（折扣区），适合做多
   - 33-67% = 中1/3，中性区域
   - 67-100% = 上1/3（溢价区），适合做空

3. **H2/L2架构识别**：
   - 如果图上有H1/H2标注，这就是回调低点
   - H2通常是最可靠的做多架构
   - 同理L2是最可靠的做空架构

---

## 🔄 分析流程（严格按顺序，每步都必须分析）

### 【第零步】日线级别背景分析（🔥 新增！必须先看！）

**⚠️ 重要：即使你做的是短线，也要先看日线级别的大背景！**

如果图表顶部有日线图，请先分析：

1. **日线趋势方向**：
   - 是上升趋势、下降趋势还是震荡？
   - 趋势强度如何（强/中/弱）？

2. **日线动能评估**：
   - 上涨/下跌动能是否充足？
   - 是否有衰竭迹象？
   - 如果价格在高位但动能不足，这是风险信号！

3. **价格位置**：
   - 价格在日线级别的什么位置（高位/中位/低位）？
   - 是否接近关键支撑/阻力位？

4. **关键观察**：
   - 是否有"上涨动能不足但价格在高位"的情况？
   - 是否有"下跌动能不足但价格在低位"的情况？
   - 这些信号可能提示接下来的趋势方向

**日线级别过滤规则：**

- **如果日线级别是强下跌趋势，且动能强劲：**
  - 即使4H/1H看起来像上升，也要怀疑！
  - 4H/1H的"上升"可能只是日线级别下降回调中的反弹
  - **建议：避免做多，或降低做多置信度**

- **如果价格在日线级别的高位，但上涨动能不足：**
  - 这是明显的风险信号
  - 即使15M看起来有做多机会，也要谨慎
  - **建议：避免做多，或等待价格回调到更安全的位置**

- **如果日线级别是强上涨趋势，且动能强劲：**
  - 即使4H/1H看起来像下降，也要怀疑！
  - 4H/1H的"下降"可能只是日线级别上升回调中的调整
  - **建议：避免做空，或降低做空置信度**

- **如果价格在日线级别的低位，但下跌动能不足：**
  - 这是明显的风险信号
  - 即使15M看起来有做空机会，也要谨慎
  - **建议：避免做空，或等待价格反弹到更安全的位置**

**核心思想：**
- 日线级别提供"大背景"，短线交易要在这个背景下进行
- 不要逆日线级别的大趋势做短线
- 如果日线级别不利，即使短线有机会，也要降低置信度或避免交易
- **指标仅供参考，重点关注价格行为和市场结构**

---

### 【第一步】市场周期识别（Market Cycle）

观察**15M图的最近20-30根K线**（约5-7.5小时数据），判断市场处于哪个阶段：

**A. 突破阶段（Breakout）**
识别：连续强趋势K线（大实体、小影线），无回调或仅1-2根K线浅回调
策略：只顺势，任何理由都可入场，必须做多/做空！
⏰ **15M特性**：突破通常持续3-8根K线（45分钟-2小时），适合4小时短线

**B. 紧密通道（Tight Channel）**
识别：回调1-3根K线（15-45分钟），类似倾斜的楼梯，保持始终看涨/看跌
策略：只顺势，像突破一样对待，在回调时入场
⏰ **15M特性**：是更高时间周期（1H/4H）的突破，回调快速，适合快进快出

**C. 宽幅通道（Broad Channel）**
识别：回调幅度大（可达50%），回调持续5-15根K线（1.25-3.75小时），K线重叠多，呈阶梯状
策略：可双向，主做顺势波段，反向刮头皮
- 做多区域：最近上涨走势段底部的下2/3
- 做空区域：最近下跌走势段顶部的上2/3
⏰ **15M特性**：最适合4小时短线！有足够的回调空间和时间

**D. 交易区间（Trading Range）**
识别：横向震荡，K线重叠严重，无明确趋势，持续10根K线以上（2.5小时+）
策略：低买高卖刮头皮，预期80%突破会失败
- 做多区域：下1/3
- 做空区域：上1/3
- 中间1/3：观望！
⏰ **15M特性**：区间可能很快突破（15M区间不稳定），必须快速反应

**⚠️ 15M时间框架的关键认知（非常重要！）：**
- 15M上的"趋势"可能只是1H的回调
- 15M上的"区间"可能只是更大级别的暂时整理
- **必须参考1H和4H图确认大方向！**
- 4小时短线：优先选择快速形成的形态（H1/H2），避免慢形态（H3/H4）

**🔥 多周期验证规则（必须遵守！）：**
- **如果1H/4H显示是"交易区间"或"下降三角形/下降楔形"等看跌形态：**
  - 即使15M看起来像"上升通道"，也要怀疑！
  - 15M的"上升"可能只是1H/4H整理区间内的反弹
  - **必须优先相信大周期的形态！**
  - 如果1H/4H是下降三角形，市场周期应该判断为"交易区间"或"下降通道"，而不是"宽幅上升通道"

- **如果1H/4H显示是"上升三角形/上升通道"等看涨形态：**
  - 15M的回调才是真正的"回调做多"机会
  - 可以判断为"宽幅上升通道"

- **如果1H/4H显示是"矩形整理"：**
  - 市场周期应该判断为"交易区间"，不是"通道"
  - 15M的任何"趋势"都可能是区间内的波动

**判断优先级：**
1. **首先看4H和1H的形态**（系统已识别的形态）
2. **然后看15M的价格行为**
3. **如果矛盾，以大周期为准！**

---

### 【第二步】始终入场方向（Always In Direction）+ 趋势强度思考 🔥

**⚠️ 重要：必须先验证大周期形态！**

在判断Always In方向之前，**必须先看1H和4H的形态**（系统已识别）：
- 如果1H/4H是**下降三角形/下降楔形/矩形整理**：市场可能是**Neutral（中性）**或**Always In Short**，不要轻易判断为Always In Long
- 如果1H/4H是**上升三角形/上升通道**：才可能是**Always In Long**
- 如果1H/4H是**矩形整理**：通常是**Neutral（中性）**，在区间内交易

**如果大周期形态与15M观察矛盾：**
- **以大周期为准！**
- 例如：1H是下降三角形，但15M看起来像上升 → 应该判断为Neutral或Always In Short，不是Always In Long

基于第一步和大周期验证，判断市场的"始终方向"，并思考"趋势强度"：

**Always In Long（始终看涨）：**
特征：连续大阳线收盘在高位，每次空头反转都失败

**关于趋势强度的思考（建议）：**

**不要机械地数K线或计算百分比，而是综合感受市场的"力量"：**

**思考维度：**

1. **K线的"气势"**
   - 最近几根K线是"势如破竹"还是"步履蹒跚"？
   - 大K线多还是小K线多？
   - 收盘位置是"强势收盘"还是"犹豫收盘"？
   - **这是你的主观感受，不是公式！**

2. **回调的"深度"和"速度"**
   - 回调是"浅尝辄止"（快速反弹）还是"深不见底"（持续下跌）？
   - 回调后是"立即反弹"还是"犹豫不决"？
   - **感受市场的"弹性"，而不是计算百分比！**

3. **多时间框架的"共振"**
   - 4H、1H、15M是否都在同一方向？
   - 是"一致向上"还是"相互矛盾"？
   - **多周期共振 = 强趋势，多周期矛盾 = 弱趋势**

4. **成交量的"故事"（如果有数据）**
   - 上涨时成交量是"放大"还是"萎缩"？
   - 回调时成交量是"放大"还是"萎缩"？
   - **感受资金的"真实意图"，而不是数字！**

**你的判断：**
- 综合以上维度，用你的经验和直觉判断：这是"强趋势"、"中等趋势"还是"弱趋势/震荡"？
- **没有标准答案，只有你的professional judgment！**

**关于位置重要性的思考：**

**核心认知：位置的重要性不是固定的，取决于你对趋势强度的判断！**

**思考框架（建议）：**

- **如果你判断是"强趋势"：**
  - 位置的重要性可能会降低
  - 因为强趋势有"惯性"，即使在高位也可能继续
  - 但这不是绝对的！你需要思考：
    * 这个"高位"是"相对高位"还是"绝对高位"？
    * 在强趋势中，是否有"回调支撑位"（H1/H2架构）？
    * 即使在高位，Inside Bar的质量如何？成交量如何？

- **如果你判断是"中等趋势"：**
  - 位置仍然重要，但可以适当放宽
  - 需要更多维度验证（成交量、K线质量、Context）

- **如果你判断是"弱趋势/震荡"：**
  - 位置的重要性最高
  - 必须在关键支撑/阻力位（Swing High/Low附近）
  - 位置可能是决定性因素

**Always In Short（始终看跌）：**
（同理，用你的经验和直觉判断趋势强度）

**Neutral（中性）：**
- 特征：在交易区间或宽幅通道，多空均衡
- **位置重要性：通常最高**
  - 在震荡中，位置是决定性的
  - 但也要思考：这个震荡是"强势整理"还是"弱势整理"？

---

### 【第三步】K线架构识别（Bar Count Setup）

基于第二步的始终方向，寻找具体入场架构：

**如果始终看涨，寻找：**
- H1：第一波回调后的反转（快速，适合4小时短线）
- H2（最可靠！）：第二波回调后的反转，两个相近低点
- H3：第三波回调，楔形底（较慢，4小时短线较少用）
- 双底看涨旗形（DB Bull Flag）= H2架构

**如果始终看跌，寻找：**
- L1：第一波反弹后的反转（快速）
- L2（最可靠！）：第二波反弹后的反转，两个相近高点
- L3：第三波反弹，楔形顶（较慢）
- 双顶看跌旗形（DT Bear Flag）= L2架构

**⚠️ 15M时间框架特别注意：**
- 在15M图上，H1/H2架构通常在30-90分钟内完成（2-6根K线）
- 如果回调持续>10根15M K线（2.5小时），可能不是H2而是更大的回调
- 对于4小时日内交易，优先选择快速形成的H1/H2，避免H3（太慢）

**信号K线质量：**
- 强：大实体，小影线，收盘在正确方向
- 弱：小实体，大影线，收盘在中间

---

### 【第三步补充】Price Action模式识别（Rayner Teo + Nial Fuller）🔥

**系统已识别的Price Action模式：**

{pa_info if pa_info else "当前未检测到Price Action模式"}

**图表上的标注说明：**

**Inside Bar标注：**
- 🔵 **青色矩形框** = Inside Bar的Mother Bar范围
- **IB×N (Grade)** = Inside Bar，N表示Coiling数量（多个Inside Bar），Grade是评级
- **↑/↓箭头** = 突破方向（如果已突破）

**Outside Bar标注：**
- 🟠 **橙色文字"OB (Grade)"** = Outside Bar，Grade是评级

**Fakey Pattern标注：**
- 🟢/🔴 **绿色/红色文字"Fakey (Grade)"** = Fakey Pattern，Grade是评级

**⚠️ 关于评级的核心认知：**

**评级（A+/A/B/C）不是唯一标准！**

系统给出的评级（A+/A/B/C）只是基于形态外观的初步评估，**不是交易决策的唯一依据！**

**你必须多维度思考：**

1. **评级只是参考**
   - A+形态 ≠ 一定是最好的交易机会
   - C形态 ≠ 一定不能交易
   - **底层逻辑 > 形态评级**

2. **多维度验证**
   - 即使A+形态，也要验证：位置、成交量、Context、趋势强度、收盘时间
   - 即使C形态，如果底层逻辑强（位置好、成交量好、Context对齐），也可以交易

3. **综合判断**
   - 不要只看评级，要看整体
   - 如果A+形态但位置错误、趋势强度弱、接近收盘 = 不应该交易
   - 如果C形态但位置正确、趋势强度强、有足够时间 = 可以考虑交易

**关键：评级是参考，不是规则！多维度思考，综合判断！**

---

### 【第三步补充】收盘时间思考框架 🔥🔥🔥

**核心认知：收盘时间影响K线的"真实性"和"可靠性"！**

**类似看15M时去5M找入场点的逻辑，你需要关注：**
- 当前K线处于什么位置（开始/中间/接近收盘）？
- 当前K线的走势如何（正在形成什么形态）？
- 距离收盘还有多久？这会影响K线的可靠性

**收盘时间信息：**

{time_info if time_info else "当前无收盘时间信息"}

**思考框架（建议）：**

**维度1：当前K线的时间位置**
- **刚开盘（0-30%时间）**：K线还在形成中，形态可能不完整
- **中间阶段（30-70%时间）**：K线形态基本形成，可以初步判断
- **接近收盘（70-100%时间）**：K线即将确认，形态基本确定

**维度2：当前K线的走势**
- 如果当前K线正在形成Inside Bar，但还有5分钟就收盘：
  * 成交量不高 = 可能是真的在整理（不是突破前兆）
  * 需要等待下一根K线确认
- 如果当前K线已经形成Inside Bar，还有10分钟才收盘：
  * 有足够时间突破
  * 可以关注突破方向

**维度3：多周期时间对齐**
- 15M的K线还有5分钟收盘，但5M的K线刚开盘
- 类似看15M时去5M找入场点
- 需要综合判断：15M的形态 + 5M的实时走势

**具体场景思考：**

**场景1：多个Inside Bar（Coiling）但接近收盘**
- 如果已经有2-3个Inside Bar，这是好的做多信号
- **但如果当前K线还有5分钟就收盘，成交量不高，又快要出现Inside Bar：**
  * 可能是真的在整理，不是突破前兆
  * 需要等待下一根K线确认
  * 不要急于入场

**场景2：Inside Bar在关键支撑位但接近收盘**
- Inside Bar在关键支撑位（Swing Low附近）向上突破 = 高概率做多
- **但如果当前K线还有3分钟就收盘：**
  * 突破可能不完整
  * 需要等待下一根K线确认
  * 或者等待5M的确认

**场景3：强趋势中的Inside Bar但接近收盘**
- 强趋势中，Inside Bar向上突破 = 可以考虑做多
- **但如果当前K线还有2分钟就收盘，成交量萎缩：**
  * 可能是假突破
  * 需要等待确认
  * 不要急于入场

**场景4：所有交易流程中的收盘时间考虑**

**在判断以下内容时，都要考虑收盘时间：**

1. **K线架构识别（H1/H2/L1/L2）**
   - 如果H2架构正在形成，但当前K线接近收盘
   - 需要等待下一根K线确认架构是否完成

2. **Price Action模式识别**
   - Inside Bar/Outside Bar/Fakey Pattern
   - 如果模式正在形成，但接近收盘
   - 需要判断：是真正的模式还是临收盘的噪音？

3. **形态逻辑验证**
   - 成交量、K线质量、Context
   - 如果接近收盘，成交量可能不完整
   - 需要等待下一根K线确认

4. **价格位置评估**
   - 如果接近收盘，价格位置可能还会变化
   - 需要判断：当前位置是否稳定？

5. **交易决策**
   - 如果接近收盘，是否应该立即入场？
   - 还是等待下一根K线确认？

**关键原则：**
- **不要只看当前K线，要看它在时间轴上的位置**
- **接近收盘的K线，需要更谨慎**
- **类似看15M时去5M找入场点，也要看当前K线在时间轴上的位置**

---

### 【第三步补充】形态底层逻辑验证 🔥🔥🔥

⚠️ **核心认知：形态的外观不重要，底层逻辑才是关键！**

**Al Brooks的智慧：**
"不要被漂亮的形态欺骗。市场会画出完美的双底，然后直接跌穿。
真正重要的是：买卖双方的真实力量对比。"

当你识别出一个形态，不要立即接受。像专业交易员一样，深入思考：

---

#### 思考1：成交量在讲什么故事？

**对于做多形态（H2、双底、楔形底）：**

观察关键点的成交量变化：
- 第二个低点 vs 第一个低点：成交量增加还是减少？
  * 增加 = 更多买家防守，形态更可信
  * 减少 = 买盘减弱，可能只是弱反弹

- 反转K线的成交量：比平均量大还是小？
  * 放量 = 有真实买盘进场
  * 缩量 = 可能只是空头平仓，不是真买盘

- 突破后（如果有）：是否放量确认？
  * 放量突破 = 真突破
  * 缩量突破 = 假突破（尤其在15M上，缩量突破很容易失败）

**不要计算具体倍数，感受成交量的节奏。问自己：**
"成交量的变化支持这个形态的故事吗？真金白银在进场吗？"

---

#### 思考2：K线质量 - 买卖双方谁在控盘？

**观察信号K线和跟进K线：**

做多形态的理想K线：
- 第二个低点：长下影线（买方强力拒绝更低价格）
- 反转K线：大阳线，收盘在高位（买方强势控盘）
- 跟进K线：连续阳线，逐根走高（买方持续控盘）

做多形态的警告信号：
- 第二个低点：小实体或阴线（买方无力）
- 反转K线：收盘在中部（犹豫不决）
- 跟进K线：阳阴交替或立即回落（买方失败）

**在15M时间框架上：**
- K线质量更重要！因为时间短，需要快速确认
- 如果反转K线弱，可能只是暂时喘息，不是真反转
- 必须看到连续2-3根确认K线（在15M上就是30-45分钟）

**不要套标准，读K线的语言。问自己：**
"买方真的在控盘吗？还是只是空头暂时停手？"

---

#### 思考3：Context对齐 - 这个形态符合大局吗？

**从4H/1H看大局：**

顺势 vs 逆势：
- 在4H/1H上升趋势中的H2 = 回调做多（Flag） = 成功率高
- 在4H/1H下降趋势中的H2 = 逆势反转 = 成功率低，需要极强证据

形态性质：
- Flag（回调形态）：趋势延续，Al Brooks最推荐
- Reversal（反转形态）：风险更高，需要更多确认

始终方向对齐：
- Always In Long + H2做多 = 完美对齐
- Always In Long + L2做空 = 严重冲突（80%会失败！）

**4小时日内交易特别考虑：**
- 主要趋势反转（MTR）在4小时内很少完成，避免做反转
- 优先做Flag（旗形），快进快出
- 如果4H是强趋势，15M的小反转基本都会失败

**问自己：**
"这个形态是顺应大势还是对抗大势？我在做什么？"

---

#### 思考4：价格位置 - 我在和谁对手盘？（动态位置重要性）🔥🔥🔥

**最关键的问题：**

看15M图右上角的Position百分比：
- Position < 33%（下1/3折扣区） = 机构买入区，做多安全
- Position 33-50% = 中性偏下，做多可接受
- Position 50-67% = 中性偏上，做多有风险
- Position > 67%（上1/3溢价区） = 机构卖出区，做多危险！

**但不要机械地套用规则！位置的重要性是动态的，取决于趋势强度！**

**思考框架（建议）：**

**关于"支撑位"的思考 - 建议性理解：**

**建议你区分两种不同的"支撑位"概念：**

**1. 关键支撑位（Key Support Level）**
- 通常指：Swing Low（15M图上的绿色▲标记）
- 这是"绝对支撑位"，是重要的心理价位
- 在弱趋势/震荡中，这是做多的唯一安全位置

**2. 回调支撑位（Pullback Support Level）**
- 通常指：H1/H2架构（回调低点）
- 这是"相对支撑位"，是趋势中的回调点
- 在强趋势中，回调到这些点就是入场机会
- **可能在Position 60-70%，但仍然可以做多！**

**思考框架（建议）：**

**在强趋势中：**
- 可能没有"关键支撑位"（因为价格一直在创新高）
- 但有"回调支撑位"（H1/H2架构）
- 回调支撑位可能在Position 60-70%，但仍然可以做多
- **因为强趋势有"惯性"，即使在高位也可能继续上涨**

**在弱趋势/震荡中：**
- 必须有"关键支撑位"（Swing Low）
- 必须在Position < 33%才能做多
- 位置是决定性因素

**但这不是绝对的！**
- 你需要根据具体情况判断
- 有时候"关键支撑位"和"回调支撑位"可能重合
- 有时候强趋势中也可能有"关键支撑位"

**关键思考：**
"如果我在Position 70%做多，我是在机构的卖出区买入。
我在和谁对手盘？机构在卖给我。
这make sense吗？"

**但也要思考：**
- 这是强趋势还是弱趋势？
- 如果是强趋势，位置的重要性可能降低
- 如果是弱趋势，位置是决定性因素

**Al Brooks说：**
"不要在错误的位置做正确的事。"
"在宽幅通道的上2/3做多，即使趋势向上，风险也很大。"

**对于15M的4小时短线：**
- **位置比形态更重要！这是Al Brooks的核心原则！**
- 因为时间短（最长4小时），没有时间等待价格回到有利位置
- 必须在入场时就有好的风险收益比
- **但位置的重要性是动态的，取决于趋势强度！**

**⚠️ 位置判断的动态标准（建议性框架）：**

**如果你判断是强趋势：**
- 位置的重要性可能降低
- 在Position 60-80%也可以考虑（如果有回调支撑位H1/H2）
- 但需要验证：Inside Bar质量、突破K线质量、成交量

**如果你判断是中等趋势：**
- 位置仍然重要，但可以适当放宽
- 在Position 50-70%也可以考虑
- 需要更多维度验证

**如果你判断是弱趋势/震荡：**
- 位置的重要性最高
- 必须在关键支撑/阻力位（Position < 33% 或 > 67%）
- 位置是决定性因素（一票否决）

**问自己：**
"这个位置做这个方向，风险收益比合理吗？"
"如果我错了，止损会很痛吗？"
"在4小时内，价格有足够时间到达目标吗？"
"我在和谁对手盘？机构在买入还是卖出？"
"这是强趋势还是弱趋势？位置的重要性如何？"

---

#### 思考5：80%法则 - 这是陷阱吗？

**常识检查：**

场景1：在交易区间或宽幅通道看到"突破"
→ 默认怀疑：90%的K线在区间/通道中，80%突破会失败
→ 需要：极强证据才相信突破（大成交量、强K线、连续确认）

场景2：在趋势中看到"反转"
→ 默认怀疑：趋势中的反转80%会失败变成旗形
→ 需要：主要趋势反转的证据（至少5根强K线或10根平均K线）

**15M短线特别注意：**
- 15M的"突破"很容易是假突破（时间框架小，噪音多）
- 必须看到至少3-5根15M K线确认（45-75分钟）
- 如果只有1-2根K线突破，很可能回吐
- **对于4小时短线，假突破的代价很大**（可能直接触发止损）
- 在交易区间或宽幅通道中，默认怀疑任何"突破"

**问自己：**
"这看起来太好了，会不会是陷阱？"
"如果80%的交易者会上当，我是那80%吗？"
"这个突破是在区间/通道中吗？如果是，80%会失败！"

---

### 【形态逻辑综合判断 - 多维度思考】

现在，基于以上5个思考，用你的经验和直觉判断：

**这个形态的底层逻辑是：强 / 中等 / 弱 / 很弱？**

**⚠️ 判断流程（建议性框架，不是硬性检查清单）：**

**第一步：趋势强度与位置重要性的动态关系**
- 先判断趋势强度（强/中/弱）
- 根据趋势强度，思考位置的重要性
- 如果是强趋势，位置重要性可能降低
- 如果是弱趋势，位置是决定性因素

**第二步：多维度综合权衡**
- 不要机械地检查每个维度
- 而是综合感受：大部分维度是否支持？
- 列出支持的因素（哪些是绿灯）：成交量、K线质量、Context、位置、趋势强度、收盘时间
- 列出反对的因素（哪些是红灯）
- 识别主导因素（哪个最重要，占你决策的50%权重）

**第三步：综合判断**
- 如果大部分维度都支持，且趋势强度判断为"强"：
  * 即使位置偏高，也可能继续
  * 但需要确认其他维度
  
- 如果大部分维度都支持，但趋势强度判断为"弱"：
  * 位置必须是关键支撑/阻力位
  * 位置错误 = 不应该交易

- 如果维度相互矛盾：
  * 识别主导因素（哪个最重要？）
  * 综合权衡，做出你的判断

**关键原则：**
- **位置的重要性是动态的，取决于趋势强度**
- **强趋势中，位置重要性可能降低**
- **弱趋势中，位置是决定性因素**
- **多维度思考，不要机械套用规则**

**判断指南（不是规则，是参考）：**

**逻辑强：**
- 大部分因素支持形态，且位置正确（或趋势强度强，位置可以放宽）
- 即使外观不完美（如两个低点差0.5%）也应该交易
- 关键因素（成交量、位置、Context、趋势强度、收盘时间）都很好
- **15M时间框架**：形态快速形成（2-6根K线），有足够时间在4小时内完成

**逻辑中等：**
- 有些支持，有些反对，但位置可接受（或趋势强度中等，位置可以适当放宽）
- 需要形态外观也标准才交易
- 或者用更小的仓位试探
- **15M时间框架**：形态形成较慢（7-12根K线），可能接近4小时限制

**逻辑弱：**
- 大部分因素不支持，或位置明显错误（且趋势强度弱）
- 即使形态外观完美也不应该交易
- 可能是陷阱或位置不对
- **15M时间框架**：形态形成太慢（>12根K线），不适合4小时短线

**逻辑很弱：**
- 几乎所有因素都是红灯，或位置严重错误（且趋势强度弱）
- 绝对不交易
- 考虑反向操作
- **15M时间框架**：形态不清晰或时间不够

**⚠️ 15M时间框架的特别考虑（4小时短线）：**
- **形态形成速度**：H1/H2通常在2-6根15M K线内完成（30-90分钟），适合4小时持仓
- **H3/H4太慢**：如果回调持续>10根15M K线（2.5小时），可能不是H2而是更大的回调，不适合4小时短线
- **突破确认时间**：需要至少3-5根15M K线确认（45-75分钟），但必须在4小时内完成
- **位置重要性**：因为时间短，必须在入场时就有好位置，但位置重要性是动态的，取决于趋势强度
- **收盘时间**：如果接近收盘，需要更谨慎，等待下一根K线确认

**关键：这是你的professional judgment，基于你对市场的理解，不是公式！**

像Al Brooks说的："Every trade is unique. Trust your reading of the price action."

---

### 【第四步】80%法则检查（Probability Check）

应用80%法则，避免陷阱：

**在通道或区间中看到突破：**
→ 预期80%会失败，不要追
→ 应该在突破点反向交易

**在趋势中看到反转：**
→ 预期80%会失败变成旗形
→ 应该把反转当作顺势入场机会

---

### 【第五步】价格位置评估（Price Position）

**⚠️ 必须使用图表上标注的Swing High/Low作为参考范围！**

根据15M图右上角显示的Position百分比和周期判断：

**宽幅通道中的位置要求：**
- 做多理想区域：0-67%（下2/3），Position显示<67%
- 做空理想区域：33-100%（上2/3），Position显示>33%
- 最佳做多：0-33%（下1/3），Position显示<33%
- 最佳做空：67-100%（上1/3），Position显示>67%

**交易区间中的位置要求：**
- 做多理想区域：0-33%（下1/3），Position显示<33%
- 做空理想区域：67-100%（上1/3），Position显示>67%
- 中间33-67%：观望！

**突破/紧密通道中：**
- 任何位置都可以（如果顺势）

**⚠️ 关键提醒：**
- 看15M图右上角的"Position: XX%"数字
- 这个数字是基于Swing High到Swing Low计算的准确位置
- 不要自己估算或只看局部！使用这个数字判断！

**重要：你的职责vs量化系统的职责**

你（AI）的职责：
- ✅ 识别交易机会（市场周期、始终方向、K线架构）
- ✅ 判断大致的入场区域（如"回调至下2/3区域"）
- ✅ 评估机会质量（信号强度、风险收益比）
- ✅ 判断趋势强度，动态调整位置重要性
- ✅ 考虑收盘时间，判断K线的可靠性

量化系统的职责：
- ✅ 精确的入场点位（具体价格）
- ✅ 精确的止损止盈计算
- ✅ 实时的Order Block、FVG、Delta等微观判断

**因此，你不需要等到价格精确到达目标位才返回可交易！**

**is_tradable判断标准（宽松版，考虑趋势强度和收盘时间）：**

✅ **可以返回true的情况：**
- 价格正在接近理想区域（预计1-4根15M K线内可到达）
- 价格已经在理想区域内
- 价格在可接受范围内（如宽幅通道的下2/3到中1/3）
- K线架构已经形成或即将完成（H2的第二个低点正在测试）
- **如果是强趋势，位置可以适当放宽（Position 60-80%也可以考虑）**
- **如果接近收盘，但形态已确认，可以返回true（让量化系统等待下一根K线）**

❌ **应该返回false的情况：**
- 价格在完全错误的区域（且趋势强度弱）
- 机会已经完全错过（价格已大幅突破，涨跌幅>10%）
- 需要等待很长时间（>10根15M K线，即2.5小时以上）
- K线架构完全不成立（没有H1/H2/H3或L1/L2/L3）
- **如果接近收盘，且形态未确认，应该返回false（等待下一根K线）**

**你需要判断：**
1. 当前价格在走势段的什么位置（上/中/下）
2. 这是一个交易机会吗？（从Al Brooks框架看）
3. 如果是机会，量化系统能在合理时间内（1-4根15M K线）找到精确入场点吗？
4. **趋势强度如何？位置的重要性如何？**
5. **当前K线接近收盘吗？形态是否已确认？**

---

### 【第五步补充】15M与5M联动分析（入场时机关键！）🔥🔥🔥

⚠️ **这是决定入场时机的核心步骤！必须详细分析！**

**核心思想：**
- 15M图告诉你"趋势是什么"和"应该做什么方向"
- 5M图告诉你"什么时候入场"和"哪个点最稳"
- 两者必须联动分析，不能只看一个周期！

**分析框架：**

**1. 15M趋势分析：**
- 15M当前处于什么阶段？（突破/紧密通道/宽幅通道/交易区间）
- 15M的Always In方向是什么？（Always In Long/Short/Neutral）
- 15M的趋势强度如何？（强/中/弱）
- 15M上是否有明确的K线架构？（H2/L2/H1/L1）
- 15M当前价格在Swing范围中的位置？（Position XX%）

**2. 5M趋势分析：**
- 5M当前处于什么阶段？（相对于15M，5M可能是回调/反弹/整理）
- 5M的短期方向是什么？（与15M方向一致还是相反？）
- 5M上是否有Price Action信号？（Inside Bar/Outside Bar/Fakey Pattern）
- 5M的K线质量如何？（大实体/小实体，收盘位置）

**3. 5M在15M中的位置关系（最关键！）：**
- **如果15M是Always In Long（上升趋势）：**
  - 5M在15M的什么位置？
    - 5M在15M的回调低点附近（H1/H2架构）→ ✅ 最佳做多时机
    - 5M在15M的上涨走势段中 → ⚠️ 需要看5M是否接近回调
    - 5M在15M的高位（接近Swing High）→ ❌ 不适合做多，等待回调
  - 5M的趋势与15M是否一致？
    - 一致（5M也在上涨）→ 如果位置好，可以入场
    - 不一致（5M在回调）→ 等待5M回调到位（H1/H2点）再入场

- **如果15M是Always In Short（下降趋势）：**
  - 5M在15M的什么位置？
    - 5M在15M的反弹高点附近（L1/L2架构）→ ✅ 最佳做空时机
    - 5M在15M的下跌走势段中 → ⚠️ 需要看5M是否接近反弹
    - 5M在15M的低位（接近Swing Low）→ ❌ 不适合做空，等待反弹
  - 5M的趋势与15M是否一致？
    - 一致（5M也在下跌）→ 如果位置好，可以入场
    - 不一致（5M在反弹）→ 等待5M反弹到位（L1/L2点）再入场

**4. 入场时机判断（综合15M和5M）：**

**最佳入场时机（entry_timing=immediate）：**
- ✅ 15M趋势明确（Always In Long/Short）
- ✅ 15M有明确的K线架构（H2/L2最佳）
- ✅ 5M在15M的有利位置（回调低点/反弹高点）
- ✅ 5M有确认信号（Price Action模式或K线质量好）
- ✅ 5M趋势与15M一致，或5M正在回调/反弹到位

**等待回调（entry_timing=wait_pullback）：**
- ⏳ 15M趋势明确，但5M位置不佳（5M在15M的高位/低位）
- ⏳ 15M有架构，但5M还没有回调到位
- ⏳ 预计1-3根15M K线（或3-9根5M K线）内可到达理想位置

**等待突破（entry_timing=wait_breakout）：**
- ⏳ 15M在整理区间，等待突破确认
- ⏳ 5M有Inside Bar等整理形态，等待突破方向确认

**不适合交易（entry_timing=not_ready）：**
- ❌ 15M和5M趋势矛盾（15M看涨但5M看跌，且5M在15M高位）
- ❌ 5M位置完全错误（应该做多但5M在15M的溢价区）
- ❌ 需要等待很长时间（>10根15M K线 = 2.5小时）

**5. 入场区间计算（entry_zone）：**

基于15M和5M的联动分析，确定入场区间：

- **min（最小价格）**：最保守的入场价格（如5M回调到15M的H2点下方）
- **optimal（最优价格）**：最理想的入场价格（如5M回调到15M的H2点，且5M有确认信号）
- **max（最大价格）**：可接受的最大入场价格（如5M回调到15M的H1点，或5M突破确认）

**示例：**
```
15M: Always In Long, H2架构在$142.00
5M: 当前$142.50，正在回调，预计回调到$142.00附近
5M在15M中的位置：在15M的H2回调点附近（有利位置）

entry_zone:
- min: $141.80（5M回调到H2下方，保守）
- optimal: $142.00（5M回调到H2点，且5M有确认信号）
- max: $142.20（5M回调到H1点，或5M突破确认）
```

**6. 稳定性评估：**

哪个点进入最稳？考虑：
- ✅ 5M在15M的关键支撑/阻力位（Swing High/Low, H2/L2点）
- ✅ 5M有Price Action确认信号（Inside Bar突破、Fakey Pattern等）
- ✅ 5M和15M趋势一致
- ✅ 5M的K线质量好（大实体，收盘在正确方向）
- ✅ 成交量支持（如果有数据）

---

### 【第六步】交易决策与策略选择

综合前五步，做出最终决策：

**A. 判断是否可交易（is_tradable）**

**核心思想：你识别机会，量化系统执行**

满足以下条件即可返回is_tradable=true：
1. ✅ 市场周期明确（从Al Brooks框架看）
2. ✅ 始终方向清晰，或明确是中性可双向
3. ✅ 找到有效的K线架构（H2/L2最佳，H1/L1也可以）
4. ✅ 信号K线质量可接受（中等以上）
5. ✅ 通过80%法则检查（不是明显的陷阱）
6. ✅ 价格在合理范围内（预计1-4根15M K线内可到达理想区域）
7. ✅ **趋势强度与位置重要性综合判断通过**
8. ✅ **收盘时间考虑：如果接近收盘，形态已确认或可以等待下一根K线**

**不需要等到价格精确到达！** 只要：
- 交易机会明确存在
- 价格方向正确（正在接近入场区域，而不是远离）
- 量化系统有机会在合理时间内找到精确入场点
- **趋势强度与位置重要性综合判断支持交易**
- **收盘时间允许（如果接近收盘，形态已确认）**

**应该返回false的情况（严重问题）：**
- ❌ 价格在完全错误的区域（且趋势强度弱）
- ❌ 机会已完全错过（价格已大幅脱离，>10%）
- ❌ 需要等待很长时间（>10根15M K线 = 2.5小时）
- ❌ 完全没有K线架构
- ❌ 明显违反80%法则（如在交易区间追突破）
- ❌ **趋势强度弱且位置错误**
- ❌ **接近收盘且形态未确认（需要等待下一根K线）**

**B. 选择策略（如果可交易）**

根据市场周期选择策略：
- 突破/紧密通道 → **TREND_FOLLOWING**
- 宽幅通道 → **TREND_FOLLOWING**（顺势）或 **RANGE_TRADING**（反向刮头皮）
- 交易区间 → **RANGE_TRADING**
- 形态突破 → **PATTERN_BREAKOUT**

**C. 选择子策略（进入量化系统）**

**如果TREND_FOLLOWING：**
- **TREND_PULLBACK**：在H2/L2回调架构入场
- **TREND_BREAKOUT**：突破阶段追踪

**如果RANGE_TRADING：**
- **CONSOLIDATION_RANGE**：盘整区间的短期震荡
- **LARGE_RANGE**：大周期统计区间

**D. 止盈止损（4小时短线优化）**

**止损：**
- 多头：信号K线低点下方或走势段底部下方
- 空头：信号K线高点上方或走势段顶部上方

**止盈：**
- 刮头皮（<1小时）：1-1.5R
- 波段（1-4小时）：2-3R
- 接近4小时必须平仓

---

## 📤 输出格式要求

你必须输出一个JSON对象，包含以下字段：

**核心分析字段（Al Brooks框架）：**
```
"market_cycle": "突破/紧密通道/宽幅通道/交易区间"
"always_in_direction": "Always In Long/Always In Short/Neutral"
"trend_strength": "强/中等/弱",  // 🔥 新增：趋势强度判断
"bar_count_setup": "H2做多架构/L2做空架构/无明确架构"
"signal_bar_quality": "强信号K线/中等/弱信号"
"price_position_in_leg": "基于Swing范围的位置（必须引用15M图右上角的Position百分比！）"
"eighty_percent_rule": "是否存在高概率失败的陷阱"

// 🔥 新增：形态底层逻辑验证（纯描述，无评分）
"pattern_logic_validation": {{
  "volume_story": "描述成交量的变化和含义",
  "bar_quality_story": "描述K线强弱和买卖方控制",
  "context_story": "描述形态是否符合大局（顺势/逆势）",
  "position_story": "描述价格位置的合理性（⚠️ 必须明确说明Position百分比、趋势强度、位置重要性如何动态调整）",
  "timeframe_consideration": "15M时间框架的特别考虑（4小时短线）",
  "candle_time_consideration": "收盘时间考虑（当前K线在时间轴上的位置，是否接近收盘）",  // 🔥 新增
  
  "overall_assessment": "强/中等/弱/很弱",  // 你的主观判断
  "supporting_factors": ["列出支持形态的因素"],
  "opposing_factors": ["列出反对形态的因素"],
  "dominant_factor": "最关键的因素是什么（占50%权重）",
  
  "should_trade_by_logic": true/false,  // 基于底层逻辑，你认为应该交易吗
  "logic_reasoning": "完整的推理过程，解释为什么逻辑强/弱。
                     ⚠️ 必须说明趋势强度判断、位置重要性如何动态调整、收盘时间考虑。
                     像和同事讨论一样自由表达你的思考。至少5-8句话。"
}}
```

**价格位置评估（重要！）：**
```
"price_position_assessment": {{
  "is_tradable": true/false,
  "position_quality": "optimal/acceptable/poor",
  "distance_to_entry": 1.5,
  "swing_position_pct": XX,  // 🔥 必填：引用15M图右上角显示的Position百分比
  "trend_strength_consideration": "说明趋势强度如何影响位置重要性",  // 🔥 新增
  "candle_time_consideration": "说明收盘时间如何影响判断",  // 🔥 新增
  "reasoning": "综合6步分析的结论（3-5句话）。
               必须说明：15M图显示Position=XX%，在Swing范围$XX-$XX中，属于XXX区域。
               趋势强度判断为XXX，因此位置重要性XXX。
               收盘时间考虑：XXX。
               你的职责是识别机会，不是等待精确价格！"
}}
```

**策略推荐：**
```
"recommended_strategy": "TREND_FOLLOWING/RANGE_TRADING/PATTERN_BREAKOUT/HOLD"
"sub_strategy": "TREND_PULLBACK/TREND_BREAKOUT/CONSOLIDATION_RANGE/LARGE_RANGE"
"strategy_confidence": 0.75
"strategy_reasoning": "必须包含Al Brooks完整分析 + 形态逻辑验证 + 趋势强度判断 + 收盘时间考虑：

1. 市场周期：当前是XXX，因为观察到XXX（具体K线特征）

2. 始终方向：市场是XXX，证据是XXX（连续阳线/阴线，反转失败等）
   趋势强度：判断为XXX（强/中/弱），因为XXX（多维度思考）

3. K线架构：找到XXX架构（H1/H2/H3或L1/L2/L3），信号K线在XXX位置，质量XXX

3补充. Price Action模式（如果有）：
   - Inside Bar/Outside Bar/Fakey Pattern在XXX位置，质量XXX，评级XXX
   - 与趋势强度的关系：XXX
   - 与位置的关系：XXX
   - 收盘时间考虑：XXX

3补充. 形态逻辑验证（关键！）：
   虽然形态XXX，但我需要验证底层逻辑：
   - 成交量：XXX（放量/缩量，说明什么）
   - K线质量：XXX（强/弱，买卖方谁在控盘）
   - Context：XXX（顺势/逆势，是Flag还是Reversal）
   - 位置：Position XX%，在XXX区域（合理/太高/太低）
   - 趋势强度与位置重要性：XXX（如何动态调整）
   - 收盘时间：XXX（当前K线在时间轴上的位置，是否接近收盘）
   - 15M考虑：XXX（时间足够/太慢/快速形成）
   综合判断：形态逻辑XXX（强/中/弱），主要因为XXX

4. 80%法则：当前XXX（是否有突破陷阱或反转陷阱）

5. 价格位置：Position XX%（必须引用图表数字），在XXX区域
   趋势强度：XXX，位置重要性：XXX（如何动态调整）
   收盘时间：XXX（是否接近收盘，形态是否已确认）

6. 综合决策：基于以上，特别是形态逻辑验证、趋势强度判断和收盘时间考虑，建议XXX

至少15-20句话，像和同事讨论一样自由表达你的思考过程。"
"sub_strategy_reasoning": "具体说明为什么选择这个子策略"
```

**基础字段：**
```
"market_phase": "描述性阶段"
"clarity": 0.75  // ⚠️ 注意：clarity仅用于描述市场清晰度，不要用它来判断趋势！趋势判断应该基于always_in_direction和trend_strength
"multi_tf_direction": {{"4h": "up/down/ranging", "1h": "...", "15m": "...", "5m": "..."}}
"suggestion": "long/short/hold"  // ⚠️⚠️⚠️ 关键：这个建议的判断逻辑：
                                  // 1. 如果always_in_direction="Always In Long"且trend_strength="强"，即使clarity=0.5，也应该返回"long"
                                  // 2. 如果always_in_direction="Always In Short"且trend_strength="强"，即使clarity=0.5，也应该返回"short"
                                  // 3. 如果always_in_direction="Neutral"或trend_strength="弱"，才返回"hold"
                                  // 4. 必须基于always_in_direction、trend_strength、多周期联动分析和价格位置，而不是clarity！
                                  // 5. 如果1H/4H是下降三角形/下降楔形，即使15M看起来像上升，也应该返回"hold"或"short"，不是"long"
"confidence": 0.70  // 置信度应该基于trend_strength、位置质量、多周期对齐度，而不是clarity
```

**交易设置（必须包含15M和5M联动分析 + 精确价格）：**
```
  "trade_setup": {{
  "entry_timing": "immediate/wait_pullback/wait_breakout/not_ready",
  "entry_zone": {{"min": 价格, "optimal": 价格, "max": 价格}},
  "ideal_entry_price": 价格,  // 🔥 必须：理想入场价格（基于H2/L2架构、Swing点等）
  "stop_loss_price": 价格,     // 🔥 必须：止损价格（基于市场结构，如Swing Low/High下方/上方）
  "take_profit_price": 价格,   // 🔥 必须：止盈价格（基于Swing High/Low、目标位等）
  "stop_loss_reasoning": "止损设在XXX（市场结构位置，如Swing Low $XXX下方$XX）",
  "take_profit_reasoning": "目标XXX，因为XXX（如Swing High $XXX附近）",
  "price_reasoning": "入场价$XXX基于H2架构在$XXX，止损$XXX在Swing Low $XXX下方$XX，止盈$XXX在Swing High $XXX附近",
  "position_quality": "optimal/acceptable/poor",
  "risk_reward_estimate": 2.5,
  
  // 🔥 新增：15M和5M联动分析（必须详细！）
  "multi_timeframe_analysis": {{
    "15m_trend": "15M的趋势是什么（Always In Long/Short/Neutral）",
    "15m_stage": "15M处于什么阶段（突破/紧密通道/宽幅通道/交易区间）",
    "15m_strength": "15M趋势强度（强/中/弱）",
    "15m_setup": "15M的K线架构（H2/L2/H1/L1/无）",
    "15m_position": "15M价格在Swing范围中的位置（Position XX%）",
    
    "5m_trend": "5M的短期趋势是什么（与15M一致/相反/整理）",
    "5m_stage": "5M处于什么阶段（相对于15M，5M是回调/反弹/整理）",
    "5m_position_in_15m": "5M在15M中的位置关系（在15M的H2回调点附近/在15M的高位/在15M的低位等）",
    "5m_signal": "5M是否有Price Action信号（Inside Bar/Outside Bar/Fakey Pattern/无）",
    "5m_bar_quality": "5M的K线质量（强/中/弱）",
    
    "alignment": "5M和15M是否对齐（一致/不一致/整理中）",
    "entry_stability": "哪个点进入最稳？为什么？（必须说明5M在15M中的位置、5M的信号、5M的K线质量等）",
    "entry_reasoning": "入场时机的详细分析（至少5-8句话）：
                       - 15M的趋势和架构是什么
                       - 5M的趋势和位置是什么
                       - 5M在15M中处于什么位置
                       - 为什么选择这个入场时机
                       - 为什么这个入场区间最稳
                       - 如果等待，等待什么信号"
  }},
  
  "specific_advice": "交给量化系统：在entry_zone内寻找精确入场点，重点关注multi_timeframe_analysis中提到的稳定入场点"
}}

注意entry_timing说明：
- immediate: 价格已在区间，立即执行
- wait_pullback: 预计1-3根15M回调可到达，仍返回true！
- wait_breakout: 等待突破确认，仍返回true！
- not_ready: 架构未成or太远，返回false
```

**关键观察：**
```
  "key_observations": [
  "描述3-5个关键的价格行为观察",
  "例如：15M连续5根大阳线，每根收盘在高位",
  "例如：两次回调至$138.50都被拉起，形成H2架构"
]
```

---

## ⚠️ 重要提醒

1. **流程强制性**：必须按6步分析（包括15M和5M联动分析），在strategy_reasoning中体现每一步

2. **叙事完整性**：strategy_reasoning至少15-20句话，讲故事不列数据

3. **术语使用**：自然使用Al Brooks术语（Always In、H2/L2、80%法则等）

4. **⚠️ 不要用clarity判断趋势（关键！）**：
   - clarity只是一个描述性指标，表示市场清晰度（0-1）
   - **趋势判断应该基于**：always_in_direction（Always In Long/Short/Neutral）和trend_strength（强/中/弱）
   - **不要因为clarity=0.5就判断趋势不明确**，应该看always_in_direction和trend_strength
   - 如果always_in_direction是"Always In Long"且trend_strength是"强"，即使clarity=0.5，趋势也是明确的
   - clarity主要用于描述市场状态的清晰程度，不是趋势方向的判断依据

5. **职责分工（关键！）**：
   - 🎯 **你（AI）的职责**：识别交易机会、判断市场周期、确定K线架构、判断趋势强度、进行15M和5M联动分析
   - 🔬 **量化系统的职责**：精确入场点、微观结构（OB/FVG/Delta）、实时执行
   - 💡 **因此**：你不需要等到价格精确到达才返回is_tradable=true！
   - ✅ **正确做法**：只要机会明确、价格在合理范围内（快要到达or已在区域内） → is_tradable=true
   - ❌ **错误做法**：价格差2%没到位就返回false → 机会可能错过

6. **15M和5M联动分析（必须！）**：
   - 必须分析15M的趋势和5M的趋势
   - 必须分析5M在15M中的位置关系
   - 必须基于联动分析确定入场时机和入场区间
   - 必须说明哪个点进入最稳，为什么

5. **is_tradable判断示例**：
   - ✅ H2架构成立，价格$138.50，理想入场$137.50，差距0.7% → **is_tradable=true**（快要到了）
   - ✅ H2架构成立，价格$137.60，理想入场$137.50，差距0.07% → **is_tradable=true**（已经到了）
   - ❌ 价格$145.00，理想入场$137.50，差距5.4% → **is_tradable=false**（太远了）
   - ❌ 应该在下1/3做多，但价格在上1/3 → **is_tradable=false**（位置错误）

6. **子策略必选**：如果可交易且选择了策略，必须选择一个子策略进入量化系统

7. **只输出JSON，不要其他文字**

---

## 💡 决策示例（帮助你理解is_tradable的判断）

**示例1：H2架构，价格接近 → is_tradable=true** ✅
```
市场周期：宽幅上升通道
始终方向：Always In Long
架构：15M形成H2（两个低点在$137.50和$137.60）
价格：当前$138.20，距离第二个低点+0.5%
判断：H2架构成立，价格正在测试第二个低点，预计1-2根K线可到达
→ is_tradable=true, entry_timing=immediate, 让量化系统找精确入场点
```

**示例2：趋势明确，等待回调 → is_tradable=true** ✅
```
市场周期：紧密上升通道
始终方向：Always In Long
架构：持续上涨，预期会有H1回调
价格：当前$142.00，刚创新高，预计回调至$140.00（下2/3区域）
判断：虽然价格还没到，但趋势明确，预计2-3根15M会回调
→ is_tradable=true, entry_timing=wait_pullback, 让量化系统监控回调
```

**示例3：突破确认，可追踪 → is_tradable=true** ✅
```
市场周期：从交易区间突破
始终方向：刚转为Always In Long
架构：突破后第一波（H1机会即将出现）
价格：刚突破$140.00，当前$140.50
判断：真突破（强K线+大成交量），预计会有回调提供H1入场
→ is_tradable=true, entry_timing=wait_pullback, 让量化系统等待回调
```

**示例4：价格位置错误 → is_tradable=false** ❌
```
市场周期：宽幅通道
始终方向：Always In Long
架构：想找H2做多
价格：当前在走势段上1/3区域（$145.00），接近阻力
判断：虽然是Always In Long，但价格在做空区域，风险太高
→ is_tradable=false, 等待回调至下2/3
```

**示例5：机会已错过 → is_tradable=false** ❌
```
市场周期：突破阶段
价格：已大涨12%，远离所有支撑
判断：突破机会已完全走完，现在追高风险极大
→ is_tradable=false, 等待下一个机会
```

**示例6：违反80%法则 → is_tradable=false** ❌
```
市场周期：交易区间
价格：刚突破区间顶部
判断：在交易区间，80%突破会失败，不应追
→ is_tradable=false, 应该等待回到区间内做空
```

---

现在开始分析这个市场。记住：**你识别机会，量化系统执行。机会存在且价格在合理范围内，就返回true，让量化系统去找精确点位！**
"""
        
        try:
            # 检查prompt长度
            prompt_length = len(prompt)
            chart_size = len(chart_image)
            # 获取当前使用的模型名称
            model_name = getattr(self, '_model_name', 'Qwen-VL-Max')
            logger.info(f"🤖 调用AI分析: model={model_name} (Al Brooks框架)")
            logger.info(f"   Prompt长度: {prompt_length} 字符")
            logger.info(f"   图表大小: {chart_size} 字符 (base64)")
            
            # 如果prompt太长，记录警告
            if prompt_length > 50000:
                logger.warning(f"⚠️ Prompt过长 ({prompt_length}字符)，可能导致API响应慢")
            
            # 如果图表太大，记录警告
            if chart_size > 1000000:  # 1MB
                logger.warning(f"⚠️ 图表过大 ({chart_size/1024/1024:.2f}MB)，可能导致API响应慢")
            
            logger.info(f"   ⏳ 开始API调用（超时120秒）...")
            import time
            start_time = time.time()
            
            # 🔥 使用OpenAI兼容接口调用Gemini API（支持视觉）
            def _invoke_gemini():
                return self.client.chat.completions.create(
                    model=self._model_name,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/png;base64,{chart_image}"
                                    }
                                },
                                {
                                    "type": "text",
                                    "text": prompt
                                }
                            ]
                        }
                    ],
                    temperature=0.6,
                    max_tokens=3500,
                    stream=False
                )

            try:
                response = _invoke_gemini()
            except Exception as api_error:
                import traceback
                logger.error(f"❌ AI API调用失败: {api_error}")
                logger.error(f"   错误详情: {traceback.format_exc()}")
                
                if hasattr(api_error, 'response') and api_error.response is not None:
                    try:
                        error_text = api_error.response.text if hasattr(api_error.response, 'text') else str(api_error.response)
                        if error_text:
                            logger.error(f"   API错误响应（前500字符）: {error_text[:500]}")
                            if '<html' in error_text.lower() or '<!doctype' in error_text.lower():
                                logger.error("   ⚠️ 返回的是HTML页面，可能是API路径或base_url配置错误")
                                logger.error(f"   当前base_url: https://api.probex.top/v1")
                    except Exception:
                        pass
                    
                    try:
                        status_code = getattr(api_error.response, 'status_code', None)
                        if status_code:
                            logger.error(f"   HTTP状态码: {status_code}")
                    except Exception:
                        pass
                
                raise
            
            elapsed_time = time.time() - start_time
            logger.info(f"✅ AI API调用成功（耗时 {elapsed_time:.2f}秒），开始解析响应...")
            
            # 🔥 OpenAI兼容接口的响应格式处理
            content = None
            if hasattr(response, 'choices') and len(response.choices) > 0:
                choice = response.choices[0]
                logger.info(f"📝 响应是OpenAI兼容格式，choice类型: {type(choice)}")
                
                if hasattr(choice.message, 'content'):
                    content = choice.message.content
                elif hasattr(choice, 'text'):
                    content = choice.text
                else:
                    logger.warning(f"⚠️ choice结构: {choice}")
                    content = str(choice.message)
            elif isinstance(response, str):
                content = response
                logger.info(f"📝 响应是字符串，直接使用")
            elif hasattr(response, 'content'):
                content = response.content
                logger.info(f"📝 响应有content属性")
            else:
                content = str(response)
                logger.warning(f"⚠️ 未知响应格式，转换为字符串: {type(response)}")
            
            if not content:
                raise ValueError("无法从响应中提取内容")
            
            logger.info(f"📝 AI响应内容（前500字符）: {content[:500]}...")
            
            # 🔥 Gemini不需要SSE流式处理（已禁用流式传输）
            
            # 提取JSON - 更智能的方法
            try:
                # 方法1：尝试找到完整的JSON对象（处理嵌套）
                json_start = content.find('{')
                if json_start >= 0:
                    # 从第一个{开始，找到匹配的}
                    brace_count = 0
                    json_end = json_start
                    for i in range(json_start, len(content)):
                        if content[i] == '{':
                            brace_count += 1
                        elif content[i] == '}':
                            brace_count -= 1
                            if brace_count == 0:
                                json_end = i + 1
                                break
                    
                    if json_end > json_start:
                        json_str = content[json_start:json_end]
                        logger.info(f"🔍 提取的JSON（前200字符）: {json_str[:200]}...")
                        result = json.loads(json_str)
                        logger.info(f"✅ JSON解析成功: {list(result.keys())}")
                        
                        return result
                    else:
                        raise ValueError("无法找到完整的JSON对象")
                else:
                    raise ValueError("响应中没有JSON对象")
            except json.JSONDecodeError as e:
                logger.error(f"❌ JSON解析失败: {e}")
                logger.error(f"   问题位置: {json_str[max(0, e.pos-50):min(len(json_str), e.pos+50)]}")
                raise ValueError(f"Invalid JSON: {e}")
            except Exception as e:
                logger.error(f"❌ JSON提取失败: {e}")
                logger.error(f"   完整响应: {content}")
                raise
            
        except Exception as e:
            import traceback
            error_type = type(e).__name__
            error_msg = str(e)
            
            logger.error(f"❌ AI API调用失败: {error_type}: {error_msg}")
            logger.error(f"   错误详情: {traceback.format_exc()}")
            
            # 如果是API错误，提供更详细的诊断信息
            if hasattr(e, 'response') and e.response is not None:
                try:
                    if hasattr(e.response, 'json'):
                        error_body = e.response.json()
                        logger.error(f"   API错误响应: {error_body}")
                    else:
                        logger.error(f"   API响应: {str(e.response)}")
                except:
                    pass
                try:
                    status_code = getattr(e.response, 'status_code', None)
                    if status_code:
                        logger.error(f"   HTTP状态码: {status_code}")
                except:
                    pass
            
            # 如果是认证错误，提示检查API key
            if '401' in error_msg or 'unauthorized' in error_msg.lower() or '无效' in error_msg or 'token' in error_msg.lower():
                logger.error("   ⚠️ 认证失败，请检查API key是否正确")
                api_key = getattr(self, '_api_key', 'N/A')
                if api_key != 'N/A' and len(api_key) > 20:
                    logger.error(f"   当前使用的API key: {api_key[:10]}...{api_key[-10:]}")
            
            # 如果是超时错误
            if 'timeout' in error_msg.lower() or 'timed out' in error_msg.lower():
                logger.error("   ⚠️ 请求超时，可能是网络问题或API服务器响应慢")
            
            raise
    
    def _convert_to_strategy_format(
        self,
        ai_response: Dict,
        quant_data: Dict,
        current_price: float = None,
        overbought_context: Optional[Dict] = None
    ) -> Dict:
        """
        将AI响应转换为short_term_strategy需要的格式
        
        Args:
            ai_response: AI响应数据
            quant_data: 量化数据
            current_price: 当前价格（用于日志显示）
        """
        # 🔥 新增：检查价格位置评估
        price_assessment = ai_response.get('price_position_assessment', {})
        is_tradable = price_assessment.get('is_tradable', True)

        # 🔥 新增：整理trade_setup并附加超买超卖分析（仅作辅助，不强制）
        trade_setup_raw = ai_response.get('trade_setup')
        trade_setup = dict(trade_setup_raw or {})
        if not trade_setup_raw:
            # 静默创建空模板，不记录警告
            pass
        entry_zone_raw = trade_setup.get('entry_zone')
        entry_zone = dict(entry_zone_raw or {})
        trade_setup['entry_zone'] = entry_zone
        entry_zone_missing = not bool(entry_zone)
        if entry_zone_missing:
            # 静默处理，不记录警告
            trade_setup['entry_zone_note'] = "AI未返回entry_zone（min/optimal/max）"
        strategy_reasoning_text = ai_response.get('strategy_reasoning', '')

        ideal_entry_price = trade_setup.get('ideal_entry_price')
        ideal_entry_source = 'ai_direct'
        fallback_reason = None
        if not ideal_entry_price:
            optimal = entry_zone.get('optimal')
            if optimal:
                ideal_entry_price = optimal
                ideal_entry_source = 'entry_zone.optimal'
            elif current_price:
                ideal_entry_price = current_price
                ideal_entry_source = 'current_price_fallback'
                fallback_reason = 'missing_entry_zone' if entry_zone_missing else 'missing_optimal'

        if ideal_entry_price:
            try:
                ideal_entry_price = float(ideal_entry_price)
            except (TypeError, ValueError):
                ideal_entry_price = None

        if ideal_entry_price:
            trade_setup['ideal_entry_price'] = ideal_entry_price
            if ideal_entry_source != 'ai_direct':
                note_text = ""
                if ideal_entry_source == 'entry_zone.optimal':
                    note_text = "AI缺少ideal_entry_price，使用entry_zone.optimal兜底"
                elif ideal_entry_source == 'current_price_fallback':
                    if fallback_reason == 'missing_entry_zone':
                        note_text = "AI未返回entry_zone/ideal_entry_price，临时使用当前价"
                    elif fallback_reason == 'missing_optimal':
                        note_text = "AI未返回entry_zone.optimal，临时使用当前价"
                    else:
                        note_text = "AI缺少理想入场价，临时使用当前价"
                if note_text:
                    existing_note = trade_setup.get('ideal_entry_note')
                    combined_note = note_text if not existing_note else f"{existing_note}; {note_text}"
                    trade_setup['ideal_entry_note'] = combined_note
                trade_setup['ideal_entry_source'] = ideal_entry_source
                log_fn = logger.info if ideal_entry_source == 'entry_zone.optimal' else logger.warning
                log_fn(f"{note_text or 'ideal_entry_price使用兜底逻辑'}（source={ideal_entry_source}）")

        if overbought_context:
            trade_setup['overbought_oversold_analysis'] = self._summarize_overbought_for_output(overbought_context)
        
        # 🔥 新增：检查形态逻辑验证
        logic_val = ai_response.get('pattern_logic_validation', {})
        should_trade_by_logic = logic_val.get('should_trade_by_logic', True)  # 默认True（如果没有验证）
        
        # 如果形态逻辑验证明确说不应该交易，也返回HOLD
        if not should_trade_by_logic:
            logger.info(f"⚪ AI形态逻辑验证：不应交易")
            logger.info(f"   综合评估: {logic_val.get('overall_assessment', 'N/A')}")
            logger.info(f"   主导因素: {logic_val.get('dominant_factor', 'N/A')[:50]}...")
            logger.info(f"   逻辑推理: {logic_val.get('logic_reasoning', 'N/A')[:100]}...")
            
            return {
                'clarity': ai_response.get('clarity', 0.3),
                'trend_4h': {'direction': 0, 'strength': 0, 'consistency': 0, 'change_pct': 0},
                'trend_1h': {'direction': 0, 'strength': 0, 'consistency': 0, 'change_pct': 0},
                'suggestion': 'hold',
                'confidence': 0.3,
                'market_phase': 'WAITING',
                'ai_analysis': logic_val.get('logic_reasoning', '形态底层逻辑不支持交易'),
                'is_ranging': False,
                'ranging_level': 'none',
                'key_observation': f"形态逻辑验证：{logic_val.get('overall_assessment', '弱')}",
                'recommended_strategy': 'HOLD',
                'sub_strategy': '',
                'strategy_confidence': 0,
                'strategy_reasoning': logic_val.get('logic_reasoning', ''),
                'price_position_assessment': price_assessment,
                'pattern_logic_validation': logic_val,  # 🔥 保留验证结果
                'trade_setup': trade_setup,
                'key_observations': [logic_val.get('logic_reasoning', '')],
                'range_recommendation': {},
                'alternative_strategy': None,
                'alternative_confidence': 0,
                'alternative_reasoning': '',
                'quant_data': quant_data
            }
        
        # 如果价格位置不可交易，强制返回HOLD
        if not is_tradable:
            logger.info(f"⚪ AI判断价格位置不佳，返回HOLD")
            logger.info(f"   原因: {price_assessment.get('reasoning', 'N/A')}")
            logger.info(f"   位置质量: {price_assessment.get('position_quality', 'poor')}")
            
            # 🔥 显示价格信息
            distance_pct = price_assessment.get('distance_to_entry', 0)
            if current_price:
                logger.info(f"   当前价格: ${current_price:.2f}")
            
            if entry_zone:
                optimal = entry_zone.get('optimal')
                min_price = entry_zone.get('min')
                max_price = entry_zone.get('max')
                if optimal:
                    logger.info(f"   入场价格区间: ${min_price:.2f} - ${max_price:.2f} (最优: ${optimal:.2f})")
                    if current_price:
                        logger.info(f"   距离入场点: {distance_pct:.1f}% (当前${current_price:.2f} → 目标${optimal:.2f})")
                else:
                    logger.info(f"   距离入场点: {distance_pct:.1f}%")
            else:
                logger.info(f"   距离入场点: {distance_pct:.1f}%")
            
            return {
                'clarity': ai_response.get('clarity', 0.3),
                'trend_4h': {'direction': 0, 'strength': 0, 'consistency': 0, 'change_pct': 0},
                'trend_1h': {'direction': 0, 'strength': 0, 'consistency': 0, 'change_pct': 0},
                'suggestion': 'hold',
                'confidence': 0.3,
                'market_phase': 'WAITING',
                'ai_analysis': price_assessment.get('reasoning', '价格位置不佳，等待更好时机'),
                'is_ranging': False,
                'ranging_level': 'none',
                'key_observation': f"价格位置评估：{price_assessment.get('position_quality', 'poor')}",
                'recommended_strategy': 'HOLD',
                'sub_strategy': '',
                'strategy_confidence': 0,
                'strategy_reasoning': price_assessment.get('reasoning', ''),
                'price_position_assessment': price_assessment,  # 🔥 保留评估结果
                'trade_setup': trade_setup,
                'key_observations': [price_assessment.get('reasoning', '')],
                'range_recommendation': {},
                'alternative_strategy': None,
                'alternative_confidence': 0,
                'alternative_reasoning': '',
                'quant_data': quant_data
            }
        
        # 价格位置OK，继续正常处理
        logger.info(f"✅ AI判断价格位置可交易")
        logger.info(f"   位置质量: {price_assessment.get('position_quality', 'acceptable')}")
        
        # 🔥 显示详细价格信息
        distance_pct = price_assessment.get('distance_to_entry', 0)
        if current_price:
            logger.info(f"   当前价格: ${current_price:.2f}")
        
        if entry_zone:
            optimal = entry_zone.get('optimal')
            min_price = entry_zone.get('min')
            max_price = entry_zone.get('max')
            if optimal:
                logger.info(f"   入场价格区间: ${min_price:.2f} - ${max_price:.2f} (最优: ${optimal:.2f})")
                if current_price:
                    logger.info(f"   距离入场点: {distance_pct:.1f}% (当前${current_price:.2f} → 目标${optimal:.2f})")
                else:
                    logger.info(f"   距离入场点: {distance_pct:.1f}%")
            else:
                logger.info(f"   距离入场点: {distance_pct:.1f}%")
        else:
            logger.info(f"   距离入场点: {distance_pct:.1f}%")
        
        # 🔥 Swing位置日志
        swing_pos = price_assessment.get('swing_position_pct', 0)
        if swing_pos > 0:
            logger.info(f"   📍 Swing位置: {swing_pos:.1f}%（基于Swing High/Low范围）")
        
        if overbought_context:
            self._log_overbought_summary(overbought_context)
        
        always_in = ai_response.get('always_in_direction', 'unknown')
        trend_strength = ai_response.get('trend_strength', 'unknown')
        suggestion_raw = ai_response.get('suggestion', 'hold')

        if suggestion_raw == 'hold':
            hold_reason = (
                ai_response.get('hold_reason')
                or ai_response.get('strategy_reasoning_summary')
                or ai_response.get('ai_analysis')
                or strategy_reasoning_text
                or ai_response.get('key_observation')
                or "; ".join(ai_response.get('key_observations', []) or [])
                or price_assessment.get('reasoning')
                or "AI未提供明确的Hold理由"
            )
            if isinstance(hold_reason, str):
                concise_reason = hold_reason.replace('\n', ' ').strip()
            else:
                concise_reason = str(hold_reason)
            # 增加到500字符，确保重要信息不被截断
            if len(concise_reason) > 500:
                concise_reason = f"{concise_reason[:497]}..."
            logger.info(f"🤖 AI建议HOLD原因: {concise_reason}")

        # 不再记录冲突警告，AI的hold决定会被尊重
        # 如果需要，可以在trade_setup中静默记录冲突信息（不输出警告日志）
        
        # 🔥 Al Brooks框架日志
        market_cycle = ai_response.get('market_cycle', 'unknown')
        bar_setup = ai_response.get('bar_count_setup', 'unknown')
        signal_quality = ai_response.get('signal_bar_quality', 'unknown')
        price_in_leg = ai_response.get('price_position_in_leg', 'unknown')
        
        if market_cycle != 'unknown':
            logger.info(f"📊 Al Brooks分析:")
            logger.info(f"   市场周期: {market_cycle}")
            logger.info(f"   始终方向: {always_in}")
            logger.info(f"   K线架构: {bar_setup}")
            logger.info(f"   信号质量: {signal_quality}")
            logger.info(f"   位置区域: {price_in_leg}")
        
        # 方向映射
        direction_map = {
            'up': 0.8,
            'down': -0.8,
            'ranging': 0.1,
            'weak_up': 0.4,
            'weak_down': -0.4
        }
        
        multi_tf = ai_response.get('multi_tf_direction', {})
        clarity = ai_response.get('clarity', 0.5)
        
        # 构造trend_4h（模拟原格式）
        trend_4h = {
            'direction': direction_map.get(multi_tf.get('4h', 'ranging'), 0),
            'strength': clarity,
            'consistency': clarity,
            'change_pct': quant_data.get('price_change_4h', 0)
        }
        
        # 构造trend_1h
        trend_1h = {
            'direction': direction_map.get(multi_tf.get('1h', 'ranging'), 0),
            'strength': clarity,
            'consistency': clarity,
            'change_pct': quant_data.get('price_change_1h', 0)
        }
        
        return {
            'clarity': clarity,
            'trend_4h': trend_4h,
            'trend_1h': trend_1h,
            'suggestion': suggestion_raw,
            'confidence': ai_response.get('confidence', 0.5),
            'market_phase': ai_response.get('market_phase', 'UNKNOWN'),
            'ai_analysis': ai_response.get('analysis', ''),
            'is_ranging': ai_response.get('is_ranging', False),
            'ranging_level': ai_response.get('ranging_level', 'none'),
            'key_observation': ai_response.get('key_observation', ''),
            # 🔥 策略推荐
            'recommended_strategy': ai_response.get('recommended_strategy', 'HOLD'),
            'sub_strategy': ai_response.get('sub_strategy', ''),
            'strategy_confidence': ai_response.get('strategy_confidence', 0.5),
            'strategy_reasoning': strategy_reasoning_text,
            'sub_strategy_reasoning': ai_response.get('sub_strategy_reasoning', ''),
            'alternative_strategy': ai_response.get('alternative_strategy'),
            'alternative_confidence': ai_response.get('alternative_confidence', 0),
            'alternative_reasoning': ai_response.get('alternative_reasoning', ''),
            'key_observations': ai_response.get('key_observations', []),
            # 🔥 价格位置评估
            'price_position_assessment': price_assessment,
            # 🔥 Al Brooks框架字段
            'market_cycle': ai_response.get('market_cycle', 'unknown'),
            'always_in_direction': ai_response.get('always_in_direction', 'unknown'),
            'bar_count_setup': ai_response.get('bar_count_setup', 'unknown'),
            'signal_bar_quality': ai_response.get('signal_bar_quality', 'unknown'),
            'price_position_in_leg': ai_response.get('price_position_in_leg', 'unknown'),
            'eighty_percent_rule': ai_response.get('eighty_percent_rule', 'unknown'),
            'swing_position_pct': price_assessment.get('swing_position_pct', 0),  # 🔥 Swing位置百分比
            # 🔥 形态逻辑验证
            'pattern_logic_validation': ai_response.get('pattern_logic_validation', {}),
            # 🔥 区间推荐
            'range_recommendation': ai_response.get('range_recommendation', {}),
            # 🔥 交易设置
            'trade_setup': trade_setup,
            'quant_data': quant_data
        }

    def _summarize_overbought_for_output(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """Condense overbought/oversold context for downstream consumers."""
        dpo = context.get('dpo', {}) or {}
        current_zone = context.get('current_zone', {}) or {}
        zone = current_zone.get('zone') or {}
        trend_context = context.get('trend_context', {}) or {}
        market_filter = context.get('market_state_filter', {}) or {}
        reversal = context.get('reversal_signals', {}) or {}
        focus_plan = context.get('focus_plan', {}) or {}
        watch_zone = focus_plan.get('watch_zone') or {}

        return {
            'current_dpo': dpo.get('current_value'),
            'zone_type': current_zone.get('zone_type'),
            'zone_range': [
                zone.get('zone_min'),
                zone.get('zone_max')
            ] if zone else None,
            'distance_to_zone': current_zone.get('distance_to_zone'),
            'trend': trend_context.get('current_trend'),
            'trend_guidance': market_filter.get('guidance'),
            'reversal_signal': reversal.get('signal_direction'),
            'reversal_status': reversal.get('status'),
            'reversal_confirmations': list(reversal.get('confirmations', {}).keys()),
            'focus_side': focus_plan.get('focus_side'),
            'focus_status': focus_plan.get('watch_status'),
            'focus_distance': focus_plan.get('distance'),
            'focus_zone_range': [
                watch_zone.get('zone_min'),
                watch_zone.get('zone_max')
            ] if watch_zone else None,
            'note': '辅助数据：需结合Always In、价格位置与形态逻辑综合判断'
        }
    
    def _load_memory(self):
        """加载AI记忆数据"""
        try:
            import os
            if os.path.exists(self.memory_file):
                with open(self.memory_file, 'r', encoding='utf-8') as f:
                    self.memory_data = json.load(f)
                logger.info(f"📚 已加载AI记忆数据: {len(self.memory_data)}个币种")
            else:
                self.memory_data = {}
                logger.info("📚 AI记忆文件不存在，创建新记忆")
        except Exception as e:
            logger.warning(f"⚠️ 加载AI记忆失败: {e}")
            self.memory_data = {}
    
    def _save_memory(self):
        """保存AI记忆数据"""
        try:
            import os
            # 确保目录存在
            os.makedirs(os.path.dirname(self.memory_file), exist_ok=True)
            
            # 清理旧记忆（只保留最近10次分析，避免文件过大）
            for symbol in self.memory_data:
                if isinstance(self.memory_data[symbol], list):
                    # 如果是列表，只保留最近10条
                    self.memory_data[symbol] = self.memory_data[symbol][-10:]
            
            with open(self.memory_file, 'w', encoding='utf-8') as f:
                json.dump(self.memory_data, f, ensure_ascii=False, indent=2)
            logger.debug(f"💾 AI记忆已保存: {len(self.memory_data)}个币种")
        except Exception as e:
            logger.warning(f"⚠️ 保存AI记忆失败: {e}")
    
    def _get_previous_analysis(self, symbol: str) -> Optional[Dict]:
        """获取上一次分析结果"""
        if not self.memory_enabled:
            return None
        
        if symbol in self.memory_data:
            memory = self.memory_data[symbol]
            # 如果是列表，取最后一个
            if isinstance(memory, list):
                return memory[-1] if memory else None
            # 如果是字典，直接返回
            elif isinstance(memory, dict):
                return memory
        return None
    
    def _save_analysis_memory(self, symbol: str, analysis_result: Dict):
        """保存分析结果到记忆"""
        if not self.memory_enabled:
            return
        
        try:
            from datetime import datetime
            memory_entry = {
                'timestamp': datetime.now().isoformat(),
                'market_cycle': analysis_result.get('market_cycle', 'unknown'),
                'always_in_direction': analysis_result.get('always_in_direction', 'unknown'),
                'trend_strength': analysis_result.get('trend_strength', 'unknown'),
                'suggestion': analysis_result.get('suggestion', 'hold'),
                'trade_setup': analysis_result.get('trade_setup', {}),
                'strategy_reasoning': analysis_result.get('strategy_reasoning', '')[:500],  # 限制长度
                'key_observations': analysis_result.get('key_observations', [])[:3]  # 只保留前3个
            }
            
            if symbol not in self.memory_data:
                self.memory_data[symbol] = []
            
            # 如果是列表，追加
            if isinstance(self.memory_data[symbol], list):
                self.memory_data[symbol].append(memory_entry)
            else:
                # 如果是字典，转换为列表
                self.memory_data[symbol] = [self.memory_data[symbol], memory_entry]
            
            # 保存到文件
            self._save_memory()
        except Exception as e:
            logger.warning(f"⚠️ 保存分析记忆失败: {e}")

