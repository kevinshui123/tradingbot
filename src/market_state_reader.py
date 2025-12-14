# -*- coding: utf-8 -*-
"""
市场状态识别器（学习图表策略）

核心功能：快速识别当前市场处于什么状态
- 震荡区间（ranging）
- 区间突破（breakout）
- 趋势延续（trending）
- 趋势回调（pullback）

设计理念：
1. 先识别市场状态，再选择策略
2. 10-15字简洁描述
3. 5秒内快速判断
"""

from typing import Dict, List, Any
from loguru import logger
import numpy as np


class MarketStateReader:
    """
    市场状态阅读器（增强版：多级状态识别）
    
    状态分类：
    1. strong_trend - 强趋势
    2. weak_trend - 弱趋势
    3. ranging - 震荡
    4. breakout - 突破
    5. pullback - 回调
    6. reversal - 反转
    7. v_reversal - V型反转
    8. squeeze - 挤压（波动率收缩）
    9. expansion - 扩张（波动率扩大）
    10. accumulation - 吸筹
    11. distribution - 派发
    """
    
    # 区间判断标准
    RANGE_ADX_THRESHOLD = 22  # ADX<22视为震荡
    RANGE_MIN_TOUCHES = 3     # 至少3次触碰边界
    RANGE_MIN_WIDTH = 0.02    # 区间宽度至少2%
    
    # 突破判断
    BREAKOUT_THRESHOLD = 0.008  # 突破0.8%算有效
    BREAKOUT_FRESH_BARS = 5     # 5根K线内算"刚突破"
    
    # 趋势强度阈值
    STRONG_TREND_MOMENTUM = 0.05  # 5%动量为强趋势
    WEAK_TREND_MOMENTUM = 0.02    # 2%动量为弱趋势
    
    # 波动率阈值
    LOW_VOLATILITY_PERCENTILE = 20  # 低于20%分位为低波动
    HIGH_VOLATILITY_PERCENTILE = 80 # 高于80%分位为高波动
    
    @staticmethod
    def read_current_state(market_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        阅读当前市场状态（增强版）
        
        Returns:
            {
                'state': 详细的市场状态,
                'sub_state': 子状态（更细分）,
                'background': '10-15字描述',
                'strategy': '具体策略',
                'bias': 'long'/'short'/'neutral',
                'confidence': 0-1,
                'state_strength': 状态强度（weak/medium/strong）,
                'context': 额外的上下文信息
            }
        """
        try:
            multi_tf = market_data.get('multi_timeframe', {})
            klines_1h = multi_tf.get('1h', [])
            klines_15m = multi_tf.get('15m', [])
            klines_4h = multi_tf.get('4h', [])
            current_price = market_data.get('price', {}).get('current', 0)
            
            if len(klines_1h) < 24 or current_price == 0:
                return MarketStateReader._default_state()
            
            # 收集所有市场特征
            market_features = MarketStateReader._collect_market_features(
                market_data, klines_4h, klines_1h, klines_15m, current_price
            )
            
            # 1. 最高优先级：V型反转
            if market_features['v_reversal']['detected']:
                return MarketStateReader._handle_v_reversal_state(market_features)
            
            # 2. 次高优先级：波动率异常（挤压或扩张）
            volatility_state = MarketStateReader._check_volatility_state(market_features)
            if volatility_state['is_extreme']:
                return volatility_state['state_info']
            
            # 3. 检查吸筹/派发模式
            accumulation_state = MarketStateReader._check_accumulation_distribution(market_features)
            if accumulation_state['detected']:
                return accumulation_state['state_info']
            
            # 4. 突破状态（比区间更优先）
            if market_features['breakout']['just_broke']:
                return MarketStateReader._handle_breakout_state(market_features)
            
            # 5. 趋势状态（强弱分级）
            if market_features['trend']['is_trending']:
                return MarketStateReader._handle_trend_state(market_features)
            
            # 6. 震荡/区间状态
            if market_features['range']['is_ranging']:
                return MarketStateReader._handle_range_state(market_features)
            
            # 7. 默认：市场不明朗
            return {
                'state': 'unclear',
                'sub_state': 'choppy',
                'background': '市场方向不明',
                'strategy': '观望为主',
                'bias': 'neutral',
                'confidence': 0.2,
                'state_strength': 'weak',
                'context': market_features
            }
            
            # 1. 区间检测（优先）
            range_result = MarketStateReader._detect_range(klines_1h, current_price)
            
            if range_result.get('is_ranging', False):
                # 在区间中
                pos_pct = range_result.get('position_pct', 50)
                
                if pos_pct > 75:
                    # 🔥 在区间顶部时，如果趋势向上，谨慎做空
                    strategy_hint = '高抛做空' if trend_direction <= 0 else '趋势向上，谨慎做空'
                    return {
                        'state': 'ranging',
                        'background': '震荡区间顶部',
                        'strategy': strategy_hint,
                        'bias': 'short' if trend_direction <= 0 else 'neutral',
                        'confidence': 0.8 if trend_direction <= 0 else 0.5,
                        'range_high': range_result.get('range_high', 0),
                        'range_low': range_result.get('range_low', 0),
                        'trend_context': '下跌趋势' if trend_direction < 0 else '上涨趋势' if trend_direction > 0 else '横盘'
                    }
                elif pos_pct < 25:
                    # 🔥 在区间底部时，如果趋势向下，不建议做多
                    if trend_direction < -0.3:  # 明显下跌趋势
                        strategy_hint = '下跌趋势，不宜抄底'
                        bias = 'neutral'
                        confidence = 0.3
                    elif trend_direction > 0.3:  # 上涨趋势
                        strategy_hint = '趋势支撑，可以做多'
                        bias = 'long'
                        confidence = 0.85
                    else:  # 横盘
                        strategy_hint = '区间底部，谨慎做多'
                        bias = 'long'
                        confidence = 0.6
                    
                    return {
                        'state': 'ranging',
                        'background': '震荡区间底部',
                        'strategy': strategy_hint,
                        'bias': bias,
                        'confidence': confidence,
                        'range_high': range_result.get('range_high', 0),
                        'range_low': range_result.get('range_low', 0),
                        'trend_context': '下跌趋势' if trend_direction < 0 else '上涨趋势' if trend_direction > 0 else '横盘'
                    }
                else:
                    return {
                        'state': 'ranging',
                        'background': '震荡区间中部',
                        'strategy': '观望等边界',
                        'bias': 'neutral',
                        'confidence': 0.3,
                        'range_high': range_result.get('range_high', 0),
                        'range_low': range_result.get('range_low', 0),
                        'trend_context': '下跌趋势' if trend_direction < 0 else '上涨趋势' if trend_direction > 0 else '横盘'
                    }
            
            # 2. 突破检测
            if range_result.get('just_broke_out', False):
                direction = '向上' if range_result.get('breakout_direction', 0) > 0 else '向下'
                bias = 'long' if range_result.get('breakout_direction', 0) > 0 else 'short'
                action = '做多' if bias == 'long' else '做空'
                
                return {
                    'state': 'breakout',
                    'background': f'区间{direction}突破',
                    'strategy': f'突破追单{action}',
                    'bias': bias,
                    'confidence': 0.85,
                    'breakout_level': range_result.get('breakout_price', current_price)
                }
            
            # 3. 趋势判断（已在前面获取）
            
            if trend_result['is_trending']:
                if trend_result['in_pullback']:
                    direction = '多头' if trend_result['direction'] > 0 else '空头'
                    action = '做多' if trend_result['direction'] > 0 else '做空'
                    
                    return {
                        'state': 'trending',
                        'background': f'{direction}趋势回调',
                        'strategy': f'回调{action}',
                        'bias': 'long' if trend_result['direction'] > 0 else 'short',
                        'confidence': 0.75,
                        'pullback_zone': trend_result.get('pullback_support', [])
                    }
                else:
                    direction = '多头' if trend_result['direction'] > 0 else '空头'
                    action = '做多' if trend_result['direction'] > 0 else '做空'
                    
                    return {
                        'state': 'trending',
                        'background': f'{direction}趋势延续',
                        'strategy': f'顺势{action}',
                        'bias': 'long' if trend_result['direction'] > 0 else 'short',
                        'confidence': 0.8
                    }
            
            # 默认：不明朗
            return MarketStateReader._default_state()
        
        except Exception as e:
            logger.error(f"❌ 市场状态识别失败: {e}")
            return MarketStateReader._default_state()
    
    @staticmethod
    def _collect_market_features(market_data: Dict, klines_4h: List, klines_1h: List, 
                                 klines_15m: List, current_price: float) -> Dict:
        """
        收集所有市场特征用于状态判断
        """
        # V型反转检测
        from src.short_term_strategy import ShortTermStrategy
        v_reversal = ShortTermStrategy.detect_v_reversal(market_data)
        
        # 趋势分析
        trend_result = MarketStateReader._analyze_trend(klines_1h, klines_15m, current_price)
        
        # 区间检测
        range_result = MarketStateReader._detect_range(klines_1h, current_price)
        
        # 计算波动率
        volatility = MarketStateReader._calculate_volatility_metrics(klines_15m, klines_1h)
        
        # 成交量分析
        volume_profile = MarketStateReader._analyze_volume_profile(klines_1h)
        
        # 动量指标
        momentum = MarketStateReader._calculate_momentum_indicators(klines_1h, klines_4h)
        
        # 市场深度（如果有）
        market_depth = market_data.get('orderbook', {})
        
        return {
            'v_reversal': v_reversal,
            'trend': trend_result,
            'range': range_result,
            'breakout': {
                'just_broke': range_result.get('just_broke_out', False),
                'direction': range_result.get('breakout_direction', 0),
                'level': range_result.get('breakout_price', 0)
            },
            'volatility': volatility,
            'volume': volume_profile,
            'momentum': momentum,
            'market_depth': market_depth,
            'current_price': current_price
        }
    
    @staticmethod
    def _handle_v_reversal_state(features: Dict) -> Dict:
        """
        处理V型反转状态
        """
        v_reversal = features['v_reversal']
        v_type = v_reversal.get('type', '')
        v_strength = v_reversal.get('v_strength', 'weak')
        confidence_base = min(0.9, 0.5 + v_reversal.get('confidence', 0) / 200)
        
        if v_type == 'bullish_v':
            # 根据V型年龄调整策略
            v_age = v_reversal.get('v_age_hours', 0)
            
            if v_age < 2:  # 非常新鲜的V型
                return {
                    'state': 'v_reversal',
                    'sub_state': 'fresh_bounce',
                    'background': f'V型底刚形成（{v_strength}）',
                    'strategy': '等待回踩确认',
                    'bias': 'neutral',  # 不急于追多
                    'confidence': confidence_base * 0.8,
                    'state_strength': v_strength,
                    'context': {
                        'bottom': v_reversal.get('bottom_price', 0),
                        'bounce_pct': v_reversal.get('bounce_pct', 0),
                        'age_hours': v_age
                    }
                }
            elif v_age < 6:  # 已经反弹一段时间
                return {
                    'state': 'v_reversal',
                    'sub_state': 'bounce_continuation',
                    'background': f'V型反弹持续中',
                    'strategy': '逢低做多',
                    'bias': 'long',
                    'confidence': confidence_base,
                    'state_strength': v_strength,
                    'context': {
                        'bottom': v_reversal.get('bottom_price', 0),
                        'bounce_quality': v_reversal.get('bounce_quality', 0)
                    }
                }
            else:  # 老V型
                return {
                    'state': 'post_v_reversal',
                    'sub_state': 'mature_recovery',
                    'background': 'V型后恢复阶段',
                    'strategy': '趋势跟随',
                    'bias': 'long',
                    'confidence': confidence_base * 0.9,
                    'state_strength': 'medium',
                    'context': {'v_age_hours': v_age}
                }
        
        else:  # bearish_v
            return {
                'state': 'v_reversal',
                'sub_state': 'top_reversal',
                'background': f'倒V顶部（{v_strength}）',
                'strategy': '逢高做空',
                'bias': 'short',
                'confidence': confidence_base,
                'state_strength': v_strength,
                'context': {
                    'top': v_reversal.get('top_price', 0)
                }
            }
    
    @staticmethod
    def _check_volatility_state(features: Dict) -> Dict:
        """
        检查波动率状态（挤压或扩张）
        """
        vol = features['volatility']
        
        if vol['current_percentile'] < MarketStateReader.LOW_VOLATILITY_PERCENTILE:
            # 低波动率 - 挤压状态
            return {
                'is_extreme': True,
                'state_info': {
                    'state': 'squeeze',
                    'sub_state': 'low_volatility',
                    'background': '波动率收缩中',
                    'strategy': '等待突破方向',
                    'bias': 'neutral',
                    'confidence': 0.7,
                    'state_strength': 'strong' if vol['current_percentile'] < 10 else 'medium',
                    'context': {
                        'volatility_percentile': vol['current_percentile'],
                        'bbands_width': vol.get('bbands_width', 0)
                    }
                }
            }
        
        elif vol['current_percentile'] > MarketStateReader.HIGH_VOLATILITY_PERCENTILE:
            # 高波动率 - 扩张状态
            trend_dir = features['trend'].get('direction', 0)
            
            return {
                'is_extreme': True,
                'state_info': {
                    'state': 'expansion',
                    'sub_state': 'high_volatility',
                    'background': '波动率扩张',
                    'strategy': '趋势跟随' if abs(trend_dir) > 0.5 else '区间交易',
                    'bias': 'long' if trend_dir > 0 else 'short' if trend_dir < 0 else 'neutral',
                    'confidence': 0.8,
                    'state_strength': 'strong' if vol['current_percentile'] > 90 else 'medium',
                    'context': {
                        'volatility_percentile': vol['current_percentile'],
                        'atr_ratio': vol.get('atr_ratio', 0)
                    }
                }
            }
        
        return {'is_extreme': False}
    
    @staticmethod
    def _check_accumulation_distribution(features: Dict) -> Dict:
        """
        检查吸筹/派发模式
        """
        volume = features['volume']
        trend = features['trend']
        range_info = features['range']
        
        # 吸筹特征：窄幅震荡 + 成交量逐渐增加 + 底部区域
        if (range_info.get('is_ranging') and 
            range_info.get('range_width_pct', 0) < 0.03 and  # 窄幅
            volume.get('trend', 0) > 0 and  # 成交量递增
            range_info.get('position_pct', 50) < 30):  # 在底部
            
            return {
                'detected': True,
                'state_info': {
                    'state': 'accumulation',
                    'sub_state': 'smart_money_buying',
                    'background': '底部吸筹阶段',
                    'strategy': '逢低建仓',
                    'bias': 'long',
                    'confidence': 0.75,
                    'state_strength': 'medium',
                    'context': {
                        'range_width': range_info.get('range_width_pct', 0),
                        'volume_trend': volume.get('trend', 0)
                    }
                }
            }
        
        # 派发特征：高位震荡 + 成交量大 + 顶部区域
        elif (range_info.get('is_ranging') and 
              volume.get('relative_volume', 0) > 1.5 and  # 放量
              range_info.get('position_pct', 50) > 70):  # 在顶部
            
            return {
                'detected': True,
                'state_info': {
                    'state': 'distribution',
                    'sub_state': 'smart_money_selling',
                    'background': '顶部派发阶段',
                    'strategy': '逢高减仓',
                    'bias': 'short',
                    'confidence': 0.75,
                    'state_strength': 'medium',
                    'context': {
                        'relative_volume': volume.get('relative_volume', 0),
                        'position_in_range': range_info.get('position_pct', 0)
                    }
                }
            }
        
        return {'detected': False}
    
    @staticmethod
    def _handle_breakout_state(features: Dict) -> Dict:
        """
        处理突破状态
        """
        breakout = features['breakout']
        volatility = features['volatility']
        volume = features['volume']
        
        # 判断突破质量
        breakout_quality = 'strong'
        confidence = 0.85
        
        if volume.get('breakout_volume_ratio', 1) < 1.5:
            breakout_quality = 'weak'
            confidence *= 0.8
        
        if volatility.get('false_breakout_risk', 0) > 0.3:
            breakout_quality = 'suspicious'
            confidence *= 0.7
        
        direction = 'up' if breakout['direction'] > 0 else 'down'
        bias = 'long' if breakout['direction'] > 0 else 'short'
        
        return {
            'state': 'breakout',
            'sub_state': f'{breakout_quality}_breakout',
            'background': f'{direction}突破（{breakout_quality}）',
            'strategy': '突破追单' if breakout_quality == 'strong' else '等待回测',
            'bias': bias,
            'confidence': confidence,
            'state_strength': breakout_quality,
            'context': {
                'breakout_level': breakout['level'],
                'volume_confirm': volume.get('breakout_volume_ratio', 1) > 1.5
            }
        }
    
    @staticmethod
    def _handle_trend_state(features: Dict) -> Dict:
        """
        处理趋势状态（区分强弱）
        """
        trend = features['trend']
        momentum = features['momentum']
        
        # 判断趋势强度
        trend_momentum = abs(momentum.get('momentum_1h', 0))
        
        if trend_momentum > MarketStateReader.STRONG_TREND_MOMENTUM:
            strength = 'strong'
            sub_state = 'strong_momentum'
        elif trend_momentum > MarketStateReader.WEAK_TREND_MOMENTUM:
            strength = 'medium'
            sub_state = 'steady_trend'
        else:
            strength = 'weak'
            sub_state = 'weak_momentum'
        
        direction = 'bullish' if trend['direction'] > 0 else 'bearish'
        bias = 'long' if trend['direction'] > 0 else 'short'
        
        # 根据趋势状态调整策略
        if trend.get('in_pullback', False):
            return {
                'state': 'pullback',
                'sub_state': f'{strength}_trend_pullback',
                'background': f'{direction}趋势回调',
                'strategy': '回调入场' if strength == 'strong' else '谨慎入场',
                'bias': bias,
                'confidence': 0.8 if strength == 'strong' else 0.65,
                'state_strength': strength,
                'context': {
                    'pullback_depth': trend.get('pullback_depth', 0),
                    'support_zone': trend.get('pullback_support', [])
                }
            }
        else:
            return {
                'state': f'{strength}_trend',
                'sub_state': f'{direction}_{strength}_trend',
                'background': f'{direction}趋势（{strength}）',
                'strategy': '顺势而为' if strength != 'weak' else '减仓跟随',
                'bias': bias,
                'confidence': 0.85 if strength == 'strong' else 0.7,
                'state_strength': strength,
                'context': {
                    'trend_momentum': trend_momentum,
                    'trend_consistency': trend.get('consistency', 0)
                }
            }
    
    @staticmethod
    def _handle_range_state(features: Dict) -> Dict:
        """
        处理震荡/区间状态
        """
        range_info = features['range']
        position = range_info.get('position_pct', 50)
        
        # 细分区间位置
        if position > 80:
            sub_state = 'range_extreme_high'
            strategy = '坚决做空'
            bias = 'short'
            confidence = 0.85
        elif position > 65:
            sub_state = 'range_upper'
            strategy = '逢高做空'
            bias = 'short'
            confidence = 0.7
        elif position < 20:
            sub_state = 'range_extreme_low'
            strategy = '坚决做多'
            bias = 'long'
            confidence = 0.85
        elif position < 35:
            sub_state = 'range_lower'
            strategy = '逢低做多'
            bias = 'long'
            confidence = 0.7
        else:
            sub_state = 'range_middle'
            strategy = '等待边界'
            bias = 'neutral'
            confidence = 0.3
        
        return {
            'state': 'ranging',
            'sub_state': sub_state,
            'background': f'震荡区间{int(position)}%位置',
            'strategy': strategy,
            'bias': bias,
            'confidence': confidence,
            'state_strength': 'strong' if range_info.get('touches', 0) > 5 else 'medium',
            'context': {
                'range_high': range_info.get('range_high', 0),
                'range_low': range_info.get('range_low', 0),
                'position_pct': position,
                'touches': range_info.get('touches', 0)
            }
        }
    
    @staticmethod
    def _calculate_volatility_metrics(klines_15m: List, klines_1h: List) -> Dict:
        """
        计算波动率指标
        """
        try:
            if len(klines_15m) < 100:
                return {'current_percentile': 50, 'bbands_width': 0, 'atr_ratio': 1}
            
            # 提取收盘价
            closes_15m = []
            for k in klines_15m:
                if isinstance(k, dict):
                    closes_15m.append(float(k.get('close', 0)))
                else:
                    closes_15m.append(float(k[4]) if len(k) > 4 else 0)
            
            closes_15m = np.array(closes_15m)
            
            # 计算历史波动率
            returns = np.diff(closes_15m) / closes_15m[:-1]
            volatilities = []
            
            # 滚动计算20期标准差
            for i in range(20, len(returns)):
                vol = np.std(returns[i-20:i])
                volatilities.append(vol)
            
            if not volatilities:
                return {'current_percentile': 50, 'bbands_width': 0, 'atr_ratio': 1}
            
            # 当前波动率在历史中的分位
            current_vol = volatilities[-1]
            percentile = (np.sum(np.array(volatilities) <= current_vol) / len(volatilities)) * 100
            
            # 布林带宽度（简化计算）
            sma_20 = np.mean(closes_15m[-20:])
            std_20 = np.std(closes_15m[-20:])
            bbands_width = (2 * std_20) / sma_20 if sma_20 > 0 else 0
            
            return {
                'current_percentile': percentile,
                'current_volatility': current_vol,
                'bbands_width': bbands_width,
                'atr_ratio': 1.0  # 简化处理
            }
        
        except Exception as e:
            logger.error(f"波动率计算失败: {e}")
            return {'current_percentile': 50, 'bbands_width': 0, 'atr_ratio': 1}
    
    @staticmethod
    def _analyze_volume_profile(klines_1h: List) -> Dict:
        """
        分析成交量特征
        """
        try:
            if len(klines_1h) < 24:
                return {'trend': 0, 'relative_volume': 1, 'breakout_volume_ratio': 1}
            
            # 提取成交量
            volumes = []
            for k in klines_1h:
                if isinstance(k, dict):
                    volumes.append(float(k.get('volume', 0)))
                else:
                    volumes.append(float(k[5]) if len(k) > 5 else 0)
            
            volumes = np.array(volumes)
            
            # 成交量趋势（递增/递减）
            recent_avg = np.mean(volumes[-6:])
            previous_avg = np.mean(volumes[-12:-6])
            volume_trend = (recent_avg - previous_avg) / previous_avg if previous_avg > 0 else 0
            
            # 相对成交量
            avg_volume = np.mean(volumes[-24:])
            current_volume = volumes[-1]
            relative_volume = current_volume / avg_volume if avg_volume > 0 else 1
            
            # 突破成交量比率（最近3根K线的平均）
            breakout_volume = np.mean(volumes[-3:])
            breakout_ratio = breakout_volume / avg_volume if avg_volume > 0 else 1
            
            return {
                'trend': volume_trend,
                'relative_volume': relative_volume,
                'breakout_volume_ratio': breakout_ratio,
                'is_climax': relative_volume > 2.5  # 放量超过2.5倍视为高潮
            }
        
        except Exception as e:
            logger.error(f"成交量分析失败: {e}")
            return {'trend': 0, 'relative_volume': 1, 'breakout_volume_ratio': 1}
    
    @staticmethod
    def _calculate_momentum_indicators(klines_1h: List, klines_4h: List) -> Dict:
        """
        计算动量指标
        """
        try:
            closes_1h = []
            for k in klines_1h[-20:]:
                if isinstance(k, dict):
                    closes_1h.append(float(k.get('close', 0)))
                else:
                    closes_1h.append(float(k[4]) if len(k) > 4 else 0)
            
            if len(closes_1h) < 10:
                return {'momentum_1h': 0, 'momentum_4h': 0, 'acceleration': 0}
            
            # 1小时动量
            momentum_1h = (closes_1h[-1] - closes_1h[0]) / closes_1h[0] if closes_1h[0] > 0 else 0
            
            # 4小时动量（如果有数据）
            momentum_4h = 0
            if len(klines_4h) >= 5:
                close_4h_start = float(klines_4h[-5].get('close', 0)) if isinstance(klines_4h[-5], dict) else float(klines_4h[-5][4])
                close_4h_end = float(klines_4h[-1].get('close', 0)) if isinstance(klines_4h[-1], dict) else float(klines_4h[-1][4])
                momentum_4h = (close_4h_end - close_4h_start) / close_4h_start if close_4h_start > 0 else 0
            
            # 加速度（动量的变化）
            if len(closes_1h) >= 20:
                momentum_early = (closes_1h[10] - closes_1h[0]) / closes_1h[0] if closes_1h[0] > 0 else 0
                momentum_late = (closes_1h[-1] - closes_1h[10]) / closes_1h[10] if closes_1h[10] > 0 else 0
                acceleration = momentum_late - momentum_early
            else:
                acceleration = 0
            
            return {
                'momentum_1h': momentum_1h,
                'momentum_4h': momentum_4h,
                'acceleration': acceleration,
                'is_accelerating': acceleration > 0.01,
                'is_decelerating': acceleration < -0.01
            }
        
        except Exception as e:
            logger.error(f"动量计算失败: {e}")
            return {'momentum_1h': 0, 'momentum_4h': 0, 'acceleration': 0}
    
    @staticmethod
    def _detect_range(klines_1h: List, current_price: float) -> Dict:
        """
        检测是否在区间中（快速判断）
        
        标准：
        - 最近24根1h K线的高低点形成明显区间
        - 至少3次触碰上下边界
        - 区间宽度 > 2%
        """
        if len(klines_1h) < 24:
            return {'is_ranging': False, 'just_broke_out': False}
        
        recent = klines_1h[-24:]
        
        # 提取高低点（安全处理）
        highs = []
        lows = []
        for k in recent:
            try:
                if isinstance(k, dict):
                    highs.append(float(k.get('high', 0)))
                    lows.append(float(k.get('low', 0)))
                elif isinstance(k, (list, tuple)) and len(k) > 3:
                    highs.append(float(k[2]))
                    lows.append(float(k[3]))
            except:
                continue
        
        highs = [h for h in highs if h > 0]
        lows = [l for l in lows if l > 0]
        
        if not highs or not lows:
            return {'is_ranging': False, 'just_broke_out': False}
        
        # 区间高低点
        range_high = max(highs)
        range_low = min(lows)
        range_width_pct = (range_high - range_low) / range_low
        
        # 判断是否足够宽
        if range_width_pct < MarketStateReader.RANGE_MIN_WIDTH:
            return {'is_ranging': False, 'just_broke_out': False}
        
        # 计算触碰次数（价格接近边界的次数）
        touches_high = sum(1 for h in highs if h > range_high * 0.995)
        touches_low = sum(1 for l in lows if l < range_low * 1.005)
        
        is_ranging = (touches_high + touches_low) >= MarketStateReader.RANGE_MIN_TOUCHES
        
        # 当前位置
        position_pct = (current_price - range_low) / (range_high - range_low) * 100 if range_high > range_low else 50
        
        # 检测突破（最近5根K线）
        just_broke_out = False
        breakout_direction = 0
        breakout_price = 0
        
        recent_5 = klines_1h[-5:]
        recent_highs = [float(k.get('high', 0) if isinstance(k, dict) else k[2]) for k in recent_5]
        recent_lows = [float(k.get('low', 0) if isinstance(k, dict) else k[3]) for k in recent_5]
        
        # 向上突破
        if any(h > range_high * (1 + MarketStateReader.BREAKOUT_THRESHOLD) for h in recent_highs):
            just_broke_out = True
            breakout_direction = 1
            breakout_price = range_high
        
        # 向下突破
        elif any(l < range_low * (1 - MarketStateReader.BREAKOUT_THRESHOLD) for l in recent_lows):
            just_broke_out = True
            breakout_direction = -1
            breakout_price = range_low
        
        return {
            'is_ranging': is_ranging,
            'range_high': range_high,
            'range_low': range_low,
            'position_pct': position_pct,
            'just_broke_out': just_broke_out,
            'breakout_direction': breakout_direction,
            'breakout_price': breakout_price,
            'touches': touches_high + touches_low
        }
    
    @staticmethod
    def _analyze_trend(klines_1h: List, klines_15m: List, current_price: float) -> Dict:
        """
        分析趋势状态（是否在趋势中，是否回调）
        """
        if len(klines_1h) < 12:
            return {'is_trending': False}
        
        # 提取1h收盘价
        closes_1h = []
        for k in klines_1h[-12:]:
            if isinstance(k, dict):
                closes_1h.append(float(k.get('close', 0)))
            elif isinstance(k, (list, tuple)) and len(k) > 4:
                closes_1h.append(float(k[4]))
        
        closes_1h = [c for c in closes_1h if c > 0]
        
        if len(closes_1h) < 12:
            return {'is_trending': False}
        
        # 简单趋势判断：12根K线的价格变化
        trend_change = (closes_1h[-1] - closes_1h[0]) / closes_1h[0]
        
        # 趋势强度：>2%算明确趋势
        if abs(trend_change) > 0.02:
            is_trending = True
            direction = 1 if trend_change > 0 else -1
            
            # 判断是否在回调（15m vs 1h方向冲突）
            if len(klines_15m) >= 8:
                closes_15m = []
                for k in klines_15m[-8:]:
                    if isinstance(k, dict):
                        closes_15m.append(float(k.get('close', 0)))
                    elif isinstance(k, (list, tuple)) and len(k) > 4:
                        closes_15m.append(float(k[4]))
                
                if len(closes_15m) >= 8:
                    trend_15m = (closes_15m[-1] - closes_15m[0]) / closes_15m[0]
                    
                    # 1h上涨但15m下跌 = 回调
                    in_pullback = (direction > 0 and trend_15m < -0.005) or \
                                  (direction < 0 and trend_15m > 0.005)
                    
                    return {
                        'is_trending': True,
                        'direction': direction,
                        'in_pullback': in_pullback,
                        'pullback_support': []
                    }
            
            return {
                'is_trending': True,
                'direction': direction,
                'in_pullback': False
            }
        
        return {'is_trending': False}
    
    @staticmethod
    def _default_state():
        """默认状态"""
        return {
            'state': 'unclear',
            'background': '市场不明朗',
            'strategy': '观望',
            'bias': 'neutral',
            'confidence': 0.2
        }

