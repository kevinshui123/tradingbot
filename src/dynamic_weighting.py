"""
🔥 Phase 3：动态权重系统

根据市场微观状态，动态调整V5评分各维度权重
"""

from typing import Dict


class DynamicWeightingSystem:
    """动态权重系统"""
    
    @staticmethod
    def get_v5_weights(strategy_type: str, micro_state: str) -> Dict[str, float]:
        """
        根据策略类型和微观状态，返回V5评分的动态权重
        
        Args:
            strategy_type: 'smc_hybrid' | 'smc_trend' | 'smc_ranging'
            micro_state: 微观市场状态
        
        Returns:
            Dict包含各维度权重（总和=1.0）
        """
        if strategy_type == 'smc_hybrid':
            return DynamicWeightingSystem._get_hybrid_weights(micro_state)
        elif strategy_type == 'smc_trend':
            return DynamicWeightingSystem._get_trend_weights(micro_state)
        elif strategy_type == 'smc_ranging':
            return DynamicWeightingSystem._get_ranging_weights(micro_state)
        else:
            # 默认均等权重
            return {
                '趋势对齐': 0.15,
                'ADX强度': 0.30,
                'SMC结构': 0.25,
                'Delta订单流': 0.20,
                '订单簿': 0.07,
                '期货市场': 0.03
            }
    
    @staticmethod
    def _get_hybrid_weights(micro_state: str) -> Dict[str, float]:
        """
        SMC Hybrid策略的动态权重
        
        微观状态：
        - trend_continuation: 趋势延续期（ADX和SMC最重要）
        - pullback_in_downtrend/uptrend: 反弹期（Delta和订单簿最重要）
        - exhaustion: 趋势衰竭期（Delta冲突检测）
        - reversal_pending: 反转待确认（多周期对齐最重要）
        - reversal_confirmed: 反转确认（均衡权重）
        - consolidation: 整理期（SMC结构最重要）
        """
        if micro_state == 'trend_continuation':
            # 趋势延续期：重ADX和SMC结构
            return {
                'ADX强度': 0.35,      # 趋势强度是核心
                'SMC结构': 0.30,      # OB清晰性
                'Delta订单流': 0.20,
                '趋势对齐': 0.10,     # 刚开始，降低权重
                '订单簿': 0.03,
                '期货市场': 0.02
            }
        
        elif micro_state in ['pullback_in_downtrend', 'pullback_in_uptrend']:
            # 反弹/回调期：重Delta和订单簿（实时压力）
            return {
                'Delta订单流': 0.35,   # 买卖压力是否耗尽
                '订单簿': 0.30,        # 实时大单压力
                'SMC结构': 0.20,       # 是否测试OB
                'ADX强度': 0.10,       # 反弹期ADX通常下降
                '趋势对齐': 0.03,      # 5m反向，不重要
                '期货市场': 0.02
            }
        
        elif micro_state == 'exhaustion':
            # 趋势衰竭期：重Delta冲突检测
            return {
                'Delta订单流': 0.40,   # Delta方向冲突是关键
                'ADX强度': 0.25,       # ADX下降
                'SMC结构': 0.20,       # 结构是否破坏
                '订单簿': 0.10,
                '趋势对齐': 0.03,
                '期货市场': 0.02
            }
        
        elif micro_state == 'reversal_pending':
            # 反转待确认：重多周期对齐
            return {
                '趋势对齐': 0.40,      # 1h/4h是否转向
                'ADX强度': 0.30,       # ADX是否下降
                'SMC结构': 0.20,       # 结构是否破坏
                'Delta订单流': 0.05,
                '订单簿': 0.03,
                '期货市场': 0.02
            }
        
        elif micro_state == 'reversal_confirmed':
            # 反转确认：均衡权重
            return {
                'ADX强度': 0.30,
                'SMC结构': 0.25,
                '趋势对齐': 0.20,
                'Delta订单流': 0.15,
                '订单簿': 0.07,
                '期货市场': 0.03
            }
        
        elif micro_state == 'consolidation':
            # 整理期：重SMC结构（区间边界）
            return {
                'SMC结构': 0.40,       # 关键位置
                '订单簿': 0.25,        # 实时压力
                'Delta订单流': 0.20,
                'ADX强度': 0.10,       # ADX低，不重要
                '趋势对齐': 0.03,
                '期货市场': 0.02
            }
        
        else:  # unknown或其他
            # 默认Phase 1配置 + 🔥 方案A修复3: 订单簿权重 7% → 10%
            return {
                'ADX强度': 0.30,
                'SMC结构': 0.25,
                'Delta订单流': 0.20,
                '趋势对齐': 0.12,      # 🔥 15% → 12%（为订单簿让出3%）
                '订单簿': 0.10,        # 🔥 方案A修复3: 7% → 10%
                '期货市场': 0.03
            }
    
    @staticmethod
    def _get_trend_weights(micro_state: str) -> Dict[str, float]:
        """
        SMC Trend策略的动态权重（短线快速）
        """
        # Trend策略主要看Delta和订单簿，微观状态影响较小
        if micro_state in ['pullback_in_downtrend', 'pullback_in_uptrend']:
            return {
                'Delta订单流': 0.40,
                '订单簿': 0.30,
                'SMC结构': 0.15,
                '趋势对齐': 0.10,
                '期货市场': 0.05
            }
        else:
            # 默认配置
            return {
                'Delta订单流': 0.30,
                '订单簿': 0.25,
                'SMC结构': 0.20,
                '趋势对齐': 0.15,
                '期货市场': 0.10
            }
    
    @staticmethod
    def _get_ranging_weights(micro_state: str) -> Dict[str, float]:
        """
        SMC Ranging策略的动态权重（区间震荡）
        """
        # Ranging策略主要看价格位置和SMC结构，微观状态影响较小
        return {
            '价格位置': 0.40,  # 必须在边界
            'SMC结构': 0.25,
            'Delta订单流': 0.15,
            '订单簿': 0.15,
            '期货市场': 0.05
        }

