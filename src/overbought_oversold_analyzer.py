"""
Overbought/Oversold resonance analyzer.

Provides lightweight quantitative context for AI prompt without imposing hard rules.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
import numpy as np
from loguru import logger


def _safe_iso(timestamp: Any) -> str:
    """Convert various timestamp formats to ISO string for logging/prompt."""
    if timestamp is None:
        return ""
    try:
        if hasattr(timestamp, "isoformat"):
            return timestamp.isoformat()
        if isinstance(timestamp, (int, float)):
            # TradingView/OKX style ms timestamps
            if timestamp > 1e12:
                timestamp = timestamp / 1000.0
            if timestamp > 1e10:
                timestamp = timestamp / 1000.0
            from datetime import datetime

            return datetime.fromtimestamp(timestamp).isoformat()
        return str(timestamp)
    except Exception:
        return str(timestamp)


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


@dataclass
class OverboughtOversoldZone:
    zone_min: float
    zone_max: float
    touches: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        prices = [touch["price"] for touch in self.touches if "price" in touch]
        indices = [touch["index"] for touch in self.touches if "index" in touch]
        return {
            "zone_min": round(self.zone_min, 2),
            "zone_max": round(self.zone_max, 2),
            "touch_count": len(self.touches),
            "touch_points": [
                {
                    "index": touch.get("index"),
                    "value": round(touch.get("value", 0), 2),
                    "price": round(touch.get("price", 0), 4),
                    "time": _safe_iso(touch.get("timestamp")),
                }
                for touch in self.touches[-5:]
            ],  # 只保留最近5个点，避免prompt过长
            "avg_price": round(float(np.mean(prices)), 4) if prices else None,
            "first_index": indices[0] if indices else None,
            "last_index": indices[-1] if indices else None,
        }


class OverboughtOversoldAnalyzer:
    """Lightweight analyzer that extracts overbought/oversold context for AI prompt."""

    @staticmethod
    def analyze(
        klines_15m: List,
        klines_5m: List,
        quant_data: Dict[str, Any],
        volume_analysis: Optional[Dict[str, Any]] = None,
        period: int = 21,
    ) -> Dict[str, Any]:
        try:
            closes, timestamps = OverboughtOversoldAnalyzer._extract_closes(klines_15m)
            if len(closes) < period + 5:
                return {}

            dpo_points = OverboughtOversoldAnalyzer._calculate_dpo(closes, timestamps, period)
            if not dpo_points:
                return {}

            dpo_values = [pt["value"] for pt in dpo_points]
            dpo_series = OverboughtOversoldAnalyzer._build_dpo_series(dpo_points, len(closes))
            historical_zones = OverboughtOversoldAnalyzer._identify_historical_zones(
                dpo_points, closes
            )

            trend_context = OverboughtOversoldAnalyzer._identify_trend_context(
                quant_data, dpo_points, historical_zones
            )

            current_zone = OverboughtOversoldAnalyzer._locate_current_zone(
                dpo_points[-1]["value"], historical_zones
            )
            focus_plan = OverboughtOversoldAnalyzer._build_focus_plan(
                trend_context, current_zone
            )

            reversal_signals = OverboughtOversoldAnalyzer._detect_reversal_signals(
                dpo_points,
                klines_15m,
                volume_analysis,
                trend_context,
                current_zone,
            )

            market_state_filter = OverboughtOversoldAnalyzer._market_state_filter(
                quant_data, trend_context.get("current_trend")
            )

            return {
                "dpo": {
                    "current_value": round(dpo_points[-1]["value"], 2),
                    "recent_extremes": {
                        "min": round(float(np.min(dpo_values[-50:])), 2),
                        "max": round(float(np.max(dpo_values[-50:])), 2),
                        "mean": round(float(np.mean(dpo_values[-50:])), 2),
                        "std": round(float(np.std(dpo_values[-50:])), 2),
                    },
                },
                "historical_zones": historical_zones,
                "trend_context": trend_context,
                "current_zone": current_zone,
                "focus_plan": focus_plan,
                "reversal_signals": reversal_signals,
                "market_state_filter": market_state_filter,
                "dpo_series": dpo_series,
            }
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning(f"⚠️ 超买超卖分析失败: {exc}")
            return {}

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _extract_closes(klines: List) -> (List[float], List[Any]):
        closes, timestamps = [], []
        if not klines:
            return closes, timestamps
        for item in klines:
            try:
                close = float(item[4])
                closes.append(close)
                timestamps.append(item[0])
            except (TypeError, ValueError, IndexError):
                continue
        return closes, timestamps

    @staticmethod
    def _calculate_dpo(closes: List[float], timestamps: List[Any], period: int) -> List[Dict]:
        arr = np.array(closes, dtype="float64")
        if len(arr) < period:
            return []

        sma = OverboughtOversoldAnalyzer._sma_full(arr, period)
        dpo_values = arr - sma

        points: List[Dict[str, Any]] = []
        for idx, value in enumerate(dpo_values):
            if np.isnan(value):
                continue
            points.append(
                {
                    "index": idx,
                    "value": float(value),
                    "price": float(closes[idx]),
                    "timestamp": timestamps[idx] if idx < len(timestamps) else None,
                }
            )
        return points

    @staticmethod
    def _sma_full(values: np.ndarray, period: int) -> np.ndarray:
        sma = np.full(len(values), np.nan, dtype="float64")
        if len(values) < period:
            return sma

        window_sum = float(np.sum(values[:period]))
        sma[period - 1] = window_sum / period
        for idx in range(period, len(values)):
            window_sum += values[idx] - values[idx - period]
            sma[idx] = window_sum / period
        return sma

    @staticmethod
    def _identify_historical_zones(dpo_points: List[Dict], closes: List[float]) -> Dict[str, List[Dict]]:
        values = [pt["value"] for pt in dpo_points]
        if not values:
            return {"oversold": [], "overbought": []}

        lower_thresh = np.percentile(values, 20)
        upper_thresh = np.percentile(values, 80)

        oversold = OverboughtOversoldAnalyzer._build_zones(
            dpo_points, lambda v: v <= lower_thresh
        )
        overbought = OverboughtOversoldAnalyzer._build_zones(
            dpo_points, lambda v: v >= upper_thresh
        )

        return {
            "oversold": [zone.to_dict() for zone in oversold],
            "overbought": [zone.to_dict() for zone in overbought],
        }

    @staticmethod
    def _build_zones(points: List[Dict], condition) -> List[OverboughtOversoldZone]:
        zones: List[OverboughtOversoldZone] = []
        current: List[Dict] = []
        for pt in points:
            if condition(pt["value"]):
                current.append(pt)
            else:
                if current:
                    zones.append(OverboughtOversoldAnalyzer._summarize_zone(current))
                    current = []
        if current:
            zones.append(OverboughtOversoldAnalyzer._summarize_zone(current))
        return zones

    @staticmethod
    def _summarize_zone(points: List[Dict]) -> OverboughtOversoldZone:
        values = [pt["value"] for pt in points]
        return OverboughtOversoldZone(
            zone_min=float(min(values)),
            zone_max=float(max(values)),
            touches=points.copy(),
        )

    @staticmethod
    def _build_dpo_series(points: List[Dict[str, Any]], total_len: int) -> List[Optional[float]]:
        """Reconstruct continuous DPO series aligned with原始15M K线。"""
        mapping = {pt['index']: pt['value'] for pt in points}
        series: List[Optional[float]] = []
        for idx in range(total_len):
            series.append(mapping.get(idx))
        return series

    @staticmethod
    def _identify_trend_context(
        quant_data: Dict[str, Any],
        dpo_points: List[Dict[str, Any]],
        historical_zones: Dict[str, List[Dict]],
    ) -> Dict[str, Any]:
        price_change_1h = quant_data.get("price_change_1h", 0)
        price_change_4h = quant_data.get("price_change_4h", 0)
        current_trend = "ranging"
        if price_change_1h > 0 and price_change_4h > 0:
            current_trend = "up"
        elif price_change_1h < 0 and price_change_4h < 0:
            current_trend = "down"
        elif price_change_1h * price_change_4h < 0:
            current_trend = "transition"

        # 最近DPO极值，帮助AI理解趋势强度
        recent_values = [pt["value"] for pt in dpo_points[-30:]]
        dpo_bias = float(np.mean(recent_values)) if recent_values else 0

        return {
            "current_trend": current_trend,
            "dpo_bias": round(dpo_bias, 2),
            "notes": (
                "趋势混合/转换期" if current_trend == "transition" else "趋势明确"
            ),
            "zone_statistics": {
                "oversold_count": len(historical_zones.get("oversold", [])),
                "overbought_count": len(historical_zones.get("overbought", [])),
            },
        }

    @staticmethod
    def _locate_current_zone(
        current_dpo: float,
        historical_zones: Dict[str, List[Dict]],
        tolerance: float = 0.6,
    ) -> Dict[str, Any]:
        def nearest_zone(zones):
            best = None
            best_distance: Optional[float] = None
            for zone in zones:
                zone_min = zone.get("zone_min")
                zone_max = zone.get("zone_max")
                if zone_min is None or zone_max is None:
                    continue
                if zone_min <= current_dpo <= zone_max:
                    return zone, 0.0
                if current_dpo < zone_min:
                    distance = abs(zone_min - current_dpo)
                else:
                    distance = abs(current_dpo - zone_max)
                if best_distance is None or distance < best_distance:
                    best_distance = distance
                    best = zone
            return best, best_distance

        oversold_zone, oversold_distance = nearest_zone(
            historical_zones.get("oversold", [])
        )
        overbought_zone, overbought_distance = nearest_zone(
            historical_zones.get("overbought", [])
        )

        zone_type = None
        zone_info = None
        distance = None
        if oversold_zone and oversold_distance is not None and oversold_distance <= tolerance:
            zone_type = "oversold"
            zone_info = oversold_zone
            distance = oversold_distance
        elif (
            overbought_zone
            and overbought_distance is not None
            and overbought_distance <= tolerance
        ):
            zone_type = "overbought"
            zone_info = overbought_zone
            distance = overbought_distance

        return {
            "current_value": round(current_dpo, 2),
            "zone_type": zone_type,
            "zone": zone_info,
            "distance_to_zone": round(distance, 3) if distance is not None else None,
            "nearest": {
                "oversold": {
                    "zone": oversold_zone,
                    "distance": round(oversold_distance, 3)
                    if oversold_zone and oversold_distance is not None
                    else None,
                },
                "overbought": {
                    "zone": overbought_zone,
                    "distance": round(overbought_distance, 3)
                    if overbought_zone and overbought_distance is not None
                    else None,
                },
            },
        }

    @staticmethod
    def _build_focus_plan(
        trend_context: Dict[str, Any],
        current_zone: Dict[str, Any],
        watch_tolerance: float = 0.8,
    ) -> Dict[str, Any]:
        """Determine which resonance band deserves attention based on trend."""
        trend = (trend_context or {}).get("current_trend", "ranging")
        focus_map = {"up": "oversold", "down": "overbought"}
        focus_side = focus_map.get(trend)
        nearest = (current_zone.get("nearest") or {}).get(focus_side, {}) if focus_side else {}
        watch_zone = nearest.get("zone")
        distance = nearest.get("distance")
        status = "none"

        if focus_side and watch_zone:
            if current_zone.get("zone_type") == focus_side:
                status = "in_zone"
                distance = current_zone.get("distance_to_zone", 0.0)
            elif distance is not None:
                status = "approaching" if distance <= watch_tolerance else "far"
        elif not focus_side:
            status = "neutral"

        guidance_map = {
            "oversold": "上升趋势：盯住折扣/超卖共振区，等待AI确认回调结束再入场",
            "overbought": "下降趋势：盯住溢价/超买共振区，等待AI确认反弹耗尽再放空",
        }

        return {
            "trend": trend,
            "focus_side": focus_side,
            "watch_status": status,
            "distance": round(distance, 3) if distance is not None else None,
            "watch_zone": watch_zone,
            "guidance": guidance_map.get(focus_side, "区间/转换期：双向谨慎，等待更多共振"),
        }

    @staticmethod
    def _detect_reversal_signals(
        dpo_points: List[Dict[str, Any]],
        klines_15m: List,
        volume_analysis: Optional[Dict[str, Any]],
        trend_context: Dict[str, Any],
        current_zone: Dict[str, Any],
        watch_tolerance: float = 0.8,
    ) -> Dict[str, Any]:
        confirmations = {}
        if len(dpo_points) >= 3:
            last_vals = [pt["value"] for pt in dpo_points[-3:]]
            if last_vals[-1] > last_vals[-2] > last_vals[-3]:
                confirmations["dpo_reversal"] = {
                    "confirmed": True,
                    "direction": "up",
                    "details": "DPO连续上升，可能从超卖区域反转",
                    "strength": 0.7,
                }
            elif last_vals[-1] < last_vals[-2] < last_vals[-3]:
                confirmations["dpo_reversal"] = {
                    "confirmed": True,
                    "direction": "down",
                    "details": "DPO连续下降，可能从超买区域反转",
                    "strength": 0.7,
                }

        valid_klines = []
        if klines_15m:
            for k in klines_15m:
                if not k or not isinstance(k, (list, tuple)) or len(k) < 5:
                    continue
                try:
                    float(k[4])
                    float(k[1])
                except (TypeError, ValueError):
                    continue
                valid_klines.append(k)

        if len(valid_klines) >= 3:
            recent_klines = valid_klines[-3:]
            last_closes = [float(k[4]) for k in recent_klines]
            candles = [float(k[4]) - float(k[1]) for k in recent_klines]
            if candles[-1] > 0 and candles[-2] > 0 and last_closes[-1] > last_closes[-2]:
                confirmations["price_reversal"] = {
                    "confirmed": True,
                    "direction": "up",
                    "details": "连续两根阳线，价格从支撑反弹",
                    "strength": 0.6,
                }
            elif candles[-1] < 0 and candles[-2] < 0 and last_closes[-1] < last_closes[-2]:
                confirmations["price_reversal"] = {
                    "confirmed": True,
                    "direction": "down",
                    "details": "连续两根阴线，价格从阻力回落",
                    "strength": 0.6,
                }

        if volume_analysis:
            volume_ratio = volume_analysis.get("volume_ratio") or volume_analysis.get(
                "recent_vs_avg"
            )
            if volume_ratio and volume_ratio > 1.3:
                confirmations["volume_confirmation"] = {
                    "confirmed": True,
                    "details": f"成交量放大 {volume_ratio:.2f}x，可能是反转/趋势加速",
                    "strength": 0.5,
                }

        # 方向统计
        direction = None
        dirs = [val.get("direction") for val in confirmations.values() if val.get("direction")]
        if dirs:
            direction = max(set(dirs), key=dirs.count)

        trend = (trend_context or {}).get("current_trend", "ranging")
        focus_side = None
        if trend == "up":
            focus_side = "oversold"
        elif trend == "down":
            focus_side = "overbought"

        # 趋势 + 区域过滤
        in_focus_zone = (
            focus_side
            and current_zone.get("zone_type") == focus_side
            and (current_zone.get("distance_to_zone") is None or current_zone.get("distance_to_zone") <= 0.3)
        )
        nearest = (current_zone.get("nearest") or {}).get(focus_side, {}) if focus_side else {}
        near_focus_zone = bool(
            focus_side
            and not in_focus_zone
            and nearest
            and nearest.get("distance") is not None
            and nearest.get("distance") <= watch_tolerance
        )

        direction_alignment = True
        if focus_side == "oversold" and direction and direction != "up":
            direction_alignment = False
        elif focus_side == "overbought" and direction and direction != "down":
            direction_alignment = False

        status = "none"
        has_signal = False
        if direction and direction_alignment and in_focus_zone:
            status = "confirmed"
            has_signal = True
        elif direction and direction_alignment and near_focus_zone:
            status = "watch"  # 临近共振区，提示重点关注
        elif direction and not direction_alignment:
            status = "conflict"

        return {
            "has_signal": has_signal,
            "status": status,
            "signal_direction": direction if direction_alignment else None,
            "confirmations": confirmations,
            "zone_alignment": {
                "focus_side": focus_side,
                "direction_alignment": direction_alignment,
                "in_focus_zone": in_focus_zone,
                "near_focus_zone": near_focus_zone,
            },
            "note": "拐点只在共振区内有效；若处于watch状态，请等待价格触碰共振区后再结合量化/形态确认。",
        }

    @staticmethod
    def _market_state_filter(
        quant_data: Dict[str, Any], current_trend: Optional[str]
    ) -> Dict[str, Any]:
        if not current_trend:
            current_trend = "ranging"

        guidance = {
            "up": "上升趋势：只关注做多机会（超卖共振），忽略超买信号",
            "down": "下降趋势：只关注做空机会（超买共振），忽略超卖信号",
            "ranging": "震荡市场：谨慎使用超买超卖信号，优先等待突破确认",
            "transition": "趋势转换期：关注极端超买/超卖与其他指标共振",
        }

        return {
            "current_trend": current_trend,
            "guidance": guidance.get(current_trend, guidance["ranging"]),
            "price_position": quant_data.get("price_position"),
        }


