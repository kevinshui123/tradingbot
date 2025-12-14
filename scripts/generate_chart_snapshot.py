import asyncio
import base64
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.okx_adapter import OKXAdapter
from src.ai_trend_analyzer import AITrendAnalyzer
from src.overbought_oversold_analyzer import OverboughtOversoldAnalyzer


def _pct_change(klines, count):
    if not klines or len(klines) < count:
        return 0.0
    start = float(klines[-count][4])
    end = float(klines[-1][4])
    if start == 0:
        return 0.0
    return (end - start) / start


async def main(symbol: str = "BTC/USDT"):
    adapter = OKXAdapter()

    async def fetch(tf: str, limit: int):
        df = await adapter.get_klines(symbol, tf, limit)
        return df.values.tolist()

    klines_5m, klines_15m, klines_1h, klines_4h = await asyncio.gather(
        fetch("5m", 240),
        fetch("15m", 200),
        fetch("1h", 200),
        fetch("4h", 200),
    )

    current_price = float(klines_5m[-1][4])
    quant_data = {
        "price_change_1h": _pct_change(klines_1h, 30),
        "price_change_4h": _pct_change(klines_4h, 30),
    }
    overbought_ctx = OverboughtOversoldAnalyzer.analyze(
        klines_15m, klines_5m, quant_data
    )

    analyzer = AITrendAnalyzer()
    img_b64 = analyzer._generate_multi_tf_chart(
        klines_5m,
        klines_15m,
        klines_1h,
        klines_4h,
        current_price,
        chart_patterns=None,
        price_action_patterns={},
        overbought_context=overbought_ctx,
    )

    output_path = Path("chart_snapshot.png")
    output_path.write_bytes(base64.b64decode(img_b64))
    print(f"Saved chart to {output_path.resolve()}")


if __name__ == "__main__":
    asyncio.run(main())

