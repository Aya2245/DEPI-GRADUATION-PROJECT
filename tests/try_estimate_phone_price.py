"""Try Tool 1 locally before integrating it with a chatbot."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pricing import estimate_phone_price


def main():
    parser = argparse.ArgumentParser(description="Try a model-level phone price estimate")
    parser.add_argument("--model", required=True, help='Example: "iPhone 13 128GB" or "Samsung A56"')
    parser.add_argument("--storage-gb", type=int)
    parser.add_argument("--condition", help="Recorded for transparency; the summary estimate does not adjust for it")
    parser.add_argument("--battery-health", type=float, help="Recorded for transparency; the summary estimate does not adjust for it")
    args = parser.parse_args()

    result = estimate_phone_price(
        args.model,
        storage_gb=args.storage_gb,
        condition=args.condition,
        battery_health=args.battery_health,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
