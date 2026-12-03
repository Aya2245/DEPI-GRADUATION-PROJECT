"""Try Tool 1 locally before integrating it with a chatbot."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pricing import estimate_phone_price


def main():
    parser = argparse.ArgumentParser(description="Try the saved CatBoost price estimator")
    parser.add_argument("--model", required=True, help='Example: "iPhone 13 128GB" or "Samsung A56"')
    parser.add_argument("--storage-gb", type=int)
    parser.add_argument("--ram-gb", type=int)
    parser.add_argument("--condition", help="Customer-reported condition text")
    parser.add_argument("--battery-health", help="Customer-reported battery health, e.g. 86% or good")
    parser.add_argument("--has-box", choices=["yes", "no", "unknown"], default="unknown")
    parser.add_argument("--has-warranty", choices=["yes", "no", "unknown"], default="unknown")
    args = parser.parse_args()

    result = estimate_phone_price(
        args.model,
        storage_gb=args.storage_gb,
        condition=args.condition,
        battery_health=args.battery_health,
        ram_gb=args.ram_gb,
        has_box={"yes": True, "no": False, "unknown": None}[args.has_box],
        has_warranty={"yes": True, "no": False, "unknown": None}[args.has_warranty],
    )
    print(json.dumps(result, ensure_ascii=True, indent=2, default=str))




if __name__ == "__main__":
    main()
