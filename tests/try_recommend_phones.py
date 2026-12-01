"""Run the recommendation tool from PowerShell before connecting a chatbot."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.market import load_frames, recommend_phones


def main():
    parser = argparse.ArgumentParser(description="Try model-level phone recommendations")
    parser.add_argument("--budget-max", type=float, required=True, help="Maximum median asking price in EGP")
    parser.add_argument("--brand", help="Brand from the cleaned specs table, e.g. apple, samsung, xiaomi")
    parser.add_argument("--min-storage-gb", type=int)
    parser.add_argument("--min-ram-gb", type=int)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--min-listings", type=int, default=5)
    parser.add_argument("--use-case", help="Optional tag such as camera, gaming, value_daily")
    args = parser.parse_args()

    market, specs = load_frames()
    results = recommend_phones(
        market,
        specs,
        budget_max=args.budget_max,
        brand=args.brand,
        min_storage_gb=args.min_storage_gb,
        min_ram_gb=args.min_ram_gb,
        top_k=args.top_k,
        min_listings=args.min_listings,
        use_case=args.use_case,
    )

    print(f"Loaded {len(market)} model summaries and {len(specs)} spec keys.")
    if not results:
        print("No models matched those filters.")
        return
    print(f"\nTop {len(results)} matching models (summary-level, not live ads):")
    for index, item in enumerate(results, start=1):
        spec = item["specs"]
        print(
            f"{index}. {item['model']} | brand={item['brand']} "
            f"| asking median={item['median_asking_price_egp']:,} EGP "
            f"| fair OOF={item['fair_price_egp']:,} EGP "
            f"| storage={spec['storage_options_gb'][0]}-{spec['storage_options_gb'][1]} GB "
            f"| RAM up to {spec['ram_max_gb']} GB "
            f"| aggregated ads={item['listings']} "
            f"| rank={item['rank_score']} "
            f"| spec status={item['spec_match_status']}"
        )


if __name__ == "__main__":
    main()
