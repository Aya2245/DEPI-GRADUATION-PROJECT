"""One-command score integrity check for the edited model ranker."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.market import load_frames, score_models

market_path = ROOT / "data" / "model_market_summary4.csv"
specs_path = ROOT / "data" / "phone_specs_by_model_clean.csv"

assert market_path.exists() and specs_path.exists()

market, specs = load_frames(str(market_path), str(specs_path))
frame = market.merge(
    specs[["canonical_model_key", "brand"]].drop_duplicates("canonical_model_key"),
    on="canonical_model_key",
    how="left",
)

scored = score_models(frame, min_listings=5)
assert not scored.empty, "No eligible models were scored"

score_columns = [
    "deal_score", "deal_component", "specs_score", "listing_count_score", "rank_score",
]
assert all(column in scored.columns for column in score_columns)

for column in ["deal_component", "specs_score", "listing_count_score", "rank_score"]:
    assert scored[column].notna().all(), f"Missing scores in {column}"
    assert scored[column].between(0, 1).all(), f"Score outside [0,1]: {column}"

expected = (
    0.5 * scored["deal_component"]
    + 0.3 * scored["specs_score"]
    + 0.2 * scored["listing_count_score"]
)
assert (expected - scored["rank_score"]).abs().max() < 1e-9
assert scored["listings"].ge(5).all()

print("Eligible models scored:", len(scored))
print("PASS: score components are in [0,1]")
print("PASS: weighted formula is correct")
print("PASS: models with fewer than 5 listings are excluded")
print("\nSCORING CHECKS PASSED")
