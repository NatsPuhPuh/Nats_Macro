import argparse
import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from part1_econometrics import run_part1
from part2_factors import run_part2
from part3_portfolio import run_part3
from part4_pricing import run_part4

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true", help="test run on made-up data")
    args = ap.parse_args()

    if args.synthetic:
        from synthetic import make_panel
        panel, status = make_panel(), {"source": "synthetic test data"}
        out = ROOT / "results" / "synthetic_test"
        note = "**TEST RUN ON MADE-UP DATA.**"
    else:
        from data_layer import update_data, explain_failures
        panel, status = update_data()
        msg = explain_failures(status)
        if msg:
            print(msg)
        out = ROOT / "results"
        note = f"Data from FRED and BIS (free, no API key), last date {panel.index.max().date()}."

    p1 = run_part1(panel, out, note)
    p2 = run_part2(panel, out)
    p3 = run_part3(panel, out)
    p4 = run_part4(panel, out, ROOT / "data" / "option_quotes.csv")
    (out / "last_run.json").write_text(json.dumps(
        {"run_at": dt.datetime.now().isoformat(timespec="seconds"), "rows": len(panel),
         "columns": list(panel.columns), "sources": status}, indent=2))
    print(json.dumps(status, indent=2))
    print(f"Results written to {out}")


if __name__ == "__main__":
    main()
