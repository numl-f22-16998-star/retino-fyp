from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Compare multiple run report.json files")
    parser.add_argument("reports", nargs="+", help="Paths to report.json files")
    return parser.parse_args()


def read_report(path: str):
    p = Path(path)
    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)

    return {
        "name": p.parent.name,
        "path": str(p),
        "best_val_macro_f1": data.get("best_val_macro_f1"),
        "test_macro_f1": data.get("test", {}).get("macro_f1"),
        "test_macro_recall": data.get("test", {}).get("macro_recall"),
        "severe_recall": data.get("safety_checks", {}).get("severe_recall"),
        "proliferative_recall": data.get("safety_checks", {}).get("proliferative_recall"),
    }


def main():
    args = parse_args()
    rows = [read_report(r) for r in args.reports]
    rows.sort(key=lambda x: (x["test_macro_f1"] is None, -(x["test_macro_f1"] or -1)))

    print("model\tval_f1\ttest_f1\ttest_recall\tsevere_recall\tprolif_recall")
    for r in rows:
        print(
            f"{r['name']}\t{r['best_val_macro_f1']}\t{r['test_macro_f1']}\t"
            f"{r['test_macro_recall']}\t{r['severe_recall']}\t{r['proliferative_recall']}"
        )


if __name__ == "__main__":
    main()
