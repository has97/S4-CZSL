#!/usr/bin/env python3
"""Aggregate S4-CZSL evaluation JSON files into per-domain and Table 3 summaries."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path


def collect_reports(root: Path):
    files = sorted(root.rglob("*.json")) if root.is_dir() else [root]
    rows = []
    for path in files:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            m = data["metrics"]
            rows.append({
                "dataset": data["dataset"],
                "backbone": data["backbone"],
                "setting": data["setting"],
                "source": data["source_domain"],
                "target": data["target_domain"],
                "S": 100.0 * float(m["best_seen"]),
                "U": 100.0 * float(m["best_unseen"]),
                "HM": 100.0 * float(m["best_hm"]),
                "AUC": 100.0 * float(m["AUC"]),
            })
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            continue
    return sorted(rows, key=lambda r: (r["dataset"], r["backbone"], r["setting"], r["source"], r["target"]))


def print_table3_summary(rows):
    """Print cross-domain averages (excluding source == target) matching Table 3 of the paper."""
    grouped = defaultdict(list)
    for r in rows:
        if r["source"] != r["target"]:
            grouped[(r["dataset"], r["backbone"], r["setting"], r["source"])].append(r)

    print("\n### S4-CZSL Cross-Domain Summary (Target != Source, matching Paper Table 3)")
    print("| Dataset | Backbone | Setting | Source | Avg S | Avg U | Avg HM | Avg AUC | #Targets |")
    print("|---|---|---|---|---:|---:|---:|---:|---:|")

    by_setting = defaultdict(list)
    for (dataset, backbone, setting, source), items in sorted(grouped.items()):
        avg_s = sum(x["S"] for x in items) / len(items)
        avg_u = sum(x["U"] for x in items) / len(items)
        avg_hm = sum(x["HM"] for x in items) / len(items)
        avg_auc = sum(x["AUC"] for x in items) / len(items)
        by_setting[(dataset, backbone, setting)].append((avg_s, avg_u, avg_hm, avg_auc))
        print(
            f"| {dataset} | {backbone} | {setting} | {source} | "
            f"{avg_s:.2f} | {avg_u:.2f} | {avg_hm:.2f} | {avg_auc:.2f} | {len(items)} |"
        )

    print("\n### Overall Average Across Source Domains")
    print("| Dataset | Backbone | Setting | Avg HM | Avg AUC | #Sources |")
    print("|---|---|---|---:|---:|---:|")
    for (dataset, backbone, setting), vals in sorted(by_setting.items()):
        overall_hm = sum(v[2] for v in vals) / len(vals)
        overall_auc = sum(v[3] for v in vals) / len(vals)
        print(f"| {dataset} | {backbone} | {setting} | {overall_hm:.2f} | {overall_auc:.2f} | {len(vals)} |")


def main() -> None:
    parser = argparse.ArgumentParser(description="Tabulate S4-CZSL evaluation reports.")
    parser.add_argument("input", type=str, help="Directory containing evaluation JSON files.")
    parser.add_argument("--output", type=str, default=None, help="Optional CSV output path.")
    args = parser.parse_args()

    rows = collect_reports(Path(args.input))
    if not rows:
        print("No evaluation JSON files found.")
        return

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fields = ["dataset", "backbone", "setting", "source", "target", "S", "U", "HM", "AUC"]
        with out_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    print("### All Source -> Target Results")
    print("| Dataset | Backbone | Setting | Source | Target | S | U | HM | AUC |")
    print("|---|---|---|---|---|---:|---:|---:|---:|")
    for r in rows:
        print(
            f"| {r['dataset']} | {r['backbone']} | {r['setting']} | {r['source']} | {r['target']} | "
            f"{r['S']:.2f} | {r['U']:.2f} | {r['HM']:.2f} | {r['AUC']:.2f} |"
        )

    print_table3_summary(rows)


if __name__ == "__main__":
    main()
