#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge RoboCasa365 sharded eval summaries.")
    parser.add_argument("--exp-dir", required=True, type=Path)
    parser.add_argument("--task-yaml", type=Path, default=None)
    parser.add_argument("--output-csv", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    return parser.parse_args()


def load_task_groups(task_yaml: Path | None) -> tuple[dict[str, int], dict[str, str]]:
    if task_yaml is None or not task_yaml.exists():
        return {}, {}

    tasks: list[str] = []
    task_to_group: dict[str, str] = {}
    active = False
    active_group = ""
    wanted = {"atomic_seen", "composite_seen", "composite_unseen"}
    for raw_line in task_yaml.read_text(encoding="utf-8").splitlines():
        line = raw_line.rstrip()
        if not line:
            continue
        if not raw_line.startswith(" ") and line.endswith(":"):
            active_group = line[:-1]
            active = active_group in wanted
            continue
        if active and line.lstrip().startswith("- "):
            task = line.lstrip()[2:].strip()
            if task and task not in tasks:
                tasks.append(task)
                task_to_group[task] = active_group

    return {task: idx for idx, task in enumerate(tasks)}, task_to_group


def main() -> int:
    args = parse_args()
    exp_dir: Path = args.exp_dir
    output_csv = args.output_csv or exp_dir / "summary_merged.csv"
    output_json = args.output_json or exp_dir / "summary_merged.json"

    rows: list[dict[str, str]] = []
    seen: set[str] = set()
    duplicates: list[str] = []
    for path in sorted(exp_dir.glob("summary_shard*of*.csv")):
        with path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                task = (row.get("task") or "").strip()
                if not task:
                    continue
                if task in seen:
                    duplicates.append(task)
                seen.add(task)
                row["summary_file"] = str(path)
                rows.append(row)

    order, task_to_group = load_task_groups(args.task_yaml)
    rows.sort(key=lambda row: (order.get(row.get("task", ""), 10_000), row.get("task", "")))

    rates: list[float] = []
    group_rates: dict[str, list[float]] = {}
    for row in rows:
        try:
            rate = float(row.get("success_rate", "nan"))
        except ValueError:
            continue
        rates.append(rate)
        group = task_to_group.get(row.get("task", ""), "unknown")
        group_rates.setdefault(group, []).append(rate)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["task", "success_rate", "log_file", "summary_file"]
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})

    output_group_csv = exp_dir / "summary_by_group.csv"
    with output_group_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["group", "num_tasks_done", "mean_success_rate"],
            lineterminator="\n",
        )
        writer.writeheader()
        for group in ["atomic_seen", "composite_seen", "composite_unseen", "unknown"]:
            vals = group_rates.get(group, [])
            if not vals:
                continue
            writer.writerow(
                {
                    "group": group,
                    "num_tasks_done": len(vals),
                    "mean_success_rate": sum(vals) / len(vals),
                }
            )

    payload = {
        "exp_dir": str(exp_dir),
        "summary_files": [str(p) for p in sorted(exp_dir.glob("summary_shard*of*.csv"))],
        "num_tasks_done": len(rows),
        "mean_success_rate": (sum(rates) / len(rates)) if rates else None,
        "group_scores": {
            group: {
                "num_tasks_done": len(vals),
                "mean_success_rate": (sum(vals) / len(vals)) if vals else None,
            }
            for group, vals in sorted(group_rates.items())
        },
        "duplicates": duplicates,
        "output_csv": str(output_csv),
        "output_group_csv": str(output_group_csv),
    }
    output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
