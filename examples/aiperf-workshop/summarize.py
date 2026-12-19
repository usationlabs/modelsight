"""Tables for the AIPerf workshop experiments. Standard library only.

AIPerf writes one folder per run. The experiments call this script to put the
runs side by side:

    summarize.py table [--out FILE] LABEL=DIR ...   one row per run
    summarize.py turns [--out FILE] LABEL=DIR ...   TTFT by turn, per run
    summarize.py capacity DIR                       requests/s of one run

LABEL=DIR splits at the last "=", so a label may contain spaces and brackets.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

SUMMARY_FILE = "profile_export_aiperf.json"
RECORDS_FILE = "profile_export.jsonl"
# A run's folder may hold this file: the share of prompt tokens served from
# vLLM's prefix cache, written by the experiment that measures it.
CACHE_HIT_FILE = "cache_hit_rate.txt"


def stat(summary: dict, metric: str, field: str = "avg") -> float | None:
    """One number from AIPerf's summary, or None when the run lacks it."""
    entry = summary.get(metric)
    if not isinstance(entry, dict):
        return None
    value = entry.get(field)
    return float(value) if isinstance(value, (int, float)) else None


def percentile(values: list[float], q: float) -> float:
    """The q-th percentile (0-100) of a non-empty list, interpolated."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def load_summary(run_dir: Path) -> dict:
    path = run_dir / SUMMARY_FILE
    if not path.is_file():
        raise SystemExit(f"no {SUMMARY_FILE} in {run_dir}: did the run fail?")
    return json.loads(path.read_text())


def error_count(summary: dict) -> float:
    counted = stat(summary, "error_request_count")
    if counted is not None:
        return counted
    errors = summary.get("error_summary") or []
    return float(sum(e.get("count", 0) for e in errors if isinstance(e, dict)))


def cache_hit_percent(run_dir: Path) -> float | None:
    path = run_dir / CACHE_HIT_FILE
    if not path.is_file():
        return None
    try:
        return float(path.read_text().strip())
    except ValueError:
        return None


def summary_row(label: str, run_dir: Path) -> dict[str, str | float | None]:
    s = load_summary(run_dir)
    good = stat(s, "good_request_fraction")
    return {
        "run": label,
        "requests": stat(s, "request_count"),
        "errors": error_count(s),
        "req/s": stat(s, "request_throughput"),
        "out tok/s": stat(s, "output_token_throughput"),
        "TTFT p50 ms": stat(s, "time_to_first_token", "p50"),
        "TTFT p99 ms": stat(s, "time_to_first_token", "p99"),
        "ITL p50 ms": stat(s, "inter_token_latency", "p50"),
        "ITL p99 ms": stat(s, "inter_token_latency", "p99"),
        "latency p99 ms": stat(s, "request_latency", "p99"),
        "good %": None if good is None else good * 100,
        "prefix hit %": cache_hit_percent(run_dir),
    }


def fmt(value: str | float | None) -> str:
    if value is None:
        return "-"
    if isinstance(value, str):
        return value
    if value == int(value) and abs(value) < 1e6:
        return str(int(value))
    return f"{value:.1f}" if abs(value) >= 100 else f"{value:.2f}"


def render(rows: list[dict]) -> str:
    """An aligned Markdown table. The first column is the row's name; any other
    column nobody has a value for is dropped."""
    headers = [h for i, h in enumerate(rows[0]) if i == 0 or any(r[h] is not None for r in rows)]
    cells = [[fmt(r[h]) for h in headers] for r in rows]
    widths = [max(len(h), *(len(c[i]) for c in cells)) for i, h in enumerate(headers)]

    def line(parts: list[str]) -> str:
        padded = [p.ljust(w) if i == 0 else p.rjust(w) for i, (p, w) in enumerate(zip(parts, widths))]
        return "| " + " | ".join(padded) + " |"

    rule = "|" + "|".join("-" * (w + 2) for w in widths) + "|"
    return "\n".join([line(headers), rule, *(line(c) for c in cells)])


def parse_runs(items: list[str]) -> list[tuple[str, Path]]:
    runs = []
    for item in items:
        label, sep, directory = item.rpartition("=")
        if not sep or not label:
            raise SystemExit(f"expected LABEL=DIR, got {item!r}")
        runs.append((label, Path(directory)))
    return runs


def turn_stats(run_dir: Path) -> dict[int, tuple[float, float, int]]:
    """Per turn index: mean prompt tokens, median TTFT in ms, request count."""
    path = run_dir / RECORDS_FILE
    if not path.is_file():
        raise SystemExit(f"no {RECORDS_FILE} in {run_dir}")
    prompt: dict[int, list[float]] = defaultdict(list)
    ttft: dict[int, list[float]] = defaultdict(list)
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        meta, metrics = record.get("metadata") or {}, record.get("metrics") or {}
        if record.get("error") or meta.get("benchmark_phase", "profiling") != "profiling":
            continue
        first = (metrics.get("time_to_first_token") or {}).get("value")
        length = (metrics.get("input_sequence_length") or {}).get("value")
        if first is None or length is None:
            continue
        turn = int(meta.get("turn_index", 0))
        ttft[turn].append(float(first))
        prompt[turn].append(float(length))
    return {
        turn: (sum(prompt[turn]) / len(prompt[turn]), percentile(ttft[turn], 50), len(ttft[turn]))
        for turn in sorted(ttft)
    }


def turns_table(runs: list[tuple[str, Path]]) -> str:
    per_run = [(label, turn_stats(path)) for label, path in runs]
    turns = sorted({t for _, stats in per_run for t in stats})
    rows: list[dict] = []
    for turn in turns:
        row: dict[str, str | float | None] = {"turn": str(turn + 1)}
        for label, stats in per_run:
            got = stats.get(turn)
            row[f"{label} prompt tok"] = got[0] if got else None
            row[f"{label} TTFT p50 ms"] = got[1] if got else None
        rows.append(row)
    return render(rows)


def emit(text: str, out: str | None) -> None:
    print(text)
    if out:
        Path(out).write_text(text + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("table", "turns"):
        p = sub.add_parser(name)
        p.add_argument("--out", help="also write the table to this file")
        p.add_argument("runs", nargs="+", metavar="LABEL=DIR")
    p = sub.add_parser("capacity")
    p.add_argument("directory", type=Path)
    args = parser.parse_args(argv)

    if args.command == "capacity":
        rate = stat(load_summary(args.directory), "request_throughput")
        if not rate:
            raise SystemExit(f"{args.directory} has no request_throughput")
        print(f"{rate:.3f}")
    elif args.command == "table":
        emit(render([summary_row(label, path) for label, path in parse_runs(args.runs)]), args.out)
    else:
        emit(turns_table(parse_runs(args.runs)), args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
