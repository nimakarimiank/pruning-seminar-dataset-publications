#!/usr/bin/env python3
"""
Plot publication counts for five model compression categories using matplotlib.pyplot.

Inputs (CSV files with ';' delimiter):
- pruning.csv                 -> "Neural Network Pruning"
- quantization.csv            -> "Quantization"
- lowrank.csv                 -> "Low-Rank Factorization"
- knowledgedistil.csv         -> "Knowledge Distillation"
- architecture.csv            -> "Neural Architecture Search"

The CSVs provided contain two leading columns: Final Publication Year;Count; and extra
empty columns. This script robustly parses only the first two columns, ignoring headers
and any extra columns. Missing years are filled with zero counts.

Usage:
    python3 plot_publications.py [--min-year YEAR] [--max-year YEAR]
                                                             [--save PATH] [--show]

Examples:
  python3 plot_publications.py --min-year 1989 --max-year 2026
    python3 plot_publications.py --save publication_trends_all_5.png
    python3 plot_publications.py --show  # also display the window

The script both shows the plot and saves it (default filename in the same folder).
"""
from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt

# File names relative to this script's location
HERE = os.path.dirname(os.path.abspath(__file__))
FILES = {
    "Neural Network Pruning": os.path.join(HERE, "pruning.csv"),
    "Quantization": os.path.join(HERE, "quantization.csv"),
    "Low-Rank Factorization": os.path.join(HERE, "lowrank.csv"),
    "Knowledge Distillation": os.path.join(HERE, "knowledgedistil.csv"),
    "Neural Architecture Search": os.path.join(HERE, "architecture.csv"),
}

COLORS = {
    "Neural Network Pruning": "#1f77b4",  # blue
    "Quantization": "#ff7f0e",  # orange
    "Low-Rank Factorization": "#2ca02c",  # green
    "Knowledge Distillation": "#d62728",  # red
    "Neural Architecture Search": "#9467bd",  # purple
}


def read_year_counts(csv_path: str) -> Dict[int, int]:
    """Read a semicolon-delimited file and return {year: count}.

    The file may include a header row and trailing empty columns. Only the
    first two columns are used. Non-integer rows are skipped.
    """
    data: Dict[int, int] = defaultdict(int)
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter=";")
        for row in reader:
            if not row:
                continue
            # Ensure we have at least two columns
            if len(row) < 2:
                continue
            year_s, count_s = row[0].strip(), row[1].strip()
            # Skip header or malformed rows
            if not year_s.isdigit():
                continue
            try:
                year = int(year_s)
                count = int(count_s)
            except ValueError:
                continue
            data[year] += count
    return dict(data)


def unify_years(series: List[Dict[int, int]], min_year: int | None, max_year: int | None) -> List[int]:
    """Return a sorted list of all years present in any series, optionally clipped."""
    years = set()
    for s in series:
        years.update(s.keys())
    if not years:
        return []
    ymin, ymax = min(years), max(years)
    if min_year is not None:
        ymin = max(ymin, min_year)
    if max_year is not None:
        ymax = min(ymax, max_year)
    return list(range(ymin, ymax + 1))


def totals_string(total: int) -> str:
    return f"total: {total:,}"


def build_dataset(min_year: int | None, max_year: int | None) -> Tuple[List[int], Dict[str, List[int]], Dict[str, int]]:
    """Load all categories, align by year, and compute totals.

    Returns (years, values_by_category, totals)
    """
    raw_series: Dict[str, Dict[int, int]] = {name: read_year_counts(path) for name, path in FILES.items()}

    years = unify_years(list(raw_series.values()), min_year, max_year)

    values_by_category: Dict[str, List[int]] = {}
    totals: Dict[str, int] = {}
    for name, mapping in raw_series.items():
        vals = [mapping.get(y, 0) for y in years]
        values_by_category[name] = vals
        totals[name] = sum(vals)
    return years, values_by_category, totals


def plot_grouped_bars(
    years: List[int],
    values_by_category: Dict[str, List[int]],
    totals: Dict[str, int],
    save_path: str | None,
    show: bool = False,
) -> None:
    n_categories = len(values_by_category)
    width = min(0.8 / max(n_categories, 1), 0.18)  # keep bars tidy across years

    fig, ax = plt.subplots(figsize=(18, 7))

    # Establish bar positions
    import numpy as np

    indices = np.arange(len(years))
    # Order categories for legend and plotting stability
    category_names = list(values_by_category.keys())

    for i, name in enumerate(category_names):
        offset = (i - (n_categories - 1) / 2) * width
        ax.bar(
            indices + offset,
            values_by_category[name],
            width=width,
            label=f"{name} ({totals_string(totals[name])})",
            color=COLORS.get(name),
            edgecolor="white",
            linewidth=0.3,
        )

    ax.set_ylabel("Number of Papers")
    ax.set_xlabel("Final Publication Year")
    ax.set_title("Neural Network Model Compression Publications by Category")

    # Tick labels: show fewer labels for readability
    ax.set_xticks(indices)
    ax.set_xticklabels([str(y) for y in years], rotation=90, fontsize=8)

    # Light grid on y
    ax.grid(True, axis="y", linestyle=":", linewidth=0.6, alpha=0.6)

    # Legend at top like the provided image (kept simple for wide compatibility)
    ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.98), framealpha=0.95)

    fig.tight_layout()

    # Save and optional show
    if save_path is None:
        save_path = os.path.join(HERE, "publication_trends_all_5.png")
    # Ensure .png extension
    root, ext = os.path.splitext(save_path)
    if ext.lower() != ".png":
        save_path = root + ".png"
    fig.savefig(save_path, dpi=200)
    print(f"Saved figure to: {save_path}")
    if show:
        plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot grouped publication trends for five categories.")
    parser.add_argument("--min-year", type=int, default=None, help="Minimum year to include (inclusive)")
    parser.add_argument("--max-year", type=int, default=None, help="Maximum year to include (inclusive)")
    parser.add_argument("--save", type=str, default=None, help="Optional path to save the figure (PNG); defaults to script directory")
    parser.add_argument("--show", action="store_true", help="Display the plot window in addition to saving the PNG")
    args = parser.parse_args()

    years, values_by_category, totals = build_dataset(args.min_year, args.max_year)
    if not years:
        raise SystemExit("No data years found.")

    plot_grouped_bars(years, values_by_category, totals, args.save, show=args.show)


if __name__ == "__main__":
    main()
