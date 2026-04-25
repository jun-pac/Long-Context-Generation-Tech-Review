from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot toy experiment metrics by document count.")
    parser.add_argument(
        "--input",
        default="Toy_experiment/Toy_results.csv",
        help="Path to the CSV file with columns: Mode, doc-number, EM, F1, Prefilling, Decoding.",
    )
    parser.add_argument(
        "--output-dir",
        default="Toy_experiment/plots",
        help="Directory where the plots will be saved.",
    )
    return parser.parse_args()


def load_rows(csv_path: Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"Mode", "doc-number", "EM", "F1", "Prefilling", "Decoding"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing required CSV columns: {sorted(missing)}")
        for row in reader:
            rows.append(
                {
                    "Mode": row["Mode"],
                    "doc-number": int(row["doc-number"]),
                    "EM": float(row["EM"]),
                    "F1": float(row["F1"]),
                    "Prefilling": float(row["Prefilling"]),
                    "Decoding": float(row["Decoding"]),
                }
            )
    if not rows:
        raise ValueError(f"No rows found in {csv_path}")
    return rows


def _style_map(modes: List[str]) -> Dict[str, Dict[str, object]]:
    colors = {
        "Teacher(1.5B)": "#1f77b4",
        "Teacher(7B)": "#d62728",
        "SLM+LM": "#2ca02c",
        "BlockAttn": "#9467bd",
        "PCED": "#ff7f0e",
    }
    markers = {
        "Teacher(1.5B)": "o",
        "Teacher(7B)": "s",
        "SLM+LM": "D",
        "BlockAttn": "^",
        "PCED": "P",
    }
    linestyles = {
        "Teacher(1.5B)": "-",
        "Teacher(7B)": "-",
        "SLM+LM": "--",
        "BlockAttn": "-.",
        "PCED": ":",
    }
    styles: Dict[str, Dict[str, object]] = {}
    fallback_colors = ["#17becf", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22"]
    for idx, mode in enumerate(modes):
        styles[mode] = {
            "color": colors.get(mode, fallback_colors[idx % len(fallback_colors)]),
            "marker": markers.get(mode, "o"),
            "linestyle": linestyles.get(mode, "-"),
        }
    return styles


def save_plots(rows: List[Dict[str, object]], output_dir: Path) -> List[Path]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"matplotlib is required for plotting: {exc}") from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    mode_to_rows: Dict[str, List[Dict[str, object]]] = {}
    for row in rows:
        mode_to_rows.setdefault(str(row["Mode"]), []).append(row)

    for mode_rows in mode_to_rows.values():
        mode_rows.sort(key=lambda item: int(item["doc-number"]))

    ordered_modes = sorted(
        mode_to_rows,
        key=lambda mode: (
            0 if mode.startswith("Teacher") else 1,
            mode,
        ),
    )
    styles = _style_map(ordered_modes)
    xticks = sorted({int(row["doc-number"]) for row in rows})

    plot_specs = [
        ("F1", "F1 Score", "f1_by_doc_number.png"),
        ("EM", "Exact Match (EM)", "em_by_doc_number.png"),
        ("Prefilling", "Average Prefilling Time (s)", "prefilling_by_doc_number.png"),
        ("Decoding", "Average Decoding Time (s)", "decoding_by_doc_number.png"),
    ]

    out_paths: List[Path] = []
    for metric_key, y_label, file_name in plot_specs:
        fig, ax = plt.subplots(figsize=(8.5, 5.6))
        for mode in ordered_modes:
            mode_rows = mode_to_rows[mode]
            xs = [int(row["doc-number"]) for row in mode_rows]
            ys = [float(row[metric_key]) for row in mode_rows]
            style = styles[mode]
            ax.plot(
                xs,
                ys,
                label=mode,
                color=style["color"],
                marker=style["marker"],
                linestyle=style["linestyle"],
                linewidth=2.4,
                markersize=8,
                markeredgewidth=0.8,
            )

        ax.set_xlabel("Document Number", fontsize=12)
        ax.set_ylabel(y_label, fontsize=12)
        ax.set_title(f"{y_label} by Document Number", fontsize=13)
        ax.set_xticks(xticks)
        ax.grid(True, which="major", linestyle="--", linewidth=0.7, alpha=0.4)
        ax.legend(title="Mode", frameon=True, fontsize=10, title_fontsize=10)
        fig.tight_layout()

        out_path = output_dir / file_name
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        out_paths.append(out_path)
    return out_paths


def main() -> None:
    args = parse_args()
    rows = load_rows(Path(args.input))
    out_paths = save_plots(rows, Path(args.output_dir))
    print("Saved plots:")
    for path in out_paths:
        print(path)


if __name__ == "__main__":
    main()
