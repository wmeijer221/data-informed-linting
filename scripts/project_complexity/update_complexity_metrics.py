"""
Helper script that calculates various complexity metrics,
stores them to a .csv file for project health tracking,
creates a figure to visualize project complexity/health,
and updates the shown numbers in the readme. This script
is wholly unrelated to the rest of the project.
"""

from collections.abc import Generator, Sequence
from pathlib import Path
import regex as re

import matplotlib.pyplot as plt
import pandas as pd
import radon

import radon.metrics

dille_version = "0.12.0"


columns = [
    "file",
    "version",
    "loc",
    "lloc",
    "sloc",
    "comments",
    "multi",
    "blank",
    "single_comments",
    "mi",
    "h1",
    "h2",
    "N1",
    "N2",
    "vocabulary",
    "length",
    "calculated_length",
    "volume",
    "difficulty",
    "effort",
    "time",
    "bugs",
]


def get_python_files(dir: Path) -> Generator[Path, None, None]:
    for entry in dir.iterdir():
        if entry.is_file() and entry.suffix == ".py":
            yield entry
        elif entry.is_dir():
            yield from get_python_files(entry)


def calculate_metrics(files: Sequence[Path]) -> Generator[list[float], None, None]:
    for file in files:
        with open(file, "r", encoding="utf-8") as input_file:
            code = input_file.read()
            raw = radon.metrics.analyze(code)
            mi = radon.metrics.mi_visit(code, True)
            hal = radon.metrics.h_visit(code)
            metrics = [
                str(file),
                dille_version,
                raw.loc,
                raw.lloc,
                raw.sloc,
                raw.comments,
                raw.multi,
                raw.blank,
                raw.single_comments,
                mi,
                hal.total.h1,
                hal.total.h2,
                hal.total.N1,
                hal.total.N2,
                hal.total.vocabulary,
                hal.total.length,
                hal.total.calculated_length,
                hal.total.volume,
                hal.total.difficulty,
                hal.total.effort,
                hal.total.time,
                hal.total.bugs,
            ]
            yield metrics


def calc_metrics(df: pd.DataFrame):
    numeric_df = df.select_dtypes(include="number")
    results = {"mean": numeric_df.mean(), "std": numeric_df.std(), "sum": numeric_df.sum()}
    return results


def save_to_file(df: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    output_path = output_dir.joinpath("complexity.csv")
    if output_path.exists():
        df2 = pd.read_csv(output_path, header=0)
        current_v = df2[df2["version"] == dille_version]
        df2 = df2.drop(current_v.index)
    else:
        df2 = pd.DataFrame(columns=columns)

    df2 = pd.concat([df2, df], ignore_index=True)
    df2.to_csv(output_path, index=False)
    return df2


def get_displayed_metrics(df: pd.DataFrame):
    res1 = calc_metrics(df)
    df2 = df[~df["file"].apply(lambda x: x.endswith("__init__.py"))]
    res2 = calc_metrics(df2)
    displayed = {
        "loc": res1["sum"]["loc"],
        "sloc": res1["sum"]["sloc"],
        "mi": res2["mean"]["mi"],
        "mi_std": res2["std"]["mi"],
    }
    return displayed


def plot_complexity_over_time(df: pd.DataFrame, output_dir: Path):
    # 1. Parse versions into a sortable and plottable format
    # We create a numeric coordinate: Major.Minor + (Patch / 10)
    # This keeps patches between the integer-like spacing of minor versions
    def version_to_coord(v_str):
        parts = [int(p) for p in v_str.split(".")]
        # Fill missing parts (e.g., '0.9' -> [0, 9, 0])
        while len(parts) < 3:
            parts.append(0)
        # Coordinate calculation: 0.9.2 becomes 0.92
        return parts[0] + (parts[1] * 1.0) + (parts[2] * 0.1)

    unique_versions = sorted(df["version"].unique(), key=lambda x: [int(i) for i in x.split(".")])

    version_coords = [version_to_coord(v) for v in unique_versions]

    locs, slocs, mis, mi_stds = [], [], [], []

    for version in unique_versions:
        displayed = get_displayed_metrics(df[df["version"].eq(version)])
        locs.append(displayed["loc"])
        slocs.append(displayed["sloc"])
        mis.append(displayed["mi"])
        mi_stds.append(displayed["mi_std"])

    # Create plotting DataFrame
    plot_df = pd.DataFrame(
        {"coord": version_coords, "label": unique_versions, "loc": locs, "sloc": slocs, "mi": mis, "mi_std": mi_stds}
    )

    fig, ax1 = plt.subplots(figsize=(12, 6))

    # Plot LOC/SLOC on numerical X-axis
    ax1.plot(plot_df["coord"], plot_df["loc"], label="LOC", color="tab:blue", marker="o", markersize=4)
    ax1.plot(plot_df["coord"], plot_df["sloc"], label="SLOC", color="tab:green", marker="o", markersize=4)

    ax1.set_ylabel("LOC / SLOC")
    ax1.set_xlabel("Dille Version")
    ax1.set_ylim(bottom=0, top=max(locs) + 2000)

    # Force the X-ticks to show the actual version strings at the calculated coordinates
    ax1.set_xticks(plot_df["coord"])
    ax1.set_xticklabels(plot_df["label"], rotation=45, ha="right")

    ax2 = ax1.twinx()

    # Plot MI and its std band
    ax2.plot(plot_df["coord"], plot_df["mi"], label="Maintainability Index", color="tab:red", linewidth=2)
    ax2.fill_between(
        plot_df["coord"],
        plot_df["mi"] - plot_df["mi_std"],
        plot_df["mi"] + plot_df["mi_std"],
        color="tab:red",
        alpha=0.15,
    )

    ax2.set_ylabel("Maintainability Index (MI)")
    ax2.set_ylim(bottom=0, top=100)
    ax2.tick_params(axis="y", labelcolor="tab:red")

    plt.title("Code Metrics: Growth and Maintainability")
    ax1.grid(True, which="both", linestyle="--", alpha=0.5)

    # Combine legends
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

    plt.tight_layout()
    fig_path = output_dir.joinpath("complexity_over_time.pdf")
    plt.savefig(fig_path)


def update_readme_buttons(df: pd.DataFrame, readme_path: Path):
    updated = get_displayed_metrics(df)
    print(f"{updated=}")
    with open(readme_path, "r+", encoding="utf-8") as readme_file:
        readme = readme_file.read()
        new_loc = int(updated["loc"])
        new_sloc = int(updated["sloc"])
        new_mi = round(updated["mi"], 1)
        new_mi_std = round(updated["mi_std"], 1)
        new_mi_grade = "A" if new_mi > 20 else "B" if new_mi > 10 else "C"
        new_color = "44cc11" if new_mi > 20 else "dfb317" if new_mi > 10 else "e05d44"
        new_readme = re.sub(r"(?<=Project_size-)(\d+)_LOC,_(\d+)_SLOC", f"{new_loc}_LOC,_{new_sloc}_SLOC", readme)
        new_readme = re.sub(
            r"(?<=Maintainability-)([A-F])_\(([\d.]+)_±_([\d.]+)\)-[0-9a-fA-F]{6}",
            f"{new_mi_grade}_({new_mi}_±_{new_mi_std})-{new_color}",
            new_readme,
        )
        readme_file.seek(0)
        readme_file.write(new_readme)


def calculate_complexity(project_root: Path, output_dir: Path, readme_path: Path):
    py_files = get_python_files(project_root)
    metrics = calculate_metrics(py_files)
    new_df = pd.DataFrame(metrics, columns=columns)
    df2 = save_to_file(new_df, output_dir)
    plot_complexity_over_time(df2, output_dir)
    update_readme_buttons(new_df, readme_path)


if __name__ == "__main__":
    root_path = Path("./dille")
    output_dir = Path("./scripts/project_complexity")
    readme_path = Path("./README.md")
    calculate_complexity(root_path, output_dir, readme_path)
