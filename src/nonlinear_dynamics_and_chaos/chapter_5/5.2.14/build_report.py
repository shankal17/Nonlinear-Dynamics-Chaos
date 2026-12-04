"""Builds reports/5.2.14.pdf from the solution script's own results and plot

Run from anywhere with: poetry run python src/nonlinear_dynamics_and_chaos/chapter_5/5.2.14/build_report.py
"""

import subprocess
from pathlib import Path

import matplotlib
import numpy as np

import solution as sol

matplotlib.use("Agg")  # write files without opening a window

SOURCE_DIR = Path(__file__).resolve().parent
PROBLEM = SOURCE_DIR.name
BUILD_DIR = SOURCE_DIR / "build"  # LaTeX intermediates
OUTPUT = SOURCE_DIR.parents[3] / "reports" / f"{PROBLEM}.pdf"


def latex_int(n):
    return f"{n:,}".replace(",", "{,}")


def main():
    BUILD_DIR.mkdir(exist_ok=True)

    rng = np.random.default_rng(sol.SEED)
    relative_counts, num_samples, traces, dets = sol.run_adaptive(
        rng, sol.TARGET_HALF_WIDTH, sol.BATCH_SIZE, sol.MAX_SAMPLES
    )
    print(sol.summarize(relative_counts, num_samples))

    rows = "\n".join(
        rf"{sol.format_label(name)} & ${p:.4f} \pm {sol.half_width(p, num_samples):.4f}$ \\"
        for name, p in relative_counts.items()
    )

    # Numbers quoted in the report, so the text can't drift from the script
    (BUILD_DIR / "values.tex").write_text("\n".join([
        rf"\newcommand{{\numsamples}}{{{latex_int(num_samples)}}}",
        rf"\newcommand{{\batchsize}}{{{latex_int(sol.BATCH_SIZE)}}}",
        rf"\newcommand{{\plotpoints}}{{{latex_int(sol.PLOT_POINTS)}}}",
        rf"\newcommand{{\targetwidth}}{{{sol.TARGET_HALF_WIDTH}}}",
        rf"\newcommand{{\seed}}{{{sol.SEED}}}",
        rf"\newcommand{{\resultrows}}{{{rows}}}",
    ]) + "\n")

    fig, ax = sol.plot_fixed_points(traces[:sol.PLOT_POINTS], dets[:sol.PLOT_POINTS])
    fig.set_size_inches(6, 4.8)
    ax.collections[0].set_rasterized(True)  # keeps the file small; text and axes stay vector
    fig.savefig(BUILD_DIR / "figure.pdf", dpi=300, bbox_inches="tight")

    subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
         "-output-directory", str(BUILD_DIR), "report.tex"],
        cwd=SOURCE_DIR, check=True, stdout=subprocess.DEVNULL,
    )
    OUTPUT.parent.mkdir(exist_ok=True)
    (BUILD_DIR / "report.pdf").replace(OUTPUT)
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
