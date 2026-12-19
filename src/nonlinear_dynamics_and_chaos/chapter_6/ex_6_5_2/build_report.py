import contextlib
import io
import subprocess
import matplotlib

from pathlib import Path

from nonlinear_dynamics_and_chaos.chapter_6.ex_6_5_2 import solution as sol
from nonlinear_dynamics_and_chaos.utils import analyze_system

matplotlib.use("Agg")

SOURCE_DIR = Path(__file__).resolve().parent
PROBLEM = "example_" + SOURCE_DIR.name.removeprefix("ex_").replace("_", ".")  # ex_6_5_2 -> example_6.5.2
BUILD_DIR = SOURCE_DIR / "build"  # LaTeX intermediates
OUTPUT = SOURCE_DIR.parents[3] / "reports" / SOURCE_DIR.parent.name / f"{PROBLEM}.pdf"  # e.g. reports/chapter_6/6.1.1.pdf

def main():
    BUILD_DIR.mkdir(exist_ok=True)

    with contextlib.redirect_stdout(io.StringIO()):
        results = analyze_system(
            sol.SYSTEM,
            xlim=sol.X_RANGE,
            ylim=sol.Y_RANGE,
            verbose=False,
            plot=True,
            n_traj=sol.N_TRAJ,
            T=sol.T,
            title=sol.TITLE,
        )

    fig = results.ax.figure
    fig.set_size_inches(6, 5.25)
    fig.savefig(BUILD_DIR / "figure.pdf", bbox_inches="tight")

    subprocess.run(
        [
            "pdflatex",
            "-interaction=nonstopmode",
            "-halt-on-error",
            "-output-directory",
            str(BUILD_DIR),
            "report.tex"
        ],
        cwd=SOURCE_DIR, check=True, stdout=subprocess.DEVNULL,
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    (BUILD_DIR / "report.pdf").replace(OUTPUT)
    print(f"Wrote {OUTPUT}")

if __name__ == "__main__":
    main()
