"""Copy handwritten-only solutions into reports/ as they are

For every problem folder with a handwritten scan (solution.pdf) but no
build_report.py, copy the scan to reports/<chapter>/<problem>.pdf. Problems
with a build_report.py make their own report and are skipped.

Run from anywhere with: poetry run python -m nonlinear_dynamics_and_chaos.copy_handwritten_reports
"""

import shutil
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
REPORTS_DIR = PACKAGE_DIR.parents[1] / "reports"

def report_name(folder):
    """problem_5_2_2 -> 5.2.2, ex_6_5_2 -> example_6.5.2"""
    name = folder.name
    if name.startswith("ex_"):
        return "example_" + name.removeprefix("ex_").replace("_", ".")
    return name.removeprefix("problem_").replace("_", ".")

def main():
    for folder in sorted(PACKAGE_DIR.glob("chapter_*/*/")):
        scan = folder / "solution.pdf"
        if not scan.is_file() or (folder / "build_report.py").is_file():
            continue

        out = REPORTS_DIR / folder.parent.name / f"{report_name(folder)}.pdf"
        rel = out.relative_to(REPORTS_DIR.parent)
        if out.is_file() and out.read_bytes() == scan.read_bytes():
            print(f"Up to date  {rel}")
            continue

        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(scan, out)
        print(f"Copied      {rel}")

if __name__ == "__main__":
    main()
