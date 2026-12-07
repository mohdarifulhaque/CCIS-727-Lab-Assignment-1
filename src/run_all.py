"""
run_all.py - runs the complete pipeline in order (from the repository root):
    python src/run_all.py
"""

import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
STEPS = ["prepare_image.py", "opencv_operations.py", "manual_calculations.py",
         "verify_matrices.py", "generate_report.py"]


def run(script, extra_args=()):
    """Run one pipeline step with the same Python interpreter; stop on error."""
    print(f"\n=== {script} ===")
    subprocess.run([sys.executable, str(SRC / script), *extra_args],
                   cwd=SRC.parent, check=True)


def main():
    for step in STEPS:
        run(step)
    print("\nPipeline finished. Open README.md for the report.")


if __name__ == "__main__":
    main()
