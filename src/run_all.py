"""One command for everything: python -m src.run_all"""
import subprocess
import sys

from . import cv, eda, predict
from .data import ROOT


def main():
    print("== EDA ==")
    eda.main()
    print("\n== Rolling-origin CV ==")
    cv.main()
    print("\n== Final fit and predictions ==")
    predict.main()
    print("\n== Spotter scorer ==", flush=True)
    subprocess.run([sys.executable, "score.py", "--predictions", "validation_predictions.csv",
                    "--december-predictions", "data/december_chart_inputs.csv"], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
