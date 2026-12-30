"""Evaluate all product series in the configured stores and generate a report."""

import importlib

importlib.import_module("99_bootstrap")

from evaluation.backtesting import run_evaluation


def main():
    """Run evaluation and write the self-contained HTML report."""
    return run_evaluation()


if __name__ == "__main__":
    main()

StartProcess = "D:\supply_chain\07_results\evaluation_report.html"