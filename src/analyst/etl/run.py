"""Run the whole pipeline: extract -> clean -> load + quality checks.

    python -m analyst.etl.run
"""
import sys
import time

from analyst.etl.clean import clean
from analyst.etl.extract import extract
from analyst.etl.load import load, summary


def main() -> int:
    t0 = time.time()
    raw = extract()
    print(f"Extracted {len(raw):,} raw rows")
    result = clean(raw)
    print(f"Cleaned: {len(result.sales):,} sales lines, {len(result.returns):,} return lines")
    report = load(result)
    print(summary(report))
    print(f"Done in {time.time() - t0:.0f}s")
    return 0 if report["all_checks_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
