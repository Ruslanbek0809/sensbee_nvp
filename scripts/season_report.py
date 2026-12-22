#!/usr/bin/env python3
# Rebuild the joint exploratory report from explicit saved jobs only.
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmark.seasons import build  # noqa: E402


# The dedicated route accepts no canonical, selection or family switches.
def main() -> None:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--peer-snapshot", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(build(args.snapshot, args.peer_snapshot, args.runs, args.out))


if __name__ == "__main__":
    main()
