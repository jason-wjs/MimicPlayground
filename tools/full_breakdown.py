"""Print aggregate Full-323K or held-out replay diagnostics without per-motion identifiers."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mimicplayground.full_breakdown import breakdown


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("--store", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(breakdown(args.store, args.replay), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
