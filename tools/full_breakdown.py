"""Print aggregate Full-323K or held-out replay diagnostics without per-motion identifiers."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mimicplayground.full_breakdown import breakdown, paired_heldout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, help="Compare two held-out replays on common successes")
    args = parser.parse_args()
    result = (
        paired_heldout(args.store, args.baseline, args.replay)
        if args.baseline
        else breakdown(args.store, args.replay)
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
