"""Generate the surface station JSON file for the Tangshan fault example."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

_STATIONS = (
    ("recv0_x_y_z", 1219.1, 19400.6, 0.0),
    ("recv1_x_y_z", 2119.1, 19400.6, 0.0),
)


def build_stations() -> dict:
    return {
        "coordinate_type": "physical",
        "stations": [
            {"name": name, "x": x, "y": y, "z": z}
            for name, x, y, z in _STATIONS
        ],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default=str(Path(__file__).resolve().parents[1] / "station_tangshan.json"),
        help="output station JSON path",
    )
    args = parser.parse_args(argv)
    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(build_stations(), fh, indent=2)
        fh.write("\n")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
