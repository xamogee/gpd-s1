"""Copy a verified external YOLO class to game_piece (class zero)."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-id",
        type=int,
        required=True,
        help="Target class ID from the external dataset's class map",
    )
    parser.add_argument(
        "--source", type=Path, default=Path("data/external/candidate_a/labels")
    )
    parser.add_argument(
        "--dest", type=Path, default=Path("data/staging/candidate_a/labels")
    )
    args = parser.parse_args()
    if args.source_id < 0:
        parser.error("Class ID must be nonnegative")
    src, dest = args.source.resolve(), args.dest.resolve()
    if src == dest or src in dest.parents or dest in src.parents:
        parser.error("Choose separate source and staging directories")
    labels = sorted(src.rglob("*.txt"))
    if not labels:
        parser.error(f"No YOLO labels found in {src}")

    remapped = {}
    for label in labels:
        output = []
        for number, row in enumerate(label.read_text().splitlines(), start=1):
            parts = row.split()
            if not parts:
                continue
            if len(parts) != 5:
                raise ValueError(
                    f"Expected five YOLO detection fields: {label}:{number}"
                )
            if int(parts[0]) == args.source_id:
                output.append("0 " + " ".join(parts[1:]) + "\n")
        remapped[label.relative_to(src)] = "".join(output)

    for name, contents in remapped.items():
        path = dest / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents)
    print(f"Wrote {len(remapped)} label files under {dest}")


if __name__ == "__main__":
    main()
