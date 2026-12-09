from pathlib import Path
from collections import Counter
import csv


def main():
    counts = Counter()
    for manifest in Path("data/field_raw").rglob("manifest.csv"):
        with manifest.open(newline="") as f:
            for row in csv.DictReader(f):
                counts[(row["session"], row["condition"])] += 1
    for (session, condition), count in sorted(counts.items()):
        print(session, condition, count, sep="\t")
    print("Total captures:", sum(counts.values()))


if __name__ == "__main__":
    main()
