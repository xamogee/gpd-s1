from pathlib import Path
import hashlib
from collections import defaultdict


def main():
    groups = defaultdict(list)
    for root in (Path("dataset"), Path("data/external")):
        for p in root.rglob("*"):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and p.is_file():
                groups[hashlib.sha256(p.read_bytes()).hexdigest()].append(str(p))
    for digest, paths in groups.items():
        if len(paths) > 1:
            print(digest[:12], *paths, sep="\n  ")


if __name__ == "__main__":
    main()
