"""Download a version-pinned detector and verify every file before use."""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

from bkk_cctv.config import file_hash
from bkk_cctv.storage import read_json


def main():
    root = Path(__file__).resolve().parents[1]
    sources = read_json(root / "model_sources.json")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=list(sources), default="yolo26x")
    args = parser.parse_args()
    for source in sources[args.model]["files"]:
        path = root / source["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            temporary = path.with_suffix(path.suffix + ".part")
            urllib.request.urlretrieve(source["url"], temporary)
            if file_hash(temporary) != source["sha256"]:
                raise ValueError(f"Download checksum mismatch: {temporary}")
            temporary.replace(path)
        if file_hash(path) != source["sha256"]:
            raise ValueError(f"Existing model file changed; no overwrite: {path}")
        print(f"Verified {path}")


if __name__ == "__main__":
    main()
