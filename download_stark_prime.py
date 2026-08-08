"""Download a processed STaRK benchmark dataset from Hugging Face."""

from __future__ import annotations

import argparse
import pathlib
import shutil
import urllib.request
import zipfile


BASE = "https://huggingface.co/datasets/snap-stanford/stark/resolve/main"
FILE_TEMPLATES = [
    "qa/{dataset}/stark_qa/stark_qa.csv",
    "qa/{dataset}/split/train.index",
    "qa/{dataset}/split/val.index",
    "qa/{dataset}/split/test.index",
    "qa/{dataset}/split/test-0.1.index",
    "skb/{dataset}/processed.zip",
]


def download(url: str, path: pathlib.Path) -> None:
    if path.exists() and path.stat().st_size:
        print(f"exists: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".partial")
    print(f"download: {url}")
    with urllib.request.urlopen(url) as response, temp.open("wb") as out:
        shutil.copyfileobj(response, out)
    temp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("prime", "amazon", "mag"), default="prime")
    parser.add_argument("--root", type=pathlib.Path)
    args = parser.parse_args()
    root = args.root or pathlib.Path(f"data/stark-{args.dataset}")
    for template in FILE_TEMPLATES:
        remote = template.format(dataset=args.dataset)
        local = root / remote.replace(f"qa/{args.dataset}/", "qa/").replace(
            f"skb/{args.dataset}/", "skb/"
        )
        download(f"{BASE}/{remote}", local)

    archive = root / "skb/processed.zip"
    processed = root / "skb/processed"
    if not (processed / "node_info.pkl").exists():
        print(f"extract: {archive}")
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(root / "skb")


if __name__ == "__main__":
    main()
