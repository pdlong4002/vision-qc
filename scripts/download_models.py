"""Download the shared ONNX models from Hugging Face into models/ (checks SHA-256).

    python scripts/download_models.py                  # backbone (99 MB) + zero-shot WinCLIP (470 MB)
    python scripts/download_models.py --skip-zeroshot  # PatchCore only

Files already present with the right checksum are skipped. Source:
https://huggingface.co/Fushi21/vision-qc-models (exported by the Kaggle notebooks in notebooks/).
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

REPO = "https://huggingface.co/Fushi21/vision-qc-models/resolve/main/"
FILES = {  # path under models/ -> sha256
    "backbone/wide_resnet50_l23.onnx": "3d37fdeb530ca539cd2da0b6674fbd9455ca90efd4a3f528449d404ab1093864",
    "zeroshot/winclip_tokens.onnx": "46ce03ca32dc59ef7a02595c0dd8073466c2286711fe529b73cce6ba74df420b",
    "zeroshot/winclip_encode.onnx": "2e8f04810a917de96edd51b018d70f42a85b622d6b0e4000bc4505cd04640b71",
    "zeroshot/winclip_text.npy": "9ab7d6fbe6ff903b3a9d871de76fc971480752c3b09c4ebe6986ed0af51b43db",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(rel: str, digest: str, dest: Path) -> None:
    target = dest / rel
    if target.is_file() and sha256(target) == digest:
        print(f"ok        {rel}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix + ".part")  # a broken download never looks finished
    with urllib.request.urlopen(REPO + rel, timeout=60) as resp, part.open("wb") as out:
        total, done, shown = int(resp.headers.get("Content-Length", 0)), 0, -1
        while block := resp.read(1 << 20):
            out.write(block)
            done += len(block)
            pct = done * 100 // total if total else 0
            if pct // 10 != shown:
                shown = pct // 10
                print(f"\r{pct:3d}%      {rel}", end="", flush=True)
    print()
    if sha256(part) != digest:
        part.unlink()
        sys.exit(f"Checksum mismatch for {rel}: deleted, try again")
    part.replace(target)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--skip-zeroshot", action="store_true", help="only the PatchCore backbone")
    ap.add_argument("--dest", type=Path, default=Path(__file__).resolve().parents[1] / "models")
    args = ap.parse_args()
    for rel, digest in FILES.items():
        if args.skip_zeroshot and rel.startswith("zeroshot/"):
            continue
        download(rel, digest, args.dest)
    print(f"Models are in {args.dest}")


if __name__ == "__main__":
    main()
