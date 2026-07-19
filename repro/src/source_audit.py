#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from pathlib import Path


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contract", type=Path, default=Path("repro/configs/source_contract.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    contract = json.loads(args.contract.read_text())
    archive = Path(contract["source_tar"])
    archive_bytes = archive.read_bytes()
    with tarfile.open(archive, "r:*") as handle:
        member = handle.extractfile(contract["primary_tex_member"])
        if member is None:
            raise RuntimeError("primary TeX member missing")
        tex_bytes = member.read()
    tex = tex_bytes.decode("utf-8")
    anchors = {anchor: tex.count(anchor) for anchor in contract["required_anchors"]}
    result = {
        "arxiv_id": contract["arxiv_id"],
        "source_tar_sha256": digest(archive_bytes),
        "source_tar_hash_verified": digest(archive_bytes) == contract["source_tar_sha256"],
        "primary_tex_sha256": digest(tex_bytes),
        "primary_tex_hash_verified": digest(tex_bytes) == contract["primary_tex_sha256"],
        "anchor_counts": anchors,
        "all_anchors_present": all(value >= 1 for value in anchors.values()),
    }
    if not all((result["source_tar_hash_verified"], result["primary_tex_hash_verified"], result["all_anchors_present"])):
        raise RuntimeError(json.dumps(result, sort_keys=True))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
