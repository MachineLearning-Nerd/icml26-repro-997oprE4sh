#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contract", type=Path, default=Path("repro/configs/source_contract.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    contract_path = args.contract if args.contract.is_absolute() else ROOT / args.contract
    contract = json.loads(contract_path.read_text())
    archive = ROOT / contract["source_tar"]
    archive_bytes = archive.read_bytes()
    with tarfile.open(archive, "r:*") as handle:
        member = handle.extractfile(contract["primary_tex_member"])
        if member is None:
            raise RuntimeError("primary TeX member missing")
        tex_bytes = member.read()
        archive_members = len(handle.getnames())
    local_tex = ROOT / contract["primary_tex_path"]
    local_pdf = ROOT / contract["primary_pdf_path"]
    tex = tex_bytes.decode("utf-8")
    anchors = {anchor: tex.count(anchor) for anchor in contract["required_anchors"]}
    result = {
        "arxiv_id": contract["arxiv_id"],
        "source_tar": contract["source_tar"],
        "source_tar_bytes": len(archive_bytes),
        "source_archive_members": archive_members,
        "source_tar_sha256": digest(archive_bytes),
        "source_tar_hash_verified": digest(archive_bytes) == contract["source_tar_sha256"],
        "primary_tex_sha256": digest(tex_bytes),
        "primary_tex_hash_verified": digest(tex_bytes) == contract["primary_tex_sha256"],
        "primary_tex_path": contract["primary_tex_path"],
        "primary_tex_file_sha256": digest(local_tex.read_bytes()),
        "primary_tex_file_hash_verified": digest(local_tex.read_bytes()) == contract["primary_tex_sha256"],
        "primary_pdf_path": contract["primary_pdf_path"],
        "primary_pdf_bytes": local_pdf.stat().st_size,
        "primary_pdf_sha256": digest(local_pdf.read_bytes()),
        "primary_pdf_hash_verified": digest(local_pdf.read_bytes()) == contract["primary_pdf_sha256"],
        "anchor_counts": anchors,
        "all_anchors_present": all(value >= 1 for value in anchors.values()),
    }
    if not all((
        result["source_tar_hash_verified"],
        result["primary_tex_hash_verified"],
        result["primary_tex_file_hash_verified"],
        result["primary_pdf_hash_verified"],
        result["all_anchors_present"],
    )):
        raise RuntimeError(json.dumps(result, sort_keys=True))
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
