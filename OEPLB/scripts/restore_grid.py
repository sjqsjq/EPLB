"""Rebuild selected benchmark JSONLs byte-for-byte without downloading data."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1] / "benchmarks"
HASHES = json.loads((ROOT / "grid_sha256.json").read_text(encoding="utf-8"))


def variant(target):
    """Return the original prompt file, ID prefix, output length and EOS mode."""
    if target.parent.name == "bookcorpus_grid":
        length, output = target.stem.split("_")
        source = target.with_name(f"{length}_short.jsonl")
        return source, f"{length}in_{output}out", {"medium": 256, "long": 1024}[output], False
    length, output = target.stem.split("_O")
    # These 512 prompts differ from the 1,024-request L4096_O1 grid.
    short_grid = target.parent.name == "comprehensive_grid" and target.stem == "L4096_O1024"
    source = target.with_name(f"{length}_O{256 if short_grid else 1}.jsonl")
    return source, target.stem, int(output), True


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as inp:
        for chunk in iter(lambda: inp.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def restore(path):
    """Create a missing, known variant atomically. Never replace user data."""
    path = Path(path)
    target = path.parent.resolve() / path.name
    key = target.relative_to(ROOT).as_posix()
    if key not in HASHES:
        raise ValueError(f"Not a generated grid input: {path}")
    if not target.exists():
        source, prefix, tokens, ignore_eos = variant(target)
        # The original BookCorpus exporter escaped non-ASCII characters.
        escape = target.parent.name == "bookcorpus_grid"
        with TemporaryDirectory(dir=target.parent, prefix=".grid-") as folder:
            temp = Path(folder) / target.name
            with source.open(encoding="utf-8") as inp, temp.open("wb") as out:
                for i, line in enumerate(inp):
                    row = json.loads(line)
                    row.update(id=f"{prefix}_{i}", max_tokens=tokens, ignore_eos=ignore_eos)
                    out.write((json.dumps(row, ensure_ascii=escape) + "\n").encode())
            if digest(temp) != HASHES[key]:
                raise ValueError(f"Rebuilt hash mismatch for {key}. Check {source}")
            try:
                os.link(temp, target)
                return target
            except FileExistsError:
                pass  # Another client may have finished first. Verify below.
    if digest(target) != HASHES[key]:
        raise ValueError(f"Existing file differs from the archive. Left untouched: {path}")
    return target


def ensure_grid(path):
    """Let clients keep using external files, including custom inputs."""
    path = Path(path)
    if path.exists():
        return
    try:
        key = (path.parent.resolve() / path.name).relative_to(ROOT).as_posix()
    except ValueError:
        return
    if key in HASHES:
        restore(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", help="Paths to individual missing variants")
    parser.add_argument("--all", action="store_true", help="Restore and verify the full grid")
    args = parser.parse_args()
    if bool(args.paths) == args.all:
        parser.error("Provide one or more paths or --all")
    paths = [ROOT / key for key in HASHES] if args.all else args.paths
    for path in paths:
        print("Verified", restore(path))


if __name__ == "__main__":
    main()
