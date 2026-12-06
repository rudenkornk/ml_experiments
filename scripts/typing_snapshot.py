#!/usr/bin/env python3

"""Prepare a source-only Python environment for type checking."""

import os
import re
from pathlib import Path


def main() -> None:
    """Copy Python sources and typing metadata without Nix runtime references."""
    output = Path(os.environ["out"])  # noqa: SIM112
    paths = dict.fromkeys(os.environ["PYTHONPATH"].split(os.pathsep))
    store_reference = re.compile(rb"/nix/store/[0-9abcdfghijklmnpqrsvwxyz]{32}-")

    for index, path in enumerate(paths):
        root = Path(path)
        for file in sorted(root.rglob("*")):
            if file.is_file() and (file.suffix in (".py", ".pyi") or file.name == "py.typed"):
                target = output / f"{index:03}" / file.relative_to(root)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(store_reference.sub(b"/nix/store/" + b"e" * 32 + b"-", file.read_bytes()))


if __name__ == "__main__":
    main()
