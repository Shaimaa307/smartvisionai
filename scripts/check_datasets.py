#!/usr/bin/env python3
"""
Standalone CLI to check what datasets are currently available under
datasets/, without needing to boot the full backend.

Usage:
    python scripts/check_datasets.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ai_engine.detection.dataset_locator import DatasetLocator, DatasetType  # noqa: E402


def main() -> int:
    locator = DatasetLocator()
    locator.ensure_directories_exist()
    result = locator.scan()

    if result.is_empty:
        print(locator.describe_missing())
        return 1

    print(f"Found {len(result.entries)} dataset asset(s):\n")
    for dataset_type in DatasetType:
        entries = result.by_type(dataset_type)
        if not entries:
            continue
        print(f"[{dataset_type.value}] ({len(entries)})")
        for entry in entries:
            print(f"  - {entry.name}  ->  {entry.path}")
        print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
