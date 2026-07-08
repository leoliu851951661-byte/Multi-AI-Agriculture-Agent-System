"""Delete the run logs in logs/ (MCP call logs, agent traces, server logs).

Removes every *.jsonl and *.log file in the project's logs/ directory so a fresh
run starts clean. Keeps the logs/ directory itself and any .gitkeep. Only touches
this project's logs/ (resolved relative to this file), never anything else.

Run:
    python clean_logs.py            # delete them
    python clean_logs.py --dry-run  # just show what WOULD be deleted
"""
from __future__ import annotations

import pathlib
import sys

LOG_DIR = pathlib.Path(__file__).resolve().parent / "logs"
PATTERNS = ("*.jsonl", "*.log")


def clean(dry_run: bool = False) -> int:
    """Delete matching log files in LOG_DIR.

    Args:
        dry_run: If True, list the files but delete nothing.

    Returns:
        The number of files deleted (or that would be deleted in a dry run).
    """
    if not LOG_DIR.is_dir():
        print(f"No logs/ directory at {LOG_DIR} — nothing to clean.")
        return 0

    files = sorted({f for pat in PATTERNS for f in LOG_DIR.glob(pat) if f.is_file()})
    if not files:
        print(f"logs/ is already clean ({LOG_DIR}).")
        return 0

    freed = 0
    for f in files:
        size = f.stat().st_size
        freed += size
        if dry_run:
            print(f"  would delete {f.name} ({size} bytes)")
        else:
            f.unlink()
            print(f"  deleted {f.name} ({size} bytes)")

    verb = "would free" if dry_run else "freed"
    print(f"{'[dry-run] ' if dry_run else ''}{len(files)} file(s), {verb} {freed} bytes.")
    return len(files)


def main() -> None:
    """CLI entry point: honor --dry-run, otherwise delete."""
    dry_run = "--dry-run" in sys.argv[1:] or "-n" in sys.argv[1:]
    clean(dry_run=dry_run)


if __name__ == "__main__":
    main()
