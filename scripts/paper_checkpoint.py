"""Transfer the latest paper account without its replaceable market data."""

import argparse
import base64
import gzip
import os
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path


MAX_SECRET_BYTES = 48 * 1024
MAX_DB_BYTES = 16 * 1024 * 1024
ACCOUNT_TABLES = {
    "live_database", "paper_state", "paper_positions", "paper_trades",
    "equity_curve", "model_runs", "scores", "candles", "quotes",
}


def read_only(path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def validate_account(connection):
    if connection.execute("PRAGMA quick_check").fetchone() != ("ok",):
        raise ValueError("SQLite integrity check failed")
    tables = {name for (name,) in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if not ACCOUNT_TABLES.issubset(tables) or "history_periods" in tables:
        raise ValueError("Expected a live paper-account database")
    if not connection.execute("SELECT 1 FROM paper_state WHERE id=1").fetchone():
        raise ValueError("Checkpoint has no paper account")
    if not connection.execute("SELECT 1 FROM model_runs LIMIT 1").fetchone():
        raise ValueError("Checkpoint has no processed bars")


def export_account(source):
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory) / "checkpoint.sqlite3"
        with closing(read_only(source)) as original, closing(sqlite3.connect(checkpoint)) as copy:
            validate_account(original)
            original.backup(copy)
            copy.execute("PRAGMA journal_mode=DELETE")
            with copy:
                copy.execute("DELETE FROM candles")
                copy.execute("DELETE FROM quotes")
            copy.execute("VACUUM")
        encoded = base64.b64encode(gzip.compress(checkpoint.read_bytes()))
    if len(encoded) > MAX_SECRET_BYTES:
        raise ValueError("Checkpoint exceeds GitHub's 48 KiB secret limit")
    sys.stdout.buffer.write(encoded)


def restore_account(destination):
    if destination.exists():
        raise ValueError("Destination already exists")
    payload = os.environ.get("PAPER_CHECKPOINT_B64", "")
    if not payload or len(payload) > MAX_SECRET_BYTES:
        raise ValueError("Set PAPER_CHECKPOINT_B64 to a valid exported checkpoint")
    destination.parent.mkdir(parents=True, exist_ok=True)
    compressed = base64.b64decode(payload, validate=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
        checkpoint = Path(directory) / "checkpoint.sqlite3"
        with tempfile.TemporaryFile() as source:
            source.write(compressed)
            source.seek(0)
            with gzip.GzipFile(fileobj=source) as packed:
                database = packed.read(MAX_DB_BYTES + 1)
        if len(database) > MAX_DB_BYTES:
            raise ValueError("Unpacked checkpoint exceeds the allowed size")
        checkpoint.write_bytes(database)
        checkpoint.chmod(0o600)
        with closing(read_only(checkpoint)) as connection:
            validate_account(connection)
        os.link(checkpoint, destination)
    print("Validated and restored the paper account")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("export", "restore"))
    parser.add_argument("database", type=Path)
    args = parser.parse_args()
    try:
        operation = export_account if args.operation == "export" else restore_account
        operation(args.database)
    except (OSError, ValueError, sqlite3.Error, EOFError) as error:
        raise SystemExit(f"Paper checkpoint transfer failed: {error}") from error


if __name__ == "__main__":
    main()
