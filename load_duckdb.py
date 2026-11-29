"""
Load the Transfermarkt CSVs (Kaggle: davidcariboo/player-scores) into one DuckDB file.

Usage (from the project folder, with .venv activated):
    python load_duckdb.py
    python load_duckdb.py --raw data/raw --db data/football.duckdb

Paths can also come from environment variables RAW_DIR and DUCKDB_PATH,
so the same script works locally and later inside Docker on GCP.
"""
import argparse
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import duckdb


def parse_args():
    p = argparse.ArgumentParser(description="Load Transfermarkt CSVs into DuckDB")
    p.add_argument("--raw", default=os.getenv("RAW_DIR", "data/raw"),
                   help="folder that contains the CSV files")
    p.add_argument("--db", default=os.getenv("DUCKDB_PATH", "data/football.duckdb"),
                   help="output DuckDB file")
    return p.parse_args()


def main():
    args = parse_args()
    raw_dir = Path(args.raw)
    db_path = Path(args.db)

    csv_files = sorted(raw_dir.glob("*.csv"))
    if not csv_files:
        sys.exit(f"No CSV files found in {raw_dir.resolve()}")

    # Rebuild from scratch every time, so the result is always reproducible.
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    con = duckdb.connect(str(db_path))
    start = time.time()

    # 1. One table per CSV, table name = file name (players.csv -> players).
    print(f"Loading {len(csv_files)} CSV files from {raw_dir} ...")
    for csv in csv_files:
        table = csv.stem.lower()
        path = csv.as_posix().replace("'", "''")
        con.execute(
            f"CREATE TABLE {table} AS "
            f"SELECT * FROM read_csv_auto('{path}', header=true, sample_size=-1)"
        )
        rows = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        print(f"  {table:<20} {rows:>12,} rows")

    # 2. Metadata: where the data came from and when. Used later for the
    #    front-end "data coverage" note and the dataset citation in the report.
    downloaded_file = raw_dir / "DOWNLOADED_AT"
    downloaded_at = downloaded_file.read_text().strip() if downloaded_file.exists() else "unknown"
    con.execute("CREATE TABLE data_meta (key VARCHAR, value VARCHAR)")
    con.executemany("INSERT INTO data_meta VALUES (?, ?)", [
        ("source", "Transfermarkt via Kaggle dataset davidcariboo/player-scores"),
        ("downloaded_at", downloaded_at),
        ("loaded_at", datetime.now(timezone.utc).isoformat(timespec="seconds")),
    ])

    # 3. Schema summary: every table, its columns and types.
    #    This file will be pasted into the text-to-SQL prompt later.
    schema_path = db_path.parent / "schema.md"
    lines = ["# Database schema", ""]
    tables = [r[0] for r in con.execute("SHOW TABLES").fetchall()]
    for table in tables:
        lines.append(f"## {table}")
        for col_name, col_type, *_ in con.execute(f"DESCRIBE {table}").fetchall():
            lines.append(f"- {col_name}: {col_type}")
        lines.append("")
    schema_path.write_text("\n".join(lines), encoding="utf-8")

    con.close()
    size_mb = db_path.stat().st_size / 1e6
    print(f"\nDone in {time.time() - start:.1f}s")
    print(f"Database: {db_path} ({size_mb:.0f} MB)")
    print(f"Schema:   {schema_path}")


if __name__ == "__main__":
    main()
