"""
Fast parquet schema scanner using pyarrow metadata (no full dataframe loading).
Scans practice_data/ and game_data/ recursively for *.parquet and *.snappy.parquet files.
"""
from pathlib import Path
import pyarrow.parquet as pq
from collections import Counter
import time
from datetime import timedelta

ID_CANDIDATES = [
    "college_gsis_id", "gsis_id", "player_id", "playerid", "nfl_id",
    "player_name", "name", "display_name"
]

def scan_one(path: Path) -> dict:
    """Scan a single parquet file using metadata only (fast, no data loading)."""
    try:
        parquet_file = pq.ParquetFile(path)
        schema = parquet_file.schema_arrow
        metadata = parquet_file.metadata
        
        # Get column names from schema
        cols = [schema.field(i).name for i in range(len(schema))]
        
        # Get row count from metadata (fast)
        num_rows = metadata.num_rows
        
        # Check for ID columns
        id_hits = [c for c in cols if c.lower() in set(x.lower() for x in ID_CANDIDATES)]
        heur_ids = [c for c in cols if ("id" in c.lower() or "gsis" in c.lower())]
        
        return {
            "file": str(path),
            "rows": num_rows,
            "cols": len(cols),
            "id_hits": id_hits,
            "heuristic_ids": heur_ids[:15],
            "sample_columns": cols[:40],
            "all_columns": cols,  # Store all columns for frequency analysis
            "error": None
        }
    except Exception as e:
        return {
            "file": str(path),
            "rows": 0,
            "cols": 0,
            "id_hits": [],
            "heuristic_ids": [],
            "sample_columns": [],
            "all_columns": [],
            "error": repr(e)
        }

def main():
    """Main scanning function with progress logging."""
    print("🔍 Starting parquet schema scan...")
    print("=" * 60)
    
    start_time = time.time()
    
    # Find all parquet files recursively
    roots = [Path("practice_data"), Path("game_data")]
    files = []
    for r in roots:
        if r.exists():
            # Recursive search for both .parquet and .snappy.parquet
            files.extend(sorted(r.rglob("*.parquet")))
            files.extend(sorted(r.rglob("*.snappy.parquet")))
    
    # Remove duplicates (in case a file matches both patterns)
    files = sorted(set(files))
    
    print(f"📁 Found {len(files)} parquet file(s) to scan\n")
    
    # Scan files with progress logging
    results = []
    column_frequency = Counter()
    
    for i, f in enumerate(files, 1):
        print(f"[{i}/{len(files)}] Scanning: {f}")
        result = scan_one(f)
        results.append(result)
        
        # Track column frequency (only for successful scans)
        if result["error"] is None:
            column_frequency.update(result["all_columns"])
        
        elapsed = time.time() - start_time
        print(f"    ✓ {result['rows']:,} rows, {result['cols']} cols (elapsed: {timedelta(seconds=int(elapsed))})")
        if result["error"]:
            print(f"    ⚠ ERROR: {result['error']}")
        print()
    
    # Ensure outputs directory exists
    out_path = Path("outputs")
    out_path.mkdir(exist_ok=True)
    
    # Write markdown report
    md_path = out_path / "parquet_schema_report.md"
    lines = ["# Parquet Schema Report\n"]
    lines.append(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    lines.append(f"Total files scanned: {len(files)}\n")
    lines.append("---\n")
    
    for item in results:
        lines.append(f"## {item['file']}")
        if item["error"]:
            lines.append(f"- **ERROR:** {item['error']}\n")
            continue
        lines.append(f"- rows: **{item['rows']:,}**  | cols: **{item['cols']}**")
        lines.append(f"- id hits: `{item['id_hits']}`")
        lines.append(f"- heuristic ids: `{item['heuristic_ids']}`")
        lines.append(f"- first columns: `{item['sample_columns']}`\n")
    
    md_path.write_text("\n".join(lines))
    
    # Write column frequency CSV
    csv_path = out_path / "parquet_column_frequency.csv"
    csv_lines = ["column_name,frequency\n"]
    for col_name, freq in column_frequency.most_common():
        csv_lines.append(f"{col_name},{freq}\n")
    csv_path.write_text("".join(csv_lines))
    
    # Final summary
    total_time = time.time() - start_time
    print("=" * 60)
    print(f"✅ Scan complete in {timedelta(seconds=int(total_time))}")
    print(f"📄 Markdown report: {md_path.absolute()}")
    print(f"📊 Column frequency: {csv_path.absolute()}")
    print(f"📈 Total columns found: {len(column_frequency)} unique column names")

if __name__ == "__main__":
    main()
