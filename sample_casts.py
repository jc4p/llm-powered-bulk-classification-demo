#!/usr/bin/env python3
"""
Sample 5,000 random top-level casts from FIDs marked as spam (spam_value=2),
filtered to only include casts made in 2025 with at least 30 characters.
Uses DuckDB for efficient processing of large parquet files.  
"""

import duckdb
import json
from pathlib import Path
import time

def main():
    print("Starting cast sampling process...")
    start_time = time.time()
    
    # Initialize DuckDB with optimized settings for your hardware
    conn = duckdb.connect()
    
    # Configure DuckDB to use available resources
    conn.execute("SET threads TO 30")  # Use 30 cores
    conn.execute("SET memory_limit = '180GB'")  # Leave some RAM for OS
    conn.execute("SET temp_directory = '/tmp'")  # Use local temp storage
    
    print("DuckDB configured with 30 threads and 180GB memory limit")
    
    # Step 1: Load spam FIDs (those with spam_value = 2)
    print("\nLoading spam FIDs from spam_labels.csv...")
    conn.execute("""
        CREATE TEMP TABLE spam_fids AS
        SELECT CAST(fid AS BIGINT) as fid
        FROM read_csv_auto('spam_labels.csv')
        WHERE spam_value = 2
    """)
    
    spam_count = conn.execute("SELECT COUNT(*) FROM spam_fids").fetchone()[0]
    print(f"Found {spam_count:,} FIDs with spam_value = 2")
    
    # Step 2: Query casts.parquet for top-level casts from spam FIDs in 2025
    print("\nQuerying casts.parquet for top-level casts from spam FIDs made in 2025...")
    print("This may take a few minutes for 183M casts...")
    
    # Calculate Farcaster timestamp for Jan 1, 2025 00:00:00 UTC
    # Unix timestamp for Jan 1, 2025: 1735689600
    # Farcaster epoch offset: 1609459200 (Jan 1, 2021)
    # Farcaster timestamp for Jan 1, 2025: 1735689600 - 1609459200 = 126230400
    
    print("Filtering for casts made in 2025 (Farcaster timestamp >= 126230400)")
    print("Also filtering for casts with at least 30 characters")
    print("Excluding casts with embeds or parent URLs")
    
    # First, let's see how many matching casts we have
    conn.execute("""
        CREATE TEMP TABLE eligible_casts AS
        SELECT c.*
        FROM 'casts.parquet' c
        INNER JOIN spam_fids s ON c.Fid = s.fid
        WHERE (c.ParentCastId IS NULL OR c.ParentCastId = '')
          AND c.Timestamp >= 126230400  -- January 1, 2025 in Farcaster epoch
          AND LENGTH(c.Text) >= 30  -- At least 30 characters
          AND (c.Embeds IS NULL OR c.Embeds = '')  -- No embeds
          AND (c.ParentUrl IS NULL OR c.ParentUrl = '')  -- No parent URL
    """)
    
    eligible_count = conn.execute("SELECT COUNT(*) FROM eligible_casts").fetchone()[0]
    print(f"Found {eligible_count:,} top-level casts from spam FIDs made in 2025 with 30+ chars, no embeds/URLs")
    
    if eligible_count == 0:
        print("No eligible casts found! Exiting.")
        return
    
    # Step 3: Random sample 5,000 casts (or all if less than 5,000)
    sample_size = min(5000, eligible_count)
    print(f"\nRandomly sampling {sample_size:,} casts...")
    
    # Use ORDER BY RANDOM() with LIMIT for random sampling
    conn.execute(f"""
        CREATE TEMP TABLE sampled_casts AS
        SELECT * FROM eligible_casts
        ORDER BY RANDOM()
        LIMIT {sample_size}
    """)
    
    final_count = conn.execute("SELECT COUNT(*) FROM sampled_casts").fetchone()[0]
    print(f"Sampled {final_count:,} casts")
    
    # Step 4: Export to JSON
    output_file = "sampled_casts.json"
    print(f"\nExporting to {output_file}...")
    
    # Get all sampled casts as dictionaries
    query_result = conn.execute("""
        SELECT 
            Fid,
            MessageType,
            Timestamp,
            Hash,
            SignatureScheme,
            Signature,
            Signer,
            Text,
            Mentions,
            ParentCastId,
            ParentUrl,
            Embeds,
            TargetHash
        FROM sampled_casts
    """)
    
    # Get column names
    columns = [desc[0] for desc in query_result.description]
    
    # Fetch all results
    result = query_result.fetchall()
    
    # Convert to list of dictionaries
    casts_list = []
    for row in result:
        cast_dict = {}
        for i, col in enumerate(columns):
            value = row[i]
            # Handle potential NULL values
            if value is None:
                cast_dict[col] = None
            else:
                cast_dict[col] = value
        casts_list.append(cast_dict)
    
    # Write to JSON file
    with open(output_file, 'w') as f:
        json.dump(casts_list, f, indent=2, default=str)
    
    # Print summary statistics
    print(f"\nSuccessfully exported {len(casts_list):,} casts to {output_file}")
    
    # Get some basic stats
    stats = conn.execute("""
        SELECT 
            COUNT(DISTINCT Fid) as unique_fids,
            MIN(Timestamp) as earliest_timestamp,
            MAX(Timestamp) as latest_timestamp,
            AVG(LENGTH(Text)) as avg_text_length
        FROM sampled_casts
    """).fetchone()
    
    print(f"\nSummary statistics:")
    print(f"  Unique FIDs: {stats[0]:,}")
    print(f"  Earliest timestamp: {stats[1]} (Farcaster epoch)")
    print(f"  Latest timestamp: {stats[2]} (Farcaster epoch)")
    print(f"  Average text length: {stats[3]:.1f} characters")
    
    # Close connection
    conn.close()
    
    elapsed = time.time() - start_time
    print(f"\nTotal processing time: {elapsed:.2f} seconds")
    print(f"Output saved to: {Path(output_file).absolute()}")

if __name__ == "__main__":
    main()