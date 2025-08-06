-- DuckDB SQL script to extract casts from date range
-- Run with: duckdb < extract_casts.sql

-- Configure DuckDB for high performance
SET memory_limit = '200GB';
SET threads = 30;
SET max_memory = '200GB';
SET worker_threads = 30;

-- Date range configuration
-- Farcaster epoch starts at 2021-01-01 00:00:00 UTC (Unix: 1609459200)
-- 2025-07-01 Unix: 1751328000, Farcaster: 141868800
-- 2025-08-05 Unix: 1754438399, Farcaster: 144979199 (end of day)

-- Export casts to JSON file
COPY (
    SELECT 
        Hash as hash,
        Fid as fid,
        Timestamp as timestamp,
        Text as text
    FROM 'casts.parquet'
    WHERE Timestamp >= 141868800  -- 2025-07-01 start
      AND Timestamp <= 144979199  -- 2025-08-05 end of day
      AND Text IS NOT NULL
      AND LENGTH(Text) > 50
      AND (ParentCastId IS NULL or ParentCastId = '')
    ORDER BY Timestamp
) TO 'casts_to_classify.json' (ARRAY TRUE);