-- DuckDB SQL script to extract casts with at least 5 reactions
-- Run with: duckdb < extract_casts_with_reactions.sql

-- Configure DuckDB for high performance
SET memory_limit = '200GB';
SET threads = 30;
SET max_memory = '200GB';
SET worker_threads = 30;

-- Date range configuration
-- Farcaster epoch starts at 2021-01-01 00:00:00 UTC (Unix: 1609459200)
-- 2025-07-01 Unix: 1751328000, Farcaster: 141868800
-- 2025-08-05 Unix: 1754438399, Farcaster: 144979199 (end of day)

-- Export casts with at least 5 reactions to JSON
COPY (
    WITH reaction_counts AS (
        SELECT 
            SPLIT_PART(TargetCastId, ':', 2) as cast_hash,
            COUNT(*) as reaction_count
        FROM 'reactions/reactions_messages/*.parquet'
        WHERE MessageType = 'ReactionAdd'
          AND TargetCastId IS NOT NULL
          AND TargetCastId != ''
          AND TargetCastId LIKE '%:%'
        GROUP BY SPLIT_PART(TargetCastId, ':', 2)
        HAVING COUNT(*) >= 5
    )
    SELECT 
        c.Hash as hash,
        c.Fid as fid,
        c.Timestamp as timestamp,
        c.Text as text,
        r.reaction_count as reactions
    FROM 'casts.parquet' c
    INNER JOIN reaction_counts r ON c.Hash = r.cast_hash
    WHERE c.Timestamp >= 141868800  -- 2025-07-01 start
      AND c.Timestamp <= 144979199  -- 2025-08-05 end of day
      AND c.Text IS NOT NULL
      AND LENGTH(c.Text) > 0
    ORDER BY r.reaction_count DESC, c.Timestamp DESC
) TO 'casts_with_reactions.json' (ARRAY TRUE);