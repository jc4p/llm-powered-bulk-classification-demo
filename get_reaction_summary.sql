-- Get summary statistics of the extracted casts
-- Run after extract_casts_with_reactions.sql

SET memory_limit = '200GB';
SET threads = 30;

-- Read the JSON file and get statistics
COPY (
    SELECT 
        COUNT(*) as total_casts,
        MIN(reactions) as min_reactions,
        MAX(reactions) as max_reactions,
        ROUND(AVG(reactions), 2) as avg_reactions,
        PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY reactions) as median_reactions,
        PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY reactions) as p75_reactions,
        PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY reactions) as p95_reactions
    FROM read_json_auto('casts_with_reactions.json')
) TO 'casts_summary.json' (ARRAY TRUE);