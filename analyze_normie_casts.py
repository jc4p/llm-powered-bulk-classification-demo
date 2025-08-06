#!/usr/bin/env python3
"""
Analyze normie casts output from filter_normie_3class.py
Shows top normie content and FID patterns
"""

import json
import pandas as pd
from collections import Counter, defaultdict
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("NORMIE CAST ANALYSIS")
print("=" * 80)

# Load the filtered normie casts
print("\n1. Loading data...")
try:
    with open('normie_casts_3class_filtered.json', 'r') as f:
        data = json.load(f)
    
    normie_casts = data['casts']
    metadata = data['metadata']
    
    print(f"   Loaded {len(normie_casts):,} normie casts")
    print(f"   Date range: {metadata['date_range']}")
    print(f"   Filter rate: {metadata['filter_rate']}")
except FileNotFoundError:
    print("ERROR: normie_casts_3class_filtered.json not found!")
    print("Please run: python filter_normie_3class.py first")
    exit(1)

# Convert to DataFrame for easier analysis
df_normie = pd.DataFrame(normie_casts)

# Also need all casts to calculate proportions
print("\n2. Loading all classified casts for proportion analysis...")
try:
    # Try to load the input file that was classified
    with open('casts_with_reactions.json', 'r') as f:
        all_casts_data = json.load(f)
    
    # We need to track which FIDs posted what
    # This will be populated from the classification run
    # For now, we'll estimate from the normie data
    print("   Note: Full proportion analysis requires all classification results")
    all_fids_posts = None
except:
    print("   Could not load full dataset, will show volume metrics only")
    all_fids_posts = None

print("\n" + "=" * 80)
print("TOP 10 PREDICTED NORMIE CASTS (Highest Probability)")
print("=" * 80)

# Sort by normie probability
top_normie = df_normie.nlargest(10, 'normie_probability')

for idx, cast in enumerate(top_normie.itertuples(), 1):
    print(f"\n{idx}. Normie Score: {cast.normie_probability:.4f}")
    print(f"   Reactions: {cast.reactions}")
    print(f"   FID: {cast.fid}")
    print(f"   Date: {cast.datetime}")
    print(f"   Text: {cast.text[:200]}{'...' if len(cast.text) > 200 else ''}")

print("\n" + "=" * 80)
print("TOP 10 MOST ENGAGING NORMIE CASTS (By Reactions)")
print("=" * 80)

# Sort by reactions
top_reactions = df_normie.nlargest(10, 'reactions')

for idx, cast in enumerate(top_reactions.itertuples(), 1):
    print(f"\n{idx}. Reactions: {cast.reactions}")
    print(f"   Normie Score: {cast.normie_probability:.4f}")
    print(f"   FID: {cast.fid}")
    print(f"   Text: {cast.text[:200]}{'...' if len(cast.text) > 200 else ''}")

print("\n" + "=" * 80)
print("TOP 10 FIDS BY NORMIE POST VOLUME")
print("=" * 80)

# Count posts per FID
fid_counts = df_normie['fid'].value_counts().head(10)

for idx, (fid, count) in enumerate(fid_counts.items(), 1):
    # Get sample posts from this FID
    fid_posts = df_normie[df_normie['fid'] == fid]
    avg_normie_score = fid_posts['normie_probability'].mean()
    avg_reactions = fid_posts['reactions'].mean()
    
    print(f"\n{idx}. FID {fid}")
    print(f"   Normie posts: {count}")
    print(f"   Avg normie score: {avg_normie_score:.3f}")
    print(f"   Avg reactions: {avg_reactions:.1f}")
    
    # Show a sample post
    sample = fid_posts.iloc[0]
    print(f"   Sample text: {sample['text'][:150]}...")

print("\n" + "=" * 80)
print("FID ANALYSIS BY NORMIE PROPORTION")
print("=" * 80)

# For proportion analysis, we need total posts per FID
# This would ideally come from all classified casts
if all_fids_posts:
    print("Full proportion analysis available")
    # Calculate proportions here
else:
    print("\nNote: Full proportion analysis requires all classification results")
    print("To get complete proportions, we'd need to modify filter_normie_3class.py")
    print("to save all results, not just normie-filtered ones.")
    
    # Show what we can with available data
    print("\nFIDs with 5+ normie posts (sorted by volume):")
    fids_with_multiple = fid_counts[fid_counts >= 5].head(20)
    
    for fid, count in fids_with_multiple.items():
        fid_posts = df_normie[df_normie['fid'] == fid]
        avg_score = fid_posts['normie_probability'].mean()
        print(f"   FID {fid}: {count} posts, avg score {avg_score:.3f}")

print("\n" + "=" * 80)
print("TEMPORAL ANALYSIS")
print("=" * 80)

# Convert datetime to pandas datetime
df_normie['date'] = pd.to_datetime(df_normie['datetime']).dt.date

# Group by date
daily_counts = df_normie.groupby('date').agg({
    'hash': 'count',
    'reactions': 'mean',
    'normie_probability': 'mean'
}).rename(columns={'hash': 'count'})

print("\nDaily normie post counts:")
for date, row in daily_counts.iterrows():
    print(f"   {date}: {row['count']} posts, "
          f"avg reactions: {row['reactions']:.1f}, "
          f"avg normie score: {row['normie_probability']:.3f}")

print("\n" + "=" * 80)
print("STATISTICAL SUMMARY")
print("=" * 80)

print(f"\nTotal normie casts: {len(df_normie):,}")
print(f"Unique FIDs: {df_normie['fid'].nunique():,}")
print(f"\nNormie probability distribution:")
print(f"   Min: {df_normie['normie_probability'].min():.3f}")
print(f"   25%: {df_normie['normie_probability'].quantile(0.25):.3f}")
print(f"   Median: {df_normie['normie_probability'].median():.3f}")
print(f"   75%: {df_normie['normie_probability'].quantile(0.75):.3f}")
print(f"   Max: {df_normie['normie_probability'].max():.3f}")
print(f"   Mean: {df_normie['normie_probability'].mean():.3f}")

print(f"\nReaction statistics for normie content:")
print(f"   Min: {df_normie['reactions'].min()}")
print(f"   Median: {df_normie['reactions'].median():.0f}")
print(f"   Mean: {df_normie['reactions'].mean():.1f}")
print(f"   Max: {df_normie['reactions'].max()}")

print("\n" + "=" * 80)
print("EXPORT OPTIONS")
print("=" * 80)

# Save detailed results to CSV
print("\nSaving detailed results to CSV files...")

# Top FIDs
top_fids_df = pd.DataFrame([
    {
        'fid': fid,
        'normie_posts': count,
        'avg_normie_score': df_normie[df_normie['fid'] == fid]['normie_probability'].mean(),
        'avg_reactions': df_normie[df_normie['fid'] == fid]['reactions'].mean()
    }
    for fid, count in fid_counts.head(100).items()
])
top_fids_df.to_csv('top_normie_fids.csv', index=False)
print("   ✓ Saved top_normie_fids.csv")

# Top posts
top_posts_df = df_normie.nlargest(100, 'normie_probability')[
    ['fid', 'normie_probability', 'reactions', 'datetime', 'text']
]
top_posts_df.to_csv('top_normie_posts.csv', index=False)
print("   ✓ Saved top_normie_posts.csv")

# Daily summary
daily_counts.to_csv('normie_daily_summary.csv')
print("   ✓ Saved normie_daily_summary.csv")

print("\n✅ Analysis complete!")
print("=" * 80)