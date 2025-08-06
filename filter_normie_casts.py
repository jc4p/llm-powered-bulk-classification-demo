#!/usr/bin/env python3
"""
Filter normie-friendly casts from pre-extracted Farcaster dataset using trained RoBERTa classifier
Expects casts_to_classify.json to exist (created by extract_casts.sql)
"""

import os
import json
import torch
import numpy as np
from datetime import datetime
from transformers import RobertaTokenizer, RobertaForSequenceClassification
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Configuration
THRESHOLD = 0.80  # Minimum probability for normie_friendly classification
BATCH_SIZE = 4096  # Much larger batch size for A100 40GB - can go even higher
MAX_LENGTH = 128
MODEL_PATH = './roberta_classifier/final_model/'
INPUT_FILE = 'casts_to_classify.json'
OUTPUT_FILE = 'normie_casts_filtered.json'

print("=" * 60)
print("Normie Cast Filter")
print("=" * 60)
print(f"Input file: {INPUT_FILE}")
print(f"Threshold: {THRESHOLD}")
print(f"Batch size: {BATCH_SIZE}")

# Check GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
else:
    print("Warning: No GPU found, using CPU")

print("\n1. Loading casts from JSON file...")

# Check if input file exists
if not os.path.exists(INPUT_FILE):
    print(f"ERROR: {INPUT_FILE} not found!")
    print("Please run: duckdb < extract_casts.sql")
    exit(1)

# Load casts from JSON
with open(INPUT_FILE, 'r') as f:
    casts = json.load(f)

print(f"   Loaded {len(casts):,} casts for processing")

if len(casts) == 0:
    print("No casts found in the input file!")
    exit(1)

# Debug: Check structure
if len(casts) > 0:
    print(f"   First cast type: {type(casts[0])}")
    if isinstance(casts[0], dict):
        print(f"   Keys: {list(casts[0].keys())[:5]}")

# Custom dataset class
class CastDataset(Dataset):
    def __init__(self, casts):
        # Ensure casts is a list of dicts
        if isinstance(casts, list) and len(casts) > 0:
            # If first element is a string, parse each as JSON
            if isinstance(casts[0], str):
                self.casts = [json.loads(cast) if isinstance(cast, str) else cast for cast in casts]
            else:
                self.casts = casts
        else:
            self.casts = casts
    
    def __len__(self):
        return len(self.casts)
    
    def __getitem__(self, idx):
        return self.casts[idx]

print("\n2. Loading RoBERTa model...")
tokenizer = RobertaTokenizer.from_pretrained(MODEL_PATH)
model = RobertaForSequenceClassification.from_pretrained(MODEL_PATH)
model.to(device)
model.eval()
print("   Model loaded successfully")

print("\n3. Processing casts...")

# Custom collate function to handle dict batching
def collate_fn(batch):
    return batch

# Create dataset and dataloader  
dataset = CastDataset(casts)
# Increase workers and enable pin_memory for faster GPU transfer
dataloader = DataLoader(
    dataset, 
    batch_size=BATCH_SIZE, 
    shuffle=False, 
    num_workers=8,  # More workers for faster data loading
    collate_fn=collate_fn,
    pin_memory=True,  # Pin memory for faster GPU transfer
    prefetch_factor=2  # Prefetch batches
)

# Process in batches
all_results = []
total_processed = 0
total_normie = 0

# Track distribution of probabilities
prob_buckets = {
    '0.85-0.90': 0,
    '0.90-0.95': 0,
    '0.95-0.99': 0,
    '0.99-1.00': 0
}

with torch.no_grad():
    for batch in tqdm(dataloader, desc="Classifying casts"):
        # Extract texts from batch
        texts = [cast['text'] for cast in batch]
        
        # Tokenize with dynamic padding (faster than max_length padding)
        inputs = tokenizer(
            texts,
            padding=True,  # Dynamic padding is faster
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors='pt'
        )
        
        # Move to GPU
        inputs = {key: val.to(device) for key, val in inputs.items()}
        
        # Get predictions
        with torch.cuda.amp.autocast():  # Use mixed precision
            outputs = model(**inputs)
            logits = outputs.logits
            probabilities = torch.nn.functional.softmax(logits, dim=-1)
        
        # Extract normie_friendly probability (class 0)
        normie_probs = probabilities[:, 0].cpu().numpy()
        
        # Process each cast in batch
        for i, cast in enumerate(batch):
            normie_prob = float(normie_probs[i])
            
            # Store result if above threshold
            if normie_prob >= THRESHOLD:
                result = {
                    'hash': cast['hash'],
                    'fid': cast['fid'],
                    'timestamp': cast['timestamp'],
                    'text': cast['text'],
                    'normie_probability': normie_prob,
                    'crypto_probability': 1.0 - normie_prob,
                    'datetime': datetime.fromtimestamp(cast['timestamp'] + 1609459200).isoformat()
                }
                all_results.append(result)
                total_normie += 1
                
                # Track probability distribution
                if normie_prob >= 0.99:
                    prob_buckets['0.99-1.00'] += 1
                elif normie_prob >= 0.95:
                    prob_buckets['0.95-0.99'] += 1
                elif normie_prob >= 0.90:
                    prob_buckets['0.90-0.95'] += 1
                else:
                    prob_buckets['0.85-0.90'] += 1
            
            total_processed += 1

print(f"\n4. Results:")
print(f"   Total casts processed: {total_processed:,}")
print(f"   Normie casts found (>={THRESHOLD}): {total_normie:,}")
print(f"   Percentage: {(total_normie/total_processed)*100:.2f}%")

print(f"\n   Probability distribution of filtered casts:")
for bucket, count in prob_buckets.items():
    percentage = (count/total_normie)*100 if total_normie > 0 else 0
    print(f"     {bucket}: {count:,} ({percentage:.1f}%)")

# Sort by probability (highest first)
all_results.sort(key=lambda x: x['normie_probability'], reverse=True)

# Save results
print(f"\n5. Saving results to {OUTPUT_FILE}...")

# Calculate date range from timestamps
if all_results:
    min_ts = min(cast['timestamp'] for cast in all_results)
    max_ts = max(cast['timestamp'] for cast in all_results)
    start_date = datetime.fromtimestamp(min_ts + 1609459200).strftime('%Y-%m-%d')
    end_date = datetime.fromtimestamp(max_ts + 1609459200).strftime('%Y-%m-%d')
else:
    start_date = end_date = "N/A"

output_data = {
    'metadata': {
        'input_file': INPUT_FILE,
        'date_range': f"{start_date} to {end_date}",
        'threshold': THRESHOLD,
        'total_processed': total_processed,
        'total_filtered': total_normie,
        'filter_rate': f"{(total_normie/total_processed)*100:.2f}%",
        'model': MODEL_PATH,
        'max_length': MAX_LENGTH,
        'probability_distribution': prob_buckets
    },
    'casts': all_results
}

with open(OUTPUT_FILE, 'w') as f:
    json.dump(output_data, f, indent=2)

print(f"   Saved {total_normie:,} normie casts")

# Show sample of top results
print("\n6. Sample of top normie-friendly casts:")
print("-" * 60)
for cast in all_results[:3]:
    print(f"Probability: {cast['normie_probability']:.4f}")
    print(f"Date: {cast['datetime']}")
    print(f"Text: {cast['text'][:200]}...")
    print("-" * 60)

print("\n✅ Processing complete!")
print(f"Output saved to: {OUTPUT_FILE}")

# Memory cleanup
del model
torch.cuda.empty_cache()