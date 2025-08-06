#!/usr/bin/env python3
"""
Filter normie-friendly casts using 3-class RoBERTa classifier
Also filters out low-quality content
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
NORMIE_THRESHOLD = 0.65  # Threshold for normie_friendly classification
LOW_QUALITY_THRESHOLD = 0.5  # Threshold to flag as low quality
BATCH_SIZE = 4096  
MAX_LENGTH = 128
MODEL_PATH = './roberta_3class_classifier/final_model/'
INPUT_FILE = 'casts_with_reactions.json'  # Updated to use file with reaction data
OUTPUT_FILE = 'normie_casts_3class_filtered.json'

print("=" * 60)
print("3-Class Normie Cast Filter")
print("=" * 60)
print(f"Input file: {INPUT_FILE}")
print(f"Normie threshold: {NORMIE_THRESHOLD}")
print(f"Low quality threshold: {LOW_QUALITY_THRESHOLD}")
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

# Custom dataset class
class CastDataset(Dataset):
    def __init__(self, casts):
        self.casts = casts
    
    def __len__(self):
        return len(self.casts)
    
    def __getitem__(self, idx):
        return self.casts[idx]

print("\n2. Loading 3-class RoBERTa model...")
print(f"   Model path: {MODEL_PATH}")
tokenizer = RobertaTokenizer.from_pretrained(MODEL_PATH)
model = RobertaForSequenceClassification.from_pretrained(MODEL_PATH)
model.to(device)
model.eval()
print("   Model loaded successfully")
print("   Classes: 0=normie_friendly, 1=crypto_insider, 2=low_quality")

print("\n3. Processing casts...")

# Custom collate function
def collate_fn(batch):
    return batch

# Create dataset and dataloader  
dataset = CastDataset(casts)
dataloader = DataLoader(
    dataset, 
    batch_size=BATCH_SIZE, 
    shuffle=False, 
    num_workers=8,
    collate_fn=collate_fn,
    pin_memory=True,
    prefetch_factor=2
)

# Process in batches
all_results = []
filtered_normie = []
total_processed = 0
total_normie = 0
total_crypto = 0
total_low_quality = 0

# Track distribution
class_predictions = {'normie': 0, 'crypto': 0, 'low_quality': 0}
normie_prob_buckets = {
    '0.65-0.75': 0,
    '0.75-0.85': 0,
    '0.85-0.95': 0,
    '0.95-1.00': 0
}

sample_count = 0  # Counter for printing samples

with torch.no_grad():
    for batch in tqdm(dataloader, desc="Classifying casts"):
        # Extract texts from batch
        texts = [cast['text'] for cast in batch]
        
        # Tokenize
        inputs = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors='pt'
        )
        
        # Move to GPU
        inputs = {key: val.to(device) for key, val in inputs.items()}
        
        # Get predictions
        with torch.cuda.amp.autocast():
            outputs = model(**inputs)
            logits = outputs.logits
            probabilities = torch.nn.functional.softmax(logits, dim=-1)
        
        # Get probabilities for all classes
        probs = probabilities.cpu().numpy()
        
        # Process each cast in batch
        for i, cast in enumerate(batch):
            normie_prob = float(probs[i][0])
            crypto_prob = float(probs[i][1])
            low_quality_prob = float(probs[i][2])
            
            # Determine predicted class
            predicted_class = np.argmax(probs[i])
            if predicted_class == 0:
                class_predictions['normie'] += 1
            elif predicted_class == 1:
                class_predictions['crypto'] += 1
            else:
                class_predictions['low_quality'] += 1
            
            # Create result with all probabilities
            result = {
                'hash': cast['hash'],
                'fid': cast['fid'],
                'timestamp': cast['timestamp'],
                'text': cast['text'],
                'reactions': cast.get('reactions', 0),  # Include reaction count
                'normie_probability': normie_prob,
                'crypto_probability': crypto_prob,
                'low_quality_probability': low_quality_prob,
                'predicted_class': ['normie_friendly', 'crypto_insider', 'low_quality'][predicted_class],
                'datetime': datetime.fromtimestamp(cast['timestamp'] + 1609459200).isoformat()
            }
            
            # Print first 5 samples
            if sample_count < 5:
                print(f"\n--- Sample {sample_count + 1} ---")
                print(f"Text: {cast['text'][:150]}...")
                print(f"Reactions: {cast.get('reactions', 0)}")
                print(f"Probabilities: Normie={normie_prob:.3f}, Crypto={crypto_prob:.3f}, LowQual={low_quality_prob:.3f}")
                print(f"Predicted: {result['predicted_class']}")
                if normie_prob >= NORMIE_THRESHOLD and low_quality_prob < LOW_QUALITY_THRESHOLD:
                    print(f"✅ INCLUDED in normie filter")
                else:
                    print(f"❌ EXCLUDED from normie filter")
                sample_count += 1
            
            # Add to all results
            all_results.append(result)
            
            # Filter for high-quality normie content
            if normie_prob >= NORMIE_THRESHOLD and low_quality_prob < LOW_QUALITY_THRESHOLD:
                filtered_normie.append(result)
                total_normie += 1
                
                # Track probability distribution
                if normie_prob >= 0.95:
                    normie_prob_buckets['0.95-1.00'] += 1
                elif normie_prob >= 0.85:
                    normie_prob_buckets['0.85-0.95'] += 1
                elif normie_prob >= 0.75:
                    normie_prob_buckets['0.75-0.85'] += 1
                else:
                    normie_prob_buckets['0.65-0.75'] += 1
            
            total_processed += 1

print(f"\n4. Results:")
print(f"   Total casts processed: {total_processed:,}")
print(f"\n   Class predictions (by highest probability):")
print(f"     Normie-friendly: {class_predictions['normie']:,} ({class_predictions['normie']/total_processed*100:.1f}%)")
print(f"     Crypto-insider: {class_predictions['crypto']:,} ({class_predictions['crypto']/total_processed*100:.1f}%)")
print(f"     Low-quality: {class_predictions['low_quality']:,} ({class_predictions['low_quality']/total_processed*100:.1f}%)")

print(f"\n   High-quality normie casts (>={NORMIE_THRESHOLD} normie, <{LOW_QUALITY_THRESHOLD} low_quality):")
print(f"     Found: {total_normie:,} ({(total_normie/total_processed)*100:.2f}%)")

print(f"\n   Normie probability distribution:")
for bucket, count in normie_prob_buckets.items():
    percentage = (count/total_normie)*100 if total_normie > 0 else 0
    print(f"     {bucket}: {count:,} ({percentage:.1f}%)")

# Sort by normie probability (highest first)
filtered_normie.sort(key=lambda x: x['normie_probability'], reverse=True)

# Save results
print(f"\n5. Saving results to {OUTPUT_FILE}...")

# Calculate date range
if filtered_normie:
    min_ts = min(cast['timestamp'] for cast in filtered_normie)
    max_ts = max(cast['timestamp'] for cast in filtered_normie)
    start_date = datetime.fromtimestamp(min_ts + 1609459200).strftime('%Y-%m-%d')
    end_date = datetime.fromtimestamp(max_ts + 1609459200).strftime('%Y-%m-%d')
else:
    start_date = end_date = "N/A"

output_data = {
    'metadata': {
        'input_file': INPUT_FILE,
        'date_range': f"{start_date} to {end_date}",
        'normie_threshold': NORMIE_THRESHOLD,
        'low_quality_threshold': LOW_QUALITY_THRESHOLD,
        'total_processed': total_processed,
        'total_filtered': total_normie,
        'filter_rate': f"{(total_normie/total_processed)*100:.2f}%",
        'class_predictions': class_predictions,
        'model': MODEL_PATH,
        'max_length': MAX_LENGTH,
        'normie_probability_distribution': normie_prob_buckets
    },
    'casts': filtered_normie
}

with open(OUTPUT_FILE, 'w') as f:
    json.dump(output_data, f, indent=2)

print(f"   Saved {total_normie:,} high-quality normie casts")

# Also save a separate file with potential low-quality content
low_quality_casts = [c for c in all_results if c['low_quality_probability'] >= LOW_QUALITY_THRESHOLD]
if low_quality_casts:
    with open('low_quality_casts.json', 'w') as f:
        json.dump({
            'metadata': {
                'total': len(low_quality_casts),
                'threshold': LOW_QUALITY_THRESHOLD
            },
            'casts': low_quality_casts[:100]  # Save sample of first 100
        }, f, indent=2)
    print(f"   Also saved {len(low_quality_casts):,} potential low-quality casts to low_quality_casts.json")

# Show samples
print("\n6. Sample of top normie-friendly casts:")
print("-" * 60)
for cast in filtered_normie[:3]:
    print(f"Normie prob: {cast['normie_probability']:.3f}, "
          f"Crypto prob: {cast['crypto_probability']:.3f}, "
          f"Low-qual prob: {cast['low_quality_probability']:.3f}")
    print(f"Predicted: {cast['predicted_class']}")
    print(f"Date: {cast['datetime']}")
    print(f"Text: {cast['text'][:200]}...")
    print("-" * 60)

print("\n✅ Processing complete!")
print(f"Output saved to: {OUTPUT_FILE}")

# Memory cleanup
del model
torch.cuda.empty_cache()