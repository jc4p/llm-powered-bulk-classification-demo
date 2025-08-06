#!/bin/bash

# Create 3-class Hugging Face compatible dataset from classified_casts_fast.json
# Classes: normie_friendly (0), crypto_insider (1), low_quality (2)

echo "Creating 3-class Hugging Face dataset..."

# Create output directory
mkdir -p hf_dataset_3class

# Extract and filter data with jq
# - confidence > 0.8
# - Map to 3 classes based on classification flags
echo "Filtering and transforming data..."
jq -c '.[] | 
  select(.classification.confidence > 0.8) | 
  {
    text: .Text, 
    label: (
      if .classification.low_quality then 
        2
      else (if .classification.crypto_insider then 
        1
      else (if .classification.normie_friendly then 
        0
      else 
        -1 end) end) end
    )
  } | 
  select(.label >= 0)' classified_casts_fast.json > hf_dataset_3class/all_data.jsonl

# Count total samples and distribution
TOTAL=$(wc -l < hf_dataset_3class/all_data.jsonl)
echo "Total samples: $TOTAL"

# Count each class
NORMIE_COUNT=$(jq -r 'select(.label == 0) | .label' hf_dataset_3class/all_data.jsonl | wc -l)
CRYPTO_COUNT=$(jq -r 'select(.label == 1) | .label' hf_dataset_3class/all_data.jsonl | wc -l)
LOW_QUALITY_COUNT=$(jq -r 'select(.label == 2) | .label' hf_dataset_3class/all_data.jsonl | wc -l)

echo "Class distribution:"
echo "  Normie-friendly: $NORMIE_COUNT"
echo "  Crypto-insider: $CRYPTO_COUNT"
echo "  Low-quality: $LOW_QUALITY_COUNT"

# Calculate 80/20 split
TRAIN_SIZE=$((TOTAL * 80 / 100))
TEST_SIZE=$((TOTAL - TRAIN_SIZE))

echo "Train size: $TRAIN_SIZE"
echo "Test size: $TEST_SIZE"

# Shuffle and split data
echo "Shuffling and splitting data..."
shuf hf_dataset_3class/all_data.jsonl > hf_dataset_3class/shuffled.jsonl

# Create train and test sets
head -n $TRAIN_SIZE hf_dataset_3class/shuffled.jsonl > hf_dataset_3class/train.jsonl
tail -n $TEST_SIZE hf_dataset_3class/shuffled.jsonl > hf_dataset_3class/test.jsonl

# Clean up temporary files
rm hf_dataset_3class/all_data.jsonl hf_dataset_3class/shuffled.jsonl

# Create dataset info file
echo "Creating dataset info..."
cat > hf_dataset_3class/dataset_info.json << EOF
{
  "description": "3-class classification dataset for Farcaster casts",
  "labels": {
    "0": "normie_friendly",
    "1": "crypto_insider",
    "2": "low_quality"
  },
  "class_distribution": {
    "normie_friendly": $NORMIE_COUNT,
    "crypto_insider": $CRYPTO_COUNT,
    "low_quality": $LOW_QUALITY_COUNT
  },
  "train_samples": $TRAIN_SIZE,
  "test_samples": $TEST_SIZE,
  "total_samples": $TOTAL,
  "features": {
    "text": "string",
    "label": "int"
  },
  "usage": "from datasets import load_dataset\ndataset = load_dataset('json', data_dir='hf_dataset_3class/')"
}
EOF

echo "Dataset created successfully!"
echo "Files created:"
echo "  - hf_dataset_3class/train.jsonl ($TRAIN_SIZE samples)"
echo "  - hf_dataset_3class/test.jsonl ($TEST_SIZE samples)"
echo "  - hf_dataset_3class/dataset_info.json"
echo ""
echo "To load in Python:"
echo "  from datasets import load_dataset"
echo "  dataset = load_dataset('json', data_dir='hf_dataset_3class/')"