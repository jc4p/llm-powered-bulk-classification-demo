#!/bin/bash

# Create Hugging Face compatible dataset from classified_casts_fast.json
# Binary classification: normie_friendly (0) vs crypto_insider (1)

echo "Creating Hugging Face dataset..."

# Create output directory
mkdir -p hf_dataset

# Extract and filter data with jq
# - confidence > 0.8
# - not low_quality 
# - clear classification (either normie_friendly OR crypto_insider, not both/neither)
# - exclude items that are BOTH normie_friendly AND low_quality
echo "Filtering and transforming data..."
jq -c '.[] | 
  select(.classification.confidence > 0.8) | 
  select(.classification.low_quality == false or .classification.normie_friendly == false) | 
  select(
    (.classification.normie_friendly == true and .classification.crypto_insider == false) or 
    (.classification.normie_friendly == false and .classification.crypto_insider == true)
  ) | 
  {
    text: .Text, 
    label: (if .classification.crypto_insider then 1 else 0 end)
  }' classified_casts_fast.json > hf_dataset/all_data.jsonl

# Count total samples
TOTAL=$(wc -l < hf_dataset/all_data.jsonl)
echo "Total samples: $TOTAL"

# Calculate 80/20 split
TRAIN_SIZE=$((TOTAL * 80 / 100))
TEST_SIZE=$((TOTAL - TRAIN_SIZE))

echo "Train size: $TRAIN_SIZE"
echo "Test size: $TEST_SIZE"

# Shuffle and split data
echo "Shuffling and splitting data..."
shuf hf_dataset/all_data.jsonl > hf_dataset/shuffled.jsonl

# Create train and test sets
head -n $TRAIN_SIZE hf_dataset/shuffled.jsonl > hf_dataset/train.jsonl
tail -n $TEST_SIZE hf_dataset/shuffled.jsonl > hf_dataset/test.jsonl

# Clean up temporary files
rm hf_dataset/all_data.jsonl hf_dataset/shuffled.jsonl

# Create dataset info file
echo "Creating dataset info..."
cat > hf_dataset/dataset_info.json << EOF
{
  "description": "Binary classification dataset for Farcaster casts",
  "labels": {
    "0": "normie_friendly",
    "1": "crypto_insider"
  },
  "train_samples": $TRAIN_SIZE,
  "test_samples": $TEST_SIZE,
  "total_samples": $TOTAL,
  "features": {
    "text": "string",
    "label": "int"
  },
  "usage": "from datasets import load_dataset\ndataset = load_dataset('json', data_dir='hf_dataset/')"
}
EOF

echo "Dataset created successfully!"
echo "Files created:"
echo "  - hf_dataset/train.jsonl ($TRAIN_SIZE samples)"
echo "  - hf_dataset/test.jsonl ($TEST_SIZE samples)"
echo "  - hf_dataset/dataset_info.json"
echo ""
echo "To load in Python:"
echo "  from datasets import load_dataset"
echo "  dataset = load_dataset('json', data_dir='hf_dataset/')"