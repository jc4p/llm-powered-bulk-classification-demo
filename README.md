# LLM-to-Classifier Pipeline

A demonstration of using LLM-generated labels to train efficient classifiers for large-scale data classification.

## 🎯 Concept

This repository demonstrates a practical approach to content classification at scale:

1. **Use an LLM to label a small sample** of your data with high quality
2. **Train a smaller, specialized model** for text in -> label out
3. **Apply the trained model** to millions of items at high speed
4. **Analyze and filter** your data based on the classifications

### Why This Approach?

- **LLMs are accurate but expensive**: Claude/GPT/Gemini can provide excellent labels but are slow and costly at scale
- **Specialized models are fast**: A fine-tuned RoBERTa can process thousands of items per second on a GPU
- **Best of both worlds**: LLM-quality labels with specialized model efficiency

## 🚀 Example Use Case

This implementation classifies Farcaster (decentralized social network) posts into categories:
- **normie_friendly**: General interest content
- **crypto_insider**: Cryptocurrency/Web3 focused content  
- **low_quality**: Spam or low-value content

## 📁 Pipeline Workflow

### Step 1: Generate Training Labels
```bash
python classify_samples_fast.py
```
Uses an LLM to classify a sample of posts, creating `classified_casts_fast.json`

### Step 2: Create Training Dataset
```bash
# For binary classification (normie vs crypto)
./create_hf_dataset.sh

# For 3-class classification (includes low_quality)
./create_3class_dataset.sh
```
Processes LLM labels into Hugging Face compatible datasets

### Step 3: Train Classifier
```bash
# Binary classifier
python train_classifier.py

# 3-class classifier
python train_3class_classifier.py
```
Fine-tunes RoBERTa on your labeled data

### Step 4: Extract Data for Classification
```bash
# Extract posts with high engagement (5+ reactions)
duckdb < extract_casts_with_reactions.sql
```
Uses DuckDB for efficient data extraction from large datasets

### Step 5: Apply Classifier at Scale
```bash
python filter_normie_3class.py
```
Runs the trained model on your full dataset with optimized batching

### Step 6: Analyze Results
```bash
python analyze_normie_casts.py
```
Generates insights about classified content and posting patterns

## ⚙️ Configuration

All scripts contain configurable parameters at the top of the files:

- **Batch sizes**: Adjust based on your GPU memory
- **Thread counts**: Match your CPU cores
- **Memory limits**: Set according to available RAM
- **Confidence thresholds**: Tune for precision/recall tradeoff

Example hardware used:
- NVIDIA A100 GPU (40GB)
- High-RAM server (200GB+)
- 30+ CPU cores

But the pipeline works on smaller hardware - just adjust the parameters accordingly.

## 🛠 Requirements

```bash
pip install transformers datasets torch scikit-learn pandas tqdm
# Install DuckDB from https://duckdb.org/docs/installation
```

## 📥 Data Requirements

To run this code, you'll need to download the Farcaster data from: https://huggingface.co/datasets/jc4p/farcaster-casts

## 📊 Data Format

### Input (LLM Classification)
```json
{
  "Text": "Post content here",
  "classification": {
    "normie_friendly": true,
    "crypto_insider": false,
    "low_quality": false,
    "confidence": 0.95
  }
}
```

### Output (Filtered Results)
```json
{
  "text": "Post content",
  "normie_probability": 0.89,
  "crypto_probability": 0.08,
  "low_quality_probability": 0.03,
  "predicted_class": "normie_friendly"
}
```

## 🔧 Adapting for Your Use Case

1. **Modify the classification categories** in `classify_samples_fast.py`
2. **Adjust the prompt** to match your domain
3. **Update dataset creation** scripts for your labels
4. **Configure model parameters** based on your hardware
5. **Customize analysis** for your specific insights

## 📈 Performance

The pipeline achieves:
- Training on thousands of LLM-labeled samples
- Processing millions of items for classification
- Sub-second inference per batch on GPU
- Significant cost reduction vs pure LLM classification

## 🤝 Contributing

This is an example implementation. Feel free to adapt the approach for your own classification needs.

## 📝 Key Insights

- **Quality over quantity**: Better to have fewer high-quality LLM labels than many poor ones
- **Iterate on prompts**: Refine your LLM prompt before generating large label sets
- **Monitor confidence**: Use LLM confidence scores to filter training data
- **Validate results**: Always manually review a sample of classifications
- **Consider multi-class**: Sometimes separate binary classifiers work better than multi-class

## 🎓 Learn More

This approach combines:
- **Few-shot learning**: LLM understands task from prompt
- **Transfer learning**: RoBERTa brings pre-trained knowledge
- **Knowledge distillation**: Small model learns from large model's outputs
- **Efficient inference**: Optimized batching and GPU utilization

Perfect for scenarios where you need to classify large amounts of text data but can't afford to run every item through an expensive LLM.

## 📄 License

This project is released under the MIT License. See [LICENSE](LICENSE) file for details.
