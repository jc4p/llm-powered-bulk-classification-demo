#!/usr/bin/env python3
"""
RoBERTa-based text classifier for Farcaster casts
3-class classification: normie_friendly (0) vs crypto_insider (1) vs low_quality (2)
"""

import os
import json
import numpy as np
from datasets import load_dataset, DatasetDict
from transformers import (
    RobertaTokenizer,
    RobertaForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
    set_seed
)
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, classification_report, confusion_matrix
import torch
from torch.utils.data import DataLoader
import warnings
warnings.filterwarnings('ignore')

# Set seed for reproducibility
set_seed(42)

print("=" * 60)
print("RoBERTa 3-Class Text Classifier Training")
print("=" * 60)

# Check GPU availability
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
else:
    print("Warning: No GPU found, using CPU (will be slow)")

print("\n1. Loading dataset...")
# Load the dataset
dataset = load_dataset('json', data_dir='hf_dataset_3class/')
print(f"  Train samples: {len(dataset['train'])}")
print(f"  Test samples: {len(dataset['test'])}")

# Check class distribution
train_labels = dataset['train']['label']
unique, counts = np.unique(train_labels, return_counts=True)
print("\n  Training set class distribution:")
for label, count in zip(unique, counts):
    class_name = ['normie_friendly', 'crypto_insider', 'low_quality'][label]
    print(f"    {class_name}: {count} ({count/len(train_labels)*100:.1f}%)")

# Create validation split from training data (90/10 split)
# Use sklearn for stratified split since HF datasets requires ClassLabel type
from sklearn.model_selection import train_test_split
train_indices = list(range(len(dataset['train'])))
train_idx, val_idx = train_test_split(
    train_indices, 
    test_size=0.1, 
    random_state=42, 
    stratify=dataset['train']['label']
)
train_val = {
    'train': dataset['train'].select(train_idx),
    'test': dataset['train'].select(val_idx)
}
dataset = DatasetDict({
    'train': train_val['train'],
    'validation': train_val['test'],
    'test': dataset['test']
})

print(f"\n  After splitting:")
print(f"    Train: {len(dataset['train'])} samples")
print(f"    Validation: {len(dataset['validation'])} samples")
print(f"    Test: {len(dataset['test'])} samples")

# Load tokenizer and model
print("\n2. Loading RoBERTa model and tokenizer...")
model_name = "roberta-base"
tokenizer = RobertaTokenizer.from_pretrained(model_name)
model = RobertaForSequenceClassification.from_pretrained(
    model_name,
    num_labels=3,
    id2label={0: "normie_friendly", 1: "crypto_insider", 2: "low_quality"},
    label2id={"normie_friendly": 0, "crypto_insider": 1, "low_quality": 2}
)
model.to(device)

print(f"  Model: {model_name}")
print(f"  Max length: 128 tokens")
print(f"  Labels: normie_friendly (0), crypto_insider (1), low_quality (2)")

# Tokenize function
def tokenize_function(examples):
    return tokenizer(
        examples['text'],
        padding='max_length',
        truncation=True,
        max_length=128,
        return_tensors=None
    )

print("\n3. Tokenizing datasets...")
tokenized_datasets = dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=['text'],
    desc="Tokenizing"
)

# Set format for PyTorch
tokenized_datasets.set_format('torch')

# Compute metrics function
def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    
    # Calculate metrics
    accuracy = accuracy_score(labels, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average='weighted', zero_division=0
    )
    
    # Per-class metrics
    precision_per_class, recall_per_class, f1_per_class, support = precision_recall_fscore_support(
        labels, predictions, average=None, zero_division=0
    )
    
    metrics = {
        'accuracy': accuracy,
        'f1': f1,
        'precision': precision,
        'recall': recall,
    }
    
    # Add per-class metrics
    class_names = ['normie', 'crypto', 'low_quality']
    for i, name in enumerate(class_names):
        if i < len(f1_per_class):
            metrics[f'f1_{name}'] = f1_per_class[i]
            metrics[f'precision_{name}'] = precision_per_class[i]
            metrics[f'recall_{name}'] = recall_per_class[i]
        else:
            metrics[f'f1_{name}'] = 0
            metrics[f'precision_{name}'] = 0
            metrics[f'recall_{name}'] = 0
    
    return metrics

print("\n4. Setting up training arguments...")
# Training arguments optimized for A100 40GB
training_args = TrainingArguments(
    output_dir='./roberta_3class_classifier',
    num_train_epochs=6,  # One more epoch for 3 classes
    per_device_train_batch_size=64,  # Can handle large batch with A100 40GB
    per_device_eval_batch_size=128,
    gradient_accumulation_steps=1,
    warmup_steps=300,  # More warmup for 3 classes
    weight_decay=0.01,
    logging_dir='./logs_3class',
    logging_steps=50,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    greater_is_better=True,
    save_total_limit=2,
    fp16=True,  # Mixed precision for faster training on A100
    dataloader_num_workers=4,
    report_to="none",  # Disable wandb/tensorboard
    seed=42,
)

print(f"  Epochs: {training_args.num_train_epochs}")
print(f"  Train batch size: {training_args.per_device_train_batch_size}")
print(f"  Eval batch size: {training_args.per_device_eval_batch_size}")
print(f"  Mixed precision (fp16): {training_args.fp16}")
print(f"  Save best model based on: {training_args.metric_for_best_model}")

# Create Trainer
print("\n5. Creating Trainer...")
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets['train'],
    eval_dataset=tokenized_datasets['validation'],
    tokenizer=tokenizer,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
)

# Train
print("\n6. Starting training...")
print("=" * 60)
train_result = trainer.train()

# Save the final model
print("\n7. Saving model...")
trainer.save_model('./roberta_3class_classifier/final_model')
tokenizer.save_pretrained('./roberta_3class_classifier/final_model')

# Evaluate on test set
print("\n8. Evaluating on test set...")
print("=" * 60)
test_results = trainer.evaluate(eval_dataset=tokenized_datasets['test'])

print("\nTest Set Results:")
print(f"  Accuracy: {test_results['eval_accuracy']:.4f}")
print(f"  F1 (weighted): {test_results['eval_f1']:.4f}")
print(f"  Precision (weighted): {test_results['eval_precision']:.4f}")
print(f"  Recall (weighted): {test_results['eval_recall']:.4f}")
print(f"\nPer-class metrics:")
print(f"  Normie-friendly - F1: {test_results['eval_f1_normie']:.4f}, "
      f"Precision: {test_results['eval_precision_normie']:.4f}, "
      f"Recall: {test_results['eval_recall_normie']:.4f}")
print(f"  Crypto-insider  - F1: {test_results['eval_f1_crypto']:.4f}, "
      f"Precision: {test_results['eval_precision_crypto']:.4f}, "
      f"Recall: {test_results['eval_recall_crypto']:.4f}")
print(f"  Low-quality     - F1: {test_results['eval_f1_low_quality']:.4f}, "
      f"Precision: {test_results['eval_precision_low_quality']:.4f}, "
      f"Recall: {test_results['eval_recall_low_quality']:.4f}")

# Get predictions for classification report
print("\n9. Generating detailed classification report...")
predictions = trainer.predict(tokenized_datasets['test'])
y_pred = np.argmax(predictions.predictions, axis=1)
y_true = predictions.label_ids

# Classification report
print("\nClassification Report:")
print("=" * 60)
target_names = ['normie_friendly', 'crypto_insider', 'low_quality']
print(classification_report(y_true, y_pred, target_names=target_names))

# Confusion matrix
print("\nConfusion Matrix:")
cm = confusion_matrix(y_true, y_pred)
print("                 Predicted")
print("              Normie  Crypto  LowQual")
print(f"Act. Normie     {cm[0,0]:4d}    {cm[0,1]:4d}     {cm[0,2]:4d}")
if len(cm) > 1:
    print(f"     Crypto     {cm[1,0]:4d}    {cm[1,1]:4d}     {cm[1,2]:4d}")
if len(cm) > 2:
    print(f"     LowQual    {cm[2,0]:4d}    {cm[2,1]:4d}     {cm[2,2]:4d}")

# Save results to file
results = {
    'model': model_name,
    'num_classes': 3,
    'max_length': 128,
    'train_samples': len(dataset['train']),
    'val_samples': len(dataset['validation']),
    'test_samples': len(dataset['test']),
    'test_accuracy': float(test_results['eval_accuracy']),
    'test_f1_weighted': float(test_results['eval_f1']),
    'test_precision_weighted': float(test_results['eval_precision']),
    'test_recall_weighted': float(test_results['eval_recall']),
    'per_class': {
        'normie_friendly': {
            'f1': float(test_results['eval_f1_normie']),
            'precision': float(test_results['eval_precision_normie']),
            'recall': float(test_results['eval_recall_normie'])
        },
        'crypto_insider': {
            'f1': float(test_results['eval_f1_crypto']),
            'precision': float(test_results['eval_precision_crypto']),
            'recall': float(test_results['eval_recall_crypto'])
        },
        'low_quality': {
            'f1': float(test_results['eval_f1_low_quality']),
            'precision': float(test_results['eval_precision_low_quality']),
            'recall': float(test_results['eval_recall_low_quality'])
        }
    },
    'confusion_matrix': cm.tolist()
}

with open('./roberta_3class_classifier/results.json', 'w') as f:
    json.dump(results, f, indent=2)

print("\n" + "=" * 60)
print("Training complete!")
print(f"Model saved to: ./roberta_3class_classifier/final_model/")
print(f"Results saved to: ./roberta_3class_classifier/results.json")
print("=" * 60)