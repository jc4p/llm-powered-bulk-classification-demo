#!/usr/bin/env python3
"""
Classify sampled casts using Gemini 2.5 Flash with structured output.
Categorizes casts as normie_friendly, crypto_insider, and/or low_quality.
"""

import json
import time
from pathlib import Path
from google import genai
from pydantic import BaseModel
from tqdm import tqdm

class CastClassification(BaseModel):
    cast_hash: str  # Hash of the cast being classified
    normie_friendly: bool  # Content accessible to mainstream audience
    crypto_insider: bool  # Contains crypto/web3 specific knowledge
    low_quality: bool  # Spam, gibberish, low-effort content
    confidence: float  # 0-1 confidence score
    reasoning: str  # Brief explanation of classification

def load_casts(filepath="sampled_casts.json"):
    """Load sampled casts from JSON file."""
    print(f"Loading casts from {filepath}...")
    with open(filepath, 'r') as f:
        casts = json.load(f)
    print(f"Loaded {len(casts):,} casts")
    return casts

def create_classification_prompt(casts_batch):
    """Create a prompt for classifying a batch of casts."""
    cast_texts = []
    for cast in casts_batch:
        cast_texts.append(f"Hash: {cast['Hash']}\nText: {cast['Text']}")
    
    casts_formatted = "\n\n---\n\n".join(cast_texts)
    
    prompt = f"""Classify each of the following Farcaster casts into three boolean categories:

1. normie_friendly: TRUE if the content is accessible to a mainstream audience without crypto/web3 knowledge. 
   Examples: general observations, mainstream topics, simple language, relatable content.

2. crypto_insider: TRUE if the content contains crypto/web3 specific knowledge, technical discussions, or insider references.
   Examples: token discussions, DeFi protocols, blockchain tech, crypto slang, alpha sharing.

3. low_quality: TRUE if the content is spam, gibberish, extremely low-effort, or meaningless.
   Examples: random characters, single words without context, obvious spam, test posts.

Note: A cast can be multiple categories (e.g., both crypto_insider and low_quality if it's low-effort crypto spam).

For each cast, provide:
- cast_hash: The hash identifier
- normie_friendly: boolean
- crypto_insider: boolean  
- low_quality: boolean
- confidence: float between 0 and 1
- reasoning: Brief explanation (max 100 chars)

Casts to classify:

{casts_formatted}"""
    
    return prompt

def classify_batch(client, casts_batch, max_retries=3):
    """Classify a batch of casts using Gemini."""
    prompt = create_classification_prompt(casts_batch)
    
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model="gemini-2.5-flash-lite",
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": list[CastClassification],
                },
            )
            
            # Parse the structured response
            classifications: list[CastClassification] = response.parsed
            return classifications
            
        except Exception as e:
            print(f"  Attempt {attempt + 1} failed: {e}")
            if attempt < max_retries - 1:
                wait_time = 2 ** attempt  # Exponential backoff
                print(f"  Retrying in {wait_time} seconds...")
                time.sleep(wait_time)
            else:
                print(f"  Failed after {max_retries} attempts")
                return None

def main():
    print("Starting cast classification process...")
    start_time = time.time()
    
    # Load casts
    casts = load_casts()
    
    # Initialize Gemini client
    print("\nInitializing Gemini client...")
    client = genai.Client()
    
    # Process in batches
    batch_size = 25  # Adjust based on API limits and response quality
    all_classifications = []
    first_sample_printed = False
    
    print(f"\nProcessing {len(casts):,} casts in batches of {batch_size}...")
    
    # Create progress bar
    total_batches = (len(casts) + batch_size - 1) // batch_size
    
    with tqdm(total=len(casts), desc="Classifying casts", unit="cast") as pbar:
        for i in range(0, len(casts), batch_size):
            batch = casts[i:i+batch_size]
            
            classifications = classify_batch(client, batch)
            
            if classifications:
                all_classifications.extend(classifications)
                
                # Print first sample classification
                if not first_sample_printed and classifications:
                    first_sample_printed = True
                    sample = classifications[0]
                    original_cast = next(c for c in batch if c['Hash'] == sample.cast_hash)
                    print(f"\n\n=== FIRST SAMPLE CLASSIFICATION ===")
                    print(f"Cast Text: {original_cast['Text'][:200]}...")
                    print(f"Hash: {sample.cast_hash[:16]}...")
                    print(f"Normie Friendly: {sample.normie_friendly}")
                    print(f"Crypto Insider: {sample.crypto_insider}")
                    print(f"Low Quality: {sample.low_quality}")
                    print(f"Confidence: {sample.confidence:.2f}")
                    print(f"Reasoning: {sample.reasoning}")
                    print("="*40 + "\n")
                
                pbar.update(len(classifications))
            else:
                pbar.set_description(f"Classifying casts (batch failed, retrying...)")
                pbar.update(len(batch))  # Still update progress even if failed
            
            # Rate limiting - be respectful of API limits
            if i + batch_size < len(casts):
                time.sleep(1)  # 1 second between batches
    
    print(f"\n\nClassified {len(all_classifications):,} casts total")
    
    # Create a mapping of classifications by hash
    classification_map = {c.cast_hash: c for c in all_classifications}
    
    # Combine original cast data with classifications
    classified_casts = []
    for cast in casts:
        cast_hash = cast['Hash']
        if cast_hash in classification_map:
            classification = classification_map[cast_hash]
            classified_cast = {
                **cast,  # Original cast data
                'classification': {
                    'normie_friendly': classification.normie_friendly,
                    'crypto_insider': classification.crypto_insider,
                    'low_quality': classification.low_quality,
                    'confidence': classification.confidence,
                    'reasoning': classification.reasoning
                }
            }
        else:
            # Cast wasn't classified (maybe due to API error)
            classified_cast = {
                **cast,
                'classification': None
            }
        classified_casts.append(classified_cast)
    
    # Save results
    output_file = "classified_casts.json"
    print(f"\nSaving results to {output_file}...")
    with open(output_file, 'w') as f:
        json.dump(classified_casts, f, indent=2, default=str)
    
    # Print summary statistics
    successful_classifications = [c for c in classified_casts if c['classification'] is not None]
    if successful_classifications:
        normie_count = sum(1 for c in successful_classifications if c['classification']['normie_friendly'])
        crypto_count = sum(1 for c in successful_classifications if c['classification']['crypto_insider'])
        low_quality_count = sum(1 for c in successful_classifications if c['classification']['low_quality'])
        avg_confidence = sum(c['classification']['confidence'] for c in successful_classifications) / len(successful_classifications)
        
        print(f"\nClassification Summary:")
        print(f"  Total classified: {len(successful_classifications):,}")
        print(f"  Normie friendly: {normie_count:,} ({normie_count/len(successful_classifications)*100:.1f}%)")
        print(f"  Crypto insider: {crypto_count:,} ({crypto_count/len(successful_classifications)*100:.1f}%)")
        print(f"  Low quality: {low_quality_count:,} ({low_quality_count/len(successful_classifications)*100:.1f}%)")
        print(f"  Average confidence: {avg_confidence:.3f}")
    
    elapsed = time.time() - start_time
    print(f"\nTotal processing time: {elapsed:.2f} seconds")
    print(f"Output saved to: {Path(output_file).absolute()}")

if __name__ == "__main__":
    main()
