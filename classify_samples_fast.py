#!/usr/bin/env python3
"""
Classify sampled casts using Gemini 2.5 Flash with structured output.
Optimized version with multiprocessing for parallel execution.
Uses 10 cores with rate limiting to stay under 10k RPM.
"""

import json
import time
import multiprocessing as mp
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from queue import Empty
from google import genai
from pydantic import BaseModel
from tqdm import tqdm
import threading
from datetime import datetime, timedelta

class CastClassification(BaseModel):
    cast_hash: str  # Hash of the cast being classified
    normie_friendly: bool  # Content accessible to mainstream audience
    crypto_insider: bool  # Contains crypto/web3 specific knowledge
    low_quality: bool  # Spam, gibberish, low-effort content
    confidence: float  # 0-1 confidence score
    reasoning: str  # Brief explanation of classification

@dataclass
class RateLimiter:
    """Token bucket rate limiter for API calls."""
    max_tokens: int
    refill_rate: float  # tokens per second
    
    def __init__(self, rpm: int):
        self.max_tokens = rpm
        self.refill_rate = rpm / 60.0
        self.tokens = self.max_tokens
        self.last_refill = time.time()
        self.lock = threading.Lock()
    
    def acquire(self, tokens: int = 1) -> float:
        """Acquire tokens, returns wait time if needed."""
        with self.lock:
            now = time.time()
            elapsed = now - self.last_refill
            self.tokens = min(self.max_tokens, self.tokens + elapsed * self.refill_rate)
            self.last_refill = now
            
            if self.tokens >= tokens:
                self.tokens -= tokens
                return 0.0
            else:
                wait_time = (tokens - self.tokens) / self.refill_rate
                return wait_time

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
   Examples: general observations, mainstream topics, simple language, relatable content. Unique content, not just inspirational posts or quotes.

2. crypto_insider: TRUE if the content contains crypto/web3 specific knowledge, technical discussions, or insider references.
   Examples: token discussions, DeFi protocols, blockchain tech, crypto slang, alpha sharing.

3. low_quality: TRUE if the content is spam, gibberish, extremely low-effort, or meaningless.
   Examples: random characters, single words without context, obvious spam, test posts, messages that would show up on an inspirational poster, messages an auntie would send you on WhatsApp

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

def classify_batch_with_retry(client, casts_batch, rate_limiter, worker_id, max_retries=3):
    """Classify a batch of casts using Gemini with rate limiting."""
    prompt = create_classification_prompt(casts_batch)
    
    for attempt in range(max_retries):
        try:
            # Check rate limit
            wait_time = rate_limiter.acquire(1)
            if wait_time > 0:
                time.sleep(wait_time)
            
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
            if attempt < max_retries - 1:
                wait_time = 2 ** attempt  # Exponential backoff
                time.sleep(wait_time)
            else:
                return None

def worker_process(worker_id: int, input_queue: mp.Queue, output_queue: mp.Queue, 
                  total_casts: int, rpm_per_worker: int):
    """Worker process that classifies batches of casts."""
    # Initialize Gemini client for this worker
    client = genai.Client()
    
    # Create rate limiter for this worker (with safety margin)
    rate_limiter = RateLimiter(rpm=rpm_per_worker)
    
    processed_count = 0
    
    while True:
        try:
            # Get next batch from queue (timeout to check for completion)
            batch_data = input_queue.get(timeout=1)
            
            if batch_data is None:  # Poison pill - worker should exit
                break
                
            batch_idx, batch = batch_data
            
            # Process the batch
            classifications = classify_batch_with_retry(
                client, batch, rate_limiter, worker_id
            )
            
            if classifications:
                output_queue.put((batch_idx, classifications))
                processed_count += len(batch)
            else:
                output_queue.put((batch_idx, None))
            
        except Empty:
            continue
        except Exception as e:
            print(f"Worker {worker_id} error: {e}")
            continue
    
    print(f"Worker {worker_id} completed: processed {processed_count} casts")

def main():
    print("Starting FAST cast classification with multiprocessing...")
    print(f"Using {mp.cpu_count()} available cores, targeting 10 cores for processing")
    start_time = time.time()
    
    # Load casts
    casts = load_casts()
    
    # Configuration
    num_workers = min(10, mp.cpu_count())  # Use up to 10 cores
    batch_size = 25  # Same as original for consistency
    total_rpm_limit = 10000  # Total rate limit
    safety_factor = 0.8  # Use 80% of limit for safety
    rpm_per_worker = int((total_rpm_limit * safety_factor) / num_workers)
    
    print(f"\nConfiguration:")
    print(f"  Workers: {num_workers}")
    print(f"  Batch size: {batch_size}")
    print(f"  RPM per worker: {rpm_per_worker}")
    print(f"  Total target RPM: {rpm_per_worker * num_workers}")
    
    # Create queues for communication
    input_queue = mp.Queue()
    output_queue = mp.Queue()
    
    # Prepare batches and add to input queue
    batches = []
    for i in range(0, len(casts), batch_size):
        batch = casts[i:i+batch_size]
        batches.append((i // batch_size, batch))
        input_queue.put((i // batch_size, batch))
    
    # Add poison pills for workers to exit
    for _ in range(num_workers):
        input_queue.put(None)
    
    total_batches = len(batches)
    print(f"\nProcessing {len(casts):,} casts in {total_batches} batches...")
    
    # Start worker processes
    processes = []
    for i in range(num_workers):
        p = mp.Process(
            target=worker_process,
            args=(i, input_queue, output_queue, len(casts), rpm_per_worker)
        )
        p.start()
        processes.append(p)
    
    # Collect results with progress bar
    results = {}
    first_sample_printed = False
    
    with tqdm(total=len(casts), desc="Classifying casts", unit="cast") as pbar:
        completed_batches = 0
        
        while completed_batches < total_batches:
            try:
                # Get result from output queue
                batch_idx, classifications = output_queue.get(timeout=1)
                
                if classifications:
                    results[batch_idx] = classifications
                    
                    # Print first sample
                    if not first_sample_printed and classifications:
                        first_sample_printed = True
                        sample = classifications[0]
                        original_batch = batches[batch_idx][1]
                        original_cast = next(c for c in original_batch if c['Hash'] == sample.cast_hash)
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
                    # Batch failed
                    pbar.update(len(batches[batch_idx][1]))
                
                completed_batches += 1
                
            except Empty:
                continue
            except Exception as e:
                print(f"Error collecting results: {e}")
                continue
    
    # Wait for all workers to complete
    for p in processes:
        p.join()
    
    # Combine results in order
    all_classifications = []
    for i in sorted(results.keys()):
        if results[i]:
            all_classifications.extend(results[i])
    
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
    output_file = "classified_casts_fast.json"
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
    print(f"Speed improvement: ~{num_workers}x theoretical speedup with {num_workers} workers")
    print(f"Output saved to: {Path(output_file).absolute()}")

if __name__ == "__main__":
    main()