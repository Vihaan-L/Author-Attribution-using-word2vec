import json
import sys
import os
import torch
import torch.optim as optim
import pickle
import re
import numpy as np
import random
from model import CBOW, Vocabulary
from k_means_constrained import KMeansConstrained
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
def preprocess(text):
    text = re.sub(r'\b\d+\.\d+\b', '^', text)
    text = re.sub(r'\b\d+\b', '@', text)
    text = re.sub(r'([^\w\s])', r' \1 ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text  
def get_text_embedding(text, model, vocab):
    word_ids = vocab.encode(preprocess(text))  
    valid_ids = [wid for wid in word_ids if wid != 0]
    if not valid_ids: 
        valid_ids = word_ids 
    if not valid_ids:
        return torch.zeros(model.P.weight.shape[1]).to(device)
    with torch.no_grad():
        indices = torch.tensor(valid_ids).to(device)
        vecs = model.P(indices)
        avg_vec = torch.mean(vecs, dim=0)
        norm = torch.norm(avg_vec)
        if norm > 0:
            avg_vec = avg_vec / norm
        return avg_vec
def finetune_on_test_data(model, chunks, vocab, epochs=5, batch_size=128):
    model.train()
    optimizer = optim.Adam(model.parameters(), lr=0.0002)
    print("Creating training pairs from test data...")
    training_pairs = []
    max_window = 5
    for chunk in chunks:
        preprocessed = preprocess(chunk)
        sentences = preprocessed.split('.')
        sentences = [s.strip() + ' .' for s in sentences if s.strip()]
        for sentence in sentences:
            encoded = vocab.encode(sentence)
            n = len(encoded)
            for j in range(n):
                target = encoded[j]
                window = random.randint(1, max_window)
                start = max(0, j - window)
                end = min(n, j + window + 1)
                context = encoded[start:j] + encoded[j+1:end]
                if not context:
                    continue
                pad_len = (2 * max_window) - len(context)
                if pad_len > 0:
                    context = context + [0] * pad_len
                elif len(context) > 2 * max_window:
                    context = context[:2 * max_window]
                training_pairs.append((context, target))
    if not training_pairs:
        print("No training pairs generated. Skipping fine-tuning.")
        return
    print(f"Generated {len(training_pairs)} training pairs from test data.")
    print(f"Fine-tuning for {epochs} epochs with batch size {batch_size}...")
    contexts_list = [pair[0] for pair in training_pairs]
    targets_list = [pair[1] for pair in training_pairs]
    contexts_tensor = torch.tensor(contexts_list, dtype=torch.long)
    targets_tensor = torch.tensor(targets_list, dtype=torch.long)
    for epoch in range(epochs):
        indices = torch.randperm(len(training_pairs))
        contexts_shuffled = contexts_tensor[indices]
        targets_shuffled = targets_tensor[indices]
        total_loss = 0
        num_batches = 0
        for i in range(0, len(training_pairs), batch_size):
            batch_contexts = contexts_shuffled[i:i+batch_size].to(device)
            batch_targets = targets_shuffled[i:i+batch_size].to(device)
            optimizer.zero_grad()
            h = model(batch_contexts)
            neg_samples = torch.randint(0, vocab.size, 
                                       (batch_targets.size(0), 5), 
                                       dtype=torch.long, device=device)
            loss = model.loss(h, batch_targets, neg_samples)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            num_batches += 1
        avg_loss = total_loss / num_batches if num_batches > 0 else 0
        print(f"  Epoch {epoch + 1}/{epochs}, Loss: {avg_loss:.4f}")
    print("Fine-tuning complete.")
def main():
    if len(sys.argv) < 3:
        print("Usage: python inference_task2.py <input_json> <output_dir>")
        sys.exit(1)
    input_file = sys.argv[1]
    output_dir = sys.argv[2]
    MODEL_PATH = './model/cbow_model.pth'
    VOCAB_PATH = './preprocessed_data/vocab.pkl'
    print("Loading resources...")
    with open(VOCAB_PATH, 'rb') as f:
        vocab = pickle.load(f)
    model = CBOW(vocab.size, 200)
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        print("Loaded pre-trained model.")
    else:
        print("Warning: Model file not found. Initializing random weights.")
    model.to(device)
    print(f"Reading input: {input_file}")
    with open(input_file, 'r') as f:
        data = json.load(f)
    k = data['num_authors']
    m = data['min_chunks_per_author'] 
    chunks = data['chunks']
    print(f"Task: Cluster {len(chunks)} chunks into {k} authors (min {m} chunks/author)")
    finetune_on_test_data(model, chunks, vocab, epochs=5, batch_size=128)
    model.eval()
    print("\nGenerating embeddings for clustering...")
    embeddings_list = []
    for i, chunk in enumerate(chunks):
        vec = get_text_embedding(chunk, model, vocab)
        embeddings_list.append(vec)
        if (i + 1) % 100 == 0:
            print(f"  Processed {i + 1}/{len(chunks)} chunks")
    X = torch.stack(embeddings_list).cpu().numpy()
    print(f"\nRunning Constrained K-Means: k={k}, min_size={m}...")
    clf = KMeansConstrained(
        n_clusters=k,
        size_min=m,
        random_state=42,
        max_iter=300
    )
    predictions = clf.fit_predict(X)
    cluster_ids = predictions.tolist()
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, 'task2_predictions.json')
    print(f"\nWriting results to {output_path}")
    with open(output_path, 'w') as f:
        json.dump(cluster_ids, f)
    print("Done.")
if __name__ == '__main__':
    main()