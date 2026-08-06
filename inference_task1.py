import json
import sys
import os
import torch
import pickle
import re
import numpy as np
from model import CBOW, Vocabulary


device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def preprocess(text):
    """
    Standard preprocessing to match training data.
    """
    text = re.sub(r'\b\d+\.\d+\b', '^', text)
    text = re.sub(r'\b\d+\b', '@', text)
    text = re.sub(r'([^\w\s])', r' \1 ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text.lower()

def get_text_embedding(text, model, vocab):
    """
    Generates a document embedding by averaging the word vectors 
    of the tokens in the text (Mean Pooling).
    """
    tokens = preprocess(text).split()
    
    # Convert tokens to indices
    word_ids = [vocab.word2id.get(w, 0) for w in tokens]
    
    # Filter out unknowns (index 0) if possible to reduce noise
    valid_ids = [wid for wid in word_ids if wid != 0]
    if not valid_ids:
        valid_ids = word_ids # Fallback if only unknowns exist
        
    if not valid_ids:
        return np.zeros(model.P.weight.shape[1])

    # Get embeddings
    with torch.no_grad():
        indices = torch.tensor(valid_ids).to(device)
        vecs = model.P(indices) # (len, dim)
        avg_vec = torch.mean(vecs, dim=0) # (dim,)
        return avg_vec.cpu().numpy()

def compute_cosine_similarity(vec1, vec2):
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return np.dot(vec1, vec2) / (norm1 * norm2)


def main():
    if len(sys.argv) < 3:
        print("Usage: python inference_task1.py <input_json> <output_dir>")
        sys.exit(1)
        
    input_file = sys.argv[1]
    output_dir = sys.argv[2]
    
    MODEL_PATH = './model/cbow_model.pth'
    VOCAB_PATH = './preprocessed_data/vocab.pkl'
    
    print(f"Loading vocabulary from {VOCAB_PATH}...")
    with open(VOCAB_PATH, 'rb') as f:
        vocab = pickle.load(f)

    print(f"Loading model from {MODEL_PATH}...")
    model = CBOW(vocab.size, 200)
    
    # Load weights
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()

    print(f"Processing input file: {input_file}")
    with open(input_file, 'r') as f:
        data = json.load(f)
        # Handle both single dict or list of dicts
        problems = [data] if isinstance(data, dict) else data

    results = []
    
    for problem in problems:
        query_id = problem['query_id']
        query_text = problem['query_text']
        candidates = problem['candidates']
        
        # Embed Query
        query_vec = get_text_embedding(query_text, model, vocab)
        
        # Score Candidates
        candidate_scores = []
        for cand_id, cand_text in candidates.items():
            cand_vec = get_text_embedding(cand_text, model, vocab)
            score = compute_cosine_similarity(query_vec, cand_vec)
            candidate_scores.append((cand_id, score))
        
        # Rank: High similarity first
        candidate_scores.sort(key=lambda x: x[1], reverse=True)
        ranked_candidate_ids = [cand_id for cand_id, score in candidate_scores]
        
        results.append({
            "query_id": query_id,
            "ranked_candidates": ranked_candidate_ids
        })

    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, 'task1_predictions.jsonl')
    
    print(f"Writing results to {output_path}")
    with open(output_path, 'w') as f:
        for res in results:
            f.write(json.dumps(res) + '\n')
            
    print("Done.")

if __name__ == '__main__':
    main()