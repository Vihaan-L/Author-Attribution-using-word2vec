import torch
import pickle
import numpy as np
import time
import re
import os
import random
import sys
from torch.utils.data import DataLoader, TensorDataset
from model import CBOW, Vocabulary

os.makedirs('./preprocessed_data', exist_ok=True)
os.makedirs('./model', exist_ok=True)

v = Vocabulary()
text_author = []

if len(sys.argv) != 2:
    print("Usage: python train.py <data_dir>")
    sys.exit(1)
else:
    data_dir_path = sys.argv[1]

ct = 1
for filename in os.listdir(data_dir_path):
    if not filename.endswith('.txt'):
        continue
        
    path = os.path.join(data_dir_path, filename)
    if not os.path.exists(path): 
        continue
    
    print(f"Processing author {ct}...")
    ct += 1
    
    with open(path, 'r') as f:
        lines = f.readlines()
    
    clean_lines = []
    for line in lines:
        line = re.sub(r'\b\d+\.\d+\b', '^', line) 
        line = re.sub(r'\b\d+\b', '@', line)      
        line = re.sub(r'([^\w\s])', r' \1 ', line) 
        clean_lines.append(line.lower())
    
    full_text = " ".join(clean_lines)
    full_text = re.sub(r'\s+', ' ', full_text).strip()
    v.add_text(full_text)
    text_author.append(full_text) 

# 2. Generate Training Pairs (Context, Target)
data_list = []
max_window = 5

for text in text_author:
    
    sentences = text.split('.')
    sentences = [s + ' .' for s in sentences]

    for sentence in sentences:
        encoded = v.encode(sentence)
        n = len(encoded)
        
        for j in range(n):
            target = encoded[j]
            window = random.randint(1, max_window)
            

            start = max(0, j - window)
            end = min(n, j + window + 1)
            
            context = encoded[start:j] + encoded[j+1:end]
            
            if not context: continue

            pad_len = (2 * max_window) - len(context)
            if pad_len > 0:
                context = context + [0] * pad_len
                
            data_list.append(context + [target])
            
            if len(data_list) % 50000 == 0:
                print(f"Generated {len(data_list)} pairs...")

# Convert to NumPy
final_data = np.array(data_list, dtype=np.int32)

# Updated Paths to ./preprocessed_data
np.save('./preprocessed_data/train_data.npy', final_data)

with open('./preprocessed_data/vocab.pkl', 'wb') as f:
    pickle.dump(v, f)

start = time.perf_counter()

# 1. Load Preprocessed Data
# Expecting final_data shape: (N, 10 context words + 1 target )
raw_data = final_data
all_tensors = torch.from_numpy(raw_data).long()

# Slicing based on the 10-word padded context window
contexts = all_tensors[:, :10]
targets = all_tensors[:, 10]

dataset = TensorDataset(contexts, targets)
dataloader = DataLoader(dataset, batch_size=256, shuffle=True)

vocab = v

# Detect hardware acceleration
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Training on: {device}")

model = CBOW(vocab.size, 200).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.002)

print("Model initialized, starting training")

prev_loss = float('inf')
epochs = 4
flag = False

for epoch in range(epochs):
    e_start = time.perf_counter()
    
    model.train()
    total_loss = 0
    print(f"starting epoch {epoch + 1}")
    
    for context, target in dataloader:
        # Time-based stopping criteria (25 minutes)
        cur = time.perf_counter()
        if cur - start > 25 * 60:
            print("Time limit reached. Stopping training.")
            flag = True
            break
            
        context = context.to(device)
        target = target.to(device)
        
        optimizer.zero_grad()
        
        h = model(context)
        
        batch_size = target.size(0)
        
        neg_samples = torch.randint(0, vocab.size, (batch_size, 5), dtype=torch.long, device=device)
        
        loss = model.loss(h, target, neg_samples)
        
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        
    e_end = time.perf_counter()
    print(f"Epoch {epoch + 1} completed in {e_end - e_start:.2f} seconds.")
    
    if flag:
        break

    avg_loss = total_loss / len(dataloader)
    print(f'Epoch {epoch + 1}/100, Loss: {avg_loss:.4f}')  
    
    if abs(prev_loss - avg_loss) < 0.001:
        print("Converged. Early stopping.")
        break
    prev_loss = avg_loss

end = time.perf_counter()
print(f"Total time taken is {end - start:.2f} seconds")  

torch.save(model.state_dict(), './model/cbow_model.pth')