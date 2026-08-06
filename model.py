import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class Vocabulary:
    def __init__(self):
        self.word2id = {"<UNK>": 0}
        self.id2word = {0: "<UNK>"}
        self.word2freq = {"<UNK>": 0}
        self.size = 1
        self.unigram_probs = None
    
    def add_word(self, word):
        if word not in self.word2id:
            self.word2id[word] = self.size
            self.id2word[self.size] = word
            self.word2freq[word] = 1
            self.size += 1
        else:
            self.word2freq[word] += 1
    
    def add_text(self, text):
        if isinstance(text, list): # Handle both string and list of tokens
            words = text
        else:
            words = text.split()
        for word in words:
            self.add_word(word)

    def encode(self, sentence):
        return [self.word2id.get(word, 0) for word in sentence.split()]

class CBOW(nn.Module):
    def __init__(self, V, d):
        super(CBOW, self).__init__()
        self.P = nn.Embedding(V, d, padding_idx=0) 
        self.Q = nn.Linear(d, V, bias=False) 

        nn.init.xavier_uniform_(self.P.weight)
        nn.init.xavier_uniform_(self.Q.weight)

    def forward(self, context):
        w_embeds = self.P(context) 
        mask = (context != 0).float().unsqueeze(2) # (batch, window, 1)
        h = (w_embeds * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        return h
    
    def loss(self, h, target_word_id, neg_samples):
        target_vectors = self.Q.weight[target_word_id]
        negative_vectors = self.Q.weight[neg_samples]
        
        pos_scores = torch.sum(h * target_vectors, dim=1)
        neg_scores = torch.bmm(negative_vectors, h.unsqueeze(2)).squeeze(2)
        
        return -(F.logsigmoid(pos_scores) + torch.sum(F.logsigmoid(-neg_scores), dim=1)).mean()
    
    def most_similar(self,word,vocab):
        # a funtion just to print the top 10 words similar to the current word, shouldnt be used for gradfient caluclatuons
        with torch.no_grad():
            word_id = vocab.word2id.get(word, 0)
            if word_id == 0:
                print(f"Word '{word}' not in vocabulary.")
                return []
            
            target_vector = self.P.weight[word_id]
            target_vector /= torch.norm(target_vector) + 1e-10
            
            all_vectors = self.P.weight
            all_vectors /= torch.norm(all_vectors, dim=1, keepdim=True) + 1e-10
            
            similarities = torch.matmul(all_vectors, target_vector)
            topk = torch.topk(similarities, k=10)
            
            similar_words = [(vocab.id2word[idx.item()], sim.item()) for idx, sim in zip(topk.indices, topk.values)]
            return similar_words



