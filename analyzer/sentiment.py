import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import pandas as pd
import numpy as np
import os

# We use a multilingual model suitable for Hinglish and emojis
MODEL_NAME = "cardiffnlp/twitter-xlm-roberta-base-sentiment"

# Try to load local first, if it fails, download and cache
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, local_files_only=True)
except Exception:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

def analyze_sentiment_batch(texts, batch_size=32):
    results = []
    
    # Label mapping for twitter-xlm-roberta-base-sentiment
    # 0 -> Negative; 1 -> Neutral; 2 -> Positive
    
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        
        inputs = tokenizer(batch, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
        
        with torch.no_grad():
            outputs = model(**inputs)
            
        logits = outputs.logits
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        
        for prob in probs:
            neg, neu, pos = prob
            score = pos - neg # Custom sentiment score between -1 and 1
            
            label_idx = np.argmax(prob)
            if label_idx == 0:
                label = 'Negative'
            elif label_idx == 2:
                label = 'Positive'
            else:
                label = 'Neutral'
                
            confidence = prob[label_idx]
            
            results.append({
                'Sentiment_Label': label,
                'Sentiment_Score': score,
                'Sentiment_Confidence': confidence,
                'Pos_Prob': pos,
                'Neg_Prob': neg,
                'Neu_Prob': neu
            })
            
    return results

def add_sentiment_to_df(df):
    if df.empty:
        return df
        
    texts = df['Clean_Message'].fillna("").tolist()
    sentiment_data = analyze_sentiment_batch(texts)
    
    sentiment_df = pd.DataFrame(sentiment_data)
    
    # Concatenate the results
    return pd.concat([df.reset_index(drop=True), sentiment_df], axis=1)
