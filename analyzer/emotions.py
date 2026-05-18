import torch
from transformers import pipeline
import pandas as pd

# Using a generic emotion model.
# Since we might not have a perfect offline Hinglish emotion model easily, 
# we rely on translation/transliteration or an English one for now, 
# but a multilingual model like 'j-hartmann/emotion-english-distilroberta-base' is popular.
# We will just use 'j-hartmann/emotion-english-distilroberta-base' and map it.

MODEL_NAME = "j-hartmann/emotion-english-distilroberta-base"

try:
    emotion_classifier = pipeline("text-classification", model=MODEL_NAME, top_k=None, device=0 if torch.cuda.is_available() else -1, model_kwargs={"local_files_only": True})
except Exception:
    emotion_classifier = pipeline("text-classification", model=MODEL_NAME, top_k=None, device=0 if torch.cuda.is_available() else -1)

# Custom Hinglish emotion mapping to enhance accuracy
HINGLISH_EMOTIONS = {
    'gussa': 'anger',
    'pagal': 'anger',
    'khush': 'joy',
    'mast': 'joy',
    'sad': 'sadness',
    'dukhi': 'sadness',
    'dar': 'fear',
    'surprise': 'surprise'
}

def get_dominant_emotion(text):
    text_lower = str(text).lower()
    
    # Simple rule-based override for Hinglish words
    for word, emotion in HINGLISH_EMOTIONS.items():
        if word in text_lower:
            return emotion
            
    # Otherwise use model
    try:
        preds = emotion_classifier(text[:512])
        # pipeline returns a list of lists when top_k=None: [[{'label': 'anger', 'score': 0.9}, ...]]
        # Sort by score
        sorted_preds = sorted(preds[0], key=lambda x: x['score'], reverse=True)
        return sorted_preds[0]['label']
    except Exception:
        return 'neutral'

def add_emotions_to_df(df):
    if df.empty:
        return df
        
    df['Emotion'] = df['Clean_Message'].apply(get_dominant_emotion)
    return df
