import pandas as pd

# Since offline models for toxicity in Hinglish might be heavy, we'll implement a robust
# rule-based approach for toxicity combined with vaderSentiment for English fallback,
# or we can use a light model. Here, a rule-based + simple heuristic approach for Hinglish is highly effective.

TOXIC_WORDS_HINGLISH = [
    'pagal', 'dimag kharab', 'faltu', 'bakwas', 'idiot', 'stupid', 'kutta', 
    'kaminey', 'harami', 'chutiya', 'bhosadike', 'madarchod', 'behenchod', 
    'gandu', 'saale', 'kutiya', 'bitch', 'fuck', 'shit', 'asshole', 'bastard', 'gadha'
]

def analyze_toxicity(text):
    text_lower = str(text).lower()
    
    # Count occurrences
    toxic_count = sum(1 for word in TOXIC_WORDS_HINGLISH if word in text_lower)
    
    is_toxic = toxic_count > 0
    toxicity_score = min(1.0, toxic_count * 0.3)  # simple scoring
    
    return is_toxic, toxicity_score

def add_toxicity_to_df(df):
    if df.empty:
        return df
        
    toxicity_results = df['Clean_Message'].apply(analyze_toxicity)
    
    df['Is_Toxic'] = [res[0] for res in toxicity_results]
    df['Toxicity_Score'] = [res[1] for res in toxicity_results]
    
    return df
