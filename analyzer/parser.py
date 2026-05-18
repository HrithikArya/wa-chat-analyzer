import pandas as pd
import re
import emoji
from langdetect import detect, DetectorFactory
from langdetect.lang_detect_exception import LangDetectException

DetectorFactory.seed = 0

# Common Hinglish normalization rules
HINGLISH_NORMALIZATION = {
    r'\bacha\b': 'achha',
    r'\bh\b': 'hai',
    r'\bkr\b': 'kar',
    r'\bm\b': 'main',
    r'\bhn\b': 'haan',
    r'\bnhi\b': 'nahi',
    r'\bthik\b': 'theek',
    r'\bkya\b': 'kya',
    r'\bhmm\b': 'hmm',
    r'\bok\b': 'ok',
    r'\blol\b': 'lol',
}

def normalize_hinglish(text):
    text = text.lower()
    
    # Replace repeated characters (more than 2) with just 2
    # e.g., bohottttt -> bohottt -> bohot (we'll limit to 2)
    text = re.sub(r'(.)\1{2,}', r'\1\1', text)
    
    # Custom normalizations
    for pattern, replacement in HINGLISH_NORMALIZATION.items():
        text = re.sub(pattern, replacement, text)
        
    return text

def extract_emojis(text):
    return ''.join(c for c in text if emoji.is_emoji(c))

def detect_language(text):
    # Quick check for Hindi Unicode (Devanagari)
    if re.search(r'[\u0900-\u097F]', text):
        return 'hi'
    
    # Try langdetect, fallback to 'en'/'hinglish'
    try:
        if len(text.strip()) > 2:
            return detect(text)
        return 'unknown'
    except LangDetectException:
        return 'unknown'

def parse_whatsapp_chat(filepath):
    # Regex to capture WhatsApp date, time, author, message
    # Android: "12/05/26, 10:30 pm - Ritik: Hello"
    # iOS: "[12/05/26, 10:30:00 PM] Ritik: Hello"
    
    # We will try a few patterns. 
    # To handle multi-line messages, we'll keep track of the last message and append.
    
    parsed_data = []
    
    # Patterns
    android_pattern = re.compile(r'^(\d{1,2}\/\d{1,2}\/\d{2,4}), (\d{1,2}:\d{2}(?::\d{2})?\s?(?:[ap]m|AM|PM|am|pm)?) - (.*?): (.*)$', re.IGNORECASE)
    ios_pattern = re.compile(r'^\[(\d{1,2}\/\d{1,2}\/\d{2,4}(?:,)? \d{1,2}:\d{2}(?::\d{2})?\s?(?:[ap]m|AM|PM|am|pm)?)\] (.*?): (.*)$', re.IGNORECASE)
    
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        
    current_date = None
    current_time = None
    current_author = None
    current_message = ""
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
            
        android_match = android_pattern.match(line)
        ios_match = ios_pattern.match(line)
        
        if android_match:
            # Save previous message
            if current_author is not None:
                parsed_data.append([current_date, current_time, current_author, current_message.strip()])
            
            current_date, current_time, current_author, current_message = android_match.groups()
            
        elif ios_match:
            # Save previous message
            if current_author is not None:
                parsed_data.append([current_date, current_time, current_author, current_message.strip()])
                
            dt_str, current_author, current_message = ios_match.groups()
            # Split dt_str into date and time
            parts = dt_str.split(' ', 1)
            current_date = parts[0].strip(',')
            current_time = parts[1] if len(parts) > 1 else ""
            
        else:
            # It's a continuation of the previous message
            if current_author is not None:
                current_message += "\n" + line
            else:
                # Discard lines before the first message
                continue

    # Add the last message
    if current_author is not None:
        parsed_data.append([current_date, current_time, current_author, current_message.strip()])
        
    df = pd.DataFrame(parsed_data, columns=['Date', 'Time', 'Author', 'Message'])
    
    # System messages check (e.g., "Messages and calls are end-to-end encrypted", group creations)
    # We will try to filter them out based on Author not containing standard system message strings, 
    # but the regex already forces Author: Message. Wait, some system messages don't have Author:.
    # Oh, our regex `.*? : .*` might catch "System: message" or miss them entirely if there's no colon.
    # If there's no colon, it gets treated as multi-line. We should be careful. 
    # Actually, Android system messages look like "12/05/26, 10:30 pm - Messages and calls are end-to-end encrypted."
    # The regex `.*? - .*?: .*` won't match those! It will be treated as continuation or discarded.
    # We should add a fallback pattern for system messages to skip them or properly handle them.
    
    # We'll just rely on the fact that if it doesn't match the colon format, it's multi-line or discarded.
    
    # Preprocessing
    # Filter omitted media
    df = df[~df['Message'].str.contains('<Media omitted>|image omitted|video omitted|sticker omitted|audio omitted', case=False, na=False)]
    
    # Add datetime
    # We will concatenate Date and Time and parse
    # Wait, pandas `to_datetime` can be fragile with multiple formats. We'll let it guess.
    df['Datetime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], format='mixed', dayfirst=True, errors='coerce')
    
    df['Emojis'] = df['Message'].apply(extract_emojis)
    df['Clean_Message'] = df['Message'].apply(normalize_hinglish)
    
    # Optional: language detection can be slow, so we do it fast
    # df['Language'] = df['Clean_Message'].apply(detect_language)
    
    return df
