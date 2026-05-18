import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
import pandas as pd
import io
import base64
import os

def plot_sentiment_timeline(df):
    if 'Datetime' not in df.columns or df.empty:
        return ""
    
    # Aggregate sentiment by day
    df_daily = df.set_index('Datetime').resample('D').agg({
        'Sentiment_Score': 'mean'
    }).reset_index()
    
    df_daily.dropna(inplace=True)
    
    fig = px.line(df_daily, x='Datetime', y='Sentiment_Score', title='Sentiment Timeline',
                  labels={'Sentiment_Score': 'Average Sentiment Score', 'Datetime': 'Date'},
                  template='plotly_dark')
    
    return fig.to_html(full_html=False, include_plotlyjs='cdn')

def plot_messages_per_day(df):
    if 'Datetime' not in df.columns or df.empty:
        return ""
        
    df_daily = df.set_index('Datetime').resample('D').size().reset_index(name='Message_Count')
    
    fig = px.bar(df_daily, x='Datetime', y='Message_Count', title='Messages per Day',
                 labels={'Message_Count': 'Number of Messages', 'Datetime': 'Date'},
                 template='plotly_dark')
    
    return fig.to_html(full_html=False, include_plotlyjs='cdn')

def plot_hourly_heatmap(df):
    if 'Datetime' not in df.columns or df.empty:
        return ""
        
    df['DayOfWeek'] = df['Datetime'].dt.day_name()
    df['Hour'] = df['Datetime'].dt.hour
    
    heatmap_data = df.groupby(['DayOfWeek', 'Hour']).size().reset_index(name='Count')
    heatmap_pivot = heatmap_data.pivot(index='DayOfWeek', columns='Hour', values='Count').fillna(0)
    
    days_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    heatmap_pivot = heatmap_pivot.reindex(days_order)
    
    fig = px.imshow(heatmap_pivot, title='Hourly Activity Heatmap',
                    labels=dict(x="Hour of Day", y="Day of Week", color="Message Count"),
                    template='plotly_dark', aspect="auto")
                    
    return fig.to_html(full_html=False, include_plotlyjs='cdn')

def plot_emotion_distribution(df):
    if 'Emotion' not in df.columns or df.empty:
        return ""
        
    emotion_counts = df['Emotion'].value_counts().reset_index()
    emotion_counts.columns = ['Emotion', 'Count']
    
    fig = px.pie(emotion_counts, names='Emotion', values='Count', title='Emotion Distribution',
                 template='plotly_dark')
                 
    return fig.to_html(full_html=False, include_plotlyjs='cdn')

def plot_user_participation(df):
    if 'Author' not in df.columns or df.empty:
        return ""
        
    author_counts = df['Author'].value_counts().reset_index()
    author_counts.columns = ['Author', 'Message Count']
    
    fig = px.bar(author_counts, x='Author', y='Message Count', title='User Participation',
                 template='plotly_dark', color='Author')
                 
    return fig.to_html(full_html=False, include_plotlyjs='cdn')

def generate_wordcloud(df):
    if df.empty:
        return ""
        
    text = " ".join(df['Clean_Message'].dropna().tolist())
    
    wordcloud = WordCloud(width=800, height=400, background_color='#1E1E1E', colormap='Blues').generate(text)
    
    img = io.BytesIO()
    wordcloud.to_image().save(img, format='PNG')
    img.seek(0)
    
    img_b64 = base64.b64encode(img.getvalue()).decode()
    return f'<img src="data:image/png;base64,{img_b64}" class="img-fluid rounded" alt="Word Cloud">'

def get_all_visualizations(df):
    return {
        'sentiment_timeline': plot_sentiment_timeline(df),
        'messages_per_day': plot_messages_per_day(df),
        'hourly_heatmap': plot_hourly_heatmap(df),
        'emotion_distribution': plot_emotion_distribution(df),
        'user_participation': plot_user_participation(df),
        'wordcloud': generate_wordcloud(df)
    }
