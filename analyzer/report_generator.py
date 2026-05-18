import os
from jinja2 import Environment, FileSystemLoader
import pandas as pd

def generate_report(df, visualizations, output_path="output/report.html"):
    # Basic statistics
    total_messages = len(df)
    unique_users = df['Author'].nunique()
    start_date = df['Datetime'].min().strftime('%Y-%m-%d') if not pd.isnull(df['Datetime'].min()) else "Unknown"
    end_date = df['Datetime'].max().strftime('%Y-%m-%d') if not pd.isnull(df['Datetime'].max()) else "Unknown"
    
    # Toxicity Stats
    toxic_count = int(df['Is_Toxic'].sum()) if 'Is_Toxic' in df.columns else 0
    toxicity_percent = round((toxic_count / total_messages) * 100, 2) if total_messages > 0 else 0
    
    # Sentiment Stats
    pos_count = len(df[df['Sentiment_Label'] == 'Positive']) if 'Sentiment_Label' in df.columns else 0
    neg_count = len(df[df['Sentiment_Label'] == 'Negative']) if 'Sentiment_Label' in df.columns else 0
    
    template_dir = os.path.join(os.path.dirname(__file__), '..', 'templates')
    env = Environment(loader=FileSystemLoader(template_dir))
    template = env.get_template('report_template.html')
    
    html_out = template.render(
        total_messages=total_messages,
        unique_users=unique_users,
        start_date=start_date,
        end_date=end_date,
        toxic_count=toxic_count,
        toxicity_percent=toxicity_percent,
        pos_count=pos_count,
        neg_count=neg_count,
        **visualizations
    )
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_out)
        
    # Save datasets
    df.to_csv("output/processed_chat.csv", index=False)
    
    return output_path
