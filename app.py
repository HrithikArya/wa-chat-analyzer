import os
import sys
import glob

from analyzer.parser import parse_whatsapp_chat
from analyzer.sentiment import add_sentiment_to_df
from analyzer.emotions import add_emotions_to_df
from analyzer.toxicity import add_toxicity_to_df
from analyzer.visualization import get_all_visualizations
from analyzer.report_generator import generate_report

def main():
    input_dir = "input"
    output_dir = "output"
    
    os.makedirs(input_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)
    
    # Find txt files in input directory
    txt_files = glob.glob(os.path.join(input_dir, "*.txt"))
    
    if not txt_files:
        print("No .txt files found in the 'input/' directory.")
        print("Please export your WhatsApp chat and place the .txt file in the 'input/' folder.")
        sys.exit(1)
        
    for filepath in txt_files:
        filename = os.path.basename(filepath)
        print(f"Processing '{filename}'...")
        
        try:
            # 1. Parse Chat
            print("  - Parsing chat and standardizing Hinglish...")
            df = parse_whatsapp_chat(filepath)
            if df.empty:
                print(f"  - Warning: '{filename}' contains no parsable messages.")
                continue
                
            # 2. Add AI Inference
            print("  - Running Sentiment Analysis...")
            df = add_sentiment_to_df(df)
            
            print("  - Running Emotion Detection...")
            df = add_emotions_to_df(df)
            
            print("  - Running Toxicity Detection...")
            df = add_toxicity_to_df(df)
            
            # 3. Generate Visualizations
            print("  - Generating interactive visualizations...")
            viz = get_all_visualizations(df)
            
            # 4. Generate Report
            print("  - Generating HTML report...")
            report_filename = f"report_{os.path.splitext(filename)[0]}.html"
            report_path = os.path.join(output_dir, report_filename)
            
            generate_report(df, viz, output_path=report_path)
            
            print(f"✅ Success! Report generated at: {report_path}")
            
        except Exception as e:
            print(f"❌ Error processing '{filename}': {str(e)}")

if __name__ == "__main__":
    main()
