import pandas as pd
import re

# Load your training data
csv_path = "mphysio_advanced_complex_training.csv"
df = pd.read_csv(csv_path)

# Regex pattern to match any Chinese characters
chinese_pattern = re.compile(r'[\u4e00-\u9fff]')

print("Scanning dataset for Chinese contamination...")
contaminated_count = 0

for idx, row in df.iterrows():
    # Check the output column where the model responses are stored
    output_text = str(row['output'])
    if chinese_pattern.search(output_text):
        contaminated_count += 1
        print(f"\n[Row {idx}] Contaminated!")
        print(f"Input: {row['input'][:50]}...")
        
        # This replaces the specific phrase Gemma hallucinated with clean English
        # "M Physio提醒：在恢复期间..." -> "M Physio Reminder: During recovery..."
        fixed_text = re.sub(
            r'M Physio提醒：.*评估和治疗。', 
            'M Physio Reminder: During the recovery period, if acute pain worsens, swelling does not subside, or new severe symptoms occur, please proceed to the nearest emergency department immediately for further evaluation and treatment.', 
            output_text
        )
        df.at[idx, 'output'] = fixed_text

if contaminated_count > 0:
    # Save the clean dataset back over the old one
    df.to_csv(csv_path, index=False)
    print(f"\n Fixed {contaminated_count} contaminated rows and saved changes to {csv_path}!")
else:
    print("\nNo Chinese characters found in the raw text columns.")