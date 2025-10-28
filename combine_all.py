import pandas as pd
from pathlib import Path

# Set the base CSV_Out folder
base_dir = Path(r"C:\Users\shash\OneDrive\Desktop\pj1\5. Battery Data Set\CSV_Out")

# Find all *_all_cycles_combined.csv files
files = list(base_dir.rglob("*_all_cycles_combined.csv"))

all_dfs = []
for f in files:
    try:
        df = pd.read_csv(f)
        df["source_file"] = f.stem  # Add column to know which file it came from
        all_dfs.append(df)
        print(f"Loaded: {f}")
    except Exception as e:
        print(f"Error loading {f}: {e}")

# Combine into one DataFrame
if all_dfs:
    combined_df = pd.concat(all_dfs, ignore_index=True)
    output_file = base_dir / "ALL_Batteries_all_cycles_combined.csv"
    combined_df.to_csv(output_file, index=False)
    print(f"\n✅ Combined CSV saved at: {output_file}")
else:
    print("No matching files found.")
