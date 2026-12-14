"""Step 1: Convert the BBC folder dataset (category/xxx.txt) into one CSV file."""
import os
import sys
import pandas as pd

# Path of the extracted 'bbc' folder (contains business/, tech/, sport/ ...)
BBC_DIR = sys.argv[1] if len(sys.argv) > 1 else "bbc"

rows = []
for category in sorted(os.listdir(BBC_DIR)):
    folder = os.path.join(BBC_DIR, category)
    if not os.path.isdir(folder):
        continue
    for fname in sorted(os.listdir(folder)):
        path = os.path.join(folder, fname)
        try:
            with open(path, encoding="utf-8") as f:
                text = f.read()
        except UnicodeDecodeError:
            with open(path, encoding="latin-1") as f:
                text = f.read()
        rows.append({"text": text.strip(), "category": category})

df = pd.DataFrame(rows)
df.to_csv("bbc_news.csv", index=False)
print("Saved bbc_news.csv ->", df.shape)
print(df["category"].value_counts())
