# BBC News Article Classifier (Multiclass NLP)

**Dataset:** BBC Full Text Document Classification (Kaggle) — 2,225 articles, 5 classes
Link: https://www.kaggle.com/datasets/shivamkushwaha/bbc-full-text-document-classification
Original source: D. Greene and P. Cunningham, ICML 2006 — http://mlg.ucd.ie/datasets/bbc.html

- Input column: `text` | Target column: `category` (business, entertainment, politics, sport, tech)
- Preprocessing: lowercase, URL/HTML/number/punctuation removal, stopword removal, Porter stemming
- Representation: TF-IDF (unigrams + bigrams, 10,000 features)
- Models: Multinomial Naive Bayes, Logistic Regression, Linear SVM
- Metrics: Accuracy, Precision, Recall, F1-score, Confusion Matrix (see `results/`)

## Run locally
```
pip install -r requirements.txt
python prepare_data.py "path/to/bbc"   # only needed to rebuild bbc_news.csv
python train.py
streamlit run app.py
```

Deployed app: <PASTE STREAMLIT LINK HERE>
GitHub: <PASTE REPO LINK HERE>
