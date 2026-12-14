# 📰 BBC News Article Classifier

A multiclass NLP text classification project that predicts the category of a news article (business, entertainment, politics, sport or tech) using machine learning, deployed as a Streamlit web app.

## 🔗 Important Links
- **Live App:** https://project-sdkcggmdia63k5fldnfri2.streamlit.app/
- **GitHub Repository:** https://github.com/Zulaikha-Arshad/Project
- **Dataset (Kaggle):** https://www.kaggle.com/datasets/shivamkushwaha/bbc-full-text-document-classification
- **Original Source:** D. Greene and P. Cunningham, ICML 2006 - http://mlg.ucd.ie/datasets/bbc.html

## 📊 Dataset
- 2,225 BBC news articles from 2004-2005
- 5 classes: business, entertainment, politics, sport, tech
- Input column: `text`
- Target column: `category`
- Missing values: none
- Duplicate articles: 98 found and removed, leaving 2,127 articles

## ⚙️ Methodology

**1. Data preparation:** The original dataset was stored as separate text files inside category folders. `prepare_data.py` combines them into a single CSV file (`bbc_news.csv`).

**2. Text preprocessing (`utils.py`):**
- Converted text to lowercase
- Removed URLs, HTML tags, numbers and punctuation
- Removed stopwords (common words like "the", "is", "and")
- Applied Porter stemming to reduce words to their root form (e.g. "running" becomes "run")

**3. Text representation:** TF-IDF (unigrams and bigrams, 10,000 features). It gives higher weight to words that are important in a document but rare across all documents.

**4. Models trained:**
- Multinomial Naive Bayes
- Logistic Regression
- Linear Support Vector Machine (SVM)

**5. Evaluation:** The data was split 80% training and 20% testing (stratified). Models were evaluated using Accuracy, Precision, Recall, F1-score and Confusion Matrix.

## 🏆 Results

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| **Logistic Regression (best)** | 98.83% | 98.85% | 98.83% | 98.83% |
| Linear SVM | 98.59% | 98.61% | 98.59% | 98.60% |
| Multinomial Naive Bayes | 97.65% | 97.67% | 97.65% | 97.66% |

**Best model:** Logistic Regression, selected because it has the highest F1-score. It is saved and used in the web app.

Confusion matrix images are in the files `cm_Logistic_Regression.png`, `cm_Linear_SVM.png` and `cm_Multinomial_Naive_Bayes.png`. The full comparison table is in `model_comparison.csv`.

## 🌐 Web App
The Streamlit app lets the user:
- Enter or paste a news article or headline
- See the predicted category
- See the confidence score and the probability of every category in a bar chart

## 📁 Project Files
| File | Purpose |
|---|---|
| `prepare_data.py` | Builds the CSV dataset from the BBC text folders |
| `train.py` | Preprocessing, training, evaluation and saving the best model |
| `utils.py` | Text cleaning function |
| `app.py` | Streamlit web application |
| `model.pkl` | Saved trained model (Logistic Regression) |
| `vectorizer.pkl` | Saved TF-IDF vectorizer |
| `bbc_news.csv` | Dataset |
| `requirements.txt` | Required Python libraries |
| `class_distribution.png`, `cm_*.png`, `model_comparison.csv` | Evaluation results |

## ▶️ Run Locally
    pip install -r requirements.txt
    python train.py
    streamlit run app.py

## 👤 Author
Zulaikha ArshadHERE>
