import re
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_stemmer = PorterStemmer()


def clean_text(text: str) -> str:
    """Lowercase -> remove urls/html/numbers/punctuation -> remove stopwords -> stemming."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)   # urls
    text = re.sub(r"<.*?>", " ", text)            # html tags
    text = re.sub(r"[^a-z\s]", " ", text)         # numbers, punctuation, symbols
    tokens = [_stemmer.stem(w) for w in text.split()
              if w not in ENGLISH_STOP_WORDS and len(w) > 2]
    return " ".join(tokens)
