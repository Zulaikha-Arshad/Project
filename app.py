import joblib
import numpy as np
import pandas as pd
import streamlit as st
from utils import clean_text

st.set_page_config(page_title="BBC News Classifier", page_icon="📰", layout="centered")


@st.cache_resource
def load_artifacts():
    return joblib.load("models/model.pkl"), joblib.load("models/vectorizer.pkl")


model, vectorizer = load_artifacts()

EMOJI = {"business": "💼", "entertainment": "🎬", "politics": "🏛️", "sport": "⚽", "tech": "💻"}

st.title("📰 BBC News Article Classifier")
st.write("Paste a news article or headline and the model will predict whether it is about "
         "**business, entertainment, politics, sport or tech**.")

examples = {
    "-- choose an example --": "",
    "Sport": "Chelsea won 2-0 against Arsenal in the Premier League with two late goals from the striker.",
    "Business": "The central bank raised interest rates as inflation and rising oil prices hit company profits and the stock market.",
    "Tech": "The company launched a new smartphone with faster processor, better software and improved internet security.",
    "Politics": "The prime minister told parliament that the government will introduce a new election bill after the opposition vote.",
    "Entertainment": "The film won three Oscars and the actor thanked the director during the award ceremony.",
}
choice = st.selectbox("Try an example", list(examples.keys()))
text = st.text_area("Enter your text", value=examples[choice], height=180,
                    placeholder="Type or paste a news article here...")

if st.button("Predict", type="primary"):
    if len(text.split()) < 3:
        st.warning("Please enter at least a few words.")
    else:
        vec = vectorizer.transform([clean_text(text)])
        pred = model.predict(vec)[0]
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(vec)[0]
        else:  # LinearSVC has no probabilities -> softmax over decision scores
            s = model.decision_function(vec)[0]
            probs = np.exp(s - s.max()) / np.exp(s - s.max()).sum()

        st.success(f"Predicted category: {EMOJI.get(pred, '')} **{pred.upper()}**")
        st.metric("Confidence", f"{probs.max() * 100:.1f}%")
        chart = pd.DataFrame({"Category": model.classes_, "Probability": probs}).set_index("Category")
        st.bar_chart(chart)
        with st.expander("Show all probabilities"):
            st.dataframe(chart.sort_values("Probability", ascending=False).style.format("{:.2%}"))

st.caption("Model trained on the BBC News dataset (2,225 articles) using TF-IDF + ML.")
