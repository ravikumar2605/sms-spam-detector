import re
import joblib
import streamlit as st

# Page configuration
st.set_page_config(page_title="SMS Spam Detector", page_icon="📩", layout="centered")

# Load saved artifacts
@st.cache_resource
def load_artifacts():
    model = joblib.load('models/spam_model.pkl')
    vectorizer = joblib.load('models/tfidf_vectorizer.pkl')
    return model, vectorizer

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    return text.strip()

model, vectorizer = load_artifacts()

# UI Layout
st.title("📩 SMS Spam Detection App")
st.write("Enter an SMS message below to check whether it is legitimate (**Ham**) or unwanted (**Spam**).")

user_input = st.text_area("Message Text", height=150, placeholder="Type or paste an SMS here...")

if st.button("Analyze Message"):
    if user_input.strip() == "":
        st.warning("Please enter a message before analyzing.")
    else:
        cleaned = clean_text(user_input)
        vectorized = vectorizer.transform([cleaned])
        prediction = model.predict(vectorized)[0]
        probabilities = model.predict_proba(vectorized)[0]

        if prediction == 1:
            st.error(f"🚨 **SPAM DETECTED** (Confidence: {probabilities[1]*100:.2f}%)")
        else:
            st.success(f"✅ **LEGITIMATE MESSAGE / HAM** (Confidence: {probabilities[0]*100:.2f}%)")
