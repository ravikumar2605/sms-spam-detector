import re
import joblib
import pandas as pd
import streamlit as st

# Page configuration
st.set_page_config(page_title="SMS Spam Detector", page_icon="📩", layout="centered")

# Load saved artifacts
@st.cache_resource
def load_artifacts():
    model = joblib.load('models/spam_model.pkl')
    vectorizer = joblib.load('models/tfidf_vectorizer.pkl')
    return model, vectorizer

# Load and cache spam/ham messages from CSV
@st.cache_data
def load_samples():

    df = pd.read_csv('spam.csv', encoding='latin-1')
    
    spam_msgs = df[df['v1'].str.lower() == 'spam']['v2'].dropna()
    ham_msgs = df[df['v1'].str.lower() == 'ham']['v2'].dropna()
    
    return spam_msgs, ham_msgs

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    return text.strip()

def set_random_message(series):
    st.session_state.msg_input = series.sample(1).iloc[0]

model, vectorizer = load_artifacts()
spam_msgs, ham_msgs = load_samples()

# UI Layout
st.title("📩 SMS Spam Detection App")
st.write("Enter an SMS message below to check whether it is legitimate (**Ham**) or unwanted (**Spam**).")

col1, col2 = st.columns(2)
col1.button("Sample Spam Message", on_click=set_random_message, args=(spam_msgs,))
col2.button("Sample Ham Message", on_click=set_random_message, args=(ham_msgs,))

user_input = st.text_area("Message Text", height=150, placeholder="Type or paste an SMS here...", key="msg_input")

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