import os
import re
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report, accuracy_score

# 1. Text cleaning helper function
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    return text.strip()

# 2. Load and prepare dataset
df = pd.read_csv('spam.csv', encoding='latin-1')[['v1', 'v2']]
df.columns = ['label', 'message']
df['label'] = df['label'].map({'ham': 0, 'spam': 1})
df['cleaned_message'] = df['message'].apply(clean_text)

# 3. Stratified split to maintain spam/ham ratio
X_train, X_test, y_train, y_test = train_test_split(
    df['cleaned_message'], df['label'], test_size=0.2, random_state=42, stratify=df['label']
)

# 4. Feature extraction with n-grams (unigrams and bigrams)
vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1, 2), max_features=5000)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# 5. Train balanced LinearSVC with probability calibration
base_svc = LinearSVC(class_weight='balanced', random_state=42)
model = CalibratedClassifierCV(base_svc)
model.fit(X_train_tfidf, y_train)

# 6. Evaluate performance
predictions = model.predict(X_test_tfidf)
print(f"Test Accuracy: {accuracy_score(y_test, predictions):.4f}\n")
print("Classification Report:\n", classification_report(y_test, predictions, target_names=['Ham', 'Spam']))

# 7. Save model and vectorizer
os.makedirs('models', exist_ok=True)
joblib.dump(model, 'models/spam_model.pkl')
joblib.dump(vectorizer, 'models/tfidf_vectorizer.pkl')
print("Model and vectorizer saved successfully to 'models/' directory.")
