# 📱 SMS Spam Detection using Machine Learning

An end-to-end Natural Language Processing (NLP) and Machine Learning project that classifies SMS text messages as either **Spam** or **Ham** (legitimate) with high precision.

## 🎯 Project Overview
With the rise of mobile messaging, unsolicited spam and phishing texts have become a major issue. This project builds a complete text classification pipeline—from raw text preprocessing and feature engineering to model comparison and evaluation—to accurately filter out unwanted SMS messages while minimizing false positives.

## 📊 Dataset
* **Source:** [SMS Spam Collection Dataset](https://kaggle.com) (UCI Machine Learning Repository / Kaggle)
* **Size:** ~5,574 labeled English SMS messages (`ham` vs. `spam`)

## 🛠️ Tech Stack
* **Language:** Python 3.x
* **Data Manipulation:** Pandas, NumPy
* **NLP & Text Processing:** NLTK (Tokenization, Stopwords Removal, Stemming), Scikit-Learn (`TfidfVectorizer` / `CountVectorizer`)
* **Machine Learning:** Scikit-Learn (Multinomial Naive Bayes, Support Vector Classifier, Logistic Regression, Random Forest)
* **Visualization:** Matplotlib, Seaborn, WordCloud

## ⚙️ Methodology & Pipeline
1. **Data Cleaning:** Removed null values, dropped duplicate records, and encoded target labels (`0` for Ham, `1` for Spam).
2. **Exploratory Data Analysis (EDA):** Analyzed class distribution, message character/word counts, and generated word clouds for frequent spam keywords.
3. **Text Preprocessing:** Converted text to lowercase, removed punctuation and special characters, filtered out stopwords, and applied Porter Stemming.
4. **Feature Extraction:** Transformed cleaned text into numerical feature vectors using TF-IDF Vectorization.
5. **Model Training & Evaluation:** Trained and evaluated multiple classification algorithms using Accuracy, Precision, Recall, F1-Score, and Confusion Matrices (prioritizing **Precision** to ensure legitimate messages are not falsely flagged as spam).

## 📈 Model Performance
*(Update these metrics with your actual model results)*

| Algorithm | Accuracy | Precision |
| :--- | :---: | :---: |
| **Multinomial Naive Bayes** | 97.1% | 100.0% |
| **Support Vector Classifier (SVC)** | 97.5% | 97.4% |
| **Random Forest** | 97.3% | 98.2% |
| **Logistic Regression** | 96.2% | 96.0% |

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com
cd sms-spam-detection
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the project
Open the train_model.py to explore the training pipeline, or run the prediction script/web app:
```bash
streamlit run app.py
```

## 📂 Repository Structure
```text
├── data/
│   └── spam.csv                  # Dataset
├── notebooks/
│   └── train_model.py            # EDA, preprocessing, and model training
├── app.py                        # (Optional) Streamlit/Flask web app
├── requirements.txt              # Project dependencies
└── README.md                     # Project documentation
```

