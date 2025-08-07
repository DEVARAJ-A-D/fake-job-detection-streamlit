# job_detector.py

import pandas as pd
import re
import nltk
import pickle
import job_detector as xgb

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, accuracy_score

# Download required NLTK data
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

# ------------------- Load and Clean Data -------------------
df = pd.read_csv('fake_job_postings.csv')  # Make sure this CSV is in your project folder

# Drop irrelevant columns
df = df.drop(['job_id', 'telecommuting', 'has_company_logo', 'has_questions'], axis=1)

# Balance the dataset
fraud0 = df[df.fraudulent == 0]
fraud1 = df[df.fraudulent == 1]
fraud0_sample = fraud0.sample(n=len(fraud1), random_state=42)
new_df = pd.concat([fraud0_sample, fraud1], axis=0).reset_index(drop=True)

# Combine text fields
new_df['text'] = new_df[['title', 'company_profile', 'description', 'requirements', 'benefits']].astype(str).agg(' '.join, axis=1)
new_df = new_df[['text', 'fraudulent']]

# ------------------- Text Preprocessing -------------------
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    tokens = nltk.word_tokenize(text)
    cleaned = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words and len(word) > 2]
    return ' '.join(cleaned)

new_df['cleaned_text'] = new_df['text'].apply(clean_text)

# ------------------- TF-IDF Vectorization -------------------
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(new_df['cleaned_text'])
y = new_df['fraudulent']

# ------------------- Train-Test Split -------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ------------------- Model Training -------------------
xgb_model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss')
xgb_model.fit(X_train, y_train)

# ------------------- Model Evaluation -------------------
y_pred = xgb_model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# ------------------- Save Model & Vectorizer -------------------
with open('xgboost_model.pkl', 'wb') as f:
    pickle.dump(xgb_model, f)

with open('tfidf_vectorizer.pkl', 'wb') as f:
    pickle.dump(vectorizer, f)

print("\n✅ Model and Vectorizer saved successfully!")
