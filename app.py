import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Load model and vectorizer
with open('xgboost_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('tfidf_vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

# Download NLTK resources (do this only once)
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('wordnet')

# Cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    tokens = nltk.word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    tokens = [w for w in tokens if w not in stop_words]
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(w) for w in tokens]
    return ' '.join(tokens)

# Streamlit UI
st.title("🕵️ Fake Job Posting Detector")

user_input = st.text_area("Paste the job description here 👇")

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter a job description.")
    else:
        cleaned = clean_text(user_input)
        vec = vectorizer.transform([cleaned])
        prediction = model.predict(vec)[0]
        
        if prediction == 1:
            st.error("🚨 This job posting is predicted to be **FAKE**.")
        else:
            st.success("✅ This job posting is predicted to be **LEGITIMATE**.")
