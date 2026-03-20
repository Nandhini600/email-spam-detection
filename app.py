from flask import Flask, render_template, request, jsonify
import os
import pickle
import re
import numpy as np

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize

nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('punkt_tab', quiet=True)

app = Flask(__name__)

MODEL_PATH = "models/naive_bayes_model.pkl"
VECTORIZER_PATH = "models/tfidf_vectorizer.pkl"

class SpamClassifier:
    def __init__(self):
        self.stemmer = PorterStemmer()
        self.stop_words = set(stopwords.words('english'))
        self.model = None
        self.vectorizer = None
        self._load_model()
    
    def _load_model(self):
        if os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH):
            with open(MODEL_PATH, 'rb') as f:
                self.model = pickle.load(f)
            with open(VECTORIZER_PATH, 'rb') as f:
                self.vectorizer = pickle.load(f)
            print(f"Model loaded: {type(self.model).__name__}")
            return True
        print("Models not found!")
        return False
    
    def preprocess_text(self, text):
        text = text.lower()
        text = re.sub(r'http\S+|www\S+|https\S+', '', text)
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        tokens = word_tokenize(text)
        tokens = [self.stemmer.stem(word) for word in tokens 
                  if word not in self.stop_words and len(word) > 2]
        return ' '.join(tokens)
    
    def classify(self, email_text):
        processed = self.preprocess_text(email_text)
        X = self.vectorizer.transform([processed])
        prediction = self.model.predict(X)[0]
        
        if hasattr(self.model, 'predict_proba'):
            probability = self.model.predict_proba(X)[0]
            spam_prob = float(probability[1] * 100)
            ham_prob = float(probability[0] * 100)
            confidence = float(max(probability) * 100)
        else:
            spam_prob = 95.0 if prediction == 1 else 5.0
            ham_prob = 95.0 if prediction == 0 else 5.0
            confidence = 90.0
        
        return {
            'prediction': 'SPAM' if prediction == 1 else 'HAM',
            'confidence': round(confidence, 2),
            'spam_probability': round(spam_prob, 2),
            'ham_probability': round(ham_prob, 2),
            'is_spam': bool(prediction == 1)
        }

classifier = SpamClassifier()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/classify', methods=['POST'])
def classify_email():
    try:
        data = request.get_json()
        email_text = data.get('email', '')
        
        if not email_text.strip():
            return jsonify({'error': 'Please enter email text'}), 400
        
        result = classifier.classify(email_text)
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    if not classifier.model:
        print("Model not found! Creating new model...")
        import pandas as pd
        from sklearn.model_selection import train_test_split
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.naive_bayes import MultinomialNB
        from sklearn.pipeline import Pipeline
        
        DATA_PATH = "data/SMSSpamCollection"
        messages = []
        labels = []
        with open(DATA_PATH, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) == 2:
                    label, message = parts
                    labels.append(1 if label == 'spam' else 0)
                    messages.append(message)
        
        X_train, X_test, y_train, y_test = train_test_split(
            messages, labels, test_size=0.2, random_state=42
        )
        
        pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
            ('nb', MultinomialNB())
        ])
        
        pipeline.fit(X_train, y_train)
        
        os.makedirs('models', exist_ok=True)
        with open(MODEL_PATH, 'wb') as f:
            pickle.dump(pipeline.named_steps['nb'], f)
        with open(VECTORIZER_PATH, 'wb') as f:
            pickle.dump(pipeline.named_steps['tfidf'], f)
        
        classifier = SpamClassifier()
    
    print("=" * 50)
    print("EMAIL SPAM CLASSIFIER WEB APP")
    print("=" * 50)
    print("\nStarting server...")
    print("Open in your browser: http://localhost:5000")
    print("\nPress CTRL+C to stop")
    print("=" * 50)
    app.run(debug=False, host='0.0.0.0', port=5000)
