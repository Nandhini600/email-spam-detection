import os
import re
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    precision_score, recall_score, f1_score, roc_curve, auc
)

warnings.filterwarnings('ignore')

nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('punkt_tab', quiet=True)

DATA_PATH = "data/SMSSpamCollection"
MODEL_PATH = "models/spam_classifier.pkl"
VECTORIZER_PATH = "models/tfidf_vectorizer.pkl"

class EmailSpamClassifier:
    def __init__(self):
        self.stemmer = PorterStemmer()
        self.stop_words = set(stopwords.words('english'))
        self.vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
        self.models = {}
        self.best_model = None
        
    def preprocess_text(self, text):
        text = text.lower()
        text = re.sub(r'http\S+|www\S+|https\S+', '', text)
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        tokens = word_tokenize(text)
        tokens = [self.stemmer.stem(word) for word in tokens 
                  if word not in self.stop_words and len(word) > 2]
        return ' '.join(tokens)
    
    def load_data(self):
        if not os.path.exists(DATA_PATH):
            print(f"Dataset not found at {DATA_PATH}")
            print("Please run: python download_data.py")
            return None, None
        
        messages = []
        labels = []
        
        with open(DATA_PATH, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) == 2:
                    label, message = parts
                    labels.append(1 if label == 'spam' else 0)
                    messages.append(message)
        
        df = pd.DataFrame({'label': labels, 'message': messages})
        print(f"Loaded {len(df)} emails")
        print(f"Spam: {sum(df['label'])} | Ham: {len(df) - sum(df['label'])}")
        return df
    
    def prepare_data(self, df):
        print("\nPreprocessing texts...")
        df['processed'] = df['message'].apply(self.preprocess_text)
        
        X = self.vectorizer.fit_transform(df['processed'])
        y = df['label']
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"Training set: {X_train.shape[0]} | Test set: {X_test.shape[0]}")
        return X_train, X_test, y_train, y_test
    
    def train_models(self, X_train, y_train):
        print("\nTraining models...")
        
        self.models = {
            'Naive Bayes': MultinomialNB(),
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
            'SVM': LinearSVC(max_iter=1000, random_state=42)
        }
        
        results = {}
        for name, model in self.models.items():
            print(f"  Training {name}...")
            model.fit(X_train, y_train)
            cv_scores = cross_val_score(model, X_train, y_train, cv=5)
            results[name] = {
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std()
            }
            print(f"    CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        
        voting_clf = VotingClassifier(
            estimators=list(self.models.items()),
            voting='hard'
        )
        print("  Training Ensemble (Voting Classifier)...")
        voting_clf.fit(X_train, y_train)
        cv_scores = cross_val_score(voting_clf, X_train, y_train, cv=5)
        results['Ensemble'] = {
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std()
        }
        print(f"    CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        self.models['Ensemble'] = voting_clf
        
        best_name = max(results, key=lambda x: results[x]['cv_mean'])
        self.best_model = self.models[best_name]
        print(f"\nBest model: {best_name}")
        
        return results
    
    def evaluate_models(self, X_test, y_test):
        print("\n" + "="*60)
        print("MODEL EVALUATION ON TEST SET")
        print("="*60)
        
        best_name = None
        best_f1 = 0
        
        for name, model in self.models.items():
            y_pred = model.predict(X_test)
            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred)
            rec = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            
            print(f"\n{name}:")
            print(f"  Accuracy:  {acc:.4f}")
            print(f"  Precision: {prec:.4f}")
            print(f"  Recall:    {rec:.4f}")
            print(f"  F1 Score:  {f1:.4f}")
            
            if f1 > best_f1:
                best_f1 = f1
                best_name = name
        
        print(f"\n{'='*60}")
        print(f"Best performing model: {best_name}")
        self.best_model = self.models[best_name]
        
        return best_name
    
    def plot_confusion_matrix(self, X_test, y_test):
        y_pred = self.best_model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Ham', 'Spam'], yticklabels=['Ham', 'Spam'])
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.title(f'Confusion Matrix - {type(self.best_model).__name__}')
        plt.tight_layout()
        plt.savefig('visualizations/confusion_matrix.png', dpi=150)
        plt.close()
        print("Saved: visualizations/confusion_matrix.png")
    
    def plot_roc_curves(self, X_test, y_test):
        plt.figure(figsize=(10, 8))
        
        for name, model in self.models.items():
            if hasattr(model, 'predict_proba'):
                y_proba = model.predict_proba(X_test)[:, 1]
            else:
                y_pred = model.predict(X_test)
                y_proba = y_pred.astype(float)
            
            fpr, tpr, _ = roc_curve(y_test, y_proba)
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc:.3f})')
        
        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves Comparison')
        plt.legend(loc='lower right')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('visualizations/roc_curves.png', dpi=150)
        plt.close()
        print("Saved: visualizations/roc_curves.png")
    
    def plot_spam_keywords(self):
        feature_names = self.vectorizer.get_feature_names_out()
        coefficients = self.best_model.coef_ if hasattr(self.best_model, 'coef_') else None
        
        if coefficients is None:
            print("Keyword importance not available for this model")
            return
        
        coef = coefficients.flatten()
        top_spam_idx = np.argsort(coef)[-20:]
        top_ham_idx = np.argsort(coef)[:20]
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        spam_words = [feature_names[i] for i in top_spam_idx]
        spam_weights = [coef[i] for i in top_spam_idx]
        axes[0].barh(spam_words, spam_weights, color='crimson', alpha=0.8)
        axes[0].set_xlabel('Coefficient Weight')
        axes[0].set_title('Top 20 Spam-Indicating Keywords')
        axes[0].invert_yaxis()
        
        ham_words = [feature_names[i] for i in top_ham_idx]
        ham_weights = [abs(coef[i]) for i in top_ham_idx]
        axes[1].barh(ham_words, ham_weights, color='forestgreen', alpha=0.8)
        axes[1].set_xlabel('Coefficient Weight (absolute)')
        axes[1].set_title('Top 20 Ham-Indicating Keywords')
        axes[1].invert_yaxis()
        
        plt.tight_layout()
        plt.savefig('visualizations/spam_keywords.png', dpi=150)
        plt.close()
        print("Saved: visualizations/spam_keywords.png")
    
    def plot_wordcloud(self, df):
        from wordcloud import WordCloud
        
        spam_text = ' '.join(df[df['label'] == 1]['processed'])
        ham_text = ' '.join(df[df['label'] == 0]['processed'])
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        wc_spam = WordCloud(width=800, height=400, background_color='black',
                           colormap='Reds', max_words=100).generate(spam_text)
        axes[0].imshow(wc_spam, interpolation='bilinear')
        axes[0].axis('off')
        axes[0].set_title('Spam Emails Word Cloud', fontsize=14)
        
        wc_ham = WordCloud(width=800, height=400, background_color='black',
                          colormap='Greens', max_words=100).generate(ham_text)
        axes[1].imshow(wc_ham, interpolation='bilinear')
        axes[1].axis('off')
        axes[1].set_title('Ham Emails Word Cloud', fontsize=14)
        
        plt.tight_layout()
        plt.savefig('visualizations/wordclouds.png', dpi=150)
        plt.close()
        print("Saved: visualizations/wordclouds.png")
    
    def plot_model_comparison(self, results):
        models = list(results.keys())
        means = [results[m]['cv_mean'] for m in models]
        stds = [results[m]['cv_std'] for m in models]
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(models, means, yerr=stds, capsize=5,
                      color=['#3498db', '#e74c3c', '#2ecc71', '#9b59b6'],
                      alpha=0.8, edgecolor='black')
        
        plt.ylabel('Cross-Validation Accuracy')
        plt.title('Model Comparison (5-Fold CV)')
        plt.ylim(0.9, 1.0)
        
        for bar, mean in zip(bars, means):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                    f'{mean:.4f}', ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        plt.savefig('visualizations/model_comparison.png', dpi=150)
        plt.close()
        print("Saved: visualizations/model_comparison.png")
    
    def visualize_results(self, X_test, y_test, df, results):
        os.makedirs('visualizations', exist_ok=True)
        print("\nGenerating visualizations...")
        self.plot_confusion_matrix(X_test, y_test)
        self.plot_roc_curves(X_test, y_test)
        self.plot_spam_keywords()
        self.plot_wordcloud(df)
        self.plot_model_comparison(results)
    
    def save_model(self):
        os.makedirs('models', exist_ok=True)
        with open(MODEL_PATH, 'wb') as f:
            pickle.dump(self.best_model, f)
        with open(VECTORIZER_PATH, 'wb') as f:
            pickle.dump(self.vectorizer, f)
        print(f"\nModel saved to {MODEL_PATH}")
        print(f"Vectorizer saved to {VECTORIZER_PATH}")
    
    def load_model(self):
        if os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH):
            with open(MODEL_PATH, 'rb') as f:
                self.best_model = pickle.load(f)
            with open(VECTORIZER_PATH, 'rb') as f:
                self.vectorizer = pickle.load(f)
            return True
        return False
    
    def classify_email(self, email_text):
        processed = self.preprocess_text(email_text)
        X = self.vectorizer.transform([processed])
        prediction = self.best_model.predict(X)[0]
        probability = self.best_model.predict_proba(X)[0]
        
        return {
            'prediction': 'SPAM' if prediction == 1 else 'HAM',
            'confidence': max(probability) * 100,
            'spam_probability': probability[1] * 100,
            'ham_probability': probability[0] * 100
        }
    
    def train_and_evaluate(self):
        df = self.load_data()
        if df is None:
            return
        
        X_train, X_test, y_train, y_test = self.prepare_data(df)
        results = self.train_models(X_train, y_train)
        self.evaluate_models(X_test, y_test)
        self.visualize_results(X_test, y_test, df, results)
        self.save_model()
        
        return df

def main():
    classifier = EmailSpamClassifier()
    
    if os.path.exists(MODEL_PATH):
        print("Loading existing model...")
        if classifier.load_model():
            print("Model loaded successfully!")
    else:
        print("Training new model...")
        classifier.train_and_evaluate()
    
    print("\n" + "="*60)
    print("REAL-TIME EMAIL CLASSIFICATION")
    print("="*60)
    print("\nEnter email text to classify (or 'quit' to exit):")
    print("-"*60)
    
    while True:
        print("\n> ", end="")
        email_text = input().strip()
        
        if email_text.lower() == 'quit':
            print("\nGoodbye!")
            break
        
        if not email_text:
            continue
        
        result = classifier.classify_email(email_text)
        
        print(f"\n  Result: {result['prediction']}")
        print(f"  Confidence: {result['confidence']:.2f}%")
        print(f"  Spam Probability: {result['spam_probability']:.2f}%")
        print(f"  Ham Probability: {result['ham_probability']:.2f}%")

if __name__ == "__main__":
    main()
