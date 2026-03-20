# Email Spam Classifier

A Machine Learning-based Email Spam Classifier that distinguishes between spam and legitimate (ham) emails using NLP techniques and supervised learning algorithms.

## Features

- **Multiple ML Models**: Naive Bayes, Logistic Regression, SVM, and Ensemble Voting
- **NLP Text Processing**: Tokenization, stemming, stopword removal using NLTK
- **TF-IDF Feature Extraction**: Captures word importance and n-gram patterns
- **Real-time Classification**: CLI interface for instant email classification
- **Visualizations**: Confusion matrix, ROC curves, keyword importance, word clouds
- **Model Persistence**: Save/load trained models for production use

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### 1. Download Dataset
```bash
python download_data.py
```

### 2. Train and Evaluate Models
```bash
python spam_classifier.py
```

The script will:
- Download the UCI SMS Spam Collection dataset
- Preprocess and vectorize the text data
- Train multiple ML models
- Display evaluation metrics
- Generate visualizations
- Save the best model

### 3. Real-time Classification

After training, enter email text when prompted:
```
Enter email text to classify (or 'quit' to exit):
> FREE MONEY! Click here now to claim your prize!
```

Output:
```
  Result: SPAM
  Confidence: 98.45%
  Spam Probability: 98.45%
  Ham Probability: 1.55%
```

## Project Structure

```
├── spam_classifier.py      # Main classifier implementation
├── download_data.py        # Dataset downloader
├── requirements.txt        # Python dependencies
├── data/                   # Dataset directory
├── models/                 # Saved models
└── visualizations/         # Generated plots
```

## Models Used

| Model | Description |
|-------|-------------|
| Naive Bayes | Fast, probabilistic classifier ideal for text |
| Logistic Regression | Linear model with strong regularization |
| SVM | Support Vector Machine with linear kernel |
| Ensemble | Voting classifier combining all models |

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC

## Visualizations

- `confusion_matrix.png` - Model prediction accuracy visualization
- `roc_curves.png` - ROC curves for all models
- `spam_keywords.png` - Top spam/ham indicating keywords
- `wordclouds.png` - Word frequency visualization
- `model_comparison.png` - Cross-validation accuracy comparison

## Dataset

Uses the [UCI SMS Spam Collection Dataset](https://archive.ics.uci.edu/ml/datasets/sms+spam+collection):
- ~5,574 labeled SMS messages
- Binary classification: spam (747) vs ham (4,827)

## Extending the Project

- Integrate with email servers (Gmail API, Outlook)
- Add phishing URL detection
- Implement multi-class classification (spam, ham, phishing, promotional)
- Deploy as web service using Flask/FastAPI
