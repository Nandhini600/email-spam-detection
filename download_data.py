import os
import urllib.request
import zipfile
import tarfile

DATA_DIR = "data"

DATASETS = {
    '1': {
        'name': 'UCI SMS Spam Collection',
        'url': 'https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip',
        'file': 'SMSSpamCollection',
        'type': 'zip'
    },
    '2': {
        'name': 'SpamAssassin Public Corpus',
        'url': 'https://spamassassin.apache.org/old/publiccorpus/',
        'file': '20030228_easy_ham_2.tar.bz2',
        'type': 'manual'
    },
    '3': {
        'name': 'Kaggle SMS Spam Collection',
        'url': 'https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv',
        'file': 'sms.tsv',
        'type': 'tsv'
    }
}

def download_uci_dataset():
    os.makedirs(DATA_DIR, exist_ok=True)
    zip_path = os.path.join(DATA_DIR, "smsspamcollection.zip")
    
    print("Downloading UCI SMS Spam Collection dataset...")
    urllib.request.urlretrieve(DATASETS['1']['url'], zip_path)
    print("Extracting...")
    
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(DATA_DIR)
    
    print(f"Dataset saved to {DATA_DIR}/SMSSpamCollection")
    return True

def download_kaggle_dataset():
    os.makedirs(DATA_DIR, exist_ok=True)
    tsv_path = os.path.join(DATA_DIR, "sms.tsv")
    
    print("Downloading Kaggle SMS Spam dataset...")
    urllib.request.urlretrieve(DATASETS['3']['url'], tsv_path)
    
    convert_tsv_to_format(tsv_path)
    print(f"Dataset saved to {DATA_DIR}/SMSSpamCollection")
    return True

def convert_tsv_to_format(tsv_path):
    output_path = os.path.join(DATA_DIR, "SMSSpamCollection")
    
    with open(tsv_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    lines = content.strip().split('\n')
    header = lines[0].split('\t')
    label_idx = header.index('label')
    message_idx = header.index('v1')
    
    if message_idx == 0:
        message_idx = header.index('v2')
    
    with open(output_path, 'w', encoding='utf-8') as out:
        for line in lines[1:]:
            parts = line.split('\t')
            if len(parts) >= 2:
                label = parts[label_idx].strip()
                message = parts[1 if label_idx == 0 else 0].strip()
                out.write(f"{label}\t{message}\n")

def main():
    print("=" * 60)
    print("DATASET DOWNLOADER - Email Spam Classifier")
    print("=" * 60)
    print("\nAvailable datasets:")
    print("  1. UCI SMS Spam Collection (5,574 messages)")
    print("  2. SpamAssassin Public Corpus (requires manual download)")
    print("  3. Kaggle SMS Spam Collection via GitHub mirror")
    print("\nDownloading dataset 1 (UCI) by default...")
    
    try:
        download_uci_dataset()
        print("\nDataset ready! Run: python spam_classifier.py")
    except Exception as e:
        print(f"Error: {e}")
        print("\nTrying alternative Kaggle mirror...")
        try:
            download_kaggle_dataset()
            print("\nDataset ready! Run: python spam_classifier.py")
        except Exception as e2:
            print(f"Alternative also failed: {e2}")

if __name__ == "__main__":
    main()
