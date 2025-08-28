import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from utils import clean_text, download_nltk_resources

def load_and_preprocess_data(fake_path="Fake.csv", true_path="True.csv"):
    """
    Load and preprocess the dataset.
    
    Args:
        fake_path (str): Path to fake news CSV file
        true_path (str): Path to true news CSV file
        
    Returns:
        tuple: Preprocessed features (X) and labels (y)
    """
    print("Loading data...")
    
    # Load datasets
    fake = pd.read_csv(fake_path)
    true = pd.read_csv(true_path)
    
    # Add labels
    fake["label"] = 0  # Fake news
    true["label"] = 1  # Real news
    
    # Combine datasets
    df = pd.concat([fake, true], axis=0)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    print("Cleaning text...")
    # Clean text
    df["text"] = df["text"].apply(clean_text)
    
    # Balance dataset
    min_len = min(len(fake), len(true))
    df_balanced = pd.concat([
        fake.sample(min_len, random_state=42), 
        true.sample(min_len, random_state=42)
    ], axis=0)
    df_balanced = df_balanced.sample(frac=1, random_state=42).reset_index(drop=True)
    
    print(f"Dataset size: {len(df_balanced)} articles")
    print(f"Fake news: {len(df_balanced[df_balanced['label'] == 0])}")
    print(f"Real news: {len(df_balanced[df_balanced['label'] == 1])}")
    
    return df_balanced["text"], df_balanced["label"]

def train_model():
    """Train and save the fake news detection model."""
    
    # Download NLTK resources
    print("Downloading NLTK resources...")
    download_nltk_resources()
    
    # Load and preprocess data
    X, y = load_and_preprocess_data()
    
    # Split data
    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # TF-IDF Vectorization
    print("Vectorizing text...")
    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)
    
    # Train model
    print("Training model...")
    model = PassiveAggressiveClassifier(max_iter=1000, random_state=42)
    model.fit(X_train_tfidf, y_train)
    
    # Evaluate model
    print("Evaluating model...")
    y_pred = model.predict(X_test_tfidf)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\n{'='*50}")
    print(f"MODEL PERFORMANCE")
    print(f"{'='*50}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Fake', 'Real']))
    
    print(f"\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    # Save model and vectorizer
    print(f"\n{'='*50}")
    print("Saving model and vectorizer...")
    joblib.dump(model, "fake_news_model.pkl")
    joblib.dump(tfidf, "tfidf_vectorizer.pkl")
    print("✅ Model saved as 'fake_news_model.pkl'")
    print("✅ Vectorizer saved as 'tfidf_vectorizer.pkl'")
    print(f"{'='*50}")

if __name__ == "__main__":
    train_model()