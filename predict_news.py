import joblib
import os
from utils import clean_text, download_nltk_resources

def load_models():
    """
    Load the trained model and vectorizer.
    
    Returns:
        tuple: (model, vectorizer) or (None, None) if files not found
    """
    model_path = "fake_news_model.pkl"
    vectorizer_path = "tfidf_vectorizer.pkl"
    
    if not os.path.exists(model_path) or not os.path.exists(vectorizer_path):
        print("❌ Model files not found!")
        print("Please run 'python train_model.py' first to train the model.")
        return None, None
    
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    return model, vectorizer

def check_news(news_text):
    """
    Classify news as real or fake.
    
    Args:
        news_text (str): News article text to classify
        
    Returns:
        str: Classification result with emoji
    """
    # Load models
    model, vectorizer = load_models()
    if model is None or vectorizer is None:
        return "❌ Error: Model not available"
    
    # Preprocess text
    cleaned_text = clean_text(news_text)
    
    # Vectorize text
    vectorized_text = vectorizer.transform([cleaned_text])
    
    # Make prediction
    prediction = model.predict(vectorized_text)[0]
    probability = model.decision_function(vectorized_text)[0]
    
    # Return result with confidence
    if prediction == 1:
        return f"✅ Real News (Confidence: {abs(probability):.2f})"
    else:
        return f"❌ Fake News (Confidence: {abs(probability):.2f})"

def interactive_mode():
    """Run interactive news checking mode."""
    print("🔍 Fake News Detector")
    print("=" * 50)
    print("Enter news text to check if it's real or fake.")
    print("Type 'quit' or 'exit' to stop.\n")
    
    # Download NLTK resources if needed
    download_nltk_resources()
    
    while True:
        try:
            user_input = input("📰 Enter news text: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break
            
            if not user_input:
                print("⚠️  Please enter some text.")
                continue
            
            result = check_news(user_input)
            print(f"🔍 Result: {result}\n")
            
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {str(e)}")

if __name__ == "__main__":
    interactive_mode()