import joblib
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

try:
    vectorizer = joblib.load("vectorizer.pkl")
    print(f"Vectorizer type: {type(vectorizer)}")
    
    # Test cases
    test_underscore = "muscle_pain high_fever headache"
    test_spaces = "muscle pain high fever headache"
    
    vec_underscore = vectorizer.transform([test_underscore])
    vec_spaces = vectorizer.transform([test_spaces])
    
    print(f"\nInput: '{test_underscore}'")
    print(f"Non-zero elements: {vec_underscore.nnz}")
    print(f"Sum: {vec_underscore.sum()}")
    
    print(f"\nInput: '{test_spaces}'")
    print(f"Non-zero elements: {vec_spaces.nnz}")
    print(f"Sum: {vec_spaces.sum()}")
    
    # Check vocabulary sample to see if it has underscores
    print("\nVocabulary sample (first 10 keys):")
    keys = list(vectorizer.vocabulary_.keys())[:10]
    print(keys)
    
    # Check if 'muscle_pain' is in vocab
    print(f"\n'muscle_pain' in vocab: {'muscle_pain' in vectorizer.vocabulary_}")
    print(f"'muscle' in vocab: {'muscle' in vectorizer.vocabulary_}")
    print(f"'pain' in vocab: {'pain' in vectorizer.vocabulary_}")
    
except Exception as e:
    print(f"Error: {e}")
