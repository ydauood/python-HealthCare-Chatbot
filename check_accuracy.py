import pandas as pd
import joblib
from sklearn.preprocessing import normalize
from sklearn.metrics import accuracy_score, classification_report
import numpy as np

def evaluate_model():
    print("Loading model and data...")
    try:
        model = joblib.load("disease_model.pkl")
        vectorizer = joblib.load("vectorizer.pkl")
        scaler = joblib.load("scaler.pkl")
        dataset = pd.read_csv("dataset.csv")
    except Exception as e:
        print(f"Error loading files: {e}")
        return

    print(f"Dataset shape: {dataset.shape}")
    
    X_processed = []
    y_true = []
    
    print("Processing dataset...")
    # Iterate through rows
    for index, row in dataset.iterrows():
        disease = row['Disease']
        symptoms = []
        
        # Determine cols that are symptoms (usually Symptom_1 to Symptom_17 based on common datasets)
        # Or just take all cols except Disease
        symptom_cols = [col for col in dataset.columns if col != 'Disease']
        
        for col in symptom_cols:
            val = row[col]
            if pd.notna(val) and val != "0" and val != 0: # Check for NaN or placeholder
                # Apply same preprocessing as app.py
                # remove leading/trailing spaces, replace _ with space
                clean_symptom = str(val).strip().replace('_', ' ')
                symptoms.append(clean_symptom)
        
        if not symptoms:
            continue
            
        # Join exactly as app.py does
        input_text = " ".join(symptoms)
        X_processed.append(input_text)
        y_true.append(disease)

    print(f"Processed {len(X_processed)} samples.")

    # Vectorize
    print("Vectorizing...")
    try:
        # vectorizer expects an iterable of strings
        X_trans = vectorizer.transform(X_processed)
        X_scaled = scaler.transform(X_trans)
        X_norm = normalize(X_scaled)
        
        # Predict
        print("Predicting...")
        y_pred = model.predict(X_norm)
        
        # Calculate accuracy
        accuracy = accuracy_score(y_true, y_pred)
        print(f"\nModel Accuracy: {accuracy * 100:.2f}%")
        
        print("\nClassification Report (Summary):")
        # Evaluate on unique diseases to avoid massive output, or just print formatted accuracy
        # print(classification_report(y_true, y_pred)) # Might be too long
        
        correct = np.sum(np.array(y_true) == np.array(y_pred))
        total = len(y_true)
        print(f"Correctly predicted: {correct}/{total}")

    except Exception as e:
        print(f"Error during evaluation: {e}")

if __name__ == "__main__":
    evaluate_model()
