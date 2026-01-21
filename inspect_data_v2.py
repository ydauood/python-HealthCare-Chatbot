import pandas as pd
import numpy as np

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)

try:
    df = pd.read_csv('dataset.csv')
    
    def get_symptoms(disease):
        subset = df[df['Disease'] == disease]
        # Flatten all columns except disease
        symptoms = subset.iloc[:, 1:].values.flatten()
        # Filter strings and strip
        unique = set([str(s).strip() for s in symptoms if str(s) != 'nan'])
        return sorted(list(unique))

    with open('symptoms_debug.txt', 'w') as f:
        f.write("DENGUE_SYMPTOMS: " + ", ".join(get_symptoms('Dengue')) + "\n")
        f.write("FUNGAL_SYMPTOMS: " + ", ".join(get_symptoms('Fungal infection')) + "\n")
        
        severity = pd.read_csv('Symptom-severity.csv')
        f.write("ALL_SYMPTOMS: " + ", ".join(severity['Symptom'].tolist()) + "\n")
    
    print("Done writing to symptoms_debug.txt")

except Exception as e:
    print(f"Error: {e}")
