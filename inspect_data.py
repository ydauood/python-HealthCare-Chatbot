import pandas as pd

try:
    df = pd.read_csv('dataset.csv')
    
    # Get unique symptoms for Dengue
    dengue_rows = df[df['Disease'] == 'Dengue']
    print("\n--- DENGUE SYMPTOMS (First 5 rows) ---")
    print(dengue_rows.iloc[:5, 1:].values) # Skip Disease column

    # Get unique symptoms for Fungal infection
    fungal_rows = df[df['Disease'] == 'Fungal infection']
    print("\n--- FUNGAL INFECTION SYMPTOMS (First 5 rows) ---")
    print(fungal_rows.iloc[:5, 1:].values)

    # Check matches for user input
    # User said: "body pain, fever, pain behind eyes, headache"
    # Mapped likely to: muscle_pain, high_fever, pain_behind_the_eyes, headache
    
    print("\n\n--- CHECKING SPECIFIC SYMPTOMS ---")
    target_symptoms = ['muscle_pain', 'high_fever', 'pain_behind_the_eyes', 'headache', 'joint_pain']
    
    for sym in target_symptoms:
        print(f"Checking {sym} presence:")
        dengue_has = df[(df['Disease'] == 'Dengue') & (df.apply(lambda row: sym in row.values, axis=1))].shape[0]
        fungal_has = df[(df['Disease'] == 'Fungal infection') & (df.apply(lambda row: sym in row.values, axis=1))].shape[0]
        print(f"  In Dengue: {dengue_has} rows")
        print(f"  In Fungal infection: {fungal_has} rows")

except Exception as e:
    print(e)
