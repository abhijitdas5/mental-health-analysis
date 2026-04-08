import pandas as pd

def load_data(path):
    return pd.read_csv(path)

def clean_data(df):
    # Drop rows where important columns missing
    df = df.dropna(subset=['Age', 'Gender', 'treatment'])

    # Fix Gender
    df['Gender'] = df['Gender'].astype(str).str.lower()
    df['Gender'] = df['Gender'].apply(lambda x: 1 if 'male' in x else 0)

    # Fix Treatment (TARGET)
    df['treatment'] = df['treatment'].astype(str).str.strip()
    df['treatment'] = df['treatment'].map({'Yes': 1, 'No': 0})

    # Remove any remaining NaN after mapping
    df = df.dropna(subset=['treatment'])

    # Convert Age to numeric
    df['Age'] = pd.to_numeric(df['Age'], errors='coerce')
    df = df.dropna(subset=['Age'])

    return df