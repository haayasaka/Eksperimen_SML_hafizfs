import os
import warnings
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')

def load_data(filepath: str) -> pd.DataFrame:
    """
    Loads raw dataset from specified CSV path.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found at: {filepath}")
    df = pd.read_csv(filepath)
    print(f"[Automation] Loaded raw dataset from {filepath} with shape {df.shape}")
    return df

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handles missing values and duplicate rows.
    """
    df_clean = df.copy()
    # Remove duplicates
    initial_len = len(df_clean)
    df_clean = df_clean.drop_duplicates()
    duplicates_removed = initial_len - len(df_clean)
    if duplicates_removed > 0:
        print(f"[Automation] Removed {duplicates_removed} duplicate rows.")
    
    # Impute numerical missing values using median
    num_cols = df_clean.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        null_count = df_clean[col].isnull().sum()
        if null_count > 0:
            median_val = df_clean[col].median()
            df_clean[col] = df_clean[col].fillna(median_val)
            print(f"[Automation] Imputed {null_count} missing values in numeric column '{col}' with median ({median_val:.4f}).")
            
    # Impute categorical missing values using mode
    cat_cols = df_clean.select_dtypes(exclude=[np.number]).columns
    for col in cat_cols:
        null_count = df_clean[col].isnull().sum()
        if null_count > 0:
            mode_val = df_clean[col].mode()[0]
            df_clean[col] = df_clean[col].fillna(mode_val)
            print(f"[Automation] Imputed {null_count} missing values in categorical column '{col}' with mode ('{mode_val}').")
            
    return df_clean

def transform_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Performs feature engineering, categorical one-hot encoding, and feature scaling.
    """
    df_transformed = df.copy()
    
    # 1. Feature Engineering: Create ratio features
    df_transformed['rooms_per_household'] = df_transformed['AveRooms'] / (df_transformed['AveOccup'] + 1e-5)
    df_transformed['bedrooms_per_room'] = df_transformed['AveBedrms'] / (df_transformed['AveRooms'] + 1e-5)
    df_transformed['population_per_household'] = df_transformed['Population'] / (df_transformed['AveOccup'] + 1e-5)
    
    # 2. Categorical One-Hot Encoding
    cat_cols = df_transformed.select_dtypes(exclude=[np.number]).columns.tolist()
    if cat_cols:
        df_transformed = pd.get_dummies(df_transformed, columns=cat_cols, drop_first=False, dtype=float)
        
    # 3. Feature Scaling on predictor features (excluding target 'median_house_value')
    target_col = 'median_house_value'
    feature_cols = [c for c in df_transformed.columns if c != target_col]
    
    scaler = StandardScaler()
    df_transformed[feature_cols] = scaler.fit_transform(df_transformed[feature_cols])
    print(f"[Automation] Applied StandardScaler to {len(feature_cols)} feature columns.")
    
    return df_transformed

def save_data(df: pd.DataFrame, output_path: str) -> None:
    """
    Saves processed DataFrame to CSV.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"[Automation] Processed dataset saved to {output_path} with shape {df.shape}")

def preprocess_data(raw_filepath: str, output_filepath: str) -> pd.DataFrame:
    """
    Automated preprocessing pipeline connecting load, clean, transform, and save functions.
    """
    df_raw = load_data(raw_filepath)
    df_cleaned = clean_data(df_raw)
    df_processed = transform_features(df_cleaned)
    save_data(df_processed, output_filepath)
    return df_processed

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    raw_path = os.path.join(base_dir, "namadataset_raw", "housing.csv")
    output_path = os.path.join(base_dir, "namadataset_preprocessing", "housing_processed.csv")
    preprocess_data(raw_path, output_path)
