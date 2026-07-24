import pandas as pd
import numpy as np
from sklearn.datasets import fetch_california_housing

def generate_housing_raw():
    data = fetch_california_housing(as_frame=True)
    df = data.frame
    
    # Rename columns to standard standard housing format
    df.rename(columns={'MedHouseVal': 'median_house_value'}, inplace=True)
    
    # Map ocean proximity based on latitude/longitude bins to simulate realistic categorical data
    conditions = [
        (df['Longitude'] < -122.3) & (df['Latitude'] > 37.5),
        (df['Longitude'] > -119.5) & (df['Latitude'] < 35.0),
        (df['Longitude'] < -121.0),
        (df['Longitude'] >= -121.0) & (df['Longitude'] <= -119.5)
    ]
    choices = ['NEAR BAY', 'NEAR OCEAN', '<1H OCEAN', 'INLAND']
    df['ocean_proximity'] = np.select(conditions, choices, default='INLAND')
    
    # Introduce small missing values (3% missing) in AveBedrms & ocean_proximity for realistic preprocessing
    np.random.seed(42)
    mask_bed = np.random.rand(len(df)) < 0.03
    df.loc[mask_bed, 'AveBedrms'] = np.nan
    
    mask_ocean = np.random.rand(len(df)) < 0.02
    df.loc[mask_ocean, 'ocean_proximity'] = np.nan

    output_path = "Eksperimen_SML_hafizfs/preprocessing/namadataset_raw/housing.csv"
    df.to_csv(output_path, index=False)
    print(f"Dataset successfully created at {output_path} with shape {df.shape}")

if __name__ == "__main__":
    generate_housing_raw()
