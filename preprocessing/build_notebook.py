import nbformat as nbf
import os

def create_experiment_notebook():
    nb = nbf.v4.new_notebook()
    cells = []
    
    # Title & Header
    title_md = """# Eksperimen Preprocessing Data Machine Learning
**Siswa:** hafizfs  
**Dataset:** Housing Dataset  
**Tujuan:** Eksperimen data loading, EDA, dan preprocessing data secara manual sesuai template Dicoding MSML.
"""
    cells.append(nbf.v4.new_markdown_cell(title_md))
    
    # Section 1 Header
    sec1_md = """## 1. Data Loading
Pada tahap ini, dataset `housing.csv` dimuat ke dalam pandas DataFrame untuk diperiksa struktur awal, tipe data, serta statistik deskriptifnya.
"""
    cells.append(nbf.v4.new_markdown_cell(sec1_md))
    
    # Cell 1: Imports
    code_import = """import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
import warnings

warnings.filterwarnings('ignore')
%matplotlib inline

print("Library berhasil diimpor.")
"""
    cells.append(nbf.v4.new_code_cell(code_import))
    
    # Cell 2: Load Data
    code_load = """# Load raw dataset
raw_data_path = 'namadataset_raw/housing.csv'
df_raw = pd.read_csv(raw_data_path)

print(f"Bentuk Dataset Raw: {df_raw.shape}")
print("\\n5 Baris Pertama Dataset:")
df_raw.head()
"""
    cells.append(nbf.v4.new_code_cell(code_load))
    
    # Cell 3: Info & Describe
    code_info = """print("--- Informasi Tipe Data & Missing Values ---")
df_raw.info()

print("\\n--- Statistik Deskriptif ---")
df_raw.describe()
"""
    cells.append(nbf.v4.new_code_cell(code_info))
    
    # Section 2 Header
    sec2_md = """## 2. Exploratory Data Analysis (EDA)
Tahap EDA dilakukan untuk memahami distribusi variabel, memeriksa adanya nilai hilang (missing values), duplikasi data, serta korelasi antar fitur.
"""
    cells.append(nbf.v4.new_markdown_cell(sec2_md))
    
    # Cell 4: Missing & Duplicate Analysis
    code_eda_missing = """# Periksa Missing Values
missing_count = df_raw.isnull().sum()
missing_percent = (missing_count / len(df_raw)) * 100
missing_df = pd.DataFrame({'Jumlah Missing': missing_count, 'Persentase (%)': missing_percent})
print("Analysis Missing Values:")
print(missing_df[missing_df['Jumlah Missing'] > 0])

# Periksa Baris Duplikat
duplicate_count = df_raw.duplicated().sum()
print(f"\\nJumlah Baris Duplikat: {duplicate_count}")
"""
    cells.append(nbf.v4.new_code_cell(code_eda_missing))
    
    # Cell 5: EDA Numerical Feature Distribution
    code_eda_dist = """# Visualisasi Distribusi Fitur Numerik
num_cols = df_raw.select_dtypes(include=[np.number]).columns

plt.figure(figsize=(15, 10))
for i, col in enumerate(num_cols, 1):
    plt.subplot(3, 3, i)
    sns.histplot(df_raw[col], kde=True, bins=30, color='skyblue')
    plt.title(f'Distribusi {col}')
plt.tight_layout()
plt.show()
"""
    cells.append(nbf.v4.new_code_cell(code_eda_dist))
    
    # Cell 6: EDA Categorical Distribution
    code_eda_cat = """# Visualisasi Distribusi Fitur Kategori
cat_cols = df_raw.select_dtypes(exclude=[np.number]).columns

plt.figure(figsize=(8, 5))
sns.countplot(data=df_raw, x='ocean_proximity', palette='viridis')
plt.title('Distribusi Ocean Proximity')
plt.xticks(rotation=45)
plt.show()
"""
    cells.append(nbf.v4.new_code_cell(code_eda_cat))
    
    # Cell 7: Correlation Heatmap
    code_eda_corr = """# Heatmap Korelasi
plt.figure(figsize=(10, 8))
sns.heatmap(df_raw[num_cols].corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Heatmap Korelasi Fitur Numerik')
plt.show()
"""
    cells.append(nbf.v4.new_code_cell(code_eda_corr))
    
    # Section 3 Header
    sec3_md = """## 3. Data Preprocessing
Tahap Preprocessing mencakup imputasi nilai hilang, feature engineering (pembuatan fitur rasio), one-hot encoding variabel kategorikal, serta feature scaling menggunakan StandardScaler.
"""
    cells.append(nbf.v4.new_markdown_cell(sec3_md))
    
    # Cell 8: Missing Value Imputation
    code_prep_imp = """df_prep = df_raw.copy()

# Imputasi Kolom Numerik dengan Median
for col in df_prep.select_dtypes(include=[np.number]).columns:
    if df_prep[col].isnull().sum() > 0:
        median_val = df_prep[col].median()
        df_prep[col].fillna(median_val, inplace=True)
        print(f"Imputasi median pada '{col}': {median_val}")

# Imputasi Kolom Kategorikal dengan Mode
for col in df_prep.select_dtypes(exclude=[np.number]).columns:
    if df_prep[col].isnull().sum() > 0:
        mode_val = df_prep[col].mode()[0]
        df_prep[col].fillna(mode_val, inplace=True)
        print(f"Imputasi mode pada '{col}': '{mode_val}'")

print(f"Jumlah Missing Values Setelah Imputasi: {df_prep.isnull().sum().sum()}")
"""
    cells.append(nbf.v4.new_code_cell(code_prep_imp))
    
    # Cell 9: Feature Engineering
    code_prep_fe = """# Feature Engineering: Membuat Fitur Rasio
df_prep['rooms_per_household'] = df_prep['AveRooms'] / (df_prep['AveOccup'] + 1e-5)
df_prep['bedrooms_per_room'] = df_prep['AveBedrms'] / (df_prep['AveRooms'] + 1e-5)
df_prep['population_per_household'] = df_prep['Population'] / (df_prep['AveOccup'] + 1e-5)

print("Fitur baru berhasil ditambahkan. Kolom saat ini:")
print(df_prep.columns.tolist())
"""
    cells.append(nbf.v4.new_code_cell(code_prep_fe))
    
    # Cell 10: One-Hot Encoding
    code_prep_ohe = """# One-Hot Encoding pada fitur kategorikal 'ocean_proximity'
cat_features = df_prep.select_dtypes(exclude=[np.number]).columns.tolist()
if cat_features:
    df_prep = pd.get_dummies(df_prep, columns=cat_features, drop_first=False, dtype=float)

print(f"Bentuk data setelah One-Hot Encoding: {df_prep.shape}")
df_prep.head()
"""
    cells.append(nbf.v4.new_code_cell(code_prep_ohe))
    
    # Cell 11: Feature Scaling & Save Processed Output
    code_prep_scale = """# Feature Scaling menggunakan StandardScaler (selain target 'median_house_value')
target_col = 'median_house_value'
feature_cols = [col for col in df_prep.columns if col != target_col]

scaler = StandardScaler()
df_prep[feature_cols] = scaler.fit_transform(df_prep[feature_cols])

print("Feature Scaling selesai.")
print(f"Bentuk Akhir DataFrame Processed: {df_prep.shape}")

# Simpan ke CSV
output_path = 'namadataset_preprocessing/housing_processed.csv'
os.makedirs(os.path.dirname(output_path), exist_ok=True)
df_prep.to_csv(output_path, index=False)
print(f"Hasil Preprocessing berhasil disimpan di: {output_path}")
"""
    cells.append(nbf.v4.new_code_cell(code_prep_scale))
    
    nb['cells'] = cells
    
    notebook_path = "Eksperimen_SML_hafizfs/preprocessing/Eksperimen_hafizfs.ipynb"
    with open(notebook_path, 'w', encoding='utf-8') as f:
        nbf.write(nb, f)
    print(f"Notebook written to {notebook_path}")

if __name__ == "__main__":
    create_experiment_notebook()
