"""
Script Pipeline Training K-Means Clustering
Topik: Klastering Pola Konsumsi Energi Rumah Tangga untuk Efisiensi Distribusi PLN
Lead Data Scientist: Sigit Miraj Permana
"""

import os
import urllib.request
import zipfile
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import joblib

# Konfigurasi Path Berdasarkan Struktur Folder
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_RAW_DIR = os.path.join(BASE_DIR, 'data', 'raw')
DATA_PROC_DIR = os.path.join(BASE_DIR, 'data', 'processed')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs')

# Memastikan folder tersedia
for directory in [DATA_RAW_DIR, DATA_PROC_DIR, MODEL_DIR, OUTPUT_DIR]:
    os.makedirs(directory, exist_ok=True)

def load_and_extract_data():
    """Mengunduh dataset dari UCI Repository dan mengekstraknya."""
    print("⏳ [1/6] Memeriksa keberadaan dataset...")
    zip_path = os.path.join(DATA_RAW_DIR, 'household_power_consumption.zip')
    txt_path = os.path.join(DATA_RAW_DIR, 'household_power_consumption.txt')
    url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/00235/household_power_consumption.zip'
    
    if not os.path.exists(txt_path):
        print("   -> Mengunduh dataset (sekitar 20MB)...")
        urllib.request.urlretrieve(url, zip_path)
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(DATA_RAW_DIR)
        print("   -> Ekstraksi selesai.")
    else:
        print("   -> Dataset lokal ditemukan.")
        
    return txt_path

def preprocess_data(file_path):
    """Pembersihan, imputasi, dan Feature Engineering berbasis deret waktu."""
    print("⚙️ [2/6] Memulai data preprocessing...")
    # Batasi 100.000 baris pertama untuk efisiensi RAM saat riset
    df = pd.read_csv(file_path, sep=';', na_values=['?'], low_memory=False, nrows=100000)
    
    # Konversi ke Datetime Index
    df['Datetime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], format='%d/%m/%Y %H:%M:%S')
    df.set_index('Datetime', inplace=True)
    df.drop(columns=['Date', 'Time'], inplace=True)
    
    # Listwise deletion untuk missing values (< 1%)
    df.dropna(inplace=True)
    
    # Pastikan tipe data numerik
    num_cols = ['Global_active_power', 'Global_reactive_power', 'Voltage', 
                'Global_intensity', 'Sub_metering_1', 'Sub_metering_2', 'Sub_metering_3']
    for col in num_cols:
        df[col] = pd.to_numeric(df[col])
        
    # Ekstraksi fitur waktu (Jam untuk pemetaan beban puncak PLN)
    df['Hour'] = df.index.hour
    
    # Simpan data bersih (opsional)
    proc_path = os.path.join(DATA_PROC_DIR, 'clean_power_data.csv')
    df.to_csv(proc_path)
    
    return df, num_cols

def scale_features(df, features):
    """Standarisasi fitur agar magnitudo Voltage tidak mendominasi Active Power."""
    print("📏 [3/6] Melakukan feature scaling...")
    scaler = StandardScaler()
    scaled_array = scaler.fit_transform(df[features])
    df_scaled = pd.DataFrame(scaled_array, columns=features, index=df.index)
    
    # Menyimpan objek scaler untuk digunakan saat inferensi/data baru
    joblib.dump(scaler, os.path.join(MODEL_DIR, 'scaler.pkl'))
    
    return df_scaled

def train_kmeans(df_scaled, n_clusters=3):
    """Melatih algoritma K-Means dan menghitung performa klastering."""
    print(f"🤖 [4/6] Melatih model K-Means dengan K={n_clusters}...")
    
    kmeans = KMeans(n_clusters=n_clusters, init='k-means++', max_iter=300, n_init=10, random_state=42)
    labels = kmeans.fit_predict(df_scaled)
    
    # Evaluasi Silhouette (gunakan sample 10.000 agar tidak out-of-memory)
    sample_size = min(10000, df_scaled.shape[0])
    sample_idx = np.random.choice(df_scaled.shape[0], sample_size, replace=False)
    sil_score = silhouette_score(df_scaled.iloc[sample_idx], labels[sample_idx])
    print(f"   -> Model berhasil dilatih! Silhouette Score: {sil_score:.4f}")
    
    # Simpan model
    model_path = os.path.join(MODEL_DIR, 'kmeans_model.pkl')
    joblib.dump(kmeans, model_path)
    print(f"   -> Model disimpan di: {model_path}")
    
    return labels

def generate_insights(df, labels, features):
    """Membuat profil centroid klaster dan visualisasi kurva beban harian."""
    print("📊 [5/6] Menghasilkan matriks riset dan visualisasi...")
    df['Cluster'] = labels
    
    # 1. Analisis Profil Centroid Rata-rata per Klaster
    cluster_profile = df.groupby('Cluster')[features].mean()
    print("\n--- PROFIL KONSUMSI RATA-RATA PER KLASTER ---")
    print(cluster_profile)
    print("---------------------------------------------\n")
    
    # 2. Visualisasi Kurva Beban Puncak Harian PLN
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=df, x='Hour', y='Global_active_power', hue='Cluster', palette='Set1', errorbar=None, linewidth=2.5)
    plt.title('Kurva Konsumsi Daya Aktif Harian Berdasarkan Klaster Pelanggan\n(Deteksi Beban Puncak/Peak Hours PLN)', fontsize=14, fontweight='bold')
    plt.xlabel('Jam dalam Sehari (0 - 23)', fontsize=12)
    plt.ylabel('Rata-rata Daya Aktif (kW)', fontsize=12)
    plt.xticks(range(0, 24))
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(title='Segmen Pelanggan', labels=['Cluster 0 (Rendah/Base Load)', 'Cluster 1 (Menengah/Konstan)', 'Cluster 2 (Tinggi/Peak Load)'])
    
    # Simpan gambar ke folder outputs
    plot_path = os.path.join(OUTPUT_DIR, 'cluster_daily_load_profile.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   -> Visualisasi kurva beban disimpan di: {plot_path}")

def run_pipeline():
    """Fungsi utama untuk menjalankan seluruh proses secara berurutan."""
    print("=========================================================")
    print("  MEMULAI PIPELINE TRAINING DATA SCIENCE - DISTRIBUSI PLN ")
    print("=========================================================\n")
    
    # Eksekusi pipeline
    data_path = load_and_extract_data()
    df_clean, features = preprocess_data(data_path)
    df_scaled = scale_features(df_clean, features)
    cluster_labels = train_kmeans(df_scaled, n_clusters=3)
    generate_insights(df_clean, cluster_labels, features)
    
    print("✅ [6/6] Selesai! Seluruh alur data, model, dan laporan berhasil digenerasi.")

if __name__ == "__main__":
    # Jalankan program
    run_pipeline()