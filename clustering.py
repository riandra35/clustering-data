import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import io
import base64
import matplotlib
matplotlib.use('Agg')

def get_numeric_data(df):
    return df.select_dtypes(include=['number']).dropna()

def generate_elbow_plot(df, max_k=10):
    data = get_numeric_data(df)
    max_k = min(max_k, len(data) - 1)
    
    ssd = []
    K = range(1, max_k + 1)
    
    for k in K:
        km = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
        km.fit(data)
        ssd.append(km.inertia_)
        
    plt.figure(figsize=(8, 4))
    plt.plot(K, ssd, 'bx-')
    plt.xlabel('Jumlah Cluster ($k$)')
    plt.ylabel('Sum of Squared Distances (SSD)')
    plt.title('Metode Elbow Untuk Menentukan Optimal $k$')
    plt.grid(True)
    
    img = io.BytesIO()
    plt.savefig(img, format='png', bbox_inches='tight')
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode('utf8')
    plt.close()
    
    return plot_url, ssd

def perform_kmeans(df, k):
    data = get_numeric_data(df)
    km = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
    clusters = km.fit_predict(data)
    
    df_result = df.copy()
    df_result['Cluster'] = None 
    df_result.loc[data.index, 'Cluster'] = clusters
    
    return df_result, data, clusters

def generate_cluster_plot(data, clusters):
    """Membuat scatter plot 2D. Menggunakan PCA jika dimensi > 2."""
    if data.shape[1] > 2:
        pca = PCA(n_components=2)
        xy = pca.fit_transform(data)
        x, y = xy[:, 0], xy[:, 1]
        xlabel, ylabel = 'Principal Component 1', 'Principal Component 2'
    elif data.shape[1] == 2:
        x, y = data.iloc[:, 0], data.iloc[:, 1]
        xlabel, ylabel = data.columns[0], data.columns[1]
    else: # Jika hanya 1D
        x = data.iloc[:, 0]
        y = [0] * len(data)
        xlabel, ylabel = data.columns[0], ''

    plt.figure(figsize=(8, 5))
    scatter = plt.scatter(x, y, c=clusters, cmap='viridis', s=50, alpha=0.7, edgecolors='k')
    
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title('Visualisasi Hasil Clustering (Proyeksi 2D)')
    
    # Legend klaster
    cbar = plt.colorbar(scatter)
    cbar.set_label('Cluster ID')
    
    plt.grid(True, linestyle='--', alpha=0.5)
    
    img = io.BytesIO()
    plt.savefig(img, format='png', bbox_inches='tight')
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode('utf8')
    plt.close()
    
    return plot_url

def get_cluster_interpretation(df_result):
    """Menghitung nilai rata-rata setiap variabel untuk interpretasi karakteristik klaster."""
    numeric_cols = df_result.select_dtypes(include=['number']).columns.tolist()
    if 'Cluster' not in numeric_cols:
        numeric_cols.append('Cluster')
    
    # Groupby berdasarkan klaster dan hitung rata-rata
    interpretation = df_result[numeric_cols].groupby('Cluster').mean().round(2).reset_index()
    return interpretation
