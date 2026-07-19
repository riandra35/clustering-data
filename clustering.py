import pandas as pd
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import io
import base64
import matplotlib
matplotlib.use('Agg') # Gunakan backend non-interaktif untuk server

def get_numeric_data(df):
    """Mengambil hanya kolom numerik dan menghapus baris dengan nilai kosong."""
    return df.select_dtypes(include=['number']).dropna()

def generate_elbow_plot(df, max_k=10):
    """Menghitung SSD dan menghasilkan grafik Elbow."""
    data = get_numeric_data(df)
    
    # Batasi max_k jika jumlah sampel data lebih sedikit dari max_k
    max_k = min(max_k, len(data) - 1)
    
    ssd = []
    K = range(1, max_k + 1)
    
    for k in K:
        km = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
        km.fit(data)
        ssd.append(km.inertia_)
        
    # Membuat plot
    plt.figure(figsize=(8, 4))
    plt.plot(K, ssd, 'bx-')
    plt.xlabel('Jumlah Cluster ($k$)')
    plt.ylabel('Sum of Squared Distances (SSD)')
    plt.title('Metode Elbow Untuk Menentukan Optimal $k$')
    plt.grid(True)
    
    # Simpan plot ke memory
    img = io.BytesIO()
    plt.savefig(img, format='png', bbox_inches='tight')
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode('utf8')
    plt.close()
    
    return plot_url, ssd

def perform_kmeans(df, k):
    """Melakukan clustering dengan nilai K yang dipilih."""
    data = get_numeric_data(df)
    km = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
    clusters = km.fit_predict(data)
    
    # Tambahkan kolom hasil cluster ke dataframe asli
    df_result = df.copy()
    
    # Karena kita drop NA pada data numerik, kita harus align index-nya
    df_result['Cluster'] = None 
    df_result.loc[data.index, 'Cluster'] = clusters
    
    return df_result
