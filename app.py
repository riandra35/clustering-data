from flask import Flask, render_template, request, flash
import pandas as pd
import io
from clustering import generate_elbow_plot, perform_kmeans

app = Flask(__name__)
app.secret_key = 'super_secret_key_untuk_flash_message'

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        # SKENARIO 1: User mengunggah file untuk melihat Elbow Method
        if 'file' in request.files:
            file = request.files['file']
            if file.filename == '':
                flash('Tidak ada file yang dipilih.')
                return render_template('index.html')
            
            try:
                # Baca file dari memory (bisa CSV atau Excel)
                if file.filename.endswith('.csv'):
                    df = pd.read_csv(file)
                elif file.filename.endswith(('.xls', '.xlsx')):
                    df = pd.read_excel(file)
                else:
                    flash('Format file tidak didukung. Gunakan CSV atau Excel.')
                    return render_template('index.html')

                # Buat plot elbow
                plot_url, ssd = generate_elbow_plot(df)
                
                # Simpan dataframe ke JSON string untuk dilempar ke form berikutnya
                df_json = df.to_json(orient='records')
                
                return render_template('index.html', plot_url=plot_url, df_json=df_json, max_k=len(ssd))
                
            except Exception as e:
                flash(f'Terjadi kesalahan saat memproses file: {str(e)}')
                return render_template('index.html')
                
        # SKENARIO 2: User melakukan submit jumlah k
        elif 'k_value' in request.form and 'df_json' in request.form:
            k = int(request.form['k_value'])
            df_json = request.form['df_json']
            
            try:
                df = pd.read_json(io.StringIO(df_json), orient='records')
                df_result = perform_kmeans(df, k)
                
                # Konversi hasil ke HTML tabel agar bisa dirender
                table_html = df_result.to_html(classes='table table-striped', index=False)
                
                return render_template('index.html', result_table=table_html)
            
            except Exception as e:
                flash(f'Terjadi kesalahan saat clustering: {str(e)}')
                return render_template('index.html')

    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True)
