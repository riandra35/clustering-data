from flask import Flask, render_template, request, flash, Response
import pandas as pd
import io
from clustering import generate_elbow_plot, perform_kmeans, generate_cluster_plot, get_cluster_interpretation

app = Flask(__name__)
app.secret_key = 'super_secret_key_untuk_flash_message'

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        # SKENARIO 1: Evaluasi Elbow
        if 'file' in request.files:
            file = request.files['file']
            if file.filename == '':
                flash('Tidak ada file yang dipilih.')
                return render_template('index.html')
            try:
                if file.filename.endswith('.csv'):
                    df = pd.read_csv(file)
                elif file.filename.endswith(('.xls', '.xlsx')):
                    df = pd.read_excel(file)
                else:
                    flash('Format file tidak didukung. Gunakan CSV atau Excel.')
                    return render_template('index.html')

                plot_url, ssd = generate_elbow_plot(df)
                df_json = df.to_json(orient='records')
                
                return render_template('index.html', elbow_plot=plot_url, df_json=df_json, max_k=len(ssd))
                
            except Exception as e:
                flash(f'Terjadi kesalahan saat memproses file: {str(e)}')
                return render_template('index.html')
                
        # SKENARIO 2: Eksekusi K-Means
        elif 'k_value' in request.form and 'df_json' in request.form:
            k = int(request.form['k_value'])
            df_json = request.form['df_json']
            
            try:
                df = pd.read_json(io.StringIO(df_json), orient='records')
                df_result, data_numeric, clusters = perform_kmeans(df, k)
                
                # 1. Visualisasi
                cluster_plot_url = generate_cluster_plot(data_numeric, clusters)
                
                # 2. Interpretasi
                interpretation_df = get_cluster_interpretation(df_result)
                interpretation_html = interpretation_df.to_html(classes='table table-bordered table-hover text-center', index=False)
                
                # 3. Data Tabel Hasil
                table_html = df_result.head(50).to_html(classes='table table-striped', index=False) # Tampilkan 50 baris pertama saja agar UI ringan
                
                # 4. JSON untuk fitur Download
                result_json = df_result.to_json(orient='records')
                
                return render_template('index.html', 
                                       result_table=table_html, 
                                       cluster_plot=cluster_plot_url,
                                       interpretation_table=interpretation_html,
                                       result_json=result_json)
            
            except Exception as e:
                flash(f'Terjadi kesalahan saat clustering: {str(e)}')
                return render_template('index.html')

    return render_template('index.html')

# SKENARIO 3: Download Data Hasil
@app.route('/download', methods=['POST'])
def download():
    result_json = request.form.get('result_json')
    if result_json:
        df = pd.read_json(io.StringIO(result_json), orient='records')
        
        output = io.StringIO()
        df.to_csv(output, index=False)
        output.seek(0)
        
        return Response(
            output.getvalue(),
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment;filename=hasil_clustering.csv"}
        )
    return "Data tidak ditemukan", 400

if __name__ == '__main__':
    app.run(debug=True)
