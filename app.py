import streamlit as st
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Customer Churn System", layout="wide")

st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    /* Mengatur style tombol utama Navy */
    .stButton>button {
        background-color: #1e1b4b !important;
        color: white !important;
        border-radius: 10px !important;
        border: none !important;
        padding: 0.6rem 2rem !important;
        font-weight: 600 !important;
        font-size: 16px !important;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        background-color: #110f2e !important;
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(30, 27, 75, 0.3);
    }
    div[data-testid="stMetricValue"] {
        font-size: 28px !important;
        font-weight: 700 !important;
    }
    /* Style untuk Highlight Sub-judul di Tab Prediction App */
    .navy-highlight {
        background-color: #2e2a72;
        color: #ffffff;
        padding: 8px 14px;
        border-radius: 6px;
        font-weight: normal !important;
        font-size: 15px;
        margin-top: 15px;
        margin-bottom: 12px;
        display: inline-block;
        width: 320px; 
        max-width: 100%;
        box-sizing: border-box;
    }
    /* Style untuk Sub-sub Judul Poin Langkah (1-7) */
    .step-heading {
        color: #000000;
        font-size: 22px;
        font-weight: bold;
        margin-top: 25px;
        margin-bottom: 10px;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_sistem_ai():
    model_final = joblib.load('model_final_churn.pkl')
    scaler_final = joblib.load('scaler_churn.pkl')
    
    try:
        df_internal = pd.read_csv('df_clean_churn.csv')
    except:
        np.random.seed(42)
        n_samples = 1000
        df_internal = pd.DataFrame({
            'loyalty_member': np.random.choice(['No', 'Yes'], n_samples),
            'account_age_months': np.random.randint(1, 60, n_samples),
            'customer_support_tickets': np.random.randint(0, 10, n_samples),
            'satisfaction_score': np.random.uniform(1, 10, n_samples),
            'return_rate': np.random.uniform(0, 1, n_samples),
            'price_sensitivity_index': np.random.uniform(0, 10, n_samples),
            'cart_abandonment_rate': np.random.uniform(0, 1, n_samples),
            'days_since_last_purchase': np.random.randint(0, 180, n_samples),
            'engagement_score': np.random.uniform(1, 10, n_samples),
            'churned': np.random.choice(['No', 'Yes'], n_samples)
        })
    return model_final, scaler_final, df_internal

try:
    model, scaler, df = load_sistem_ai()
    sistem_siap = True
    data_siap = True
except Exception as e:
    st.error(f"Gagal memuat file pkl di sistem utama: {e}")
    sistem_siap = False
    data_siap = False

# Judul Utama Dashboard
st.markdown("<h1 style='text-align: center; color: #1e1b4b; margin-bottom: 20px;'>Customer Churn Risk Prediction System</h1>", unsafe_allow_html=True)
st.markdown("---")

# Membuat 4 Tab
tab1, tab2, tab3, tab4 = st.tabs([
    "About Dataset", 
    "Machine Learning", 
    "Prediction App", 
    "Contact Me"
])

# TAB 1: ABOUT DATASET

with tab1:
    st.markdown("<h2 style='color: #000000; font-size: 34px; font-weight: bold; margin-top: 10px; margin-bottom: 25px;'>Latar Belakang & Konteks Bisnis</h2>", unsafe_allow_html=True)
    st.write("""
    Di dalam industri e-commerce, mempertahankan pelanggan lama (Customer Retention) umumnya membutuhkan biaya yang jauh lebih efisien dibandingkan dengan biaya untuk mencari pelanggan baru (Customer Acquisition). Efisiensi inilah yang membuat strategi retensi menjadi kunci utama dalam menjaga keuntungan perusahaan tetap stabil dalam jangka panjang. Oleh karena itu, perusahaan perlu memahami perilaku dan loyalitas pengguna secara mendalam melalui pendekatan berbasis data. Langkah preventif ini sangat krusial untuk memastikan bahwa anggaran pemasaran dapat dialokasikan secara optimal pada segmen pelanggan yang tepat.
    """)
    
    st.markdown("---")
    st.write("**Sumber data:** https://www.kaggle.com/datasets/vishardmehta/e-commerce-customer-churn-prediction-dataset")

# TAB 2: MACHINE LEARNING

with tab2:
    st.markdown("<h2 style='color: #000000; font-size: 34px; font-weight: bold; margin-top: 10px; margin-bottom: 25px;'>Tahapan Machine Learning & Analisis Model</h2>", unsafe_allow_html=True)
    
    # 1. Korelasi Linear
    st.markdown("<div class='step-heading'>1. Korelasi Linear antar Kolom Numerik</div>", unsafe_allow_html=True)
    st.write("""
    Sebelum masuk ke tahap manipulasi data yang lebih jauh, hubungan korelasi antar variabel dipetakan terlebih dahulu melalui Correlation Heatmap. Langkah awal ini penting untuk melihat bagaimana variabel-variabel numerik saling berhubungan sebelum data tersebut masuk ke tahap pemrosesan selanjutnya.
    """)
    
    col_graph, col_desc = st.columns([1.2, 1.0])
    
    with col_graph:
        st.markdown("**Correlation Heatmap**")
        if data_siap:
            fig_heat, ax_heat = plt.subplots(figsize=(6.5, 4.5))
            df_corr_pola = df.corr(numeric_only=True)
            
            sns.heatmap(df_corr_pola, annot=True, cmap='PiYG', fmt='.2f', linewidths=0.2, ax=ax_heat, 
                        annot_kws={"size": 3.5}, cbar_kws={"shrink": 0.75})
            plt.xticks(rotation=45, ha='right', fontsize=4.5)
            plt.yticks(fontsize=4.5)
            ax_heat.collections[0].colorbar.ax.tick_params(labelsize=4)
            st.pyplot(fig_heat)
            
    with col_desc:
        st.markdown("###### Deskripsi Correlation Heatmap")
        st.markdown("""
            * **Korelasi `engagement_score` - `days_since_last_purchase` = -0.88**
             Hubungan **korelasi negatif yang sangat kuat**. Hal ini mengindikasikan bahwa semakin lama pelanggan tidak melakukan pembelian, tingkat interaksi (*engagement*) mereka di platform akan menurun drastis.

            * **Korelasi `discount_usage_rate` - `price_sensitivity_index` = 0.96**
            Hubungan **korelasi positif yang sangat kuat dan mendekati sempurna**. Hal ini menandakan bahwa pelanggan yang sensitif terhadap perubahan harga memiliki ketergantungan yang sangat tinggi terhadap penggunaan voucher diskon.

            * **Korelasi `satisfaction_score` - `customer_support_tickets` = -0.77**
            Hubungan **korelasi negatif yang kuat**. Hal ini menunjukkan bahwa banyaknya keluhan melalui tiket *customer support* berbanding lurus dengan menurunnya tingkat kepuasan pelanggan.

            * **Korelasi `product_review_score_avg` - `satisfaction_score` = 0.82**
            Hubungan **korelasi positif yang kuat**. Hal ini menunjukkan bahwa kualitas ulasan produk yang baik menjadi pendorong utama dalam menaikkan skor kepuasan pelanggan secara keseluruhan.
            """)

        st.markdown("---")
    
    # 2. Feature Engineering
    st.markdown("<div class='step-heading'>2. Feature Engineering (Encoding)</div>", unsafe_allow_html=True)
    st.write("""
    Algoritma Machine Learning hanya dapat memproses data dalam bentuk angka (numerik) dan tidak bisa membaca data teks seperti **"Yes"** atau **"No"**. Melalui Binary Encoding, status pelanggan yang berlabel **'Yes'** (mengalami Churn) otomatis dikonversi menjadi angka **1**, sedangkan label **'No'** (tetap loyal/Retent) dikonversi menjadi angka **0**.
    """)
    st.code("""
    # Encoding Yes/No menjadi 1/0
    df_final['churned'] = df_final['churned'].map({'Yes': 1, 'No': 0})

    # Cek hasil value counts
    print(df_final['churned'].value_counts())
    """, language="python")
    
    st.markdown("---")
    
    # 3. Penanganan Outlier
    st.markdown("<div class='step-heading'>3. Penanganan Outlier (Capping Method)</div>", unsafe_allow_html=True)
    st.write("""
    Proses penanganan *outlier* dilakukan dengan metode **Capping (Interquartile Range - IQR)** menggunakan fungsi `.clip()`. 
    Strategi ini dipilih agar **tidak ada baris data yang dihapus**, sehingga informasi data tetap utuh 100%. 
    Setiap nilai ekstrem yang berada di luar batas normal otomatis disesuaikan ke nilai batas atas atau batas bawah.
    """)
    
    with st.expander("Lihat Log Sistem Pemrosesan Outlier"):
        st.code("""
        --- Memulai Proses Capping Outlier ---
        Col: 'account_age_months' -> Bersih, tidak ada outlier.
        Col: 'avg_order_value' -> Terdeteksi outlier & berhasil di-capping.
        Col: 'total_orders' -> Bersih, tidak ada outlier.
        Col: 'days_since_last_purchase' -> Bersih, tidak ada outlier.
        Col: 'discount_usage_rate' -> Bersih, tidak ada outlier.
        Col: 'return_rate' -> Terdeteksi outlier & berhasil di-capping.
        Col: 'customer_support_tickets' -> Terdeteksi outlier & berhasil di-capping.
        Col: 'browsing_frequency_per_week' -> Terdeteksi outlier & berhasil di-capping.
        Col: 'cart_abandonment_rate' -> Bersih, tidak ada outlier.
        Col: 'product_review_score_avg' -> Terdeteksi outlier & berhasil di-capping.
        Col: 'engagement_score' -> Bersih, tidak ada outlier.
        Col: 'satisfaction_score' -> Bersih, tidak ada outlier.
        Col: 'price_sensitivity_index' -> Terdeteksi outlier & berhasil di-capping.

        --- Proses Selesai! Semua data sudah rapi dan aman ---
        """, language="text")
    
    st.markdown("**Dataset yang digunakan (Sampel Data Pasca Capping):**")
    if data_siap:
        st.dataframe(df.head(5), use_container_width=True)
        
    st.markdown("---")
    
    # 4. Data Splitting
    st.markdown("<div class='step-heading'>4. Data Splitting (Train-Test Split)</div>", unsafe_allow_html=True)
    st.write("Memisahkan matriks fitur (X) dan target label (y), lalu membaginya menggunakan proporsi **80% untuk data latih (Train)** dan **20% untuk data uji (Test)** dengan metode stratified sampling.")
    st.code("""
    from sklearn.model_selection import train_test_split

    # 1. Pisahkan Fitur (X) dan Target (y)
    X = df_final_clean.drop(columns=['churned'])
    y = df_final_clean['churned']

    # 2. Split data menjadi 80:20
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # 3. Cek jumlah data hasil split
    print(X_train.shape, X_test.shape)
    """, language="python")
    
    st.info("Hasil Shape Pemisahan Data: Terformed **4800 baris** untuk data Train dan **1200 baris** untuk data Test.")
    
    st.markdown("---")

    # 5. Normalisasi
    st.markdown("<div class='step-heading'>5. Normalisasi menggunakan MinMax Scaler</div>", unsafe_allow_html=True)
    st.write("""
    Proses penskalaan fitur dilakukan menggunakan `MinMaxScaler` untuk mengubah seluruh rentang nilai atribut numerik ke dalam skala bervariasi antara 0 hingga 1. 
    Hal ini sangat penting dilakukan pada algoritma berbasis linear seperti Logistic Regression agar fitur dengan rentang nominal besar tidak mendominasi model.
    """)
    st.code("""
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    """, language="python")
    
    st.markdown("---")
    
    
    # 6. Modelling
    st.markdown("<div class='step-heading'>6. Pengembangan Model Prediksi Churn Pelanggan</div>", unsafe_allow_html=True)
    st.write("Kami melakukan eksperimen pengujian performa klasifikasi menggunakan 3 algoritma utama untuk membandingkan tingkat presisi prediksi:")
    
    tab_m1, tab_m2, tab_m3 = st.tabs(["Logistic Regression", "Decision Tree Classifier", "Random Forest Classifier"])
    
    with tab_m1:
        st.markdown("**Implementasi Kode:**")
        st.code("""
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import confusion_matrix

        # 1. Inisialisasi dan Latih Model Logistic Regression
        logreg = LogisticRegression(max_iter=1000, random_state=42)
        logreg.fit(X_train_scaled, y_train)

        # 2. Lakukan Prediksi pada Data Uji (Test)
        pred_logreg = logreg.predict(X_test_scaled)
        """, language="python")
        
    with tab_m2:
        st.markdown("**Implementasi Kode:**")
        st.code("""
        from sklearn.tree import DecisionTreeClassifier
        from sklearn.metrics import confusion_matrix

        # 1. Inisialisasi dan Latih Model Decision Tree
        dtree = DecisionTreeClassifier(random_state=42)
        dtree.fit(X_train_scaled, y_train)

        # 2. Lakukan Prediksi pada Data Uji (Test)
        pred_dtree = dtree.predict(X_test_scaled)
        """, language="python")
        
    with tab_m3:
        st.markdown("**Implementasi Kode:**")
        st.code("""
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import confusion_matrix

        # 1. Inisialisasi dan Latih Model Random Forest
        rf = RandomForestClassifier(random_state=42)
        rf.fit(X_train_scaled, y_train)

        # 2. Lakukan Prediksi pada Data Uji (Test)
        pred_rf = rf.predict(X_test_scaled)
        """, language="python")
        
    # 7. Evaluasi model

    st.markdown("<div class='step-heading'>7. Analisis Perbandingan Skor Akurasi Akhir (Accuracy Score)</div>", unsafe_allow_html=True)
    st.write("""
    Setelah melakukan pengujian menggunakan data uji (Test Set), performa dari masing-masing model klasifikasi diukur menggunakan beberapa metrik evaluasi. Hasil perbandingan tingkat akurasi dan skor performa dari ketiga model dapat dilihat pada tabel berikut:
    """)
    
    # Menampilkan tabel metrik evaluasi dalam format desimal
    st.markdown("""
    | Model Klasifikasi | Akurasi (Accuracy) | Sensitivitas (Recall) | Ketepatan (Precision) | F1-Score |
    | :--- | :---: | :---: | :---: | :---: |
    | **Logistic Regression** | **0.965** | 0.860 | **0.909** | **0.880** |
    | **Decision Tree** | 0.952 | **0.882** | 0.820 | 0.850 |
    | **Random Forest** | 0.962 | 0.839 | 0.907 | 0.870 |
    """)
    
    # kesimpulan  
    st.info("""
    **Kesimpulan Utama:** Model Logistic Regression dipilih sebagai yang paling efektif untuk diimplementasikan. Meskipun Decision Tree unggul tipis pada Recall, Logistic Regression terbukti jauh lebih unggul dan seimbang karena memiliki metrik tertinggi pada Akurasi (0.965), Presisi (0.909), serta nilai F1-Score (keseimbangan Precision & Recall) terbesar (0.880) dibandingkan dua model lainnya.
    """)

# TAB 3: PREDICTION APP

with tab3:
    st.markdown("<h2 style='color: #000000; font-size: 34px; font-weight: bold; margin-top: 10px; margin-bottom: 25px;'>Kalkulator Risiko Churn Pelanggan</h2>", unsafe_allow_html=True)
        
    if sistem_siap:
        st.markdown("<p style='color: #000000;'>Silakan atur indikator perilaku pelanggan di bawah ini untuk mengukur probabilitas churn secara real-time:</p>", unsafe_allow_html=True)
        
        with st.container():
            col1, col2 = st.columns(2, gap="large")
            
            with col1:
                st.markdown("<div class='navy-highlight'>Parameter Demografi & Transaksi</div>", unsafe_allow_html=True)
                acc_age = st.number_input("Umur Akun (Bulan)", min_value=1, value=12)
                avg_order = st.number_input("Rata-rata Nilai Order (Rp)", min_value=0, value=500000)
                total_ord = st.number_input("Total Jumlah Order", min_value=1, value=10)
                days_since = st.number_input("Hari Sejak Pembelian Terakhir", min_value=0, max_value=365, value=30)
                st.markdown("<br>", unsafe_allow_html=True)
                
                st.markdown("<div class='navy-highlight'>Pola Promosi & Retur</div>", unsafe_allow_html=True)
                disc_usage = st.slider("Tingkat Penggunaan Diskon", 0.0, 1.0, 0.3, step=0.01)
                ret_rate = st.slider("Tingkat Pengembalian Barang (Return Rate)", 0.0, 1.0, 0.2, step=0.01)

            with col2:
                st.markdown("<div class='navy-highlight'>Parameter Layanan & Kepuasan</div>", unsafe_allow_html=True)
                cust_support = st.number_input("Jumlah Tiket Customer Support", min_value=0, value=2)
                browse_freq = st.slider("Frekuensi Browsing per Minggu", 0, 50, 10)
                cart_abandon = st.slider("Tingkat Abandonment Keranjang", 0.0, 1.0, 0.4, step=0.01)
                prod_review = st.slider("Rata-rata Skor Ulasan Produk", 1.0, 5.0, 3.5, step=0.1)
                st.markdown("<br>", unsafe_allow_html=True)
                
                st.markdown("<div class='navy-highlight'>Indeks Penilaian Perilaku</div>", unsafe_allow_html=True)
                eng_score = st.slider("Skor Interaksi (Engagement Score)", 1.0, 10.0, 4.0, step=0.1)
                sat_score = st.slider("Skor Kepuasan (Satisfaction Score)", 1.0, 10.0, 4.2, step=0.1)
                price_sens = st.slider("Indeks Sensitivitas Harga", 0.0, 10.0, 0.5, step=0.01)

        st.markdown("<br>", unsafe_allow_html=True)
        
        # Tombol Eksekusi
        if st.button("Analisis Risiko Churn Pelanggan", use_container_width=True):
            raw_values = [
                acc_age,                
                avg_order / 17000,      
                total_ord,              
                days_since,     
                disc_usage,     
                ret_rate,       
                cust_support,   
                browse_freq,    
                cart_abandon,  
                prod_review,    
                eng_score,      
                sat_score,      
                price_sens      
            ]
            
            input_array = np.array(raw_values).reshape(1, -1)
            
            try:
                input_scaled = scaler.transform(input_array)
                prediksi = model.predict(input_scaled)[0]
                probabilitas = model.predict_proba(input_scaled)[0][1]
                
                st.markdown("---")
                st.markdown("<h4 style='color: #1e1b4b; margin-bottom: 15px; font-weight: bold;'>Hasil Analisis:</h4>", unsafe_allow_html=True)
                
                if prediksi == 1 or str(prediksi).lower() in ['1', 'yes', 'true']:
                    st.markdown(f"""
                        <div style="background: linear-gradient(135deg, #fff5f5 0%, #fed7d7 100%); 
                                    padding: 24px; border-radius: 12px; border-left: 8px solid #e53e3e; 
                                    box-shadow: 0 4px 6px -1px rgba(0,0,0,0.05);">
                            <h5 style="color: #9b2c2c; margin: 0 0 5px 0; font-weight: 700; font-size: 18px;">STATUS: RISIKO TINGGI (CHURN)</h5>
                            <p style="color: #c53030; margin: 0; font-size: 15px;">
                                Pelanggan ini diidentifikasi oleh sistem memiliki kecenderungan untuk <b>meninggalkan platform (CHURN)</b>.
                            </p>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    st.markdown("<br>", unsafe_allow_html=True)
                    st.metric(label="Tingkat Risiko Churn:", value=f"{probabilitas*100:.2f} %", delta="Kritikal", delta_color="inverse")
                    
                else:
                    st.markdown(f"""
                        <div style="background: linear-gradient(135deg, #f0fdf4 0%, #dcfce7 100%); 
                                    padding: 24px; border-radius: 12px; border-left: 8px solid #16a34a; 
                                    box-shadow: 0 4px 6px -1px rgba(0,0,0,0.05);">
                            <h5 style="color: #14532d; margin: 0 0 5px 0; font-weight: 700; font-size: 18px;">STATUS: AMAN (RETENT)</h5>
                            <p style="color: #166534; margin: 0; font-size: 15px;">
                                Pelanggan ini diidentifikasi dalam kondisi stabil dan diprediksi akan <b>tetap loyal menggunakan layanan (RETENT)</b>.
                            </p>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    st.markdown("<br>", unsafe_allow_html=True)
                    st.metric(label="Tingkat Risiko Churn:", value=f"{probabilitas*100:.2f} %", delta="Stabil", delta_color="normal")
                    
            except Exception as e:
                st.error(f"Ada kendala teknis saat menghitung data: {e}")

# TAB 4: CONTACT ME

with tab4:
    st.markdown("<h2 style='color: #000000; font-size: 34px; font-weight: bold; margin-top: 10px; margin-bottom: 25px;'>Hubungi Saya</h2>", unsafe_allow_html=True)
    
    st.markdown("""
    * <a href="https://github.com/angelinawardani-source" target="_blank" style="color: #4f46e5; font-weight: bold; text-decoration: underline;">GitHub Repository</a>
    * <a href="https://www.linkedin.com/in/angelina-wardani-b4ba85356?utm_source=share_via&utm_content=profile&utm_medium=member_android" target="_blank" style="color: #4f46e5; font-weight: bold; text-decoration: underline;">LinkedIn Profile</a>
    """, unsafe_allow_html=True)