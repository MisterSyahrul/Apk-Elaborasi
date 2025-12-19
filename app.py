import streamlit as st
from transformers import pipeline

# --- Konfigurasi Model Bahasa Inggris/Default (GPT-2) ---
MODEL_NAME = "gpt2" 

# --- Custom CSS untuk Estetika ---
def apply_custom_css():
    st.markdown(
        """
        <style>
        /* Mengganti warna primary (biru Streamlit) */
        .stButton>button {
            background-color: #4CAF50; /* Hijau yang lebih menarik */
            color: white;
            border-radius: 8px;
            padding: 10px 24px;
        }
        /* Mengatur tampilan output dalam box/card */
        .output-box {
            /* Output akan mengikuti lebar halaman (wide) */
            border: 2px solid #4CAF50; 
            border-radius: 12px;
            padding: 20px;
            background-color: #f0fff0; /* Warna latar belakang sangat soft */
            box-shadow: 0 4px 8px 0 rgba(0,0,0,0.1);
            margin-top: 15px;
            white-space: pre-wrap; /* Memastikan teks panjang tidak keluar box */
        }
        /* Menyesuaikan header subheader */
        h3 {
            color: #2F4F4F; /* Dark Slate Gray */
            font-weight: 600;
        }
        /* Custom header untuk sidebar */
        .css-vk325g {
            font-size: 1.5rem;
            color: #4CAF50;
            font-weight: 700;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

# --- Fungsi untuk Memuat Model (Dilakukan Sekali) ---
@st.cache_resource
def load_generator_model():
    """Memuat model generasi teks hanya sekali menggunakan caching Streamlit."""
    try:
        generator = pipeline("text-generation", model=MODEL_NAME)
        return generator
    except Exception as e:
        st.error(f"Gagal memuat model '{MODEL_NAME}'. Pastikan Anda terhubung ke internet. Error: {e}")
        st.stop() 

# =================================================================
#                         APLIKASI STREAMLIT (UI)
# =================================================================

# 1. Terapkan CSS Kustom
apply_custom_css()

# 2. Muat Model
generator = load_generator_model()

# 3. Pengaturan Halaman dan Header
# PERUBAHAN KRUSIAL: Mengubah layout menjadi "wide"
st.set_page_config(page_title="Aplikasi Elaborasi Teks AI", layout="wide") 

# Menggunakan markdown untuk judul yang lebih bergaya dan ikon
st.markdown("<h1>✍️ Pengembang Teks Kreatif AI</h1>", unsafe_allow_html=True)
st.markdown("---") # Garis pemisah yang bersih

# 4. Area Input Utama
st.subheader("Masukkan Ide Awal Anda")
initial_text = st.text_area(
    "Mulai dengan beberapa kata atau kalimat untuk dikembangkan:", 
    placeholder="Contoh: 'The future of artificial intelligence is...' ",
    height=150,
    label_visibility="collapsed" # Menyembunyikan label bawaan agar tampilan lebih bersih
)

# 5. Pengaturan Generasi di Sidebar 
with st.sidebar:
    st.header("⚙️ Pengaturan Generasi")
    st.info("Atur parameter ini untuk mengontrol kreativitas output AI.")

    # Parameter Panjang
    max_length = st.slider(
        'Panjang Maksimum Teks Output (Token/Kata)', 
        min_value=50, max_value=300, value=150, step=10,
        help="Menentukan jumlah maksimum token/kata yang dihasilkan AI."
    )

    # Parameter Kreativitas (Range slider diperluas ke 2.0 sesuai perubahan Anda)
    temperature = st.slider(
        'Kreativitas (Temperature)', 
        min_value=0.1, max_value=2.0, value=0.7, step=0.05,
        help="Nilai tinggi (dekat 1.0 ke atas) menghasilkan teks yang lebih kreatif/beragam, nilai rendah (dekat 0.1) lebih logis dan terfokus pada topik awal."
    )

# 6. Tombol Aksi
# MENGHAPUS KOLOM TENGAH agar tombol dan output menggunakan lebar penuh halaman
if st.button('✨ Mulai Elaborasi Teks', type="primary", use_container_width=True):
    if initial_text:
        # 7. Proses dan Hasil
        with st.container():
            st.markdown("---")
            
            with st.spinner('⏳ AI sedang berpikir dan mengembangkan ide...'):
                try:
                    results = generator(
                        initial_text, 
                        max_length=max_length, 
                        temperature=temperature,
                        do_sample=True,
                        num_return_sequences=1,
                        pad_token_id=generator.tokenizer.eos_token_id 
                    )
                    
                    generated_text = results[0]['generated_text']
                    
                    # Menampilkan Hasil dalam Box Estetik (menggunakan custom CSS)
                    st.subheader("✅ Hasil Pengembangan Teks")
                    st.markdown(f'<div class="output-box">{generated_text}</div>', unsafe_allow_html=True)
                    
                except Exception as e:
                    st.error(f"Terjadi kesalahan saat generasi: {e}")
    else:
        st.warning("Mohon masukkan teks awal terlebih dahulu.")