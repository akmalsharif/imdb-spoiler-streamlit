"""Streamlit prototype — IMDb spoiler detection."""
from pathlib import Path
from collections import Counter
import io
import pandas as pd
import streamlit as st
from src.inference import load_model, build_demo, predict_reviews, get_threshold

ROOT = Path(__file__).resolve().parent
MAX_BATCH = 1000
MAX_TEXT = 20_000
st.set_page_config(page_title="IMDb Spoiler Detector", page_icon="🎬", layout="wide")

@st.cache_resource(show_spinner=False)
def research_model(model_stamp, meta_stamp):
    return load_model(ROOT)

@st.cache_resource(show_spinner=False)
def demo_model():
    return build_demo()

@st.cache_resource(show_spinner=False)
def prepare_nltk(mode):
    from src.nltk_setup import ensure_resources
    ensure_resources(mode)
    return True

def run_predictions(texts, pipe, meta):
    if any(isinstance(t, str) and len(t) > MAX_TEXT for t in texts):
        st.error(f"Setiap ulasan maksimal {MAX_TEXT:,} karakter.")
        return None
    try:
        with st.spinner("Memproses ulasan dan menghitung skor model..."):
            prepare_nltk(meta["preprocessing"])
            return pd.DataFrame(predict_reviews(texts, pipe, meta))
    except Exception as exc:
        st.error(f"Prediksi gagal: {exc}")
        return None

def show_result(row, meta):
    if row["status"] != "OK":
        st.warning(row["status"] + ". Masukkan ulasan bahasa Inggris yang lebih lengkap.")
        return
    if row["prediction"] == "Spoiler":
        st.error("⚠️ Spoiler terdeteksi")
    else:
        st.success("Non-Spoiler terdeteksi")
    c1, c2 = st.columns(2)
    score = row["score"]
    threshold = get_threshold(meta)
    if meta["score_kind"] == "proba":
        c1.metric("Estimasi probabilitas Spoiler", f"{score:.1%}")
        c2.metric("Threshold keputusan", f"{threshold:.1%}")
        st.progress(float(score))
        st.caption("Estimasi dari classifier; probabilitas belum tentu terkalibrasi.")
    else:
        c1.metric("Skor keputusan SVM", f"{score:.4f}")
        c2.metric("Threshold keputusan", f"{threshold:.4f}")
        st.caption("Skor SVM adalah decision score, bukan probabilitas atau persentase keyakinan.")
    with st.expander("Teks setelah preprocessing"):
        st.write(row["clean_text"])
    terms = Counter(row["clean_text"].split()).most_common(12)
    if terms:
        st.markdown("**Kata yang muncul pada ulasan**")
        st.bar_chart(pd.DataFrame(terms, columns=["Kata", "Frekuensi"]).set_index("Kata"))
        st.caption("Frekuensi kata, bukan kontribusi fitur terhadap keputusan model.")

def word_cloud(texts):
    import matplotlib.pyplot as plt
    from wordcloud import WordCloud
    joined = " ".join(t for t in texts if isinstance(t, str))
    if not joined.strip():
        return
    cloud = WordCloud(width=1000, height=400, background_color="white", colormap="viridis",
                      collocations=False, stopwords=set(), random_state=42).generate(joined)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.imshow(cloud, interpolation="bilinear")
    ax.axis("off")
    st.pyplot(fig)
    plt.close(fig)

st.title("IMDb Spoiler Detector")
st.caption("Text Mining · Kelompok 8 · Klasifikasi ulasan film berbahasa Inggris")
st.sidebar.header("Model")
file_model = ROOT / "models/final_model.joblib"
file_meta = ROOT / "models/final_model_meta.json"
available = file_model.is_file() and file_meta.is_file()
mode = st.sidebar.radio("Sumber model", ["Model penelitian", "Demo sintetis"], 
                        help="Model penelitian memakai artefak notebook 03. Demo hanya untuk uji antarmuka.")
pipe = meta = None
if mode == "Demo sintetis":
    pipe, meta = demo_model()
    st.warning("MODE DEMO — model dilatih pada 12 contoh teks buatan, bukan dataset IMDb. Prediksi demo tidak mewakili hasil penelitian.")
elif not available:
    st.info("Model penelitian belum tersedia. Salin final_model.joblib dan final_model_meta.json dari notebook 03 ke folder models/. Petunjuk tersedia di README.")
else:
    try:
        pipe, meta = research_model(file_model.stat().st_mtime_ns, file_meta.stat().st_mtime_ns)
    except Exception as exc:
        st.error(f"Model tidak dapat dimuat: {exc}")

if meta:
    st.sidebar.markdown(f"**{meta.get('algorithm_name', meta.get('algorithm', 'Classifier'))}**")
    st.sidebar.write("Fitur:", meta.get("feature_method", "-").upper())
    st.sidebar.write("Preprocessing:", meta["preprocessing"])
    st.sidebar.write("Threshold:", f"{get_threshold(meta):.4f}")
    st.sidebar.caption("Threshold tuning dari Validation" if "threshold_tuned" in meta else "Threshold default")
else:
    st.sidebar.caption("Jalankan notebook 03 hingga evaluasi selesai.")
st.sidebar.caption("Sistem dapat salah mendeteksi spoiler; jangan mengandalkan hasil sebagai jaminan bebas spoiler.")

single, batch, evaluation, method = st.tabs(["Deteksi teks", "Unggah file", "Evaluasi model", "Metodologi"])

with single:
    st.subheader("Analisis satu ulasan")
    st.write("Masukkan ulasan film dalam bahasa Inggris untuk mendeteksi kemungkinan spoiler.")
    example = st.selectbox("Contoh ulasan", ["Tulis sendiri", "Contoh spoiler", "Contoh non-spoiler"])
    examples = {"Tulis sendiri": "", "Contoh spoiler": "At the end, the hero dies and his brother is revealed to be the killer.",
                "Contoh non-spoiler": "The acting is excellent, the soundtrack is wonderful, and the film has beautiful cinematography."}
    with st.form("single"):
        text = st.text_area("Ulasan film", value=examples[example], key=f"review_{example}", height=175, max_chars=MAX_TEXT,
                            placeholder="Type your movie review here...")
        submitted = st.form_submit_button("Deteksi spoiler", type="primary", disabled=pipe is None)
    if submitted:
        if not text.strip():
            st.warning("Masukkan teks terlebih dahulu.")
        else:
            data = run_predictions([text], pipe, meta)
            if data is not None:
                show_result(data.iloc[0].to_dict(), meta)

with batch:
    st.subheader("Analisis beberapa ulasan")
    st.write("Unggah CSV dengan kolom review_text (atau pilih kolom teks lain), atau TXT dengan satu ulasan per baris.")
    uploaded = st.file_uploader("File ulasan", type=["csv", "txt"])
    st.download_button("Unduh contoh CSV", "review_text\nThe acting was excellent.\nAt the end the hero dies.\n",
                       "contoh_ulasan.csv", "text/csv")
    if uploaded:
        try:
            if uploaded.name.lower().endswith(".csv"):
                df = pd.read_csv(io.BytesIO(uploaded.getvalue()), encoding="utf-8-sig", dtype=str, keep_default_na=False)
            else:
                df = pd.DataFrame({"review_text": uploaded.getvalue().decode("utf-8-sig").splitlines()})
            if df.empty or len(df.columns) == 0:
                st.warning("File tidak memiliki ulasan.")
            elif len(df) > MAX_BATCH:
                st.warning(f"Maksimal {MAX_BATCH:,} ulasan per file.")
            else:
                column = st.selectbox("Kolom ulasan", df.columns.tolist(), index=df.columns.tolist().index("review_text") if "review_text" in df else 0)
                st.dataframe(df.head(5), use_container_width=True, hide_index=True)
                if st.button("Analisis semua ulasan", type="primary", disabled=pipe is None):
                    result = run_predictions(df[column].tolist(), pipe, meta)
                    if result is not None:
                        counts = result["prediction"].value_counts()
                        a,b,c = st.columns(3)
                        a.metric("Spoiler", int(counts.get("Spoiler", 0)))
                        b.metric("Non-Spoiler", int(counts.get("Non-Spoiler", 0)))
                        c.metric("Tidak diklasifikasi", int(result["prediction"].isna().sum()))
                        st.dataframe(result, use_container_width=True, hide_index=True)
                        st.download_button("Unduh hasil klasifikasi", result.to_csv(index=False).encode("utf-8-sig"),
                                           "hasil_klasifikasi.csv", "text/csv")
                        if not counts.empty:
                            st.bar_chart(counts.rename("Jumlah"))
                            st.markdown("**Word cloud ulasan terunggah**")
                            word_cloud(result["clean_text"])
        except (ValueError, UnicodeError, pd.errors.ParserError) as exc:
            st.error(f"File tidak dapat dibaca. Gunakan CSV/TXT UTF-8. Detail: {exc}")

with evaluation:
    st.subheader("Evaluasi model pada data Test")
    if not meta or meta.get("demo"):
        st.info("Metrik penelitian ditampilkan setelah model asli beserta metadata evaluasi tersedia. Tidak ada metrik IMDb untuk model demo.")
    elif "test_metrics_tuned" not in meta:
        st.info("Jalankan Bagian 8 notebook 03 untuk memperoleh evaluasi Test dan threshold yang dipilih pada Validation.")
    else:
        tuned = meta["test_metrics_tuned"]
        cols = st.columns(4)
        for col, label, key in zip(cols, ["F1-score", "Precision", "Recall", "Accuracy"], ["F1","Precision","Recall","Accuracy"]):
            value = tuned.get(key)
            col.metric(label, f"{value:.2%}" if value is not None else "—")
        default = meta.get("test_metrics_default", {})
        metrics = ["F1","Precision","Recall","Accuracy","PR_AUC","ROC_AUC","Balanced_Acc","MCC","F1_Macro"]
        table = pd.DataFrame({"Metrik": metrics, "Default": [default.get(k) for k in metrics],
                              "Tuned (Validation)": [tuned.get(k) for k in metrics]}).set_index("Metrik")
        st.dataframe(table.style.format("{:.4f}", na_rep="—"), use_container_width=True)
        st.bar_chart(table.loc[["F1","Precision","Recall","Accuracy"]])
        st.caption("Test terpisah dari Train dan Validation berdasarkan movie_id (sesuai rancangan notebook). Kelas positif: Spoiler.")
        matrix = ROOT / "artifacts/figures/evaluation_confusion_matrix.png"
        if matrix.is_file():
            st.markdown("**Confusion matrix**")
            st.image(str(matrix), use_container_width=True)
        else:
            st.info("Salin evaluation_confusion_matrix.png dari output notebook 03 untuk menampilkan matriks asli.")
        for name, title in [("evaluation_roc_pr_curves.png", "Kurva ROC / Precision–Recall")]:
            figure = ROOT / "artifacts/figures" / name
            if figure.is_file():
                st.markdown(f"**{title}**")
                st.image(str(figure), use_container_width=True)
        if meta.get("test_bootstrap_ci95"):
            with st.expander("Interval kepercayaan bootstrap 95%"):
                st.dataframe(pd.DataFrame.from_dict(meta["test_bootstrap_ci95"], orient="index", columns=["Batas bawah","Batas atas"]))

with method:
    st.subheader("Alur klasifikasi")
    st.markdown("""
1. **Input:** ulasan film bahasa Inggris.
2. **Preprocessing:** normalisasi, pembersihan teks, dan varian yang dipilih saat training.
3. **Feature extraction:** BoW atau TF-IDF menggunakan vocabulary yang sudah di-fit pada Train.
4. **Klasifikasi:** classifier terbaik berdasarkan F1 Validation (tie-breaker PR-AUC).
5. **Keputusan:** skor kelas Spoiler dibandingkan threshold dari Validation.
6. **Evaluasi:** performa dilaporkan pada Test, bukan dari teks yang baru diunggah tanpa label.
""")
    if meta and not meta.get("demo"):
        with st.expander("Konfigurasi model penelitian"):
            st.json({k:meta.get(k) for k in ["algorithm_name","feature_scenario","preprocessing","params","score_kind","sklearn_version","selection"]})
