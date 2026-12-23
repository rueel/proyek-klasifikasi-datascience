import json
import pathlib
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Konfigurasi Halaman Streamlit
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Sistem Klasifikasi Risiko Customer Churn Telekomunikasi (CRISP-DM)",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = pathlib.Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"
META_PATH = BASE_DIR / "models" / "model_metadata.json"
RAW_CSV = BASE_DIR / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
FIG_DIR = BASE_DIR / "reports" / "figures"

st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 60%, #0F766E 100%);
        color: white;
        padding: 1.5rem 2rem;
        border-radius: 12px;
        margin-bottom: 1.2rem;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.14);
    }
    .hero-box h1 {
        color: white !important;
        font-size: 1.65rem !important;
        margin: 0 0 0.35rem 0 !important;
    }
    .hero-box p {
        color: #E2E8F0 !important;
        margin: 0 !important;
        font-size: 0.95rem;
    }
    .risk-high {
        background-color: #FFF1F2;
        border-left: 6px solid #E11D48;
        padding: 1.15rem 1.4rem;
        border-radius: 10px;
        color: #881337;
    }
    .risk-low {
        background-color: #F0FDFA;
        border-left: 6px solid #0F766E;
        padding: 1.15rem 1.4rem;
        border-radius: 10px;
        color: #134E4A;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    return model, meta


def prepare_features(df_in: pd.DataFrame) -> pd.DataFrame:
    """Konstruksi fitur sesuai tahap Data Preparation CRISP-DM."""
    df = df_in.copy()
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])
    if "Churn" in df.columns:
        df = df.drop(columns=["Churn"])

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].astype(str).str.strip(), errors="coerce")
    df["TotalCharges"] = np.where(df["TotalCharges"].isna(), 0.0, df["TotalCharges"])

    service_cols = [
        "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"
    ]
    df["TotalServices"] = sum((df[c] == "Yes").astype(int) for c in service_cols)
    df["AvgMonthlySpend"] = np.where(df["tenure"] > 0, df["TotalCharges"] / df["tenure"], df["MonthlyCharges"])
    df["ChargeDiffFromAvg"] = df["MonthlyCharges"] - df["AvgMonthlySpend"]
    df["HasProtectionOrSupport"] = (
        (df["OnlineSecurity"] == "Yes")
        | (df["OnlineBackup"] == "Yes")
        | (df["DeviceProtection"] == "Yes")
        | (df["TechSupport"] == "Yes")
    ).astype(int)
    df["IsAutoPay"] = df["PaymentMethod"].astype(str).str.contains("automatic", case=False, na=False).astype(int)
    return df


model, meta = load_artifacts()

# ---------------------------------------------------------------------------
# Sidebar: Identitas Proyek dan Konfigurasi Model
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## Identitas Proyek")
    st.info(
        "**Nama:** Made Krisna Hery Gunawan\n\n"
        "**NIM:** 2401010397\n\n"
        "**Institusi:** Institut Bisnis dan Teknologi Indonesia (INSTIKI)\n\n"
        "**Metodologi:** CRISP-DM Classification"
    )
    st.markdown("---")
    st.markdown("## Konfigurasi Model")
    st.caption(f"**Model Terpilih:** `{meta['winner_model']}`")
    st.caption(
        f"**CV ROC-AUC:** `{meta['model_comparison'][-1]['CV_ROC_AUC_Mean']:.4f}` | "
        f"**Test ROC-AUC:** `{meta['metrics_default_050']['roc_auc']:.4f}`"
    )

    th_mode = st.radio(
        "Pengaturan Ambang Keputusan (Threshold):",
        options=[
            f"Ambang Maksimum F1 ({meta['optimal_f1_threshold']:.2f})",
            "Ambang Default (0.50)",
            "Ambang Kustom (Slider)",
        ],
        index=0,
    )
    if "Maksimum F1" in th_mode:
        threshold = float(meta["optimal_f1_threshold"])
    elif "Default" in th_mode:
        threshold = 0.50
    else:
        threshold = st.slider("Nilai Threshold Probabilitas Churn:", 0.15, 0.85, 0.33, 0.01)

    st.caption(
        f"Observasi dengan probabilitas >= **{threshold:.2f}** diklasifikasikan ke kelas **Churn (1)**."
    )

# ---------------------------------------------------------------------------
# Banner Judul Utama
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-box">
        <h1>Sistem Klasifikasi Risiko Customer Churn Telekomunikasi</h1>
        <p>Simulasi Inferensi Pipeline CRISP-DM | Dataset Publik Kaggle: IBM Telco Customer Churn (N = 7.043 Pelanggan)</p>
    </div>
    """,
    unsafe_allow_html=True,
)

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric("Model Terpilih", "Gradient Boosting", "GridSearchCV (5-Fold CV)")
kpi2.metric("Test ROC-AUC", f"{meta['metrics_default_050']['roc_auc']:.4f}", "CV ROC-AUC: 0.8500")
kpi3.metric("Test Recall (Churn)", f"{meta['metrics_optimal_threshold']['recall']*100:.2f}%", f"Pada Threshold {meta['optimal_f1_threshold']:.2f}")
kpi4.metric("Estimasi Manfaat Bersih", f"${meta['metrics_optimal_threshold']['estimated_net_benefit_usd']:,.0f}", "+$11,800 vs Threshold 0.50")

tab1, tab2, tab3 = st.tabs([
    "Prediksi Pelanggan Individu",
    "Prediksi Massal (Batch CSV)",
    "Evaluasi Model CRISP-DM",
])

# ===========================================================================
# TAB 1: PREDIKSI INDIVIDU
# ===========================================================================
with tab1:
    st.subheader("Formulir Inferensi Probabilitas Churn Pelanggan")
    preset_col1, preset_col2, _ = st.columns([1.45, 1.45, 2.1])

    if "preset" not in st.session_state:
        st.session_state["preset"] = "high_risk"

    if preset_col1.button("Muat Profil Contoh Risiko Tinggi", use_container_width=True):
        st.session_state["preset"] = "high_risk"
    if preset_col2.button("Muat Profil Contoh Risiko Rendah", use_container_width=True):
        st.session_state["preset"] = "loyal"

    is_high = st.session_state["preset"] == "high_risk"

    with st.form("single_prediction_form"):
        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown("#### Profil Demografi dan Masa Langganan")
            gender = st.selectbox("Jenis Kelamin (gender)", ["Female", "Male"], index=0 if is_high else 1)
            senior = st.selectbox("Status Lansia (SeniorCitizen)", [0, 1], format_func=lambda x: "1 - Lansia (Ya)" if x == 1 else "0 - Non-Lansia (Tidak)", index=0)
            partner = st.selectbox("Memiliki Pasangan (Partner)", ["No", "Yes"], index=0 if is_high else 1)
            dependents = st.selectbox("Memiliki Tanggungan (Dependents)", ["No", "Yes"], index=0 if is_high else 1)
            tenure = st.slider("Masa Berlangganan / Tenure (Bulan)", 0, 72, 2 if is_high else 54)

        with c2:
            st.markdown("#### Layanan Telepon dan Internet")
            phone = st.selectbox("Layanan Telepon (PhoneService)", ["Yes", "No"], index=0)
            multilines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"], index=0 if is_high else 1)
            internet = st.selectbox("Jenis Internet (InternetService)", ["Fiber optic", "DSL", "No"], index=0 if is_high else 1)
            sec = st.selectbox("Online Security", ["No", "Yes", "No internet service"], index=0 if is_high else 1)
            backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"], index=0 if is_high else 1)
            dev_prot = st.selectbox("Device Protection", ["No", "Yes", "No internet service"], index=0 if is_high else 1)
            tech = st.selectbox("Tech Support", ["No", "Yes", "No internet service"], index=0 if is_high else 1)

        with c3:
            st.markdown("#### Kontrak, Pembayaran, dan Tagihan")
            tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"], index=0 if is_high else 1)
            movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"], index=0)
            contract = st.selectbox("Jenis Kontrak (Contract)", ["Month-to-month", "One year", "Two year"], index=0 if is_high else 2)
            paperless = st.selectbox("Tagihan Paperless (PaperlessBilling)", ["Yes", "No"], index=0 if is_high else 1)
            payment = st.selectbox(
                "Metode Pembayaran (PaymentMethod)",
                ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
                index=0 if is_high else 3,
            )
            monthly = st.number_input("Tagihan Bulanan / MonthlyCharges (USD)", min_value=15.0, max_value=150.0, value=85.50 if is_high else 68.40, step=0.5)
            default_total = round(float(monthly * max(tenure, 1)) if tenure > 0 else 0.0, 2)
            total_charges = st.number_input("Total Tagihan Akumulatif / TotalCharges (USD)", min_value=0.0, max_value=12000.0, value=default_total, step=5.0)

        submitted = st.form_submit_button("Hitung Estimasi Probabilitas Churn", type="primary", use_container_width=True)

    raw_record = pd.DataFrame([{
        "gender": gender, "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
        "tenure": tenure, "PhoneService": phone, "MultipleLines": multilines,
        "InternetService": internet, "OnlineSecurity": sec, "OnlineBackup": backup,
        "DeviceProtection": dev_prot, "TechSupport": tech, "StreamingTV": tv, "StreamingMovies": movies,
        "Contract": contract, "PaperlessBilling": paperless, "PaymentMethod": payment,
        "MonthlyCharges": monthly, "TotalCharges": total_charges,
    }])

    prepped_record = prepare_features(raw_record)
    prob_churn = float(model.predict_proba(prepped_record)[0, 1])
    pred_churn = int(prob_churn >= threshold)

    st.markdown("---")
    res_left, res_right = st.columns([1.25, 1.25])

    with res_left:
        if pred_churn == 1:
            risk_tier = "Tinggi (>= 0.60)" if prob_churn >= 0.60 else f"Menengah ({threshold:.2f}-0.59)"
            st.markdown(
                f"""
                <div class="risk-high">
                    <h3 style="margin-top:0;">Hasil Klasifikasi: Prediksi Churn (Kelas 1 - Kelompok Risiko {risk_tier})</h3>
                    <p style="font-size:1.05rem; margin-bottom:0.3rem;">
                        Probabilitas Churn: <b>{prob_churn*100:.2f}%</b> (Ambang Keputusan: <b>{threshold*100:.0f}%</b>)
                    </p>
                    <p style="margin-bottom:0;">Estimasi probabilitas melampaui ambang keputusan; profil pelanggan termasuk dalam daftar sasaran retensi.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="risk-low">
                    <h3 style="margin-top:0;">Hasil Klasifikasi: Prediksi Tidak Churn (Kelas 0 - Kelompok Risiko Rendah)</h3>
                    <p style="font-size:1.05rem; margin-bottom:0.3rem;">
                        Probabilitas Churn: <b>{prob_churn*100:.2f}%</b> (Ambang Keputusan: <b>{threshold*100:.0f}%</b>)
                    </p>
                    <p style="margin-bottom:0;">Estimasi probabilitas berada di bawah ambang keputusan; tidak diperlukan alokasi insentif retensi khusus.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("#### Nilai Fitur Hasil Konstruksi (Feature Engineering)")
        fe_view = prepped_record[[
            "TotalServices", "AvgMonthlySpend", "ChargeDiffFromAvg", "HasProtectionOrSupport", "IsAutoPay"
        ]].T.rename(columns={0: "Nilai Fitur"})
        st.dataframe(fe_view, use_container_width=True)

    with res_right:
        st.markdown("#### Faktor Risiko Teridentifikasi dan Opsi Tindakan Operasional")
        recs = []
        if contract == "Month-to-month":
            recs.append("**Penawaran Kontrak Tahunan:** Evaluasi pemberian insentif peralihan dari kontrak *Month-to-month* ke kontrak *One year*.")
        if tenure <= 6:
            recs.append("**Pendampingan Masa Awal Langganan:** Masa langganan berada pada rentang <= 6 bulan; jadwalkan kontak layanan purnajual.")
        if internet == "Fiber optic" and (sec == "No" or tech == "No"):
            recs.append("**Penambahan Layanan Proteksi/Dukungan:** Pertimbangkan paket percobaan *Online Security* atau *Tech Support* pada layanan *Fiber optic*.")
        if payment == "Electronic check":
            recs.append("**Peralihan Metode Pembayaran Otomatis:** Tawarkan opsi registrasi pembayaran otomatis (*Bank transfer* atau *Credit card automatic*).")
        if monthly >= 80:
            recs.append("**Peninjauan Kesesuaian Paket Tarif:** Nilai tagihan bulanan >= USD 80; tinjau kesesuaian paket layanan dengan kebutuhan penggunaan.")
        if not recs:
            recs.append("**Pemeliharaan Layanan Reguler:** Tidak ditemukan faktor risiko utama pada atribut kontrak, masa langganan, maupun metode pembayaran.")

        for r in recs:
            st.markdown(f"- {r}")

        st.progress(min(max(prob_churn, 0.01), 0.99), text=f"Probabilitas Prediksi Kelas Churn: {prob_churn*100:.2f}%")

# ===========================================================================
# TAB 2: PREDIKSI MASSAL (BATCH CSV)
# ===========================================================================
with tab2:
    st.subheader("Inferensi Massal Data Pelanggan (Batch CSV)")
    st.write("Unggah berkas CSV dengan skema atribut Telco Customer Churn, atau gunakan 30 sampel data uji untuk pengujian skoring tabel.")

    uploaded_file = st.file_uploader("Unggah Berkas CSV Pelanggan", type=["csv"])
    use_sample = st.checkbox("Gunakan 30 sampel pelanggan acak dari dataset (random_state=42)", value=True if uploaded_file is None else False)

    df_batch_raw = None
    if uploaded_file is not None:
        df_batch_raw = pd.read_csv(uploaded_file)
    elif use_sample and RAW_CSV.exists():
        df_batch_raw = pd.read_csv(RAW_CSV).sample(30, random_state=42).reset_index(drop=True)

    if df_batch_raw is not None:
        df_batch_feat = prepare_features(df_batch_raw)
        probs_b = model.predict_proba(df_batch_feat)[:, 1]
        preds_b = (probs_b >= threshold).astype(int)

        out_df = pd.DataFrame({
            "customerID": df_batch_raw["customerID"] if "customerID" in df_batch_raw.columns else [f"CUST-{i+1:04d}" for i in range(len(df_batch_raw))],
            "Contract": df_batch_raw["Contract"],
            "tenure": df_batch_raw["tenure"],
            "InternetService": df_batch_raw["InternetService"],
            "MonthlyCharges": df_batch_raw["MonthlyCharges"],
            "Probabilitas_Churn": np.round(probs_b, 4),
            "Prediksi_Kelas": np.where(preds_b == 1, "Churn (1)", "Tidak Churn (0)"),
        }).sort_values("Probabilitas_Churn", ascending=False).reset_index(drop=True)

        n_churn = int(preds_b.sum())
        mrr_risk = float(df_batch_raw.loc[preds_b == 1, "MonthlyCharges"].sum())

        b1, b2, b3 = st.columns(3)
        b1.metric("Jumlah Observasi Dianalisis", f"{len(out_df):,}")
        b2.metric("Terklasifikasi Churn (Kelas 1)", f"{n_churn:,} ({n_churn/len(out_df)*100:.1f}%)")
        b3.metric("Total Tagihan Bulanan Kelas 1 (MRR)", f"${mrr_risk:,.2f} / bln")

        st.dataframe(out_df, use_container_width=True, height=340)
        st.download_button(
            "Unduh Hasil Prediksi (.csv)",
            data=out_df.to_csv(index=False).encode("utf-8"),
            file_name="hasil_prediksi_prioritas_churn.csv",
            mime="text/csv",
        )

# ===========================================================================
# TAB 3: EVALUASI MODEL CRISP-DM
# ===========================================================================
with tab3:
    st.subheader("Perbandingan Metrik Evaluasi 6 Skenario Model Klasifikasi")
    comp_df = pd.DataFrame(meta["model_comparison"]).sort_values("Test_ROC_AUC", ascending=False).reset_index(drop=True)
    st.dataframe(comp_df, use_container_width=True)

    g1, g2 = st.columns(2)
    with g1:
        if (FIG_DIR / "08_roc_dan_pr_curve.png").exists():
            st.image(str(FIG_DIR / "08_roc_dan_pr_curve.png"), caption="Kurva ROC dan Precision-Recall Seluruh Model")
        if (FIG_DIR / "09_feature_importance_terbaik.png").exists():
            st.image(str(FIG_DIR / "09_feature_importance_terbaik.png"), caption="15 Fitur dengan Nilai Feature Importance Tertinggi")
    with g2:
        if (FIG_DIR / "07_confusion_matrix_models.png").exists():
            st.image(str(FIG_DIR / "07_confusion_matrix_models.png"), caption="Perbandingan Confusion Matrix pada Data Uji")
        if (FIG_DIR / "10_optimasi_threshold_dampak_bisnis.png").exists():
            st.image(str(FIG_DIR / "10_optimasi_threshold_dampak_bisnis.png"), caption="Analisis Ambang Keputusan dan Simulasi Biaya-Manfaat")
