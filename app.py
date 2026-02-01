import streamlit as st
import numpy as np
import pandas as pd
import joblib
import altair as alt
import os

# ======================================================
# PAGE CONFIG
# ======================================================
st.set_page_config(
    page_title="Prediksi Risiko Banjir Perkotaan",
    page_icon="🌧️",
    layout="wide"
)

# ======================================================
# LOAD MODEL
# ======================================================
@st.cache_resource
def load_models():
    lr = joblib.load("model/logreg_model.pkl")
    xgb = joblib.load("model/xgb_model.pkl")
    scaler = joblib.load("model/scaler.pkl")
    return lr, xgb, scaler

logreg_model, xgb_model, scaler = load_models()

# ======================================================
# SIDEBAR
# ======================================================
with st.sidebar:
    st.title("🌧️ Flood Risk ML App")
    st.markdown("""
**Prediksi Risiko Banjir Perkotaan**

📊 Dataset  
- Rainfall in India (1901–2015)

🤖 Model  
- Logistic Regression  
- XGBoost

🏷️ Label  
- 1 → Risiko Tinggi  
- 0 → Risiko Rendah
""")
    st.markdown("---")
    st.caption("Capstone Project / UAS PEMBELAJARAN MESIN Teknik Informatika")

# ======================================================
# HEADER
# ======================================================
st.title("🌧️ Prediksi Risiko Banjir Perkotaan")
st.write(
    "Aplikasi ini membandingkan **Logistic Regression** dan **XGBoost** "
    "untuk memprediksi **risiko banjir perkotaan** "
    "berdasarkan **curah hujan bulanan**."
)

st.markdown("---")

# ======================================================
# INPUT
# ======================================================
st.subheader("📥 Input Curah Hujan Bulanan (mm)")

scenario = st.selectbox(
    "🌦️ Pilih skenario kondisi hujan",
    (
        "Input Manual",
        "🌤️ Musim Kemarau",
        "🌦️ Normal",
        "🌧️ Musim Hujan",
        "⛈️ Hujan Ekstrem"
    )
)

default_values = [100.0] * 12
if scenario == "🌤️ Musim Kemarau":
    default_values = [40.0] * 12
elif scenario == "🌦️ Normal":
    default_values = [120.0] * 12
elif scenario == "🌧️ Musim Hujan":
    default_values = [200.0] * 12
elif scenario == "⛈️ Hujan Ekstrem":
    default_values = [400.0] * 12

months = [
    "Januari","Februari","Maret","April","Mei","Juni",
    "Juli","Agustus","September","Oktober","November","Desember"
]

cols = st.columns(3)
rainfall = []

for i, m in enumerate(months):
    with cols[i % 3]:
        rainfall.append(
            st.number_input(
                m, 0.0, 2000.0,
                value=default_values[i],
                step=10.0
            )
        )

# ======================================================
# PREDICTION BUTTON
# ======================================================
st.markdown("---")

if st.button("🔍 Prediksi Risiko Banjir", use_container_width=True):

    monthly = np.array(rainfall)

    X = np.hstack([
        monthly,
        monthly.sum(),
        monthly.mean(),
        monthly.max(),
        monthly.min(),
        monthly.std()
    ]).reshape(1, -1)

    # Logistic Regression
    lr_prob = logreg_model.predict_proba(scaler.transform(X))[0][1]
    lr_pred = int(lr_prob >= 0.5)

    # XGBoost
    xgb_prob = xgb_model.predict_proba(X)[0][1]
    xgb_pred = int(xgb_prob >= 0.5)

    st.session_state["done"] = True
    st.session_state["lr_prob"] = lr_prob
    st.session_state["xgb_prob"] = xgb_prob
    st.session_state["lr_pred"] = lr_pred
    st.session_state["xgb_pred"] = xgb_pred
    st.session_state["monthly"] = monthly

# ======================================================
# RESULT (SELALU MUNCUL, TERMASUK MANUAL)
# ======================================================
if st.session_state.get("done", False):

    lr_prob = st.session_state["lr_prob"]
    xgb_prob = st.session_state["xgb_prob"]
    lr_pred = st.session_state["lr_pred"]
    xgb_pred = st.session_state["xgb_pred"]
    monthly = st.session_state["monthly"]

    st.markdown("---")
    st.subheader("📊 Hasil Prediksi")

    c1, c2 = st.columns(2)

    with c1:
        st.metric(
            "📈 Logistic Regression",
            f"{lr_prob:.2%}",
            "Risiko Tinggi" if lr_pred else "Risiko Rendah"
        )

    with c2:
        st.metric(
            "🌲 XGBoost",
            f"{xgb_prob:.2%}",
            "Risiko Tinggi" if xgb_pred else "Risiko Rendah"
        )

    st.info("Model mengklasifikasikan Risiko Tinggi jika probabilitas ≥ 0.5")

    # ==================================================
    # PERBANDINGAN SKENARIO (JIKA BUKAN MANUAL)
    # ==================================================
    if scenario != "Input Manual":

        scenario_monthly = np.array(default_values)

        X_s = np.hstack([
            scenario_monthly,
            scenario_monthly.sum(),
            scenario_monthly.mean(),
            scenario_monthly.max(),
            scenario_monthly.min(),
            scenario_monthly.std()
        ]).reshape(1, -1)

        s_lr = logreg_model.predict_proba(
            scaler.transform(X_s)
        )[0][1]
        s_xgb = xgb_model.predict_proba(X_s)[0][1]

        compare_df = pd.DataFrame({
            "Kondisi": ["Input Manual", "Input Manual", scenario, scenario],
            "Model": ["Logistic Regression", "XGBoost",
                      "Logistic Regression", "XGBoost"],
            "Probabilitas Risiko": [
                lr_prob, xgb_prob,
                s_lr, s_xgb
            ]
        })

        st.subheader("📊 Perbandingan Risiko Manual vs Skenario")

        st.altair_chart(
            alt.Chart(compare_df)
            .mark_bar(size=50)
            .encode(
                x="Kondisi",
                y=alt.Y("Probabilitas Risiko", scale=alt.Scale(domain=[0,1])),
                color="Model",
                column="Model",
                tooltip=[
                    "Kondisi","Model",
                    alt.Tooltip("Probabilitas Risiko", format=".2%")
                ]
            )
            .properties(height=350),
            use_container_width=True
        )

    # ==================================================
    # RESULT
    # ==================================================
    st.subheader("📊 Hasil Prediksi")

    c1, c2 = st.columns(2)

    with c1:
        st.metric(
            "📈 Logistic Regression",
            f"{lr_prob:.2%}",
            "Risiko Tinggi" if lr_pred else "Risiko Rendah"
        )

    with c2:
        st.metric(
            "🌲 XGBoost",
            f"{xgb_prob:.2%}",
            "Risiko Tinggi" if xgb_pred else "Risiko Rendah"
        )
    
        # ==================================================
    # THRESHOLD INFO
    # ==================================================
    st.info("Model mengklasifikasikan Risiko Tinggi jika probabilitas ≥ 0.5")

    # ==================================================
    # RINGKASAN STATISTIK CURAH HUJAN
    # ==================================================
    st.subheader("📋 Ringkasan Statistik Curah Hujan")

    summary_df = pd.DataFrame({
        "Total Curah Hujan (mm)": [monthly.sum()],
        "Rata-rata Bulanan (mm)": [monthly.mean()],
        "Maksimum (mm)": [monthly.max()],
        "Minimum (mm)": [monthly.min()],
        "Standar Deviasi": [monthly.std()]
    })

    st.dataframe(summary_df, use_container_width=True)

    # ==================================================
    # INTERPRETASI OTOMATIS
    # ==================================================

    # ==================================================
    # GRAFIK CURAH HUJAN BULANAN
    # ==================================================
    st.markdown("---")
    st.subheader("🌧️ Pola Curah Hujan Bulanan")

    rain_df = pd.DataFrame({
        "Bulan": months,
        "Curah Hujan (mm)": monthly
    })

    line_chart = (
        alt.Chart(rain_df)
        .mark_line(point=True, strokeWidth=3)
        .encode(
            x=alt.X("Bulan", sort=months),
            y="Curah Hujan (mm)",
            tooltip=["Bulan", "Curah Hujan (mm)"]
        )
        .properties(height=350)
    )

    st.altair_chart(line_chart, use_container_width=True)

    # ==================================================
    # GRAFIK DISTRIBUSI CURAH HUJAN
    # ==================================================
    st.subheader("📊 Distribusi Curah Hujan per Bulan")

    bar_chart = (
        alt.Chart(rain_df)
        .mark_bar()
        .encode(
            x=alt.X("Bulan", sort=months),
            y="Curah Hujan (mm)",
            color=alt.Color(
                "Curah Hujan (mm)",
                scale=alt.Scale(scheme="blues")
            ),
            tooltip=["Bulan", "Curah Hujan (mm)"]
        )
        .properties(height=350)
    )

    st.altair_chart(bar_chart, use_container_width=True)

    st.subheader("🧠 Interpretasi Singkat")

    if lr_prob >= 0.5 or xgb_prob >= 0.5:
        st.write(
            "Berdasarkan pola curah hujan yang relatif tinggi dan konsisten, "
            "kedua model memprediksi **risiko banjir tinggi**."
        )
    else:

        st.write(
            "Curah hujan berada pada rentang relatif rendah hingga sedang, "
            "sehingga model memprediksi **risiko banjir rendah**."
        )

    # ==================================================
    # PROBABILITY COMPARISON
    # ==================================================
    st.markdown("---")
    st.subheader("📊 Perbandingan Probabilitas Risiko")

    prob_df = pd.DataFrame({
        "Model": ["Logistic Regression", "XGBoost"],
        "Probabilitas": [lr_prob, xgb_prob]
    })

    st.altair_chart(
        alt.Chart(prob_df)
        .mark_bar(size=70)
        .encode(
            x="Model",
            y=alt.Y("Probabilitas", scale=alt.Scale(domain=[0, 1])),
            color="Model",
            tooltip=[alt.Tooltip("Probabilitas", format=".2%")]
        )
        .properties(height=350),
        use_container_width=True
    )

# ======================================================
# EVALUASI MODEL
# ======================================================
st.markdown("---")
st.subheader("🧪 Evaluasi Kinerja Model")

metrics_path = "model/metrics.csv"

if os.path.exists(metrics_path):
    metrics_df = pd.read_csv(metrics_path)

    c1, c2 = st.columns(2)

    with c1:
        lr_m = metrics_df[metrics_df["Model"] == "Logistic Regression"].iloc[0]
        st.metric("📈 LR - F1 Score", f"{lr_m['F1_Score']:.3f}")
        st.metric("📈 LR - AUC", f"{lr_m['AUC']:.3f}")

    with c2:
        xgb_m = metrics_df[metrics_df["Model"] == "XGBoost"].iloc[0]
        st.metric("🌲 XGB - F1 Score", f"{xgb_m['F1_Score']:.3f}")
        st.metric("🌲 XGB - AUC", f"{xgb_m['AUC']:.3f}")
else:
    st.warning("⚠️ File evaluasi model (metrics.csv) belum tersedia.")

# ======================================================
# ROC CURVE
# ======================================================
st.markdown("---")
st.subheader("📈 ROC Curve")

roc_lr = "model/roc_lr.csv"
roc_xgb = "model/roc_xgb.csv"

if os.path.exists(roc_lr) and os.path.exists(roc_xgb):
    lr_df = pd.read_csv(roc_lr)
    xgb_df = pd.read_csv(roc_xgb)

    lr_df["Model"] = "Logistic Regression"
    xgb_df["Model"] = "XGBoost"

    roc_df = pd.concat([lr_df, xgb_df])

    st.altair_chart(
    alt.Chart(roc_df)
    .mark_line(point=True, strokeWidth=3)
    .encode(
        x=alt.X(
            "fpr",
            title="False Positive Rate",
            scale=alt.Scale(domain=[0, 1])
        ),
        y=alt.Y(
            "tpr",
            title="True Positive Rate",
            scale=alt.Scale(domain=[0, 1])
        ),
        color="Model",
        tooltip=["Model", "fpr", "tpr"]
    )
    .properties(height=400),
    use_container_width=True
)

# ======================================================
# CONFUSION MATRIX
# ======================================================
st.markdown("---")
st.subheader("📊 Confusion Matrix")

def plot_cm(df, title, scheme):
    df_plot = df.reset_index().melt("index")
    return (
        alt.Chart(df_plot)
        .mark_rect(stroke="black")
        .encode(
            x=alt.X("variable:N", title="Predicted"),
            y=alt.Y("index:N", title="Actual"),
            color=alt.Color(
                "value:Q",
                scale=alt.Scale(type="log", scheme=scheme)
            ),
            tooltip=["index", "variable", "value"]
        )
        .properties(title=title, height=300)
    )

cm_lr = "model/cm_logreg.csv"
cm_xgb = "model/cm_xgb.csv"

if os.path.exists(cm_lr) and os.path.exists(cm_xgb):
    c1, c2 = st.columns(2)

    with c1:
        df_lr = pd.read_csv(cm_lr, index_col=0)
        st.altair_chart(plot_cm(df_lr, "Logistic Regression", "blues"),
                        use_container_width=True)

    with c2:
        df_xgb = pd.read_csv(cm_xgb, index_col=0)
        st.altair_chart(plot_cm(df_xgb, "XGBoost", "greens"),
                        use_container_width=True)
else:
    st.warning("⚠️ File Confusion Matrix belum tersedia.")

# ======================================================
# FOOTER
# ======================================================
st.markdown("---")
st.caption(
    "Logistic Regression vs XGBoost | "
    "Rainfall in India (1901–2015) | "
    "Capstone Project / UAS PEMBELAJARAN MESIN Teknik Informatika"
)
