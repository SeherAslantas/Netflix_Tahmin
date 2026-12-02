
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
from tensorflow.keras.models import load_model

st.set_page_config(
    page_title="Netflix Subscriber Forecast",
    page_icon="🎬",
    layout="wide"
)

st.title("🎬 Netflix Abone Sayısı Tahmini")
st.write("LSTM modeli ile Netflix'in gelecek dönemlerdeki abone sayısını tahmin edin.")

# Model ve scaler yükleme
@st.cache_resource
def load_files():
    model = load_model("netflix_lstm.keras")
    scaler = joblib.load("netflix_scaler.pkl")
    return model, scaler

model, scaler = load_files()

# Veri yükleme
df = pd.read_csv("Netflix-Subscriptions.csv")
df["Subscribers"] = pd.to_numeric(df["Subscribers"], errors="coerce")
df = df.dropna(subset=["Subscribers"])
df = df.sort_values("Time Period").reset_index(drop=True)

# Geçmiş veriler
st.subheader("📊 Netflix Abone Verileri")

col1, col2 = st.columns(2)

with col1:
    st.metric("Toplam Dönem", len(df))

with col2:
    st.metric(
        "Son Abone Sayısı",
        f"{df['Subscribers'].iloc[-1]:,.2f}"
    )

# Geçmiş grafik
fig = go.Figure()

fig.add_trace(go.Scatter(
    x=df["Time Period"],
    y=df["Subscribers"],
    mode="lines+markers",
    name="Gerçek Abone Sayısı"
))

fig.update_layout(
    title="Netflix Abone Sayısının Zaman İçindeki Değişimi",
    xaxis_title="Dönem",
    yaxis_title="Abone Sayısı",
    template="plotly_white"
)

st.plotly_chart(fig, use_container_width=True)

# Tahmin
st.subheader("🔮 Gelecek Abone Sayısı Tahmini")

periods = st.slider(
    "Kaç gelecek çeyrek tahmin edilsin?",
    min_value=1,
    max_value=8,
    value=4
)

if st.button("Tahmin Et", type="primary"):

    window = 4

    if len(df) < window:
        st.error("Tahmin için yeterli geçmiş veri bulunmuyor.")
    else:
        # Son 4 dönemlik veri
        last_values = df["Subscribers"].values[-window:]
        current_input = scaler.transform(
            last_values.reshape(-1, 1)
        )

        predictions = []

        for _ in range(periods):
            X = current_input[-window:].reshape(1, window, 1)

            pred = model.predict(X, verbose=0)

            predicted_value = scaler.inverse_transform(pred)[0, 0]
            predictions.append(predicted_value)

            current_input = np.vstack([
                current_input,
                pred
            ])

        # Gelecek dönem etiketleri
        future_labels = [
            f"Tahmin {i+1}"
            for i in range(periods)
        ]

        forecast_df = pd.DataFrame({
            "Dönem": future_labels,
            "Tahmin Edilen Abone Sayısı": predictions
        })

        st.success("Tahminler başarıyla oluşturuldu.")

        st.dataframe(
            forecast_df,
            use_container_width=True,
            hide_index=True
        )

        # Tahmin grafiği
        forecast_fig = go.Figure()

        forecast_fig.add_trace(go.Scatter(
            x=df["Time Period"],
            y=df["Subscribers"],
            mode="lines+markers",
            name="Gerçek Abone Sayısı"
        ))

        forecast_fig.add_trace(go.Scatter(
            x=future_labels,
            y=predictions,
            mode="lines+markers",
            name="Tahmin Edilen Abone Sayısı",
            line=dict(dash="dash")
        ))

        forecast_fig.update_layout(
            title="Netflix Gelecek Abone Sayısı Tahmini",
            xaxis_title="Dönem",
            yaxis_title="Abone Sayısı",
            template="plotly_white"
        )

        st.plotly_chart(
            forecast_fig,
            use_container_width=True
        )

        st.metric(
            "Son Tahmin",
            f"{predictions[-1]:,.2f}"
        )

st.caption("Netflix Subscriber Forecasting | LSTM Deep Learning Model")
