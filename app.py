import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn as sns
import pywt

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="Smart Power Quality Analyzer", layout="wide")

st.markdown("""
    <h1 style='text-align: center; color: #4ade80;'>
    ⚡ Smart Power Quality Analyzer
    </h1>
""", unsafe_allow_html=True)

st.caption("Real-time Signal Analysis using FFT, Wavelets & AI")

# ---------------- SIGNAL SETUP ----------------
fs = 1000
t = np.linspace(0, 1, fs)

# ---------------- TRAIN MODEL ----------------
@st.cache_resource
def train_model():
    X, y = [], []
    freq = 50

    for _ in range(300):
        signals = [
            (np.sin(2*np.pi*freq*t), "Normal"),
            (0.5*np.sin(2*np.pi*freq*t), "Sag"),
            (1.5*np.sin(2*np.pi*freq*t), "Swell"),
            (np.sin(2*np.pi*freq*t)
             + 0.5*np.sin(2*np.pi*3*freq*t)
             + 0.3*np.sin(2*np.pi*5*freq*t), "Harmonic")
        ]

        for signal, label in signals:
            signal += np.random.normal(0, 0.05, len(t))

            fft_vals = np.abs(np.fft.fft(signal)[:fs//2])
            f = np.fft.fftfreq(len(signal), 1/fs)[:fs//2]

            V1 = fft_vals[np.argmin(np.abs(f - freq))]
            V3 = fft_vals[np.argmin(np.abs(f - 3*freq))]
            V5 = fft_vals[np.argmin(np.abs(f - 5*freq))]
            V7 = fft_vals[np.argmin(np.abs(f - 7*freq))]

            thd = np.sqrt(V3**2 + V5**2 + V7**2) / V1 * 100

            rms = np.sqrt(np.mean(signal**2))
            peak = np.max(signal)
            mean = np.mean(signal)

            X.append([V1, V3, V5, V7, thd, rms, peak, mean])
            y.append(label)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    model = GradientBoostingClassifier()
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    cm = confusion_matrix(y_test, preds)

    return model, acc, cm

model, accuracy, cm = train_model()

# ---------------- SIDEBAR ----------------
st.sidebar.header("⚙️ Signal Controls")

amp = st.sidebar.slider("Amplitude", 0.1, 3.0, 1.0)
freq_main = st.sidebar.slider("Frequency", 40, 60, 50)
noise = st.sidebar.slider("Noise", 0.0, 0.1, 0.02)

expr = st.sidebar.text_input(
    "Signal Equation",
    "sin(2*pi*f*t) + 0.5*sin(2*pi*3*f*t)"
)

expr = expr.replace("f", str(freq_main))

safe = {"sin": np.sin, "cos": np.cos, "pi": np.pi, "t": t}

try:
    signal = amp * eval(expr, {"__builtins__": None}, safe)
except:
    st.error("Invalid expression")
    signal = np.zeros_like(t)

signal += np.random.normal(0, noise, len(t))

# ---------------- FFT ----------------
fft_vals = np.abs(np.fft.fft(signal)[:fs//2])
freq = np.fft.fftfreq(len(signal), 1/fs)[:fs//2]

# ---------------- WAVELET ----------------
coeffs = pywt.wavedec(signal, 'db4', level=3)

# ---------------- FEATURES ----------------
V1 = fft_vals[np.argmin(np.abs(freq - freq_main))]
V3 = fft_vals[np.argmin(np.abs(freq - 3*freq_main))]
V5 = fft_vals[np.argmin(np.abs(freq - 5*freq_main))]
V7 = fft_vals[np.argmin(np.abs(freq - 7*freq_main))]

thd = np.sqrt(V3**2 + V5**2 + V7**2) / V1 * 100

rms = np.sqrt(np.mean(signal**2))
peak = np.max(signal)
mean = np.mean(signal)

prediction = model.predict([[V1, V3, V5, V7, thd, rms, peak, mean]])[0]

# ---------------- UI ----------------
st.markdown("---")
st.markdown("## 📡 Signal Analysis")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### 🟢 Time Domain")
    fig, ax = plt.subplots()
    ax.plot(t, signal)
    ax.set_facecolor("#020617")
    fig.patch.set_facecolor('#020617')
    ax.tick_params(colors='white')
    st.pyplot(fig)

with col2:
    st.markdown("### 🔵 FFT Spectrum")
    fig2, ax2 = plt.subplots()
    ax2.plot(freq, fft_vals)
    ax2.set_facecolor("#020617")
    fig2.patch.set_facecolor('#020617')
    ax2.tick_params(colors='white')
    st.pyplot(fig2)

st.markdown("---")
st.markdown("## 📊 Power Quality Metrics")

col3, col4, col5 = st.columns(3)

col3.metric("THD (%)", f"{thd:.2f}")
col4.metric("RMS", f"{rms:.3f}")
col5.metric("Peak", f"{peak:.3f}")

st.markdown("---")
st.markdown("## 🤖 AI Analysis")

col6, col7 = st.columns(2)

with col6:
    st.metric("Prediction", prediction)

    if thd > 15:
        st.error("⚠️ Severe Distortion")
    elif thd > 5:
        st.warning("⚠️ Moderate Distortion")
    else:
        st.success("✅ Normal")

with col7:
    st.metric("Model Accuracy", f"{accuracy*100:.2f}%")

st.markdown("---")
st.markdown("## 🌊 Wavelet Analysis")
st.write(coeffs)

st.markdown("---")
st.markdown("## 📉 Model Performance")

fig3, ax3 = plt.subplots()
sns.heatmap(cm, annot=True, fmt='d', cmap="Blues")
st.pyplot(fig3)