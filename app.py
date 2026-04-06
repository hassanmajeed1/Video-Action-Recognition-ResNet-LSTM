import streamlit as st
import tensorflow as tf
import keras
import cv2
import numpy as np
import tempfile
import os
import time

from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input

# ═══════════════════════════════════════════════════════════
#  MONKEY PATCH  (fixes quantization_config bug on Windows)
# ═══════════════════════════════════════════════════════════
original_dense_from_config = keras.layers.Dense.from_config

@classmethod
def patched_dense_from_config(cls, config):
    config.pop('quantization_config', None)
    return original_dense_from_config.__func__(cls, config)

keras.layers.Dense.from_config = patched_dense_from_config

# ═══════════════════════════════════════════════════════════
#  PAGE CONFIG  (must be the very first Streamlit call)
# ═══════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Action AI · Hassan Majeed",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ═══════════════════════════════════════════════════════════
#  CUSTOM CSS
# ═══════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:wght@400;500&display=swap');

html, body, [data-testid="stAppViewContainer"] {
    background: #0a0a0f !important;
    color: #e8e6df !important;
    font-family: 'Syne', sans-serif !important;
}
[data-testid="stHeader"]  { background: transparent !important; }
[data-testid="stSidebar"] { display: none; }
.block-container {
    padding: 2rem 3rem 4rem !important;
    max-width: 1200px !important;
}

/* ── Hero ── */
.hero { text-align: center; padding: 3rem 0 2rem; }
.hero-eyebrow {
    font-family: 'DM Mono', monospace;
    font-size: 0.72rem; letter-spacing: 0.22em;
    color: #ff6b35; text-transform: uppercase; margin-bottom: 0.8rem;
}
.hero-title {
    font-size: clamp(2.4rem, 5vw, 4.2rem);
    font-weight: 800; line-height: 1.05; letter-spacing: -0.03em;
    background: linear-gradient(135deg, #ffffff 30%, #ff6b35 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text; margin: 0;
}
.hero-sub {
    margin-top: 0.8rem; color: #6b6a64; font-size: 0.95rem;
    font-family: 'DM Mono', monospace; letter-spacing: 0.04em;
}
.divider { border: none; border-top: 1px solid #1e1e28; margin: 1.5rem 0 2.5rem; }

/* ── Upload zone ── */
[data-testid="stFileUploader"] {
    background: #0f0f18 !important;
    border: 1.5px dashed #2a2a3a !important;
    border-radius: 16px !important;
    padding: 1.5rem !important;
}
[data-testid="stFileUploader"]:hover { border-color: #ff6b35 !important; }
[data-testid="stFileUploader"] label { color: #9b9a94 !important; font-size: 0.9rem !important; }

/* ── VIDEO FIX: caps height so tall portrait videos don't dominate ── */
video {
    border-radius: 14px !important;
    border: 1px solid #1e1e28 !important;
    width: 100% !important;
    max-height: 320px !important;
    object-fit: contain !important;
    background: #000 !important;
}
[data-testid="stVideo"] {
    max-height: 340px !important;
    overflow: hidden !important;
}

/* ── Section labels ── */
.section-label {
    font-family: 'DM Mono', monospace;
    font-size: 0.68rem; letter-spacing: 0.2em;
    color: #ff6b35; text-transform: uppercase;
    margin-bottom: 0.6rem; display: block;
}

/* ── Predict button ── */
[data-testid="baseButton-primary"] {
    background: #ff6b35 !important; border: none !important;
    border-radius: 10px !important; color: #0a0a0f !important;
    font-family: 'Syne', sans-serif !important; font-weight: 700 !important;
    font-size: 0.95rem !important; letter-spacing: 0.04em !important;
    padding: 0.65rem 2rem !important; width: 100% !important;
}
[data-testid="baseButton-primary"]:hover { opacity: 0.88 !important; }

/* ── Result card ── */
.result-card {
    background: linear-gradient(135deg, #13131e 0%, #0f0f18 100%);
    border: 1px solid #2a2a3a; border-radius: 20px;
    padding: 2rem; margin-top: 1rem; text-align: center;
    position: relative; overflow: hidden;
}
.result-card::before {
    content: ''; position: absolute; top: 0; left: 0; right: 0; height: 2px;
    background: linear-gradient(90deg, transparent, #ff6b35, transparent);
}
.result-label {
    font-family: 'DM Mono', monospace; font-size: 0.68rem;
    letter-spacing: 0.2em; color: #6b6a64; text-transform: uppercase; margin-bottom: 0.5rem;
}
.result-class  { font-size: 2.4rem; font-weight: 800; letter-spacing: -0.02em; color: #ffffff; line-height: 1.1; }
.result-conf   { font-family: 'DM Mono', monospace; font-size: 1.1rem; color: #ff6b35; margin-top: 0.4rem; font-weight: 500; }

/* ── Score bars ── */
.score-row      { display: flex; align-items: center; gap: 12px; margin-bottom: 10px; }
.score-name     { font-family: 'DM Mono', monospace; font-size: 0.78rem; color: #9b9a94; width: 150px; flex-shrink: 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.score-name.top { color: #ffffff; font-weight: 500; }
.score-bar-bg   { flex: 1; height: 6px; background: #1e1e28; border-radius: 99px; overflow: hidden; }
.score-bar-fill { height: 100%; border-radius: 99px; background: #3a3a4a; }
.score-bar-fill.top { background: linear-gradient(90deg, #ff6b35, #ff9a6b); }
.score-pct      { font-family: 'DM Mono', monospace; font-size: 0.75rem; color: #6b6a64; width: 44px; text-align: right; flex-shrink: 0; }
.score-pct.top  { color: #ff6b35; }

/* ── Info chips ── */
.info-chip {
    display: inline-flex; align-items: center; gap: 6px;
    background: #1a1a26; border: 1px solid #2a2a3a; border-radius: 99px;
    padding: 4px 14px; font-family: 'DM Mono', monospace; font-size: 0.7rem;
    color: #6b6a64; margin: 0.2rem;
}

/* ── Debug box ── */
.debug-box {
    background: #0f0f18; border: 1px solid #2a2a3a; border-radius: 12px;
    padding: 1rem 1.2rem; margin-top: 0.5rem;
    font-family: 'DM Mono', monospace; font-size: 0.72rem;
    color: #6b6a64; line-height: 1.8; white-space: pre;
}
.debug-box b { color: #ff6b35; }

/* ── Streamlit overrides ── */
p  { color: #9b9a94 !important; }
h1, h2, h3 { color: #e8e6df !important; font-family: 'Syne', sans-serif !important; }
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════
#  CLASS INDICES — EXACT MATCH TO TRAINING NOTEBOOK
#
#  Your training notebook used:
#      CLASS_TO_IDX = {cls: i for i, cls in enumerate(SELECTED_CLASSES)}
#
#  This means index = position in the list below, NOT alphabetical.
#  Basketball=0, WritingOnBoard=1, Swing=2 ... HorseRiding=14
#
#  The previous code used sorted() which gave alphabetical order
#  (Archery=0, Basketball=1 ...) — completely wrong → wrong predictions.
# ═══════════════════════════════════════════════════════════
SELECTED_CLASSES = [
    "Basketball",     # index 0
    "WritingOnBoard", # index 1
    "Swing",          # index 2
    "SkyDiving",      # index 3
    "MilitaryParade", # index 4
    "CricketBowling", # index 5
    "WalkingWithDog", # index 6
    "TennisSwing",    # index 7
    "SoccerPenalty",  # index 8
    "Skiing",         # index 9
    "Surfing",        # index 10
    "Archery",        # index 11
    "BoxingSpeedBag", # index 12
    "Diving",         # index 13
    "HorseRiding"     # index 14
]

IDX_TO_CLASS = {i: cls for i, cls in enumerate(SELECTED_CLASSES)}

CLASS_EMOJI = {
    "Archery": "🏹", "Basketball": "🏀", "BoxingSpeedBag": "🥊",
    "CricketBowling": "🏏", "Diving": "🤿", "HorseRiding": "🏇",
    "MilitaryParade": "🎖️", "Skiing": "⛷️", "SkyDiving": "🪂",
    "SoccerPenalty": "⚽", "Surfing": "🏄", "Swing": "🎡",
    "TennisSwing": "🎾", "WalkingWithDog": "🐕", "WritingOnBoard": "📝"
}

# ═══════════════════════════════════════════════════════════
#  MODEL LOADING
# ═══════════════════════════════════════════════════════════
@st.cache_resource
def load_lstm_model():
    return keras.saving.load_model('models/best_model.keras', compile=False)

@st.cache_resource
def load_feature_extractor():
    return ResNet50(weights='imagenet', include_top=False, pooling='avg')

# ═══════════════════════════════════════════════════════════
#  VIDEO PROCESSING
# ═══════════════════════════════════════════════════════════
def process_video(video_path):
    cap          = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps          = cap.get(cv2.CAP_PROP_FPS) or 30.0

    if total_frames == 0:
        cap.release()
        return None, 0, 0.0

    # Deterministic: pick exactly 16 evenly-spaced positions
    frame_indices = np.linspace(0, total_frames - 1, 16, dtype=int)

    frames = []
    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if ret:
            frame = cv2.resize(frame, (224, 224))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
        else:
            frames.append(np.zeros((224, 224, 3), dtype=np.uint8))

    cap.release()

    frames              = np.array(frames, dtype=np.float32)  # (16,224,224,3)
    frames_preprocessed = preprocess_input(frames)
    features            = feature_extractor.predict(frames_preprocessed, verbose=0)

    return np.expand_dims(features, axis=0), total_frames, fps  # (1,16,2048)

# ═══════════════════════════════════════════════════════════
#  LOAD MODELS
# ═══════════════════════════════════════════════════════════
with st.spinner("Loading AI models…"):
    try:
        lstm_model        = load_lstm_model()
        feature_extractor = load_feature_extractor()
        models_loaded     = True
    except Exception as e:
        models_loaded = False
        model_error   = str(e)

# ═══════════════════════════════════════════════════════════
#  HERO
# ═══════════════════════════════════════════════════════════
st.markdown("""
<div class="hero">
    <div class="hero-eyebrow">Deep Learning · Computer Vision</div>
    <h1 class="hero-title">Action Recognizer</h1>
    <p class="hero-sub">ResNet50 + LSTM · 15 Sports Classes · by Hassan Majeed</p>
</div>
<hr class="divider"/>
""", unsafe_allow_html=True)

if not models_loaded:
    st.error(f"❌ Model failed to load: `{model_error}`")
    st.info("Make sure `models/best_model.keras` is in the same folder as this script.")
    st.stop()

# ═══════════════════════════════════════════════════════════
#  MAIN LAYOUT
# ═══════════════════════════════════════════════════════════
col_upload, col_gap, col_result = st.columns([1.1, 0.08, 1.0])

# ─── Left: Upload ──────────────────────────────────────────
with col_upload:
    st.markdown('<span class="section-label">01 · Upload Video</span>', unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Drop a sports video here",
        type=["mp4", "mov", "avi", "mkv"],
        label_visibility="collapsed"
    )

    if uploaded_file:
        st.video(uploaded_file)
        size_mb = uploaded_file.size / (1024 * 1024)
        ext     = uploaded_file.name.split('.')[-1].upper()
        st.markdown(f"""
        <div style="margin-top:0.8rem">
            <span class="info-chip">📁 {uploaded_file.name[:24]}{'…' if len(uploaded_file.name)>24 else ''}</span>
            <span class="info-chip">💾 {size_mb:.1f} MB</span>
            <span class="info-chip">🎞 {ext}</span>
        </div>""", unsafe_allow_html=True)

# ─── Right: Prediction ─────────────────────────────────────
with col_result:
    st.markdown('<span class="section-label">02 · AI Prediction</span>', unsafe_allow_html=True)

    if not uploaded_file:
        st.markdown("""
        <div style="background:#0f0f18;border:1.5px dashed #1e1e28;border-radius:16px;
            padding:3rem 2rem;text-align:center;margin-top:0.2rem;">
            <div style="font-size:2.5rem;margin-bottom:0.8rem;">🎬</div>
            <p style="color:#3a3a4a !important;font-family:'DM Mono',monospace;
               font-size:0.78rem;letter-spacing:0.05em;">Upload a video to begin</p>
        </div>""", unsafe_allow_html=True)

    else:
        predict_btn = st.button("Analyse Video ▶", type="primary")

        if predict_btn:
            with st.spinner("Extracting features and running inference…"):

                tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
                tfile.write(uploaded_file.read())
                tfile.close()

                t0 = time.time()
                data, total_frames, fps = process_video(tfile.name)
                os.unlink(tfile.name)

                if data is not None:
                    preds    = lstm_model.predict(data, verbose=0)[0]
                    elapsed  = time.time() - t0
                    best_idx = int(np.argmax(preds))
                    label    = IDX_TO_CLASS[best_idx]
                    conf     = float(preds[best_idx])
                    emoji    = CLASS_EMOJI.get(label, "🎯")

                    # ── Result card ──
                    st.markdown(f"""
                    <div class="result-card">
                        <div class="result-label">Detected Action</div>
                        <div class="result-class">{emoji} {label}</div>
                        <div class="result-conf">{conf*100:.1f}% confidence</div>
                        <div style="margin-top:1rem">
                            <span class="info-chip">⚡ {elapsed:.2f}s</span>
                            <span class="info-chip">🧠 ResNet50 + LSTM</span>
                            <span class="info-chip">🎞 {total_frames} frames</span>
                        </div>
                    </div>""", unsafe_allow_html=True)

                    # ── Top-5 bars ──
                    st.markdown("<br>", unsafe_allow_html=True)
                    st.markdown('<span class="section-label">Top Predictions</span>', unsafe_allow_html=True)

                    results = sorted(
                        [(IDX_TO_CLASS[i], float(preds[i])) for i in range(len(SELECTED_CLASSES))],
                        key=lambda x: x[1], reverse=True
                    )

                    bars_html = ""
                    for i, (cls_name, score) in enumerate(results[:5]):
                        top_cls = "top" if i == 0 else ""
                        em      = CLASS_EMOJI.get(cls_name, "·")
                        bars_html += f"""
                        <div class="score-row">
                            <div class="score-name {top_cls}">{em} {cls_name}</div>
                            <div class="score-bar-bg">
                                <div class="score-bar-fill {top_cls}" style="width:{score*100:.1f}%"></div>
                            </div>
                            <div class="score-pct {top_cls}">{score*100:.1f}%</div>
                        </div>"""
                    st.markdown(bars_html, unsafe_allow_html=True)

                    # ── Debug panel ──
                    with st.expander("🔍 Debug: Raw Predictions (click to expand)"):
                        rows = "\n".join(
                            [f"  [{i:2d}] {IDX_TO_CLASS[i]:<18} → {float(preds[i])*100:6.3f}%"
                             for i in range(len(SELECTED_CLASSES))]
                        )
                        duration = total_frames / fps if fps > 0 else 0
                        st.markdown(f"""<div class="debug-box"><b>All class scores:</b>
{rows}

<b>Winner:</b> index {best_idx} → {label}
<b>Total frames:</b> {total_frames}  |  <b>FPS:</b> {fps:.1f}  |  <b>Duration:</b> {duration:.1f}s
<b>Frames sampled:</b> 16 via linspace
<b>Class order:</b> insertion order (matches training notebook)</div>""",
                            unsafe_allow_html=True)

                    st.balloons()

# ═══════════════════════════════════════════════════════════
#  FOOTER
# ═══════════════════════════════════════════════════════════
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("""
<hr class="divider"/>
<div style="text-align:center;">
    <p style="font-family:'DM Mono',monospace;font-size:0.68rem;
       letter-spacing:0.12em;color:#3a3a4a !important;">
        HASSAN MAJEED · ACTION AI · ResNet50 + LSTM PIPELINE
    </p>
</div>""", unsafe_allow_html=True)