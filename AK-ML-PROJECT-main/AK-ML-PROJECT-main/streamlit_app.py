"""
Streamlit Web App — Document Classifier
Run with:  streamlit run streamlit_app.py
"""

import streamlit as st
import joblib
import os
import re
import numpy as np

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DocClassify AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.stApp { background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 50%, #16213e 100%); }

.hero {
    text-align: center;
    padding: 2.5rem 1rem 1.5rem;
    background: linear-gradient(135deg, rgba(78,205,196,0.1), rgba(255,107,107,0.1));
    border-radius: 20px;
    border: 1px solid rgba(78,205,196,0.2);
    margin-bottom: 2rem;
}
.hero h1 { font-size: 2.8rem; font-weight: 700;
    background: linear-gradient(90deg, #4ECDC4, #FF6B6B);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin-bottom: 0.3rem;
}
.hero p { color: #aaa; font-size: 1.05rem; margin: 0; }

.metric-card {
    background: linear-gradient(135deg, rgba(78,205,196,0.08), rgba(255,107,107,0.08));
    border: 1px solid rgba(78,205,196,0.25);
    border-radius: 14px;
    padding: 1.2rem 1rem;
    text-align: center;
}
.metric-card h2 { font-size: 2rem; font-weight: 700; margin: 0;
    background: linear-gradient(90deg, #4ECDC4, #45B7D1);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.metric-card p  { color: #888; font-size: 0.82rem; margin: 0.3rem 0 0; }

.result-box {
    background: linear-gradient(135deg, rgba(78,205,196,0.12), rgba(69,183,209,0.12));
    border: 2px solid rgba(78,205,196,0.4);
    border-radius: 16px;
    padding: 1.8rem;
    margin-top: 1.5rem;
    text-align: center;
}
.result-box h2 { font-size: 2rem; font-weight: 700; color: #4ECDC4; margin: 0; }
.result-box p  { color: #aaa; margin: 0.5rem 0 0; }

.confidence-bar {
    background: rgba(255,255,255,0.06);
    border-radius: 8px;
    height: 10px;
    margin: 0.3rem 0;
    overflow: hidden;
}
.confidence-fill {
    height: 100%;
    border-radius: 8px;
    background: linear-gradient(90deg, #4ECDC4, #FF6B6B);
    transition: width 0.6s ease;
}

.tag {
    display: inline-block;
    background: rgba(78,205,196,0.15);
    border: 1px solid rgba(78,205,196,0.3);
    border-radius: 20px;
    padding: 0.25rem 0.75rem;
    font-size: 0.78rem;
    color: #4ECDC4;
    margin: 0.2rem;
}

.sidebar-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 12px;
    padding: 1rem;
    margin-bottom: 1rem;
}
</style>
""", unsafe_allow_html=True)

# ── Load Model ────────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_model():
    model  = joblib.load(os.path.join(BASE, 'model.pkl'))
    tfidf  = joblib.load(os.path.join(BASE, 'vectorizer.pkl'))
    labels = joblib.load(os.path.join(BASE, 'labels.pkl'))
    return model, tfidf, labels

try:
    clf, vectorizer, target_names = load_model()
    model_loaded = True
except FileNotFoundError:
    model_loaded = False

# ── Preprocess ────────────────────────────────────────────────────────────────
try:
    import nltk
    from nltk.stem import WordNetLemmatizer
    from nltk.corpus import stopwords
    nltk.download('wordnet',   quiet=True)
    nltk.download('stopwords', quiet=True)
    _lemmatizer = WordNetLemmatizer()
    _stop_words = set(stopwords.words('english'))
    def preprocess(text):
        text   = re.sub(r'[^a-zA-Z\s]', '', text.lower())
        tokens = text.split()
        tokens = [_lemmatizer.lemmatize(t) for t in tokens
                  if t not in _stop_words and len(t) > 2]
        return ' '.join(tokens)
except Exception:
    def preprocess(text):
        return text.lower()

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🧠 DocClassify AI")
    st.markdown("---")

    if model_loaded:
        st.markdown('<div class="sidebar-card">', unsafe_allow_html=True)
        st.markdown("**✅ Model Loaded**")
        st.markdown(f"Classes: **{len(target_names)}**")
        st.markdown(f"Features: **{len(vectorizer.get_feature_names_out()):,}**")
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("**Categories:**")
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
        for i, name in enumerate(target_names):
            st.markdown(
                f'<span class="tag" style="border-color:{colors[i]};color:{colors[i]}">'
                f'{name.split(".")[-1]}</span>',
                unsafe_allow_html=True
            )
    else:
        st.error("⚠️ Run `data.py` first to generate model files.")

    st.markdown("---")
    st.markdown("**How it works:**")
    st.markdown("""
1. Enter or select sample text  
2. Click **Classify**  
3. View predicted category & confidence  
    """)
    st.markdown("---")
    st.markdown('<small style="color:#555">Built with scikit-learn + Streamlit</small>',
                unsafe_allow_html=True)

# ── HERO ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <h1>🧠 DocClassify AI</h1>
  <p>Multinomial Naive Bayes / SVM · TF-IDF · Real-time Text Classification</p>
</div>
""", unsafe_allow_html=True)

# ── TABS ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🔍 Classify", "📊 Batch Analysis", "ℹ️ About"])

# ─────────────────────────────────────────────────────────────────────────────
# TAB 1 — CLASSIFY
# ─────────────────────────────────────────────────────────────────────────────
with tab1:
    col_input, col_result = st.columns([1.1, 1], gap="large")

    with col_input:
        st.markdown("#### ✍️ Enter Document Text")

        # Quick examples
        st.markdown("**Quick examples:**")
        example_map = {
            "Religion":  "I believe in God and Jesus saves.",
            "Graphics":  "OpenGL shader programming for 3D rendering pipelines.",
            "Medicine":  "Clinical trials show the new drug reduces cancer tumours.",
            "Atheism":   "Science and reason make religion obsolete in modern society.",
        }
        ex_cols = st.columns(4)
        for i, (label, txt) in enumerate(example_map.items()):
            if ex_cols[i].button(label, use_container_width=True):
                st.session_state['input_text'] = txt

        user_text = st.text_area(
            "Document",
            value=st.session_state.get('input_text', ''),
            height=200,
            placeholder="Paste or type text to classify...",
            label_visibility="collapsed"
        )

        word_count = len(user_text.split()) if user_text.strip() else 0
        st.caption(f"Word count: **{word_count}**")

        classify_btn = st.button("🚀 Classify Document", type="primary",
                                  use_container_width=True,
                                  disabled=(not model_loaded or word_count == 0))

    with col_result:
        st.markdown("#### 📈 Classification Result")

        if classify_btn and user_text.strip():
            with st.spinner("Analyzing..."):
                processed = preprocess(user_text)
                vec       = vectorizer.transform([processed])
                pred_idx  = clf.predict(vec)[0]
                category  = target_names[pred_idx]

                # Confidence
                if hasattr(clf, 'predict_proba'):
                    proba  = clf.predict_proba(vec)[0]
                    conf   = float(proba[pred_idx]) * 100
                    scores = {target_names[i]: float(p) for i, p in enumerate(proba)}
                elif hasattr(clf, 'decision_function'):
                    df_raw = clf.decision_function(vec)[0]
                    # Softmax-like normalization
                    df_exp = np.exp(df_raw - df_raw.max())
                    proba  = df_exp / df_exp.sum()
                    conf   = float(proba[pred_idx]) * 100
                    scores = {target_names[i]: float(p) for i, p in enumerate(proba)}
                else:
                    conf   = None
                    scores = {}

            short_cat = category.split('.')[-1].replace('-', ' ').title()
            conf_str  = f"{conf:.1f}%" if conf is not None else "N/A"

            st.markdown(f"""
            <div class="result-box">
                <h2>{short_cat}</h2>
                <p>Full category: <code>{category}</code></p>
                <p style="font-size:1.4rem; margin-top:0.8rem; color:#96CEB4;">
                    Confidence: <strong>{conf_str}</strong>
                </p>
            </div>
            """, unsafe_allow_html=True)

            if scores:
                st.markdown("**Confidence breakdown:**")
                CAT_COLORS = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
                sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
                for i, (cat, prob) in enumerate(sorted_scores):
                    pct = prob * 100
                    col_l, col_r = st.columns([3, 1])
                    col_l.markdown(
                        f'<span style="font-size:0.85rem;color:{CAT_COLORS[i]}">'
                        f'{cat.split(".")[-1]}</span>', unsafe_allow_html=True
                    )
                    col_r.markdown(
                        f'<span style="font-size:0.85rem;color:{CAT_COLORS[i]};'
                        f'font-weight:600">{pct:.1f}%</span>', unsafe_allow_html=True
                    )
                    st.markdown(
                        f'<div class="confidence-bar">'
                        f'<div class="confidence-fill" style="width:{pct}%;'
                        f'background:linear-gradient(90deg,{CAT_COLORS[i]},{CAT_COLORS[i]}88);">'
                        f'</div></div>',
                        unsafe_allow_html=True
                    )
        else:
            st.info("Enter some text and click **Classify Document** to see results.")

# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 — BATCH ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
with tab2:
    st.markdown("#### 📋 Batch Document Classification")
    st.markdown("Enter one document per line:")

    batch_text = st.text_area(
        "Batch input",
        height=200,
        placeholder="Document 1 text here\nDocument 2 text here\n...",
        label_visibility="collapsed"
    )

    if st.button("🔄 Classify All", type="primary",
                  disabled=(not model_loaded or not batch_text.strip())):
        lines = [l.strip() for l in batch_text.strip().split('\n') if l.strip()]
        if lines:
            import pandas as pd
            rows = []
            with st.spinner(f"Classifying {len(lines)} documents..."):
                for line in lines:
                    proc     = preprocess(line)
                    vec      = vectorizer.transform([proc])
                    pred_idx = clf.predict(vec)[0]
                    category = target_names[pred_idx]
                    short    = category.split('.')[-1]

                    if hasattr(clf, 'predict_proba'):
                        proba = clf.predict_proba(vec)[0]
                        conf  = float(proba[pred_idx]) * 100
                    elif hasattr(clf, 'decision_function'):
                        df_raw = clf.decision_function(vec)[0]
                        df_exp = np.exp(df_raw - df_raw.max())
                        proba  = df_exp / df_exp.sum()
                        conf   = float(proba[pred_idx]) * 100
                    else:
                        conf = None

                    rows.append({
                        'Text (preview)': line[:60] + '...' if len(line) > 60 else line,
                        'Category':       short,
                        'Full Category':  category,
                        'Confidence':     f"{conf:.1f}%" if conf else "N/A",
                    })

            df = pd.DataFrame(rows)
            st.dataframe(df, use_container_width=True)

            # Category distribution pie
            cat_counts = df['Category'].value_counts()
            st.markdown("**Category Distribution:**")
            st.bar_chart(cat_counts)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 3 — ABOUT
# ─────────────────────────────────────────────────────────────────────────────
with tab3:
    st.markdown("#### ℹ️ About This Project")
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("""
**Pipeline Overview:**
- Dataset: 20 Newsgroups (4 categories)  
- Preprocessing: NLTK Lemmatization + Stopword removal  
- Features: TF-IDF (unigrams + bigrams)  
- Tuning: GridSearchCV (5-fold CV)  
- Models compared: NB · LR · LinearSVM · SGD  
- Persistence: joblib (`.pkl` files)  
        """)

    with c2:
        st.markdown("""
**Technologies:**
- scikit-learn  
- NLTK  
- NumPy / Pandas  
- Matplotlib / Seaborn  
- Streamlit  

**Categories:**
- `alt.atheism`  
- `soc.religion.christian`  
- `comp.graphics`  
- `sci.med`  
        """)

    st.markdown("---")
    st.markdown("**Run the training pipeline:**")
    st.code("python data.py", language="bash")
    st.markdown("**Launch this app:**")
    st.code("streamlit run streamlit_app.py", language="bash")
