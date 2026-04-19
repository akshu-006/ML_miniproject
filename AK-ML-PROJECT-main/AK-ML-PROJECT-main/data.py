import numpy as np
import pandas as pd
import re
import warnings
import joblib
import os

warnings.filterwarnings('ignore')

# ============================================================================
# IMPORTS
# ============================================================================
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.svm import LinearSVC
from sklearn.model_selection import (
    train_test_split, GridSearchCV, cross_val_score, StratifiedKFold
)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report, roc_auc_score
)
from sklearn.preprocessing import label_binarize
from sklearn.pipeline import Pipeline
from sklearn.decomposition import LatentDirichletAllocation

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

# NLTK
import nltk
nltk.download('wordnet',   quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('punkt',     quiet=True)
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords

# ============================================================================
# 1. CONFIGURATION
# ============================================================================
CATEGORIES = ['alt.atheism', 'soc.religion.christian', 'comp.graphics', 'sci.med']
RANDOM_STATE = 42
TEST_SIZE    = 0.2
OUTPUT_DIR   = os.path.dirname(os.path.abspath(__file__))

print("=" * 70)
print("  UPGRADED DOCUMENT CLASSIFICATION — MULTI-MODEL NLP PIPELINE")
print("=" * 70)

# ============================================================================
# 2. TEXT PREPROCESSING
# ============================================================================
print("\n[1] Setting up Text Preprocessor (NLTK Lemmatizer)...")
lemmatizer = WordNetLemmatizer()
stop_words  = set(stopwords.words('english'))

def preprocess(text):
    text   = re.sub(r'[^a-zA-Z\s]', '', text.lower())
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(t) for t in tokens
              if t not in stop_words and len(t) > 2]
    return ' '.join(tokens)

print("  ✓ Lemmatizer ready")

# ============================================================================
# 3. DATA LOADING
# ============================================================================
print("\n[2] Loading 20 Newsgroups Dataset...")
dataset = fetch_20newsgroups(
    subset='all',
    categories=CATEGORIES,
    shuffle=True,
    random_state=RANDOM_STATE,
    remove=('headers', 'footers', 'quotes')
)

X_raw        = dataset.data
y            = dataset.target
target_names = dataset.target_names

print(f"  ✓ Loaded {len(X_raw)} documents across {len(target_names)} categories")
print(f"  ✓ Categories: {target_names}")
print(f"  ✓ Class distribution: {dict(zip(target_names, np.bincount(y)))}")

# ============================================================================
# 4. PREPROCESSING
# ============================================================================
print("\n[3] Preprocessing documents (lemmatization + stopword removal)...")
X = [preprocess(doc) for doc in X_raw]
print(f"  ✓ Preprocessed {len(X)} documents")

# ============================================================================
# 5. TRAIN-TEST SPLIT
# ============================================================================
print("\n[4] Splitting Data...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)
print(f"  ✓ Training samples: {len(X_train)}")
print(f"  ✓ Test samples:     {len(X_test)}")

# ============================================================================
# 6. GRIDSEARCHCV — HYPERPARAMETER TUNING (on best model: LinearSVC)
# ============================================================================
print("\n[5] Running GridSearchCV for Hyperparameter Tuning (LinearSVC)...")
print("    (This may take a few minutes...)")

svc_pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(stop_words='english', lowercase=True)),
    ('clf',   LinearSVC())
])

param_grid = {
    'tfidf__max_features': [5000, 10000],
    'tfidf__ngram_range':  [(1, 1), (1, 2)],
    'tfidf__max_df':       [0.7, 0.9],
    'clf__C':              [0.5, 1.0, 2.0],
}

cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
grid_search = GridSearchCV(
    svc_pipeline, param_grid,
    cv=cv_strategy, n_jobs=-1,
    scoring='f1_weighted', verbose=0
)
grid_search.fit(X_train, y_train)

best_params = grid_search.best_params_
best_score  = grid_search.best_score_
print(f"  ✓ Best CV F1:  {best_score:.4f}")
print(f"  ✓ Best Params: {best_params}")

# ============================================================================
# 7. MULTI-MODEL COMPARISON
# ============================================================================
print("\n[6] Comparing Multiple Classifiers...")

# Shared vectorizer with best params found above
best_max_features = best_params['tfidf__max_features']
best_ngram        = best_params['tfidf__ngram_range']
best_max_df       = best_params['tfidf__max_df']

shared_tfidf = TfidfVectorizer(
    max_features=best_max_features,
    ngram_range=best_ngram,
    max_df=best_max_df,
    stop_words='english',
    lowercase=True
)

X_train_tfidf = shared_tfidf.fit_transform(X_train)
X_test_tfidf  = shared_tfidf.transform(X_test)

models = {
    'Multinomial NB':      MultinomialNB(alpha=0.5),
    'Logistic Regression': LogisticRegression(max_iter=1000, C=1.0,
                                               solver='lbfgs'),
    'Linear SVM':          LinearSVC(C=best_params['clf__C'], max_iter=2000),
    'SGD Classifier':      SGDClassifier(loss='hinge', max_iter=200,
                                          random_state=RANDOM_STATE),
}

comparison_results = {}
cv_results         = {}

for name, clf in models.items():
    clf.fit(X_train_tfidf, y_train)
    y_pred = clf.predict(X_test_tfidf)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted')
    rec  = recall_score(y_test, y_pred,    average='weighted')
    f1   = f1_score(y_test, y_pred,        average='weighted')

    comparison_results[name] = {
        'clf': clf, 'y_pred': y_pred,
        'Accuracy': acc, 'Precision': prec, 'Recall': rec, 'F1': f1
    }

    # 5-fold cross-validation
    cv_pipe = Pipeline([('tfidf', shared_tfidf), ('clf', clf)])
    cv_scores = cross_val_score(
        Pipeline([
            ('tfidf', TfidfVectorizer(
                max_features=best_max_features, ngram_range=best_ngram,
                max_df=best_max_df, stop_words='english')),
            ('clf', clf)
        ]),
        X_train, y_train, cv=3, scoring='f1_weighted'
    )
    cv_results[name] = cv_scores
    print(f"  ✓ {name:<22} Acc={acc:.4f}  F1={f1:.4f}  CV-F1={cv_scores.mean():.4f}±{cv_scores.std():.4f}")

# ============================================================================
# 8. SELECT BEST MODEL
# ============================================================================
best_model_name = max(comparison_results, key=lambda k: comparison_results[k]['F1'])
best_clf        = comparison_results[best_model_name]['clf']
best_y_pred     = comparison_results[best_model_name]['y_pred']

print(f"\n  🏆 Best Model: {best_model_name}")

# ============================================================================
# 9. DETAILED METRICS FOR BEST MODEL
# ============================================================================
print("\n" + "=" * 70)
print(f"  DETAILED METRICS — {best_model_name}")
print("=" * 70)
acc  = comparison_results[best_model_name]['Accuracy']
prec = comparison_results[best_model_name]['Precision']
rec  = comparison_results[best_model_name]['Recall']
f1   = comparison_results[best_model_name]['F1']

print(f"\n  Accuracy:  {acc:.4f}")
print(f"  Precision: {prec:.4f}")
print(f"  Recall:    {rec:.4f}")
print(f"  F1-Score:  {f1:.4f}")

# ROC-AUC (only for models with predict_proba)
if hasattr(best_clf, 'predict_proba'):
    y_proba = best_clf.predict_proba(X_test_tfidf)
    y_bin   = label_binarize(y_test, classes=list(range(len(target_names))))
    auc     = roc_auc_score(y_bin, y_proba, multi_class='ovr', average='weighted')
    print(f"  ROC-AUC:   {auc:.4f}")
else:
    print(f"  ROC-AUC:   N/A (model doesn't support predict_proba)")

print("\n" + "-" * 70)
print("  CLASSIFICATION REPORT")
print("-" * 70)
print(classification_report(y_test, best_y_pred, target_names=target_names))

# Confusion Matrix
cm = confusion_matrix(y_test, best_y_pred)
print("\n  Confusion Matrix:")
print(cm)

# ============================================================================
# 10. FEATURE IMPORTANCE (TOP WORDS PER CLASS)
# ============================================================================
print("\n" + "=" * 70)
print("  TOP DISCRIMINATIVE FEATURES (TF-IDF)")
print("=" * 70)
feature_names = shared_tfidf.get_feature_names_out()

if hasattr(best_clf, 'feature_log_prob_'):
    # Naive Bayes
    for idx, cat in enumerate(target_names):
        top_idx  = np.argsort(best_clf.feature_log_prob_[idx])[-10:][::-1]
        top_words = [feature_names[i] for i in top_idx]
        print(f"\n  {cat}: {', '.join(top_words)}")
elif hasattr(best_clf, 'coef_'):
    # SVM / LR / SGD
    for idx, cat in enumerate(target_names):
        top_idx   = np.argsort(best_clf.coef_[idx])[-10:][::-1]
        top_words = [feature_names[i] for i in top_idx]
        print(f"\n  {cat}: {', '.join(top_words)}")

# ============================================================================
# 11. LDA TOPIC MODELING
# ============================================================================
print("\n" + "=" * 70)
print("  LDA TOPIC MODELING (10 Topics)")
print("=" * 70)
lda = LatentDirichletAllocation(n_components=10, max_iter=20,
                                  random_state=RANDOM_STATE, n_jobs=-1)
lda.fit(X_train_tfidf)

# Use only single-word features for LDA topics
unigram_tfidf = TfidfVectorizer(
    max_features=best_max_features,
    ngram_range=(1, 1),
    max_df=best_max_df,
    stop_words='english'
)
unigram_tfidf.fit(X_train)
lda2 = LatentDirichletAllocation(n_components=10, max_iter=20,
                                   random_state=RANDOM_STATE, n_jobs=-1)
lda2.fit(unigram_tfidf.transform(X_train))
feat_names_uni = unigram_tfidf.get_feature_names_out()

for idx, topic in enumerate(lda2.components_):
    top_words = [feat_names_uni[i] for i in topic.argsort()[-8:]][::-1]
    print(f"  Topic {idx+1:>2}: {', '.join(top_words)}")

# ============================================================================
# 12. SAVE MODEL (JOBLIB)
# ============================================================================
print("\n[7] Saving Best Model...")
save_path_model      = os.path.join(OUTPUT_DIR, 'model.pkl')
save_path_vectorizer = os.path.join(OUTPUT_DIR, 'vectorizer.pkl')
save_path_labels     = os.path.join(OUTPUT_DIR, 'labels.pkl')

joblib.dump(best_clf,       save_path_model)
joblib.dump(shared_tfidf,   save_path_vectorizer)
joblib.dump(list(target_names), save_path_labels)

print(f"  ✓ Model saved:      {save_path_model}")
print(f"  ✓ Vectorizer saved: {save_path_vectorizer}")
print(f"  ✓ Labels saved:     {save_path_labels}")

# ============================================================================
# 13. VISUALIZATIONS — PREMIUM MULTI-PANEL FIGURE
# ============================================================================
print("\n[8] Generating Visualizations...")

plt.style.use('seaborn-v0_8-darkgrid')
fig = plt.figure(figsize=(22, 18))
fig.patch.set_facecolor('#0f0f1a')
gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.38)

PALETTE = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4',
           '#FFEAA7', '#DDA0DD', '#98D8C8', '#F7DC6F']

# ── Panel 1: Confusion Matrix (best model) ──
ax1 = fig.add_subplot(gs[0, 0])
short_names = [n.split('.')[-1][:10] for n in target_names]
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=short_names, yticklabels=short_names,
            ax=ax1, linewidths=0.5, cbar_kws={'shrink': 0.8})
ax1.set_title(f'Confusion Matrix\n{best_model_name}',
              fontsize=11, fontweight='bold', color='white', pad=10)
ax1.set_xlabel('Predicted', color='#aaa', fontsize=9)
ax1.set_ylabel('Actual',    color='#aaa', fontsize=9)
ax1.tick_params(colors='#aaa', labelsize=8)
ax1.set_facecolor('#1a1a2e')

# ── Panel 2: Model Comparison Bar Chart ──
ax2 = fig.add_subplot(gs[0, 1])
model_names  = list(comparison_results.keys())
model_f1s    = [comparison_results[m]['F1'] for m in model_names]
model_accs   = [comparison_results[m]['Accuracy'] for m in model_names]
x = np.arange(len(model_names))
bars1 = ax2.bar(x - 0.2, model_accs, 0.35, label='Accuracy',
                color=PALETTE[2], alpha=0.85, edgecolor='white', linewidth=0.5)
bars2 = ax2.bar(x + 0.2, model_f1s,  0.35, label='F1-Score',
                color=PALETTE[0], alpha=0.85, edgecolor='white', linewidth=0.5)
ax2.set_xticks(x)
ax2.set_xticklabels([m.replace(' ', '\n') for m in model_names],
                    fontsize=8, color='#aaa')
ax2.set_ylim([0.7, 1.0])
ax2.set_title('Model Comparison', fontsize=11, fontweight='bold', color='white')
ax2.legend(fontsize=8, facecolor='#1a1a2e', labelcolor='white')
ax2.tick_params(colors='#aaa', labelsize=8)
ax2.set_facecolor('#1a1a2e')
for bar in list(bars1) + list(bars2):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
             f'{bar.get_height():.3f}', ha='center', va='bottom',
             fontsize=7, color='white', fontweight='bold')

# ── Panel 3: Cross-Validation Scores ──
ax3 = fig.add_subplot(gs[0, 2])
cv_means = [cv_results[m].mean() for m in model_names]
cv_stds  = [cv_results[m].std()  for m in model_names]
bars3 = ax3.barh(model_names, cv_means, xerr=cv_stds,
                 color=PALETTE[:len(model_names)], alpha=0.85,
                 edgecolor='white', linewidth=0.5, capsize=4,
                 error_kw={'ecolor': 'white', 'alpha': 0.7})
ax3.set_xlim([0.7, 1.0])
ax3.set_title('Cross-Validation F1\n(3-Fold)', fontsize=11,
              fontweight='bold', color='white')
ax3.tick_params(colors='#aaa', labelsize=8)
ax3.set_facecolor('#1a1a2e')
for i, (mean, std) in enumerate(zip(cv_means, cv_stds)):
    ax3.text(mean + 0.002, i, f'{mean:.3f}±{std:.3f}',
             va='center', fontsize=7.5, color='white')

# ── Panel 4: Per-Metric Radar Breakdown ──
ax4 = fig.add_subplot(gs[1, 0])
metrics_list = ['Accuracy', 'Precision', 'Recall', 'F1']
for i, (name, res) in enumerate(comparison_results.items()):
    vals = [res[m] for m in metrics_list]
    ax4.plot(metrics_list, vals, marker='o', label=name,
             color=PALETTE[i], linewidth=2, markersize=6)
ax4.set_ylim([0.7, 1.0])
ax4.set_title('Metrics per Model', fontsize=11, fontweight='bold', color='white')
ax4.legend(fontsize=7, facecolor='#1a1a2e', labelcolor='white', loc='lower right')
ax4.tick_params(colors='#aaa', labelsize=8)
ax4.set_facecolor('#1a1a2e')

# ── Panel 5: Class Distribution ──
ax5 = fig.add_subplot(gs[1, 1])
class_counts = np.bincount(y)
wedge_props  = {'linewidth': 2, 'edgecolor': '#0f0f1a'}
wedges, texts, autotexts = ax5.pie(
    class_counts,
    labels=[n.split('.')[-1] for n in target_names],
    autopct='%1.1f%%',
    colors=PALETTE[:len(target_names)],
    wedgeprops=wedge_props,
    startangle=140
)
for t in texts + autotexts:
    t.set_color('white')
    t.set_fontsize(8)
ax5.set_title('Class Distribution', fontsize=11, fontweight='bold', color='white')
ax5.set_facecolor('#1a1a2e')

# ── Panel 6: GridSearchCV Heatmap (C vs max_features) ──
ax6 = fig.add_subplot(gs[1, 2])
cv_res_df = pd.DataFrame(grid_search.cv_results_)
pivot_mask = cv_res_df[
    (cv_res_df['param_tfidf__ngram_range'].astype(str) == str(best_ngram)) &
    (cv_res_df['param_tfidf__max_df'] == best_max_df)
].pivot_table(
    index='param_clf__C',
    columns='param_tfidf__max_features',
    values='mean_test_score'
)
if not pivot_mask.empty:
    sns.heatmap(pivot_mask, annot=True, fmt='.3f', cmap='YlOrRd',
                ax=ax6, cbar_kws={'shrink': 0.8}, linewidths=0.5)
    ax6.set_title('GridSearch Heatmap\n(C vs max_features)', fontsize=11,
                  fontweight='bold', color='white')
    ax6.tick_params(colors='#aaa', labelsize=8)
    ax6.set_facecolor('#1a1a2e')
    ax6.set_xlabel('max_features', color='#aaa', fontsize=9)
    ax6.set_ylabel('C',           color='#aaa', fontsize=9)
else:
    ax6.set_visible(False)

# ── Panel 7: Top Words — Best Model (bottom row spanning full width) ──
ax7 = fig.add_subplot(gs[2, :])
ax7.set_facecolor('#1a1a2e')
ax7.axis('off')

top_n = 8
if hasattr(best_clf, 'coef_'):
    coef = best_clf.coef_
    x_pos = 0
    for cat_idx, cat_name in enumerate(target_names):
        top_idx   = np.argsort(coef[cat_idx])[-top_n:][::-1]
        top_words = [feature_names[i]   for i in top_idx]
        top_vals  = [coef[cat_idx][i]   for i in top_idx]
        y_pos = np.arange(top_n) * 0.12
        for j, (word, val) in enumerate(zip(top_words, top_vals)):
            ax7.text(x_pos, 0.85 - j * 0.1, f'{word}',
                     transform=ax7.transAxes,
                     fontsize=8.5, color=PALETTE[cat_idx],
                     fontweight='bold' if j == 0 else 'normal')
        ax7.text(x_pos, 0.97, cat_name.split('.')[-1].upper(),
                 transform=ax7.transAxes,
                 fontsize=9, color=PALETTE[cat_idx], fontweight='bold')
        x_pos += 0.25

ax7.set_title(f'Top {top_n} Discriminative Words per Category ({best_model_name})',
              fontsize=11, fontweight='bold', color='white', pad=10)

# ── Global Title ──
fig.suptitle(
    'Upgraded NLP Pipeline — Document Classification Report',
    fontsize=16, fontweight='bold', color='white', y=0.98
)

out_path = os.path.join(OUTPUT_DIR, 'classification_results.png')
plt.savefig(out_path, dpi=150, bbox_inches='tight',
            facecolor=fig.get_facecolor())
plt.close()
print(f"  ✓ Visualization saved → {out_path}")

# ============================================================================
# 14. SAMPLE PREDICTIONS
# ============================================================================
print("\n" + "=" * 70)
print("  SAMPLE PREDICTIONS")
print("=" * 70)

sample_docs = [
    "I believe in God and Jesus Christ saved my soul",
    "The graphics card is powerful for 3D gaming and rendering",
    "Medical research shows promising new cancer treatment options",
    "Religion has no place in modern scientific discourse",
    "OpenGL shader programming for real-time rendering pipelines",
    "Doctors recommend new vaccine for infectious disease prevention",
]

sample_tfidf = shared_tfidf.transform([preprocess(d) for d in sample_docs])
preds        = best_clf.predict(sample_tfidf)

for i, (doc, pred) in enumerate(zip(sample_docs, preds)):
    print(f"\n  Doc {i+1}: \"{doc[:55]}...\"")
    print(f"  → Predicted: {target_names[pred]}")

# ============================================================================
# 15. MODEL SUMMARY
# ============================================================================
print("\n" + "=" * 70)
print("  MODEL SUMMARY")
print("=" * 70)
print(f"  Best Model:        {best_model_name}")
print(f"  Best Params:       {best_params}")
print(f"  Test Accuracy:     {acc:.4f}")
print(f"  Test F1 (weighted):{f1:.4f}")
print(f"  Features:          {len(feature_names)}")
print(f"  Train Samples:     {len(X_train)}")
print(f"  Test Samples:      {len(X_test)}")
print(f"  Saved Model:       model.pkl")
print("\n" + "=" * 70)
print("  CLASSIFICATION COMPLETE ✓")
print("=" * 70)

# ============================================================================
# 16. REUSABLE CLASSIFICATION FUNCTION
# ============================================================================
def classify_document(text: str) -> dict:
    """
    Classify a document using the trained best model.
    Returns category, confidence (if available), and all scores.
    """
    processed   = preprocess(text)
    vec         = shared_tfidf.transform([processed])
    pred_idx    = best_clf.predict(vec)[0]
    category    = target_names[pred_idx]

    result = {
        'text':               text[:120] + '...' if len(text) > 120 else text,
        'predicted_category': category,
        'model_used':         best_model_name,
    }

    if hasattr(best_clf, 'predict_proba'):
        proba = best_clf.predict_proba(vec)[0]
        result['confidence'] = float(proba[pred_idx])
        result['all_scores'] = {target_names[i]: float(p) for i, p in enumerate(proba)}

    return result

print("\n  [CLASSIFY FUNCTION READY]")
print("  Usage: classify_document('your text here')")