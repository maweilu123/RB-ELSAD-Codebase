#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Script Name: train_lightgbm_fixed.py
Function: LightGBM Model Training & Evaluation (Scientific Version V2)
Description:
    1. Feature Engineering: One-Hot, TF-IDF, SVD, BERT Embeddings.
    2. Model Training: LightGBM with Stratified K-Fold CV.
    3. Visualization: Learning Curves (Loss/AUC), Confusion Matrix, Feature Importance.
    4. Reporting: Generates a comprehensive HTML report.
"""

import os
import json
import joblib
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import base64
from scipy.sparse import hstack, csr_matrix

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, accuracy_score, precision_recall_curve, auc
from lightgbm import LGBMClassifier
from sentence_transformers import SentenceTransformer
import lightgbm as lgb

# ================== Configuration ==================
# Dynamically determine paths based on the script's location
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)  # Assuming script is in '04_Model_Training'

DATA_PATH = os.path.join(PROJECT_ROOT, "data", "annotation", "data_annotated_final.csv")
SAVE_DIR = os.path.join(PROJECT_ROOT, "model", "final_advanced")
LOG_PATH = os.path.join(SAVE_DIR, "train_process.log")

# BERT Model Path (Fallback to download if local path not exists)
BERT_MODEL_PATH = "/home/models/BERTopic/paraphrase-multilingual-MiniLM-L12-v2"
if not os.path.exists(BERT_MODEL_PATH):
    BERT_MODEL_PATH = "paraphrase-multilingual-MiniLM-L12-v2"

os.makedirs(SAVE_DIR, exist_ok=True)

# Logging Setup
logging.basicConfig(
    filename=LOG_PATH,
    filemode='w',
    format="%(asctime)s [%(levelname)s] %(message)s",
    level=logging.INFO
)
logger = logging.getLogger()
console = logging.StreamHandler()
console.setLevel(logging.INFO)
logger.addHandler(console)

sns.set_theme(style="whitegrid")

# ================== Helper Functions ==================
def img_to_base64(path):
    """Convert image file to base64 string for HTML embedding."""
    if not os.path.exists(path): return ""
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

def decouple_scores(df):
    """Extract numeric features from 'source' and 'score' columns."""
    sources = df['source'].fillna('').astype(str).str.lower()
    raw_scores = pd.to_numeric(df['score'], errors='coerce').fillna(0.0)
    
    # Feature: Is keyword matching source?
    df['feat_is_keyword'] = sources.apply(lambda x: 1 if 'keyword' in x else 0)
    
    # Feature: Elasticsearch score (BM25 can be > 1.0)
    df['feat_score_es'] = 0.0
    mask_es = sources.str.contains('elasticsearch')
    df.loc[mask_es & (raw_scores > 1.0), 'feat_score_es'] = raw_scores
    
    # Feature: Semantic score (Cosine similarity 0-1)
    df['feat_score_sem'] = 0.0
    mask_sem = sources.str.contains('semantic')
    mask_valid_sem = mask_sem & (raw_scores <= 1.0) & (raw_scores > 0)
    df.loc[mask_valid_sem, 'feat_score_sem'] = raw_scores
    # Cap overly high scores (anomalies)
    df.loc[mask_sem & (raw_scores > 1.0), 'feat_score_sem'] = 0.8
    
    return df[['feat_is_keyword', 'feat_score_es', 'feat_score_sem']]

def plot_learning_curves(evals_result, save_path):
    """Plot Loss and AUC curves during training."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 1. Log Loss Curve
    ax = axes[0]
    if 'binary_logloss' in evals_result['training']:
        ax.plot(evals_result['training']['binary_logloss'], label='Train Loss', color='blue')
        ax.plot(evals_result['valid_1']['binary_logloss'], label='Val Loss', color='red')
    ax.set_title("Learning Curve: Log Loss")
    ax.set_xlabel("Iterations")
    ax.set_ylabel("Loss")
    ax.legend()
    
    # 2. AUC Curve
    ax = axes[1]
    if 'auc' in evals_result['training']:
        ax.plot(evals_result['training']['auc'], label='Train AUC', color='blue')
        ax.plot(evals_result['valid_1']['auc'], label='Val AUC', color='red')
    ax.set_title("Learning Curve: AUC")
    ax.set_xlabel("Iterations")
    ax.set_ylabel("AUC")
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_pr_curve(y_true, y_prob, save_path):
    """Plot Precision-Recall Curve and find optimal F0.5 threshold."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    pr_auc = auc(recall, precision)
    
    # Calculate F0.5 Score (Beta=0.5 weights Precision higher)
    beta = 0.5
    fbeta = (1 + beta**2) * (precision * recall) / ((beta**2 * precision) + recall + 1e-10)
    best_idx = np.argmax(fbeta)
    # Thresholds array is 1 element shorter than precision/recall
    best_thresh = thresholds[best_idx] if best_idx < len(thresholds) else 1.0
    
    plt.figure(figsize=(7, 5))
    plt.plot(recall, precision, label=f'PR Curve (AUC={pr_auc:.3f})', color='darkorange')
    plt.scatter(recall[best_idx], precision[best_idx], marker='o', color='red', label=f'Max F0.5 @ {best_thresh:.2f}', zorder=10)
    
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve (F0.5 Optimized)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(save_path, dpi=300)
    plt.close()
    
    return best_thresh, fbeta[best_idx]

# ================== Main Execution ==================
def main():
    logger.info("🚀 [Step 1] Loading and Preprocessing Data...")
    
    if not os.path.exists(DATA_PATH):
        logger.error(f"File not found: {DATA_PATH}")
        return

    df = pd.read_csv(DATA_PATH, dtype=str)
    # Clean labels
    df = df.dropna(subset=['label'])
    df = df[df['label'].isin(['0', '1', '0.0', '1.0'])]
    df['label'] = df['label'].astype(float).astype(int)
    y = df['label']
    
    logger.info(f"Valid Samples: {len(df)}")

    # Combine text fields
    df["text_combined"] = (
        df["name"].fillna("") + " " +
        df["paper_title"].fillna("") + " " + 
        df.get("paper_keywords", pd.Series([""]*len(df))).fillna("") + " " +
        df["paper_abstract"].fillna("")
    ).str.lower()

    # Split dataset
    X_text_train, X_text_test, y_train, y_test, df_train, df_test = train_test_split(
        df["text_combined"], y, df, test_size=0.2, random_state=42, stratify=y
    )
    
    # ================== Feature Engineering ==================
    logger.info("💡 [Step 2] Feature Engineering...")

    # 1. Numeric Features from Scores
    num_train = decouple_scores(df_train)
    num_test = decouple_scores(df_test)
    
    # 2. Categorical Features (One-Hot)
    df_train['source'] = df_train['source'].fillna('unknown')
    df_test['source'] = df_test['source'].fillna('unknown')
    df_train['entity_label'] = df_train['entity_label'].fillna('unknown')
    df_test['entity_label'] = df_test['entity_label'].fillna('unknown')
    
    enc = OneHotEncoder(handle_unknown='ignore', sparse_output=True)
    cat_train = enc.fit_transform(df_train[['source', 'entity_label']])
    cat_test = enc.transform(df_test[['source', 'entity_label']])
    joblib.dump(enc, os.path.join(SAVE_DIR, "encoder.pkl"))

    # 3. Text Features (TF-IDF + SVD)
    tfidf = TfidfVectorizer(max_features=20000, ngram_range=(1, 2))
    tfidf_train = tfidf.fit_transform(X_text_train)
    tfidf_test = tfidf.transform(X_text_test)
    joblib.dump(tfidf, os.path.join(SAVE_DIR, "tfidf.pkl"))
    
    svd = TruncatedSVD(n_components=128, random_state=42)
    svd_train = svd.fit_transform(tfidf_train)
    svd_test = svd.transform(tfidf_test)
    joblib.dump(svd, os.path.join(SAVE_DIR, "svd.pkl"))

    # 4. BERT Embeddings
    try:
        bert_model = SentenceTransformer(BERT_MODEL_PATH)
        bert_train = bert_model.encode(X_text_train.tolist(), batch_size=64, show_progress_bar=True)
        bert_test = bert_model.encode(X_text_test.tolist(), batch_size=64, show_progress_bar=True)
    except Exception as e:
        logger.warning(f"BERT loading failed ({e}). Skipping BERT features.")
        bert_train = np.zeros((len(X_text_train), 0))
        bert_test = np.zeros((len(X_text_test), 0))

    # Stack all features
    X_train_final = hstack([
        csr_matrix(num_train.values), 
        cat_train, 
        csr_matrix(svd_train), 
        csr_matrix(bert_train)
    ]).tocsr()
    
    X_test_final = hstack([
        csr_matrix(num_test.values), 
        cat_test, 
        csr_matrix(svd_test), 
        csr_matrix(bert_test)
    ]).tocsr()
    
    # ================== Cross Validation ==================
    logger.info("📊 [Step 3] Cross Validation (with Learning Curves)...")
    
    params = {
        "objective": "binary",
        "metric": ["auc", "binary_logloss"],
        "boosting_type": "gbdt",
        "n_estimators": 500,
        "num_leaves": 31,
        "learning_rate": 0.05,
        "n_jobs": -1,
        "verbose": -1,
        "random_state": 42
    }

    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    auc_scores = []
    
    # Only plot learning curve for the first fold
    learning_curve_generated = False
    lc_path = os.path.join(SAVE_DIR, "learning_curve.png")

    for fold, (train_idx, val_idx) in enumerate(kf.split(X_train_final, y_train)):
        model = LGBMClassifier(**params)
        
        model.fit(
            X_train_final[train_idx], y_train.iloc[train_idx],
            eval_set=[(X_train_final[train_idx], y_train.iloc[train_idx]), 
                      (X_train_final[val_idx], y_train.iloc[val_idx])],
            eval_names=['training', 'valid_1'],
            callbacks=[
                lgb.early_stopping(stopping_rounds=50, verbose=False),
                lgb.log_evaluation(period=0)
            ]
        )
        
        if not learning_curve_generated:
            plot_learning_curves(model.evals_result_, lc_path)
            logger.info(f"📈 Learning curve saved: {lc_path}")
            learning_curve_generated = True

        y_prob_val = model.predict_proba(X_train_final[val_idx])[:, 1]
        score = roc_auc_score(y_train.iloc[val_idx], y_prob_val)
        auc_scores.append(score)
        logger.info(f"  Fold {fold+1} AUC: {score:.4f}")
        
    mean_auc = np.mean(auc_scores)
    logger.info(f"✅ Mean CV AUC: {mean_auc:.4f}")

    # ================== Final Model Training ==================
    logger.info("🏆 [Step 4] Training Final Model...")
    final_model = LGBMClassifier(**params)
    final_model.fit(X_train_final, y_train)
    joblib.dump(final_model, os.path.join(SAVE_DIR, "final_lgb_model.pkl"))

    # Test set prediction
    y_prob = final_model.predict_proba(X_test_final)[:, 1]
    test_auc = roc_auc_score(y_test, y_prob)
    
    # 1. Plot PR Curve & Get Optimal Threshold
    pr_path = os.path.join(SAVE_DIR, "pr_curve.png")
    best_thresh, best_f05 = plot_pr_curve(y_test, y_prob, pr_path)
    logger.info(f"🔍 Optimal Threshold (Max F0.5): {best_thresh:.4f} | F0.5 Score: {best_f05:.4f}")

    # 2. Optimized Predictions
    y_pred_opt = (y_prob >= best_thresh).astype(int)
    test_acc = accuracy_score(y_test, y_pred_opt)
    report = classification_report(y_test, y_pred_opt, output_dict=True)
    
    # 3. Confusion Matrix
    cm = confusion_matrix(y_test, y_pred_opt)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f"Confusion Matrix (Thresh={best_thresh:.2f})")
    cm_path = os.path.join(SAVE_DIR, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=300)
    plt.close()

    # 4. Feature Importance
    feat_names = []
    feat_names.extend(num_train.columns.tolist())
    feat_names.extend(enc.get_feature_names_out().tolist())
    feat_names.extend([f"SVD_{i}" for i in range(svd_train.shape[1])])
    feat_names.extend([f"BERT_{i}" for i in range(bert_train.shape[1])])
    
    plt.figure(figsize=(10, 8))
    importances = final_model.feature_importances_
    indices = np.argsort(importances)[-20:]
    plt.barh(range(len(indices)), importances[indices], align='center')
    try:
        plt.yticks(range(len(indices)), [feat_names[i] for i in indices])
    except:
        plt.yticks(range(len(indices)), indices)
    plt.title("Top 20 Feature Importance")
    fi_path = os.path.join(SAVE_DIR, "feature_importance.png")
    plt.tight_layout()
    plt.savefig(fi_path, dpi=300)
    plt.close()

    # ================== Generate HTML Report ==================
    logger.info("📄 Generating HTML Report...")
    cm_b64 = img_to_base64(cm_path)
    fi_b64 = img_to_base64(fi_path)
    lc_b64 = img_to_base64(lc_path)
    pr_b64 = img_to_base64(pr_path)
    
    report_df = pd.DataFrame(report).T
    
    html = f"""
    <html>
    <head><title>LightGBM Experiment Report</title>
    <style>body{{font-family:sans-serif; margin:30px;}} table{{border-collapse:collapse; width:80%;}} th,td{{border:1px solid #ddd; padding:8px; text-align:center;}} img{{max-width:600px; border:1px solid #ccc; margin:10px;}}</style>
    </head>
    <body>
    <h1>LightGBM Experiment Report</h1>
    <p><b>Data Path:</b> {DATA_PATH}</p>
    <p><b>Samples:</b> {len(df)} (Pos: {sum(y==1)}, Neg: {sum(y==0)})</p>
    <hr>
    <h2>1. Performance Metrics (Optimized Threshold: {best_thresh:.4f})</h2>
    <p><b>Test AUC:</b> {test_auc:.4f} &nbsp;|&nbsp; <b>Test Accuracy:</b> {test_acc:.4f} &nbsp;|&nbsp; <b>Max F0.5:</b> {best_f05:.4f}</p>
    <h3>Classification Report</h3>
    {report_df.to_html(float_format="%.3f")}
    <hr>
    <h2>2. Precision-Recall Curve</h2>
    <img src="data:image/png;base64,{pr_b64}">
    <hr>
    <h2>3. Learning Process (Fold 1)</h2>
    <img src="data:image/png;base64,{lc_b64}">
    <hr>
    <h2>4. Visualization</h2>
    <h3>Confusion Matrix</h3>
    <img src="data:image/png;base64,{cm_b64}">
    <h3>Feature Importance</h3>
    <img src="data:image/png;base64,{fi_b64}">
    </body>
    </html>
    """
    
    with open(os.path.join(SAVE_DIR, "report.html"), "w", encoding='utf-8') as f:
        f.write(html)
        
    logger.info(f"🎉 Pipeline Finished! Report: {os.path.join(SAVE_DIR, 'report.html')}")

    # Save Test Predictions
    test_result_df = pd.DataFrame({
        'true_label': y_test.values,
        'pred_prob': y_prob
    })
    threshold_data_path = os.path.join(SAVE_DIR, "test_set_predictions.csv")
    test_result_df.to_csv(threshold_data_path, index=False)
    logger.info(f"Predictions saved: {threshold_data_path}")

if __name__ == "__main__":
    main()