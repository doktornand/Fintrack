"""
================================================================================
FRAUD MODEL VALIDATOR — GRADIO APP v4.0
================================================================================
Application Gradio pour la validation de modèles de détection de fraude.

Fonctionnalités:
  ▸ Upload de fichiers (CSV, Excel, Parquet, JSON)
  ▸ Chargement depuis URL (HuggingFace Datasets, Kaggle, URL directe)
  ▸ Détection automatique des colonnes (label, score, features)
  ▸ Suite complète de métriques (SR 11-7, ECB TRIM, AMLD6, Bâle III)
  ▸ Visualisations interactives Plotly (ROC, PR, DET, Lift, Calibration…)
  ▸ Analyses ultra-scientifiques (MF-DFA, RMT, Transfer Entropy, BOCD, ESN)
  ▸ Rapport HTML téléchargeable
================================================================================
"""

import gradio as gr
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import io, os, sys, warnings, json, tempfile, traceback
from datetime import datetime
from pathlib import Path

warnings.filterwarnings("ignore")

# ── Import du validateur ──────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
from Fraud_Model_Validator_v3d import FraudModelValidatorV3

# ── Palettes ──────────────────────────────────────────────────────────────────
PALETTE = {
    "primary":   "#4361ee",
    "secondary": "#f72585",
    "success":   "#4cc9f0",
    "warning":   "#f8961e",
    "danger":    "#ef233c",
    "neutral":   "#6c757d",
    "purple":    "#7209b7",
    "teal":      "#2ec4b6",
    "bg":        "#0f0e17",
    "card":      "#1a1a2e",
    "text":      "#fffffe",
    "muted":     "#a7a9be",
}

PLOTLY_TEMPLATE = dict(
    layout=dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(20,20,40,0.7)",
        font=dict(color="#e0e0ff", family="Inter, system-ui, sans-serif", size=12),
        xaxis=dict(gridcolor="rgba(255,255,255,0.08)", zerolinecolor="rgba(255,255,255,0.15)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.08)", zerolinecolor="rgba(255,255,255,0.15)"),
        colorway=[PALETTE["primary"], PALETTE["secondary"], PALETTE["success"],
                  PALETTE["warning"], PALETTE["teal"], PALETTE["purple"]],
        legend=dict(bgcolor="rgba(0,0,0,0.5)", bordercolor="rgba(255,255,255,0.1)"),
        hoverlabel=dict(bgcolor="#1a1a2e", font_color="#ffffff"),
        margin=dict(l=40, r=20, t=50, b=40),
    )
)


# =============================================================================
# DATA LOADING — smart multi-format ingestion
# =============================================================================

def smart_load_file(file_obj) -> pd.DataFrame:
    """
    Chargement intelligent depuis un fichier uploadé.
    Supporte: CSV, TSV, Excel (.xlsx/.xls), Parquet, JSON, JSONL, Arrow/Feather.
    Détecte automatiquement le séparateur pour les CSV.
    """
    if file_obj is None:
        raise ValueError("Aucun fichier fourni.")

    path = file_obj.name if hasattr(file_obj, 'name') else str(file_obj)
    ext = Path(path).suffix.lower()

    loaders = {
        ".csv":     lambda p: _load_csv(p),
        ".tsv":     lambda p: pd.read_csv(p, sep="\t"),
        ".txt":     lambda p: _load_csv(p),
        ".xlsx":    lambda p: pd.read_excel(p),
        ".xls":     lambda p: pd.read_excel(p, engine="xlrd"),
        ".parquet": lambda p: pd.read_parquet(p),
        ".json":    lambda p: _load_json(p),
        ".jsonl":   lambda p: pd.read_json(p, lines=True),
        ".feather": lambda p: pd.read_feather(p),
        ".arrow":   lambda p: pd.read_feather(p),
    }

    loader = loaders.get(ext, lambda p: _load_csv(p))
    df = loader(path)
    return _clean_dataframe(df)


def _load_csv(path: str) -> pd.DataFrame:
    """Détection automatique du séparateur CSV."""
    import csv
    with open(path, 'r', encoding='utf-8-sig', errors='replace') as f:
        sample = f.read(4096)
    dialect = csv.Sniffer().sniff(sample, delimiters=',;\t|')
    sep = dialect.delimiter if dialect else ','
    return pd.read_csv(path, sep=sep, encoding='utf-8-sig', on_bad_lines='skip')


def _load_json(path: str) -> pd.DataFrame:
    """Charge JSON (objet, tableau, ou JSONL)."""
    with open(path, 'r', encoding='utf-8') as f:
        raw = f.read().strip()
    if raw.startswith('[') or raw.startswith('{'):
        try:
            data = json.loads(raw)
            return pd.DataFrame(data if isinstance(data, list) else [data])
        except json.JSONDecodeError:
            pass
    return pd.read_json(io.StringIO(raw), lines=True)


def _clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Nettoie et normalise le DataFrame."""
    df.columns = df.columns.astype(str).str.strip().str.lower().str.replace(r'\s+', '_', regex=True)
    df = df.loc[:, ~df.columns.duplicated()]
    for col in df.select_dtypes(include='object'):
        try:
            df[col] = pd.to_numeric(df[col], errors='ignore')
        except Exception:
            pass
    return df


def load_from_url(url: str, hf_token: str = "") -> pd.DataFrame:
    """
    Chargement depuis URL:
      - HuggingFace Datasets (hf:// ou datasets de /)
      - URL directe (CSV, Parquet, JSON)
      - Kaggle (format kaggle://owner/dataset/file)
    """
    url = url.strip()
    if not url:
        raise ValueError("URL vide.")

    # ── HuggingFace Datasets ──────────────────────────────────────────────────
    if "huggingface.co/datasets" in url or url.startswith("hf://"):
        return _load_huggingface(url, hf_token)

    # ── Kaggle ───────────────────────────────────────────────────────────────
    if url.startswith("kaggle://"):
        return _load_kaggle(url)

    # ── URL directe (csv/parquet/json) ───────────────────────────────────────
    return _load_direct_url(url)


def _load_huggingface(url: str, token: str = "") -> pd.DataFrame:
    """Charge un dataset HuggingFace via l'API datasets."""
    from datasets import load_dataset

    # Extraire le repo_id depuis l'URL
    if "huggingface.co/datasets/" in url:
        repo_id = url.split("huggingface.co/datasets/")[1].split("/")[0:2]
        repo_id = "/".join(repo_id).split("?")[0]
    elif url.startswith("hf://"):
        repo_id = url[5:].lstrip("/")
    else:
        repo_id = url

    kwargs = {"token": token} if token else {}
    ds = load_dataset(repo_id, split="train", **kwargs)
    df = ds.to_pandas()
    return _clean_dataframe(df)


def _load_kaggle(url: str) -> pd.DataFrame:
    """Charge depuis Kaggle (kaggle://owner/dataset/filename.csv)."""
    import subprocess, tempfile, zipfile
    parts = url.replace("kaggle://", "").split("/")
    if len(parts) < 3:
        raise ValueError("Format: kaggle://owner/dataset/filename.csv")
    owner, dataset, filename = parts[0], parts[1], "/".join(parts[2:])
    slug = f"{owner}/{dataset}"

    with tempfile.TemporaryDirectory() as tmp:
        result = subprocess.run(
            ["kaggle", "datasets", "download", "-d", slug, "-p", tmp, "--unzip"],
            capture_output=True, text=True
        )
        if result.returncode != 0:
            raise RuntimeError(f"Kaggle error: {result.stderr}\n"
                               "Assurez-vous d'avoir ~/.kaggle/kaggle.json configuré.")
        target = os.path.join(tmp, filename)
        if not os.path.exists(target):
            # Chercher par nom
            for f in Path(tmp).glob("**/*"):
                if f.name == filename:
                    target = str(f)
                    break
        if not os.path.exists(target):
            raise FileNotFoundError(f"Fichier '{filename}' non trouvé après téléchargement.")
        return smart_load_file(type('obj', (object,), {'name': target})())


def _load_direct_url(url: str) -> pd.DataFrame:
    """Télécharge depuis une URL directe (raw CSV, Parquet, JSON)."""
    import urllib.request
    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(url.split("?")[0]).suffix or ".csv") as tmp:
        urllib.request.urlretrieve(url, tmp.name)
        return smart_load_file(type('obj', (object,), {'name': tmp.name})())


# =============================================================================
# COLUMN AUTO-DETECTION
# =============================================================================

LABEL_PATTERNS  = ["is_fraud", "fraud", "label", "target", "class", "y", "fraud_label",
                   "fraudulent", "isFraud", "fraude", "classe"]
SCORE_PATTERNS  = ["score", "proba", "probability", "pred_proba", "fraud_prob",
                   "fraud_score", "prediction", "pred", "confidence", "risk_score"]
DATE_PATTERNS   = ["date", "timestamp", "time", "datetime", "transaction_date",
                   "created_at", "created", "tx_date"]
AMOUNT_PATTERNS = ["amount", "montant", "value", "transaction_amount", "amt",
                   "tx_amount", "sum", "total"]
SOURCE_PATTERNS = ["sender", "from", "source", "account_from", "sender_id",
                   "from_id", "payer", "src_id"]
TARGET_PATTERNS = ["receiver", "to", "target", "account_to", "receiver_id",
                   "to_id", "payee", "dst_id"]


def _match_col(columns, patterns):
    cols_lower = {c.lower(): c for c in columns}
    for p in patterns:
        if p.lower() in cols_lower:
            return cols_lower[p.lower()]
    # Partial match
    for p in patterns:
        for c in columns:
            if p.lower() in c.lower():
                return c
    return None


def auto_detect_columns(df: pd.DataFrame) -> dict:
    """Détecte automatiquement les colonnes clés dans le DataFrame."""
    cols = list(df.columns)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    label_col  = _match_col(cols, LABEL_PATTERNS)
    score_col  = _match_col(cols, SCORE_PATTERNS)
    date_col   = _match_col(cols, DATE_PATTERNS)
    amount_col = _match_col(cols, AMOUNT_PATTERNS)
    source_col = _match_col(cols, SOURCE_PATTERNS)
    target_col = _match_col(cols, TARGET_PATTERNS)

    # Heuristics si non trouvé
    if label_col is None:
        # Chercher colonne binaire {0,1}
        for c in numeric_cols:
            vals = df[c].dropna().unique()
            if set(vals).issubset({0, 1, 0.0, 1.0}) and df[c].mean() < 0.5:
                label_col = c
                break

    if score_col is None:
        # Chercher colonne float ∈ [0,1]
        for c in numeric_cols:
            if c == label_col:
                continue
            col_data = df[c].dropna()
            if (col_data.between(0, 1).mean() > 0.95 and
                    col_data.dtype in [np.float64, np.float32]):
                score_col = c
                break

    # Feature cols = numériques hors label/score/date
    excluded = {label_col, score_col, date_col, amount_col, source_col, target_col}
    feature_cols = [c for c in numeric_cols
                    if c not in excluded and df[c].nunique() > 2]

    return {
        "label":    label_col,
        "score":    score_col,
        "date":     date_col,
        "amount":   amount_col,
        "source":   source_col,
        "target":   target_col,
        "features": feature_cols,
    }


# =============================================================================
# PLOTLY VISUALIZATIONS
# =============================================================================

def _apply_template(fig):
    fig.update_layout(**PLOTLY_TEMPLATE["layout"])
    return fig


def plot_roc_pr_det(y_true, y_score):
    """ROC + Precision-Recall + DET + KS en 2×2 Plotly interactif."""
    from sklearn.metrics import (roc_curve, roc_auc_score, precision_recall_curve,
                                  average_precision_score, det_curve)

    fpr, tpr, thresh = roc_curve(y_true, y_score)
    auc = roc_auc_score(y_true, y_score)
    gini = 2 * auc - 1
    ks = np.max(tpr - fpr)
    ks_idx = np.argmax(tpr - fpr)

    prec, rec, _ = precision_recall_curve(y_true, y_score)
    ap = average_precision_score(y_true, y_score)
    baseline = np.mean(y_true)

    fig = make_subplots(rows=2, cols=2,
                        subplot_titles=["Courbe ROC", "Precision-Recall",
                                        "Detection Error Tradeoff (DET)", "KS Plot — Distributions"])

    # ── ROC ──────────────────────────────────────────────────────────────────
    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', name=f'ROC (AUC={auc:.4f})',
                             line=dict(color=PALETTE["primary"], width=2.5),
                             fill='tozeroy', fillcolor='rgba(67,97,238,0.12)'), row=1, col=1)
    fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode='lines', name='Aléatoire',
                             line=dict(color='gray', dash='dash', width=1)), row=1, col=1)
    fig.add_trace(go.Scatter(x=[fpr[ks_idx]], y=[tpr[ks_idx]], mode='markers+text',
                             name=f'KS={ks:.3f}', text=[f'KS={ks:.3f}'],
                             textposition='top right',
                             marker=dict(color=PALETTE["secondary"], size=10, symbol='star')),
                 row=1, col=1)
    fig.add_shape(type='line', x0=fpr[ks_idx], x1=fpr[ks_idx],
                  y0=fpr[ks_idx], y1=tpr[ks_idx],
                  line=dict(color=PALETTE["secondary"], dash='dot'), row=1, col=1)

    # ── PR ───────────────────────────────────────────────────────────────────
    fig.add_trace(go.Scatter(x=rec, y=prec, mode='lines', name=f'PR (AP={ap:.4f})',
                             line=dict(color=PALETTE["success"], width=2.5),
                             fill='tozeroy', fillcolor='rgba(76,201,240,0.1)'), row=1, col=2)
    fig.add_trace(go.Scatter(x=[0,1], y=[baseline,baseline], mode='lines', name='Baseline',
                             line=dict(color=PALETTE["danger"], dash='dash', width=1)), row=1, col=2)

    # ── DET ──────────────────────────────────────────────────────────────────
    try:
        from sklearn.metrics import det_curve
        fpr_d, fnr_d, _ = det_curve(y_true, y_score)
        eer_idx = np.argmin(np.abs(fpr_d - fnr_d))
        eer = (fpr_d[eer_idx] + fnr_d[eer_idx]) / 2
        fig.add_trace(go.Scatter(x=fpr_d*100, y=fnr_d*100, mode='lines',
                                 name=f'DET (EER={eer:.3f})',
                                 line=dict(color=PALETTE["warning"], width=2.5)), row=2, col=1)
        fig.add_trace(go.Scatter(x=[fpr_d[eer_idx]*100], y=[fnr_d[eer_idx]*100],
                                 mode='markers', name=f'EER={eer:.3f}',
                                 marker=dict(color=PALETTE["danger"], size=10)), row=2, col=1)
        fig.update_xaxes(type='log', row=2, col=1)
        fig.update_yaxes(type='log', row=2, col=1)
    except Exception:
        pass

    # ── KS Plot ──────────────────────────────────────────────────────────────
    x = np.linspace(0, 1, 300)
    s_pos = y_score[y_true == 1]
    s_neg = y_score[y_true == 0]
    cdf_pos = np.array([np.mean(s_pos <= xi) for xi in x])
    cdf_neg = np.array([np.mean(s_neg <= xi) for xi in x])
    ks_x = x[np.argmax(np.abs(cdf_pos - cdf_neg))]

    fig.add_trace(go.Scatter(x=x, y=cdf_neg, mode='lines', name='Légitimes (CDF)',
                             line=dict(color=PALETTE["neutral"], width=2)), row=2, col=2)
    fig.add_trace(go.Scatter(x=x, y=cdf_pos, mode='lines', name='Fraudes (CDF)',
                             line=dict(color=PALETTE["secondary"], width=2)), row=2, col=2)
    fig.add_vline(x=ks_x, line=dict(color=PALETTE["danger"], dash='dash'), row=2, col=2)

    fig.update_layout(height=700, title_text=f"<b>Diagnostic Curves</b> — AUC={auc:.4f}, GINI={gini:.4f}",
                      showlegend=True)
    _apply_template(fig)
    return fig


def plot_lift_gain(y_true, y_score, deciles=10):
    """Lift, Cumulative Gain et Fraud Rate par décile — Plotly."""
    df = pd.DataFrame({'y': y_true, 's': y_score})
    df['decile'] = pd.qcut(df['s'], q=deciles, labels=False, duplicates='drop')
    df['decile'] = deciles - df['decile']
    total_fraud = df['y'].sum()
    baseline = df['y'].mean()

    rows, cum_f, cum_n = [], 0, 0
    for d in range(1, deciles + 1):
        m = df['decile'] == d
        n = m.sum()
        f = df.loc[m, 'y'].sum()
        cum_f += f; cum_n += n
        rows.append({
            'Décile': d, 'N': n, 'Fraudes': f,
            'Lift': (f/n) / baseline if n > 0 and baseline > 0 else 0,
            'Gain Cumulé': cum_f / total_fraud if total_fraud > 0 else 0,
            'Taux Fraude (%)': 100 * f / n if n > 0 else 0,
            '% Population': 100 * cum_n / len(df),
        })
    ld = pd.DataFrame(rows)

    fig = make_subplots(rows=1, cols=3, subplot_titles=["Lift par Décile",
                                                         "Gain Cumulé", "Taux de Fraude (%)"])

    colors_lift = [PALETTE["danger"] if l > 2 else PALETTE["warning"] if l > 1
                   else PALETTE["success"] for l in ld["Lift"]]
    fig.add_trace(go.Bar(x=ld['Décile'], y=ld['Lift'], name='Lift',
                         marker_color=colors_lift, text=ld['Lift'].round(2),
                         textposition='outside'), row=1, col=1)
    fig.add_hline(y=1, line=dict(color='gray', dash='dash'), row=1, col=1)

    fig.add_trace(go.Scatter(x=ld['% Population'], y=ld['Gain Cumulé']*100,
                             mode='lines+markers', name='Modèle',
                             line=dict(color=PALETTE["primary"], width=2.5),
                             fill='tozeroy', fillcolor='rgba(67,97,238,0.1)'), row=1, col=2)
    fig.add_trace(go.Scatter(x=[0,100], y=[0,100], mode='lines', name='Aléatoire',
                             line=dict(color='gray', dash='dash')), row=1, col=2)

    fig.add_trace(go.Bar(x=ld['Décile'], y=ld['Taux Fraude (%)'],
                         name='Taux Fraude', marker_color=PALETTE["teal"]), row=1, col=3)
    fig.add_hline(y=baseline*100, line=dict(color=PALETTE["secondary"], dash='dash'), row=1, col=3)

    fig.update_layout(height=420, showlegend=True)
    _apply_template(fig)
    return fig, ld


def plot_calibration(y_true, y_score, n_bins=10):
    """Reliability diagram + distribution des scores + Brier par décile."""
    from sklearn.calibration import calibration_curve
    from sklearn.metrics import brier_score_loss, log_loss

    prob_t, prob_p = calibration_curve(y_true, y_score, n_bins=n_bins, strategy='uniform')
    brier = brier_score_loss(y_true, y_score)
    bss = 1 - brier / (np.mean(y_true) * (1 - np.mean(y_true)) + 1e-10)

    fig = make_subplots(rows=1, cols=3,
                        subplot_titles=["Reliability Diagram",
                                        "Distribution des Scores",
                                        "Log-Loss par Décile"])

    fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode='lines', name='Parfait',
                             line=dict(color='gray', dash='dash')), row=1, col=1)
    fig.add_trace(go.Scatter(x=prob_p, y=prob_t, mode='lines+markers',
                             name=f'Modèle (BSS={bss:.3f})',
                             line=dict(color=PALETTE["primary"], width=2.5),
                             marker=dict(size=8)), row=1, col=1)

    bins = np.linspace(0, 1, 50)
    s_pos = y_score[y_true == 1]
    s_neg = y_score[y_true == 0]
    fig.add_trace(go.Histogram(x=s_neg, name='Légitimes', opacity=0.7, nbinsx=40,
                               marker_color=PALETTE["neutral"], histnorm='probability density'),
                  row=1, col=2)
    fig.add_trace(go.Histogram(x=s_pos, name='Fraudes', opacity=0.7, nbinsx=40,
                               marker_color=PALETTE["secondary"], histnorm='probability density'),
                  row=1, col=2)

    df_d = pd.DataFrame({'y': y_true, 'p': y_score})
    df_d['dec'] = pd.qcut(df_d['p'], q=10, labels=False, duplicates='drop')
    ll = df_d.groupby('dec').apply(
        lambda g: log_loss(g['y'], g['p']) if len(g['y'].unique()) > 1 else np.nan
    ).reset_index(name='ll').dropna()
    fig.add_trace(go.Bar(x=ll['dec'], y=ll['ll'], name='Log-Loss',
                         marker_color=PALETTE["warning"]), row=1, col=3)

    fig.update_layout(height=420, title_text=f"<b>Calibration Analysis</b> — Brier={brier:.4f}",
                      barmode='overlay')
    _apply_template(fig)
    return fig


def plot_shap_importance(model, X, feature_names):
    """Feature importance — SHAP si disponible, sinon permutation."""
    import plotly.express as px
    try:
        import shap
        explainer = shap.TreeExplainer(model) if hasattr(model, 'predict_proba') else shap.Explainer(model)
        sv = explainer(X[:min(500, len(X))])
        importance = np.abs(sv.values).mean(axis=0)
        fname = feature_names
    except Exception:
        from sklearn.inspection import permutation_importance as pi
        r = pi(model, X, np.zeros(len(X)), n_repeats=5, random_state=42)
        importance = np.abs(r.importances_mean)
        fname = feature_names

    idx = np.argsort(importance)[::-1][:20]
    fig = go.Figure(go.Bar(
        y=[fname[i] for i in idx][::-1],
        x=importance[idx][::-1],
        orientation='h',
        marker=dict(
            color=importance[idx][::-1],
            colorscale=[[0, PALETTE["teal"]], [0.5, PALETTE["primary"]], [1, PALETTE["secondary"]]],
        ),
        text=[f"{v:.4f}" for v in importance[idx][::-1]],
        textposition='outside',
    ))
    fig.update_layout(height=max(350, len(idx)*22), title="<b>Feature Importance</b>",
                      xaxis_title="Importance Moyenne |SHAP|")
    _apply_template(fig)
    return fig


def plot_confusion_matrix(tp, fp, fn, tn):
    """Matrice de confusion heatmap."""
    z = [[tn, fp], [fn, tp]]
    text = [[f"TN={tn:,}", f"FP={fp:,}"], [f"FN={fn:,}", f"TP={tp:,}"]]
    fig = go.Figure(go.Heatmap(
        z=z, text=text, texttemplate="%{text}",
        colorscale=[[0, "#1a1a4e"], [0.5, PALETTE["primary"]], [1, PALETTE["secondary"]]],
        showscale=False,
        x=["Prédit Légitime", "Prédit Fraude"],
        y=["Réel Légitime", "Réel Fraude"],
    ))
    fig.update_layout(height=350, title="<b>Matrice de Confusion</b>")
    _apply_template(fig)
    return fig


def plot_threshold_analysis(y_true, y_score):
    """Courbe F1/Précision/Recall vs. seuil + courbe coût."""
    from sklearn.metrics import precision_score, recall_score, f1_score
    thresholds = np.linspace(0.01, 0.99, 100)
    metrics = []
    for t in thresholds:
        yp = (y_score >= t).astype(int)
        metrics.append({
            'threshold': t,
            'precision': precision_score(y_true, yp, zero_division=0),
            'recall': recall_score(y_true, yp, zero_division=0),
            'f1': f1_score(y_true, yp, zero_division=0),
        })
    mdf = pd.DataFrame(metrics)

    fig = make_subplots(rows=1, cols=2, subplot_titles=["Métriques vs. Seuil",
                                                         "F1 vs. Seuil (zoom)"])
    for col_name, color, name in [('precision', PALETTE["success"], 'Precision'),
                                   ('recall', PALETTE["warning"], 'Recall'),
                                   ('f1', PALETTE["primary"], 'F1')]:
        fig.add_trace(go.Scatter(x=mdf['threshold'], y=mdf[col_name],
                                 mode='lines', name=name, line=dict(color=color, width=2)),
                      row=1, col=1)

    best_f1_idx = mdf['f1'].idxmax()
    best_t = mdf.loc[best_f1_idx, 'threshold']
    fig.add_vline(x=best_t, line=dict(color=PALETTE["secondary"], dash='dash'), row=1, col=1)
    fig.add_trace(go.Scatter(x=mdf['threshold'], y=mdf['f1'],
                             mode='lines', name='F1',
                             line=dict(color=PALETTE["primary"], width=3),
                             fill='tozeroy', fillcolor='rgba(67,97,238,0.08)'),
                 row=1, col=2)
    fig.add_vline(x=best_t, line=dict(color=PALETTE["secondary"], dash='dash'), row=1, col=2)
    fig.add_annotation(x=best_t, y=mdf.loc[best_f1_idx, 'f1'],
                       text=f"Optimal: {best_t:.2f}", showarrow=True,
                       font=dict(color=PALETTE["secondary"]), row=1, col=2)

    fig.update_layout(height=420, title="<b>Threshold Analysis</b>")
    _apply_template(fig)
    return fig, best_t


def plot_benford(amounts):
    """Loi de Benford — distribution observée vs théorique."""
    from scipy import stats
    amounts = np.asarray(amounts)
    amounts = amounts[amounts > 0]
    benford_exp = np.array([np.log10(1 + 1/d) for d in range(1, 10)])

    def first_digit(x):
        s = f"{x:.6e}".replace('.', '').lstrip('0').replace('-', '')
        return int(s[0]) if s else None

    digits = pd.Series([first_digit(a) for a in amounts]).dropna().astype(int)
    obs = digits.value_counts().reindex(range(1, 10), fill_value=0)
    obs_pct = obs / obs.sum()
    chi2, p = stats.chisquare(obs.values, benford_exp * len(digits))
    mad = np.mean(np.abs(obs_pct.values - benford_exp))

    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=["Distribution Observée vs Benford",
                                        "Z-Scores par Chiffre"])
    digits_x = list(range(1, 10))
    fig.add_trace(go.Bar(x=digits_x, y=obs_pct.values*100, name='Observé',
                         marker_color=PALETTE["primary"], opacity=0.8), row=1, col=1)
    fig.add_trace(go.Scatter(x=digits_x, y=benford_exp*100, mode='lines+markers',
                             name="Benford's Law", line=dict(color=PALETTE["success"], width=2.5),
                             marker=dict(size=7)), row=1, col=1)

    z = (obs_pct.values - benford_exp) / np.sqrt(benford_exp * (1 - benford_exp) / len(digits))
    bar_cols = [PALETTE["danger"] if abs(zi) > 1.96 else PALETTE["teal"] for zi in z]
    fig.add_trace(go.Bar(x=digits_x, y=z, name='Z-Score', marker_color=bar_cols), row=1, col=2)
    fig.add_hline(y=1.96, line=dict(color=PALETTE["danger"], dash='dash'), row=1, col=2)
    fig.add_hline(y=-1.96, line=dict(color=PALETTE["danger"], dash='dash'), row=1, col=2)

    conf = "✅ Conforme" if mad < 0.006 else "⚠️ Marginale" if mad < 0.015 else "🚨 Non-conforme"
    fig.update_layout(height=420, barmode='group',
                      title=f"<b>Loi de Benford</b> — MAD={mad:.4f} {conf}  |  χ²(p={p:.4f})")
    _apply_template(fig)
    return fig, mad, p


def plot_ultra_radar(ultra: dict):
    """Radar chart des scores ultra-scientifiques."""
    scores = {
        'MF-DFA': min(1, ultra.get('multifractal_width', 0) / 2),
        'Transfer Entropy': min(1, ultra.get('transfer_entropy_mean', 0) * 3),
        'BOCD': ultra.get('bocd_max_prob', 0),
        'RMT': ultra.get('rmt_anomaly_score', 0),
        'ESN': min(1, ultra.get('esn_anomaly_score', 0) * 2),
        'SSA': 0.6 if ultra.get('ssa_anomaly', False) else 0.1,
        'RQA': ultra.get('rqa_determinism', 0),
    }
    cats = list(scores.keys())
    vals = list(scores.values())
    vals += [vals[0]]
    cats += [cats[0]]

    fig = go.Figure(go.Scatterpolar(
        r=vals, theta=cats, fill='toself',
        fillcolor='rgba(114,9,183,0.2)',
        line=dict(color=PALETTE["purple"], width=2.5),
        marker=dict(size=7, color=PALETTE["purple"]),
        name='Ultra Scores'
    ))
    glob = ultra.get('global_ultra_anomaly_score', 0)
    level = ultra.get('ultra_risk_level', 'N/A')
    color = PALETTE["danger"] if glob > 0.5 else PALETTE["warning"] if glob > 0.3 else PALETTE["success"]

    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1], gridcolor='rgba(255,255,255,0.1)')),
        title=f"<b>Ultra-Scientific Anomaly Radar</b><br>Score Global: {glob:.4f} — <span style='color:{color}'>{level}</span>",
        height=480,
    )
    _apply_template(fig)
    return fig


def plot_stress_test(stress_df: pd.DataFrame):
    """Bar chart horizontal du stress test."""
    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=["AUC Drop par Scénario (%)", "AUC Absolue"])

    colors = [PALETTE["danger"] if d > 10 else PALETTE["warning"] if d > 5
              else PALETTE["success"] for d in stress_df['auc_drop_pct']]
    fig.add_trace(go.Bar(y=stress_df['scenario'], x=stress_df['auc_drop_pct'],
                         orientation='h', marker_color=colors,
                         text=stress_df['auc_drop_pct'].round(2).astype(str) + "%",
                         textposition='outside', name='AUC Drop'), row=1, col=1)
    fig.add_vline(x=5, line=dict(color=PALETTE["warning"], dash='dash'), row=1, col=1)
    fig.add_vline(x=10, line=dict(color=PALETTE["danger"], dash='dash'), row=1, col=1)

    fig.add_trace(go.Bar(y=stress_df['scenario'], x=stress_df['auc'],
                         orientation='h', marker_color=PALETTE["primary"], name='AUC'), row=1, col=2)
    fig.add_vline(x=0.7, line=dict(color=PALETTE["warning"], dash='dash'), row=1, col=2)
    fig.add_vline(x=0.8, line=dict(color=PALETTE["success"], dash='dash'), row=1, col=2)

    fig.update_layout(height=max(400, len(stress_df)*30),
                      title="<b>Stress Testing Réglementaire</b>")
    _apply_template(fig)
    return fig


def plot_cv_stability(cv_df: pd.DataFrame):
    """Visualisation des folds de cross-validation."""
    key_metrics = ['auc_roc', 'gini', 'ks_statistic', 'f1_score', 'mcc']
    key_metrics = [m for m in key_metrics if m in cv_df.columns]

    fig = go.Figure()
    for m in key_metrics:
        fig.add_trace(go.Box(y=cv_df[m], name=m.upper().replace('_', ' '),
                             boxpoints='all', jitter=0.3,
                             marker=dict(size=6),
                             line=dict(width=2)))

    fig.update_layout(height=420, title="<b>Cross-Validation Stability</b>")
    _apply_template(fig)
    return fig


def build_metrics_table(metrics: dict) -> pd.DataFrame:
    """Construit un DataFrame lisible depuis les métriques."""
    key_map = {
        'auc_roc': ('AUC-ROC', '.4f'),
        'gini': ('GINI', '.4f'),
        'ks_statistic': ('KS-Statistic', '.4f'),
        'h_measure': ('H-Measure', '.4f'),
        'average_precision': ('Avg Precision (AUCPR)', '.4f'),
        'precision': ('Precision', '.4f'),
        'recall': ('Recall (TPR)', '.4f'),
        'f1_score': ('F1-Score', '.4f'),
        'mcc': ('MCC', '.4f'),
        'balanced_accuracy': ('Balanced Accuracy', '.4f'),
        'brier_score': ('Brier Score', '.4f'),
        'log_loss': ('Log-Loss', '.4f'),
        'expected_cost': ('Expected Cost/tx', '.2f'),
        'tp': ('True Positives', 'd'),
        'fp': ('False Positives', 'd'),
        'fn': ('False Negatives', 'd'),
        'tn': ('True Negatives', 'd'),
        'prevalence': ('Fraud Rate', '.4f'),
    }
    rows = []
    for k, (label, fmt) in key_map.items():
        if k in metrics:
            v = metrics[k]
            rows.append({'Métrique': label, 'Valeur': format(v, fmt)})
    return pd.DataFrame(rows)


# =============================================================================
# CORE VALIDATION PIPELINE
# =============================================================================

def run_validation(
    df: pd.DataFrame,
    label_col: str,
    score_col: str,
    feature_cols_str: str,
    date_col: str,
    amount_col: str,
    source_col: str,
    target_col: str,
    model_name: str,
    cost_fn: float,
    cost_fp: float,
    do_bootstrap: bool,
    do_ultra: bool,
    do_stress: bool,
    do_cv: bool,
    do_graph: bool,
    progress=gr.Progress(),
):
    """Pipeline principal de validation — retourne tous les artefacts Gradio."""

    progress(0, desc="🚀 Initialisation…")
    logs = []
    log = lambda msg: logs.append(msg)

    try:
        # ── Préparer les arrays ────────────────────────────────────────────────
        y_true = df[label_col].values.astype(int)
        y_score = df[score_col].values.astype(float)

        # Feature columns
        if feature_cols_str and feature_cols_str.strip():
            feature_cols = [c.strip() for c in feature_cols_str.split(',') if c.strip() in df.columns]
        else:
            auto = auto_detect_columns(df)
            feature_cols = auto['features']

        if len(feature_cols) == 0:
            feature_cols = [c for c in df.select_dtypes(include=np.number).columns
                           if c not in [label_col, score_col]][:15]

        validator = FraudModelValidatorV3(model_name=model_name, cost_fn=cost_fn, cost_fp=cost_fp)
        log(f"✅ Données chargées: {len(df):,} transactions | Fraudes: {y_true.sum():,} ({y_true.mean()*100:.2f}%)")
        log(f"📊 Features: {len(feature_cols)} colonnes | Label: '{label_col}' | Score: '{score_col}'")

        # ── 1. Performance ─────────────────────────────────────────────────────
        progress(0.1, desc="📊 Métriques de performance…")
        metrics = validator.calculate_performance_metrics(
            y_true, y_score, bootstrap=do_bootstrap, n_bootstrap=500
        )
        log(f"✅ Performance: AUC={metrics['auc_roc']:.4f}, F1={metrics['f1_score']:.4f}")

        fig_curves = plot_roc_pr_det(y_true, y_score)
        fig_cm = plot_confusion_matrix(metrics['tp'], metrics['fp'], metrics['fn'], metrics['tn'])
        fig_thresh, best_t = plot_threshold_analysis(y_true, y_score)
        metrics_df = build_metrics_table(metrics)

        # ── 2. Lift & Gain ────────────────────────────────────────────────────
        progress(0.2, desc="📈 Lift & Gains…")
        fig_lift, lift_df = plot_lift_gain(y_true, y_score)
        log(f"✅ Top décile lift: {lift_df['Lift'].iloc[0]:.2f}x")

        # ── 3. Calibration ────────────────────────────────────────────────────
        progress(0.3, desc="⚖️ Calibration…")
        fig_cal = plot_calibration(y_true, y_score)
        cal = validator.calibration_analysis(y_true, y_score)
        log(f"✅ Calibration: ECE={cal['ece']:.4f}, BSS={cal['brier_skill_score']:.4f}")

        # ── 4. Benford ────────────────────────────────────────────────────────
        fig_benford = None
        if amount_col and amount_col in df.columns:
            progress(0.4, desc="🔢 Loi de Benford…")
            amounts = df[amount_col].dropna().values
            if len(amounts) > 100:
                fig_benford, mad, benford_p = plot_benford(amounts)
                validator.benford_law_analysis(df, amount_col=amount_col)
                log(f"✅ Benford: MAD={mad:.4f}, p={benford_p:.4f}")

        # ── 5. Stress Test ────────────────────────────────────────────────────
        fig_stress = None
        if do_stress and len(feature_cols) > 0:
            progress(0.5, desc="🔥 Stress Testing…")
            try:
                from sklearn.ensemble import GradientBoostingClassifier
                from sklearn.preprocessing import StandardScaler
                X_feat = df[feature_cols].fillna(0).values
                scaler = StandardScaler()
                X_scaled = scaler.fit_transform(X_feat)
                mdl = GradientBoostingClassifier(n_estimators=50, random_state=42)
                mdl.fit(X_scaled, y_true)
                predict_fn = lambda X: mdl.predict_proba(scaler.transform(X))[:, 1]
                X_df = pd.DataFrame(X_feat, columns=feature_cols)
                stress_df = validator.stress_test(X_df, y_true, predict_fn)
                fig_stress = plot_stress_test(stress_df)
                log(f"✅ Stress test: Max AUC drop = {stress_df['auc_drop_pct'].max():.2f}%")
            except Exception as e:
                log(f"⚠️ Stress test ignoré: {e}")

        # ── 6. Cross-Validation ───────────────────────────────────────────────
        fig_cv = None
        if do_cv and len(feature_cols) > 0:
            progress(0.6, desc="🔄 Cross-Validation…")
            try:
                from sklearn.ensemble import GradientBoostingClassifier
                X_df = df[feature_cols].fillna(0)
                y_ser = pd.Series(y_true)
                n = min(8000, len(X_df))
                idx = np.random.choice(len(X_df), n, replace=False)
                cv_df = validator.cross_validate(
                    X_df.iloc[idx], y_ser.iloc[idx],
                    GradientBoostingClassifier(n_estimators=50, random_state=42), n_splits=5
                )
                fig_cv = plot_cv_stability(cv_df)
                log(f"✅ Cross-val: AUC={cv_df['auc_roc'].mean():.4f} ± {cv_df['auc_roc'].std():.4f}")
            except Exception as e:
                log(f"⚠️ Cross-val ignorée: {e}")

        # ── 7. Graph Analysis ─────────────────────────────────────────────────
        if do_graph and source_col and target_col and source_col in df.columns and target_col in df.columns:
            progress(0.7, desc="🕸️ Graph Analysis…")
            try:
                validator.graph_anomaly_detection(
                    df.sample(min(5000, len(df)), random_state=42),
                    source_col=source_col, target_col=target_col,
                    amount_col=amount_col if amount_col and amount_col in df.columns else 'amount',
                    fraud_col=label_col
                )
                log("✅ Graph analysis terminée")
            except Exception as e:
                log(f"⚠️ Graph ignoré: {e}")

        # ── 8. Ultra-Scientific ───────────────────────────────────────────────
        fig_ultra = None
        if do_ultra:
            progress(0.8, desc="🧪 Ultra-Scientific Detection…")
            try:
                df_ultra = df.copy()
                if date_col and date_col in df.columns:
                    df_ultra[date_col] = pd.to_datetime(df_ultra[date_col], errors='coerce')
                if score_col in df_ultra.columns:
                    pass  # déjà présent
                ultra = validator.ultra_scientific_detection(
                    df_ultra,
                    feature_cols=feature_cols[:8],
                    time_col=date_col if date_col and date_col in df.columns else None,
                    value_col=amount_col if amount_col and amount_col in df.columns else feature_cols[0] if feature_cols else None
                )
                fig_ultra = plot_ultra_radar(ultra)
                log(f"✅ Ultra score: {ultra.get('global_ultra_anomaly_score', 0):.4f} — {ultra.get('ultra_risk_level', 'N/A')}")
            except Exception as e:
                log(f"⚠️ Ultra ignoré: {e}")

        # ── 9. Rapport HTML ───────────────────────────────────────────────────
        progress(0.9, desc="📄 Génération du rapport HTML…")
        html_path = f"/tmp/validation_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
        try:
            validator.generate_html_report(output_path=html_path)
            log(f"✅ Rapport HTML généré: {html_path}")
        except Exception as e:
            log(f"⚠️ HTML: {e}")
            html_path = None

        # ── Conclusion ────────────────────────────────────────────────────────
        progress(1.0, desc="✅ Validation terminée")
        auc = metrics['auc_roc']
        ultra_score = validator.validation_results.get('ultra_scientific', {}).get('global_ultra_anomaly_score', 0)

        if auc >= 0.8 and ultra_score < 0.3:
            verdict = f"✅ **MODÈLE VALIDÉ** — AUC={auc:.4f}, Ultra={ultra_score:.4f}"
            verdict_class = "success"
        elif auc >= 0.7:
            verdict = f"⚠️ **MODÈLE OK** (monitoring recommandé) — AUC={auc:.4f}"
            verdict_class = "warning"
        else:
            verdict = f"🚨 **MODÈLE REJETÉ** — AUC={auc:.4f} insuffisant"
            verdict_class = "danger"

        log(f"\n{'='*50}")
        log(f"VERDICT FINAL: {verdict.replace('**', '')}")

        return (
            "\n".join(logs),           # log_output
            metrics_df,                # metrics_table
            fig_curves,                # fig_curves
            fig_cm,                    # fig_cm
            fig_thresh,                # fig_thresh
            fig_lift,                  # fig_lift
            lift_df,                   # lift_table
            fig_cal,                   # fig_cal
            fig_benford,               # fig_benford
            fig_stress,                # fig_stress
            fig_cv,                    # fig_cv
            fig_ultra,                 # fig_ultra
            verdict,                   # verdict_md
            html_path,                 # html_file
        )

    except Exception as e:
        err = f"❌ ERREUR: {str(e)}\n\n{traceback.format_exc()}"
        log(err)
        empty = go.Figure()
        _apply_template(empty)
        return (
            "\n".join(logs), pd.DataFrame(), empty, empty, empty,
            empty, pd.DataFrame(), empty, None, None, None, None,
            f"❌ Erreur: {str(e)}", None
        )


# =============================================================================
# GRADIO UI
# =============================================================================

CSS = """
/* ── Global ── */
:root {
    --bg-dark: #0f0e17;
    --card-bg: #1a1a2e;
    --accent: #4361ee;
    --accent2: #f72585;
    --text: #e0e0ff;
    --muted: #8888aa;
    --radius: 12px;
    --success: #2ec4b6;
    --warning: #f8961e;
    --danger: #ef233c;
}
body, .gradio-container {
    background: var(--bg-dark) !important;
    color: var(--text) !important;
    font-family: 'Inter', 'Segoe UI', system-ui, sans-serif !important;
}
/* Cards */
.card { background: var(--card-bg); border-radius: var(--radius);
        border: 1px solid rgba(255,255,255,0.07); padding: 16px; margin: 6px 0; }
/* Header */
.app-header {
    background: linear-gradient(135deg, #0f0e17 0%, #16213e 50%, #0f3460 100%);
    border-bottom: 2px solid var(--accent);
    padding: 24px 32px; border-radius: var(--radius); margin-bottom: 16px;
    text-align: center;
}
.app-header h1 { font-size: 2rem; font-weight: 800; letter-spacing: -0.5px;
    background: linear-gradient(90deg, #4361ee, #f72585, #4cc9f0);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text; margin: 0; }
.app-header p { color: var(--muted); margin: 6px 0 0 0; font-size: 0.92rem; }
/* Tabs */
.tab-nav button { background: transparent !important; color: var(--muted) !important;
    border-bottom: 2px solid transparent !important; font-weight: 500; }
.tab-nav button.selected { color: var(--accent) !important;
    border-bottom: 2px solid var(--accent) !important; }
/* Verdict */
.verdict-box { padding: 18px 24px; border-radius: var(--radius);
    font-size: 1.15rem; font-weight: 700; text-align: center; margin: 12px 0;
    border: 1px solid rgba(255,255,255,0.12); }
/* Inputs */
.gr-input, .gr-textbox, .gr-dropdown { background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(255,255,255,0.12) !important; color: var(--text) !important;
    border-radius: 8px !important; }
/* Buttons */
.gr-button-primary { background: linear-gradient(135deg, #4361ee, #7209b7) !important;
    border: none !important; color: white !important; font-weight: 700 !important;
    border-radius: 8px !important; padding: 12px 28px !important;
    font-size: 1rem !important; }
.gr-button-secondary { background: rgba(255,255,255,0.07) !important;
    border: 1px solid rgba(255,255,255,0.15) !important; color: var(--text) !important; }
/* Log box */
.log-box { font-family: 'Fira Code', monospace; font-size: 0.82rem;
    background: #0a0a18; border: 1px solid rgba(255,255,255,0.1);
    border-radius: 8px; padding: 12px; white-space: pre-wrap; }
/* Badge */
.badge { display:inline-block; padding: 3px 10px; border-radius: 20px;
    font-size: 0.75rem; font-weight: 700; margin: 2px; }
.badge-blue  { background: rgba(67,97,238,0.25); color: #4361ee; }
.badge-pink  { background: rgba(247,37,133,0.2);  color: #f72585; }
.badge-teal  { background: rgba(46,196,182,0.2);  color: #2ec4b6; }
/* Info cards row */
.info-row { display: flex; gap: 12px; flex-wrap: wrap; margin: 8px 0; }
.info-card { flex: 1; min-width: 140px; background: rgba(255,255,255,0.04);
    border-radius: 10px; padding: 12px 16px; border: 1px solid rgba(255,255,255,0.07); }
.info-card .val { font-size: 1.5rem; font-weight: 800; color: var(--accent); }
.info-card .lab { font-size: 0.75rem; color: var(--muted); margin-top: 2px; }
/* Divider */
.divider { height: 1px; background: rgba(255,255,255,0.07); margin: 12px 0; }
/* Section title */
.section-title { font-size: 0.8rem; font-weight: 700; text-transform: uppercase;
    letter-spacing: 1.5px; color: var(--muted); margin: 16px 0 8px 0; }
"""

HEADER_HTML = """
<div class="app-header">
  <h1>🛡️ FraudShield Validator v4.0</h1>
  <p>
    <span class="badge badge-blue">SR 11-7</span>
    <span class="badge badge-pink">ECB TRIM</span>
    <span class="badge badge-teal">AMLD6</span>
    <span class="badge badge-blue">Bâle III/IV</span>
    &nbsp;&nbsp;|&nbsp;&nbsp;
    Validation avancée de modèles de détection de fraude financière
  </p>
</div>
"""


def load_and_preview(file_obj, url_input, hf_token):
    """Charge les données et retourne un aperçu + suggestions de colonnes."""
    try:
        if file_obj is not None:
            df = smart_load_file(file_obj)
            source = f"📁 Fichier: {Path(file_obj.name).name}"
        elif url_input and url_input.strip():
            df = load_from_url(url_input.strip(), hf_token.strip())
            source = f"🌐 URL: {url_input[:60]}…"
        else:
            return (None, "⚠️ Fournissez un fichier ou une URL.", *[""] * 7,
                    gr.update(choices=[]), gr.update(choices=[]),
                    gr.update(choices=[]), gr.update(choices=[]),
                    gr.update(choices=[]), gr.update(choices=[]),
                    gr.update(choices=[]))

        auto = auto_detect_columns(df)
        cols = list(df.columns)
        num_cols = df.select_dtypes(include=np.number).columns.tolist()

        preview_info = (
            f"**{source}**\n\n"
            f"📊 **{len(df):,}** lignes × **{len(cols)}** colonnes  |  "
            f"Numériques: {len(num_cols)}  |  "
            f"Fraudes détectées: ~{df[auto['label']].sum() if auto['label'] else '?'}\n\n"
            f"**Colonnes détectées auto:**  "
            f"Label=`{auto['label'] or '—'}`  |  "
            f"Score=`{auto['score'] or '—'}`  |  "
            f"Date=`{auto['date'] or '—'}`  |  "
            f"Montant=`{auto['amount'] or '—'}`"
        )

        feat_str = ", ".join(auto['features'][:20]) if auto['features'] else ""

        col_opts = [None] + cols
        num_opts = [None] + num_cols

        return (
            df.head(100),
            preview_info,
            auto.get('label') or "",
            auto.get('score') or "",
            feat_str,
            auto.get('date') or "",
            auto.get('amount') or "",
            auto.get('source') or "",
            auto.get('target') or "",
            gr.update(choices=col_opts, value=auto.get('label')),
            gr.update(choices=col_opts, value=auto.get('score')),
            gr.update(choices=[None] + cols, value=auto.get('date')),
            gr.update(choices=[None] + cols, value=auto.get('amount')),
            gr.update(choices=[None] + cols, value=auto.get('source')),
            gr.update(choices=[None] + cols, value=auto.get('target')),
        )

    except Exception as e:
        err = f"❌ Erreur de chargement: {str(e)}"
        empty = [None, err, "", "", "", "", "", "", ""]
        empties = [gr.update(choices=[]), gr.update(choices=[]),
                   gr.update(choices=[]), gr.update(choices=[]),
                   gr.update(choices=[]), gr.update(choices=[])]
        return (*empty, *empties)


def run_from_ui(
    dataframe_state, label_col, score_col, feature_cols_str,
    date_col, amount_col, source_col, target_col,
    model_name, cost_fn, cost_fp,
    do_bootstrap, do_ultra, do_stress, do_cv, do_graph,
    progress=gr.Progress()
):
    """Wrapper appelé depuis le bouton Gradio."""
    if dataframe_state is None:
        return (
            "❌ Aucune donnée chargée. Uploadez un fichier ou entrez une URL.",
            *[None] * 12,
            "❌ Données manquantes", None
        )

    df = dataframe_state
    if label_col not in df.columns:
        return (f"❌ Colonne label '{label_col}' introuvable.", *[None]*12, "❌", None)
    if score_col not in df.columns:
        return (f"❌ Colonne score '{score_col}' introuvable.", *[None]*12, "❌", None)

    return run_validation(
        df=df,
        label_col=label_col,
        score_col=score_col,
        feature_cols_str=feature_cols_str or "",
        date_col=date_col or "",
        amount_col=amount_col or "",
        source_col=source_col or "",
        target_col=target_col or "",
        model_name=model_name or "FraudModel",
        cost_fn=float(cost_fn or 5000),
        cost_fp=float(cost_fp or 100),
        do_bootstrap=bool(do_bootstrap),
        do_ultra=bool(do_ultra),
        do_stress=bool(do_stress),
        do_cv=bool(do_cv),
        do_graph=bool(do_graph),
        progress=progress,
    )


# =============================================================================
# GRADIO APP DEFINITION
# =============================================================================

def build_app():
    with gr.Blocks(css=CSS, title="FraudShield Validator v4.0", theme=gr.themes.Base()) as demo:

        # ── State ──────────────────────────────────────────────────────────────
        df_state = gr.State(None)

        gr.HTML(HEADER_HTML)

        # ══════════════════════════════════════════════════════════════════════
        # TAB 1: DATA INGESTION
        # ══════════════════════════════════════════════════════════════════════
        with gr.Tabs():
            with gr.Tab("📥 Données"):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.HTML('<div class="section-title">Upload fichier local</div>')
                        file_input = gr.File(
                            label="CSV · Excel · Parquet · JSON · Feather",
                            file_types=[".csv", ".tsv", ".xlsx", ".xls", ".parquet",
                                        ".json", ".jsonl", ".feather", ".arrow", ".txt"],
                        )

                    with gr.Column(scale=1):
                        gr.HTML('<div class="section-title">Charger depuis une URL</div>')
                        url_input = gr.Textbox(
                            label="URL (HuggingFace / Kaggle / directe)",
                            placeholder="https://huggingface.co/datasets/… · kaggle://owner/dataset/file.csv · https://…/data.parquet",
                        )
                        hf_token = gr.Textbox(label="HuggingFace Token (optionnel, datasets privés)",
                                              type="password", placeholder="hf_…")
                        gr.HTML("""
                        <div style="font-size:0.78rem; color:#8888aa; margin-top:6px;">
                        <b>Exemples:</b><br>
                        🤗 <code>https://huggingface.co/datasets/nellikodexai/fraud-data-kaggle-dataset</code><br>
                        🐉 <code>kaggle://mlg-ulb/creditcardfraud/creditcard.csv</code><br>
                        🔗 <code>https://raw.githubusercontent.com/…/fraud.csv</code>
                        </div>""")

                load_btn = gr.Button("⚡ Charger & Analyser les colonnes", variant="primary")

                gr.HTML('<div class="divider"></div>')
                preview_info = gr.Markdown(label="Aperçu")
                preview_table = gr.Dataframe(label="Aperçu des données (100 premières lignes)",
                                              wrap=True)

            # ══════════════════════════════════════════════════════════════════
            # TAB 2: CONFIGURATION
            # ══════════════════════════════════════════════════════════════════
            with gr.Tab("⚙️ Configuration"):
                with gr.Row():
                    with gr.Column():
                        gr.HTML('<div class="section-title">Colonnes Cibles</div>')
                        label_col_dd  = gr.Dropdown(label="🎯 Colonne Label (0/1)", choices=[], allow_custom_value=True)
                        score_col_dd  = gr.Dropdown(label="📊 Colonne Score/Proba ∈ [0,1]", choices=[], allow_custom_value=True)
                        date_col_dd   = gr.Dropdown(label="📅 Colonne Date (optionnel)", choices=[], allow_custom_value=True)
                        amount_col_dd = gr.Dropdown(label="💶 Colonne Montant (optionnel)", choices=[], allow_custom_value=True)
                        source_col_dd = gr.Dropdown(label="🔵 Colonne Source/Expéditeur (optionnel, graph)", choices=[], allow_custom_value=True)
                        target_col_dd = gr.Dropdown(label="🔴 Colonne Cible/Destinataire (optionnel, graph)", choices=[], allow_custom_value=True)
                        feature_cols_txt = gr.Textbox(
                            label="🧮 Feature Columns (séparées par virgule — auto si vide)",
                            placeholder="col1, col2, col3, …",
                            lines=2
                        )

                    with gr.Column():
                        gr.HTML('<div class="section-title">Paramètres du Modèle</div>')
                        model_name_in = gr.Textbox(label="Nom du modèle", value="FraudDetectionModel")
                        cost_fn_in = gr.Number(label="💸 Coût Faux Négatif (fraude manquée, €)", value=5000)
                        cost_fp_in = gr.Number(label="💸 Coût Faux Positif (fausse alarme, €)", value=100)

                        gr.HTML('<div class="section-title" style="margin-top:20px;">Analyses à Exécuter</div>')
                        do_bootstrap_cb = gr.Checkbox(label="Bootstrap CI (500 itérations)", value=True)
                        do_ultra_cb     = gr.Checkbox(label="🧪 Ultra-Scientific Detection (MF-DFA, RMT, ESN…)", value=True)
                        do_stress_cb    = gr.Checkbox(label="🔥 Stress Testing réglementaire", value=True)
                        do_cv_cb        = gr.Checkbox(label="🔄 Cross-Validation 5-Fold", value=True)
                        do_graph_cb     = gr.Checkbox(label="🕸️ Graph Anomaly Detection", value=False)

                run_btn = gr.Button("🚀 LANCER LA VALIDATION COMPLÈTE", variant="primary",
                                    scale=2)

            # ══════════════════════════════════════════════════════════════════
            # TAB 3: RÉSULTATS
            # ══════════════════════════════════════════════════════════════════
            with gr.Tab("📊 Résultats"):
                verdict_md = gr.Markdown("*Lancez la validation pour voir les résultats.*",
                                          label="Verdict")
                gr.HTML('<div class="divider"></div>')

                with gr.Row():
                    with gr.Column(scale=1):
                        gr.HTML('<div class="section-title">Métriques Clés</div>')
                        metrics_table = gr.Dataframe(label="Métriques de Performance")
                    with gr.Column(scale=1):
                        gr.HTML('<div class="section-title">Logs</div>')
                        log_output = gr.Textbox(label="Logs de validation", lines=18,
                                                 elem_classes=["log-box"])

                html_download = gr.File(label="📄 Télécharger le rapport HTML")

            # ══════════════════════════════════════════════════════════════════
            # TAB 4: VISUALIZATIONS
            # ══════════════════════════════════════════════════════════════════
            with gr.Tab("📈 Courbes Diagnostiques"):
                fig_curves_out = gr.Plot(label="ROC · PR · DET · KS")
                with gr.Row():
                    fig_cm_out    = gr.Plot(label="Matrice de Confusion")
                    fig_thresh_out = gr.Plot(label="Threshold Analysis")

            with gr.Tab("📊 Lift & Calibration"):
                fig_lift_out = gr.Plot(label="Lift & Cumulative Gain")
                lift_table_out = gr.Dataframe(label="Tableau Lift par Décile")
                fig_cal_out  = gr.Plot(label="Calibration Probabiliste")

            with gr.Tab("🔢 Benford · Stress · CV"):
                fig_benford_out = gr.Plot(label="Loi de Benford (Montants)")
                fig_stress_out  = gr.Plot(label="Stress Testing")
                fig_cv_out      = gr.Plot(label="Cross-Validation Stability")

            with gr.Tab("🧪 Ultra-Scientific"):
                fig_ultra_out = gr.Plot(label="Ultra Anomaly Radar")
                gr.HTML("""
                <div class="card" style="margin-top:12px;">
                <div class="section-title">Méthodes Ultra-Scientifiques</div>
                <div style="display:grid; grid-template-columns: 1fr 1fr; gap:12px; margin-top:8px; font-size:0.87rem; color:#a7a9be;">
                    <div>🔬 <b>MF-DFA</b> — Multifractal Detrended Fluctuation Analysis<br>
                         <i>Détecte le lissage artificiel des séries temporelles</i></div>
                    <div>🔄 <b>Transfer Entropy</b> — Flux d'information causal<br>
                         <i>Identifie les liens causaux anormaux entre variables</i></div>
                    <div>📡 <b>BOCD</b> — Bayesian Online Changepoint Detection<br>
                         <i>Micro-changements de régime dans les scores</i></div>
                    <div>📐 <b>RMT</b> — Random Matrix Theory<br>
                         <i>Corrélations non-naturelles (fraude collective)</i></div>
                    <div>🧠 <b>ESN</b> — Echo State Network<br>
                         <i>Dynamique non-linéaire cachée</i></div>
                    <div>📈 <b>SSA + RQA</b> — Singular Spectrum + Recurrence Analysis<br>
                         <i>Persistance spectrale anormale</i></div>
                </div>
                </div>""")

        # ══════════════════════════════════════════════════════════════════════
        # WIRING
        # ══════════════════════════════════════════════════════════════════════

        # Load button
        load_btn.click(
            fn=load_and_preview,
            inputs=[file_input, url_input, hf_token],
            outputs=[
                preview_table, preview_info,
                # text fields (not used after, overwritten by dropdowns)
                gr.State(), gr.State(), gr.State(),
                gr.State(), gr.State(), gr.State(), gr.State(),
                # dropdowns
                label_col_dd, score_col_dd, date_col_dd,
                amount_col_dd, source_col_dd, target_col_dd,
            ]
        )

        # Also load file when dropped (auto-trigger)
        def store_df_and_preview(file_obj, url_input, hf_token):
            """Charge, store le df dans le state, et retourne le preview."""
            try:
                if file_obj is not None:
                    df = smart_load_file(file_obj)
                elif url_input and url_input.strip():
                    df = load_from_url(url_input.strip(), hf_token.strip())
                else:
                    return None, "", pd.DataFrame(), *[""] * 6, *[gr.update(choices=[])] * 6

                auto = auto_detect_columns(df)
                cols = list(df.columns)
                num_cols = df.select_dtypes(include=np.number).columns.tolist()

                preview_info_txt = (
                    f"**{len(df):,}** lignes × **{len(cols)}** colonnes  |  "
                    f"Colonnes numériques: {len(num_cols)}"
                )
                feat_str = ", ".join(auto['features'][:20])
                col_opts = [None] + cols

                return (
                    df,
                    preview_info_txt,
                    df.head(100),
                    auto.get('label') or "",
                    auto.get('score') or "",
                    feat_str,
                    auto.get('date') or "",
                    auto.get('amount') or "",
                    auto.get('source') or "",
                    auto.get('target') or "",
                    gr.update(choices=col_opts, value=auto.get('label')),
                    gr.update(choices=col_opts, value=auto.get('score')),
                    gr.update(choices=col_opts, value=auto.get('date')),
                    gr.update(choices=col_opts, value=auto.get('amount')),
                    gr.update(choices=col_opts, value=auto.get('source')),
                    gr.update(choices=col_opts, value=auto.get('target')),
                )
            except Exception as e:
                return (None, f"❌ {e}", pd.DataFrame(),
                        *[""] * 6, *[gr.update(choices=[])] * 6)

        load_btn.click(
            fn=store_df_and_preview,
            inputs=[file_input, url_input, hf_token],
            outputs=[
                df_state, preview_info, preview_table,
                gr.State(), gr.State(), gr.State(), gr.State(),
                gr.State(), gr.State(), gr.State(),
                label_col_dd, score_col_dd, date_col_dd,
                amount_col_dd, source_col_dd, target_col_dd,
            ]
        )

        # Run validation
        run_btn.click(
            fn=run_from_ui,
            inputs=[
                df_state,
                label_col_dd, score_col_dd, feature_cols_txt,
                date_col_dd, amount_col_dd, source_col_dd, target_col_dd,
                model_name_in, cost_fn_in, cost_fp_in,
                do_bootstrap_cb, do_ultra_cb, do_stress_cb, do_cv_cb, do_graph_cb,
            ],
            outputs=[
                log_output, metrics_table,
                fig_curves_out, fig_cm_out, fig_thresh_out,
                fig_lift_out, lift_table_out, fig_cal_out,
                fig_benford_out, fig_stress_out, fig_cv_out, fig_ultra_out,
                verdict_md, html_download,
            ]
        )

    return demo


# =============================================================================
# LAUNCH
# =============================================================================

if __name__ == "__main__":
    demo = build_app()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
    )
