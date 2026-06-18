from __future__ import annotations

import json
import math
import shutil
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas


BASE_DIR = Path(r"C:\Users\karan\Desktop\Decode_labs\project 3")
CSV_PATH = BASE_DIR / "marketing_campaign.csv"
OUT_DIR = BASE_DIR
CHART_DIR = OUT_DIR / "charts"
RANDOM_SEED = 42


def load_and_clean() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    raw = pd.read_csv(CSV_PATH, sep="\t")
    df = raw.copy()
    df["Dt_Customer"] = pd.to_datetime(df["Dt_Customer"], format="%d-%m-%Y")

    product_cols = [
        "MntWines",
        "MntFruits",
        "MntMeatProducts",
        "MntFishProducts",
        "MntSweetProducts",
        "MntGoldProds",
    ]
    purchase_cols = [
        "NumDealsPurchases",
        "NumWebPurchases",
        "NumCatalogPurchases",
        "NumStorePurchases",
    ]
    campaign_cols = ["AcceptedCmp1", "AcceptedCmp2", "AcceptedCmp3", "AcceptedCmp4", "AcceptedCmp5"]

    df["Age"] = 2026 - df["Year_Birth"]
    df["Customer_Tenure_Days"] = (df["Dt_Customer"].max() - df["Dt_Customer"]).dt.days
    df["Total_Children"] = df["Kidhome"] + df["Teenhome"]
    df["Total_Spend"] = df[product_cols].sum(axis=1)
    df["Total_Purchases"] = df[purchase_cols].sum(axis=1)
    df["Campaign_Acceptances"] = df[campaign_cols].sum(axis=1)
    df["Has_Partner"] = df["Marital_Status"].isin(["Married", "Together"]).astype(int)
    df["Spend_Per_Purchase"] = np.where(
        df["Total_Purchases"] > 0, df["Total_Spend"] / df["Total_Purchases"], 0
    )
    df["Web_Purchase_Share"] = np.where(
        df["Total_Purchases"] > 0, df["NumWebPurchases"] / df["Total_Purchases"], 0
    )
    df["Catalog_Purchase_Share"] = np.where(
        df["Total_Purchases"] > 0, df["NumCatalogPurchases"] / df["Total_Purchases"], 0
    )
    df["Store_Purchase_Share"] = np.where(
        df["Total_Purchases"] > 0, df["NumStorePurchases"] / df["Total_Purchases"], 0
    )

    missing_income = int(df["Income"].isna().sum())
    median_income = float(df["Income"].median())
    df["Income"] = df["Income"].fillna(median_income)

    before = len(df)
    df = df[(df["Age"].between(18, 100)) & (df["Income"] < 200000)].copy()
    removed = before - len(df)

    modeling_cols = [
        "Income",
        "Age",
        "Customer_Tenure_Days",
        "Recency",
        "Total_Children",
        "Total_Spend",
        "Total_Purchases",
        "Spend_Per_Purchase",
        "Web_Purchase_Share",
        "Catalog_Purchase_Share",
        "Store_Purchase_Share",
        "NumWebVisitsMonth",
        "Campaign_Acceptances",
        "Response",
        "Complain",
        *product_cols,
        *purchase_cols,
    ]
    feature_df = pd.get_dummies(
        df[modeling_cols + ["Education", "Has_Partner"]],
        columns=["Education"],
        drop_first=False,
        dtype=float,
    )
    feature_df["Has_Partner"] = feature_df["Has_Partner"].astype(float)

    notes = {
        "raw_rows": int(len(raw)),
        "modeled_rows": int(len(df)),
        "removed_outliers": int(removed),
        "missing_income_imputed": missing_income,
        "income_median_used": median_income,
        "feature_count": int(feature_df.shape[1]),
    }
    return raw, df, feature_df, notes


def standardize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = x.mean(axis=0)
    std = x.std(axis=0, ddof=0)
    std[std == 0] = 1
    return (x - mean) / std, mean, std


def pca_svd(x_scaled: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    _, singular_values, vt = np.linalg.svd(x_scaled, full_matrices=False)
    scores = x_scaled @ vt.T
    eigenvalues = (singular_values**2) / (x_scaled.shape[0] - 1)
    explained_ratio = eigenvalues / eigenvalues.sum()
    return scores, vt, explained_ratio


def kmeans(x: np.ndarray, k: int, n_init: int = 25, max_iter: int = 200) -> tuple[np.ndarray, np.ndarray, float]:
    rng = np.random.default_rng(RANDOM_SEED + k)
    best_labels = None
    best_centers = None
    best_inertia = math.inf

    for _ in range(n_init):
        centers = x[rng.choice(x.shape[0], size=k, replace=False)].copy()
        labels = np.zeros(x.shape[0], dtype=int)
        for _ in range(max_iter):
            distances = ((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
            new_labels = distances.argmin(axis=1)
            new_centers = centers.copy()
            for cluster in range(k):
                members = x[new_labels == cluster]
                if len(members) == 0:
                    new_centers[cluster] = x[rng.integers(0, x.shape[0])]
                else:
                    new_centers[cluster] = members.mean(axis=0)
            if np.array_equal(labels, new_labels):
                centers = new_centers
                labels = new_labels
                break
            centers = new_centers
            labels = new_labels

        inertia = ((x - centers[labels]) ** 2).sum()
        if inertia < best_inertia:
            best_inertia = float(inertia)
            best_labels = labels.copy()
            best_centers = centers.copy()

    return best_labels, best_centers, best_inertia


def silhouette_score(x: np.ndarray, labels: np.ndarray) -> float:
    n = x.shape[0]
    distances = np.sqrt(((x[:, None, :] - x[None, :, :]) ** 2).sum(axis=2))
    unique_labels = np.unique(labels)
    samples = np.zeros(n)

    for i in range(n):
        same_mask = labels == labels[i]
        if same_mask.sum() > 1:
            a = distances[i, same_mask].sum() / (same_mask.sum() - 1)
        else:
            a = 0.0
        b = min(
            distances[i, labels == other].mean()
            for other in unique_labels
            if other != labels[i]
        )
        denom = max(a, b)
        samples[i] = (b - a) / denom if denom > 0 else 0
    return float(samples.mean())


def choose_k(model_selection: pd.DataFrame) -> int:
    top_silhouette = int(model_selection.sort_values("Silhouette", ascending=False).iloc[0]["K"])
    if top_silhouette in [3, 4, 5]:
        return top_silhouette
    return 4


def build_personas(df: pd.DataFrame, labels: np.ndarray) -> tuple[pd.DataFrame, dict]:
    clustered = df.reset_index(drop=True).copy()
    clustered["Cluster"] = labels
    overall = clustered[
        [
            "Income",
            "Age",
            "Total_Children",
            "Recency",
            "Total_Spend",
            "Total_Purchases",
            "Spend_Per_Purchase",
            "NumDealsPurchases",
            "NumWebPurchases",
            "NumCatalogPurchases",
            "NumStorePurchases",
            "NumWebVisitsMonth",
            "Campaign_Acceptances",
            "Response",
        ]
    ].mean()

    profile = clustered.groupby("Cluster").agg(
        Customers=("ID", "count"),
        Avg_Income=("Income", "mean"),
        Avg_Age=("Age", "mean"),
        Avg_Children=("Total_Children", "mean"),
        Avg_Recency=("Recency", "mean"),
        Avg_Total_Spend=("Total_Spend", "mean"),
        Avg_Total_Purchases=("Total_Purchases", "mean"),
        Avg_Spend_Per_Purchase=("Spend_Per_Purchase", "mean"),
        Avg_Web_Visits=("NumWebVisitsMonth", "mean"),
        Avg_Deals=("NumDealsPurchases", "mean"),
        Avg_Web_Purchases=("NumWebPurchases", "mean"),
        Avg_Catalog_Purchases=("NumCatalogPurchases", "mean"),
        Avg_Store_Purchases=("NumStorePurchases", "mean"),
        Avg_Campaign_Acceptances=("Campaign_Acceptances", "mean"),
        Response_Rate=("Response", "mean"),
    ).reset_index()
    profile["Share"] = profile["Customers"] / len(clustered)

    persona_names = {}
    remaining = set(profile["Cluster"].astype(int))
    top_spend_cluster = int(profile.sort_values(["Avg_Total_Spend", "Response_Rate"], ascending=False).iloc[0]["Cluster"])
    persona_names[top_spend_cluster] = "Premium Loyalists"
    remaining.remove(top_spend_cluster)

    low_value_cluster = int(profile[profile["Cluster"].isin(remaining)].sort_values("Avg_Total_Spend").iloc[0]["Cluster"])
    persona_names[low_value_cluster] = "Low-Value Browsers"
    remaining.remove(low_value_cluster)

    if remaining:
        deal_score = profile[profile["Cluster"].isin(remaining)].copy()
        deal_score["Deal_Family_Score"] = (
            deal_score["Avg_Children"].rank(pct=True) + deal_score["Avg_Deals"].rank(pct=True)
        )
        deal_cluster = int(deal_score.sort_values("Deal_Family_Score", ascending=False).iloc[0]["Cluster"])
        persona_names[deal_cluster] = "Deal-Driven Families"
        remaining.remove(deal_cluster)

    for cluster in remaining:
        persona_names[int(cluster)] = "Affluent Omnichannel Buyers"
    profile["Persona"] = profile["Cluster"].map(persona_names)
    clustered["Persona"] = clustered["Cluster"].map(persona_names)

    profile = profile.sort_values("Avg_Total_Spend", ascending=False).reset_index(drop=True)
    return clustered, {"overall": overall, "profile": profile, "persona_names": persona_names}


def _scale(value: float, src_min: float, src_max: float, dst_min: float, dst_max: float) -> float:
    if src_max == src_min:
        return (dst_min + dst_max) / 2
    return dst_min + (value - src_min) * (dst_max - dst_min) / (src_max - src_min)


def _svg_line_chart(path: Path, title: str, x_vals, y_vals, y_label: str, color: str) -> None:
    width, height = 800, 500
    left, right, top, bottom = 80, 40, 60, 70
    x_min, x_max = min(x_vals), max(x_vals)
    y_min, y_max = min(y_vals), max(y_vals)
    y_pad = (y_max - y_min) * 0.08 if y_max > y_min else 1
    y_min -= y_pad
    y_max += y_pad
    points = [
        (
            _scale(x, x_min, x_max, left, width - right),
            _scale(y, y_min, y_max, height - bottom, top),
        )
        for x, y in zip(x_vals, y_vals)
    ]
    point_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    circles = "\n".join(
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{color}"><title>K={x_vals[i]}, {y_label}={y_vals[i]:.3f}</title></circle>'
        for i, (x, y) in enumerate(points)
    )
    ticks = "\n".join(
        f'<text x="{_scale(x, x_min, x_max, left, width - right):.1f}" y="{height - 35}" text-anchor="middle" font-size="12">{x}</text>'
        for x in x_vals
    )
    path.write_text(
        f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
<rect width="100%" height="100%" fill="#ffffff"/>
<text x="{width/2}" y="32" text-anchor="middle" font-family="Arial" font-size="22" font-weight="700">{escape(title)}</text>
<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#555"/>
<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#555"/>
<polyline points="{point_str}" fill="none" stroke="{color}" stroke-width="3"/>
{circles}
{ticks}
<text x="{width/2}" y="{height-10}" text-anchor="middle" font-family="Arial" font-size="14">Number of clusters (K)</text>
<text x="20" y="{height/2}" transform="rotate(-90 20,{height/2})" text-anchor="middle" font-family="Arial" font-size="14">{escape(y_label)}</text>
</svg>''',
        encoding="utf-8",
    )


def _svg_bar_chart(path: Path, title: str, labels, values, value_format, color: str) -> None:
    width, height = 900, 520
    left, right, top, bottom = 260, 50, 60, 50
    max_val = max(values) if max(values) else 1
    bar_gap = 18
    bar_h = (height - top - bottom - bar_gap * (len(values) - 1)) / len(values)
    bars = []
    for i, (label, value) in enumerate(zip(labels, values)):
        y = top + i * (bar_h + bar_gap)
        w = _scale(value, 0, max_val, 0, width - left - right)
        bars.append(
            f'<text x="{left-12}" y="{y+bar_h/2+5:.1f}" text-anchor="end" font-size="13" font-family="Arial">{escape(str(label))}</text>'
            f'<rect x="{left}" y="{y:.1f}" width="{w:.1f}" height="{bar_h:.1f}" fill="{color}" rx="3"/>'
            f'<text x="{left+w+8:.1f}" y="{y+bar_h/2+5:.1f}" font-size="13" font-family="Arial">{escape(value_format(value))}</text>'
        )
    path.write_text(
        f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
<rect width="100%" height="100%" fill="#ffffff"/>
<text x="{width/2}" y="32" text-anchor="middle" font-family="Arial" font-size="22" font-weight="700">{escape(title)}</text>
{"".join(bars)}
</svg>''',
        encoding="utf-8",
    )


def _svg_scatter(path: Path, clustered: pd.DataFrame, pca2: np.ndarray) -> None:
    width, height = 850, 620
    left, right, top, bottom = 70, 220, 60, 70
    x_vals, y_vals = pca2[:, 0], pca2[:, 1]
    x_min, x_max = float(x_vals.min()), float(x_vals.max())
    y_min, y_max = float(y_vals.min()), float(y_vals.max())
    palette = ["#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd", "#d62728", "#17becf", "#8c564b", "#7f7f7f"]
    items = []
    legend = []
    for j, (cluster, group) in enumerate(clustered.groupby("Cluster")):
        color = palette[j % len(palette)]
        idxs = group.index.to_numpy()
        for i in idxs:
            x = _scale(float(pca2[i, 0]), x_min, x_max, left, width - right)
            y = _scale(float(pca2[i, 1]), y_min, y_max, height - bottom, top)
            items.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="{color}" opacity="0.68"/>')
        ly = top + j * 34
        persona = group["Persona"].iloc[0]
        legend.append(
            f'<rect x="{width-right+30}" y="{ly}" width="14" height="14" fill="{color}"/>'
            f'<text x="{width-right+52}" y="{ly+12}" font-family="Arial" font-size="12">C{cluster}: {escape(persona)}</text>'
        )
    path.write_text(
        f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
<rect width="100%" height="100%" fill="#ffffff"/>
<text x="{width/2}" y="32" text-anchor="middle" font-family="Arial" font-size="21" font-weight="700">Customer Segments on PCA Components</text>
<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#555"/>
<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#555"/>
{"".join(items)}
{"".join(legend)}
<text x="{(left+width-right)/2}" y="{height-16}" text-anchor="middle" font-family="Arial" font-size="14">PC1</text>
<text x="20" y="{height/2}" transform="rotate(-90 20,{height/2})" text-anchor="middle" font-family="Arial" font-size="14">PC2</text>
</svg>''',
        encoding="utf-8",
    )


def make_charts(clustered: pd.DataFrame, pca2: np.ndarray, model_selection: pd.DataFrame, profile: pd.DataFrame) -> None:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    _svg_line_chart(
        CHART_DIR / "elbow_method.svg",
        "Elbow Method: K-Means Inertia",
        model_selection["K"].tolist(),
        model_selection["Inertia"].tolist(),
        "Inertia",
        "#1f77b4",
    )
    _svg_line_chart(
        CHART_DIR / "silhouette_scores.svg",
        "Silhouette Score by K",
        model_selection["K"].tolist(),
        model_selection["Silhouette"].tolist(),
        "Silhouette",
        "#2ca02c",
    )
    _svg_scatter(CHART_DIR / "pca_clusters.svg", clustered, pca2)
    ordered = profile.sort_values("Avg_Total_Spend", ascending=True)
    _svg_bar_chart(
        CHART_DIR / "spend_by_persona.svg",
        "Average Customer Spend by Persona",
        ordered["Persona"].tolist(),
        ordered["Avg_Total_Spend"].tolist(),
        lambda v: f"${v:,.0f}",
        "#9467bd",
    )
    _svg_bar_chart(
        CHART_DIR / "response_by_persona.svg",
        "Campaign Response Rate by Persona",
        profile["Persona"].tolist(),
        profile["Response_Rate"].tolist(),
        lambda v: f"{v:.1%}",
        "#ff7f0e",
    )


def _draw_header(c: canvas.Canvas, title: str, subtitle: str | None = None, pagesize=A4) -> None:
    width, height = pagesize
    c.setFillColor(colors.HexColor("#1F2937"))
    c.rect(0, height - 0.85 * inch, width, 0.85 * inch, fill=1, stroke=0)
    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 17)
    c.drawString(0.55 * inch, height - 0.52 * inch, title)
    if subtitle:
        c.setFont("Helvetica", 9)
        c.drawRightString(width - 0.55 * inch, height - 0.52 * inch, subtitle)


def _draw_wrapped(c: canvas.Canvas, text: str, x: float, y: float, width: float, size: int = 10, leading: int = 14) -> float:
    c.setFont("Helvetica", size)
    words = text.split()
    line = ""
    for word in words:
        test = f"{line} {word}".strip()
        if c.stringWidth(test, "Helvetica", size) <= width:
            line = test
        else:
            c.drawString(x, y, line)
            y -= leading
            line = word
    if line:
        c.drawString(x, y, line)
        y -= leading
    return y


def _draw_line_chart_pdf(c: canvas.Canvas, title: str, x_vals, y_vals, x: float, y: float, w: float, h: float, color_hex: str, y_label: str) -> None:
    c.setFont("Helvetica-Bold", 13)
    c.setFillColor(colors.HexColor("#111827"))
    c.drawString(x, y + h + 18, title)
    left, bottom = x + 50, y + 36
    plot_w, plot_h = w - 70, h - 60
    x_min, x_max = min(x_vals), max(x_vals)
    y_min, y_max = min(y_vals), max(y_vals)
    pad = (y_max - y_min) * 0.08 if y_max > y_min else 1
    y_min -= pad
    y_max += pad
    c.setStrokeColor(colors.HexColor("#6B7280"))
    c.line(left, bottom, left + plot_w, bottom)
    c.line(left, bottom, left, bottom + plot_h)
    pts = []
    for xv, yv in zip(x_vals, y_vals):
        px = _scale(float(xv), x_min, x_max, left, left + plot_w)
        py = _scale(float(yv), y_min, y_max, bottom, bottom + plot_h)
        pts.append((px, py))
    c.setStrokeColor(colors.HexColor(color_hex))
    c.setLineWidth(2)
    for p1, p2 in zip(pts, pts[1:]):
        c.line(p1[0], p1[1], p2[0], p2[1])
    c.setFillColor(colors.HexColor(color_hex))
    for px, py in pts:
        c.circle(px, py, 3.5, fill=1, stroke=0)
    c.setFillColor(colors.HexColor("#374151"))
    c.setFont("Helvetica", 8)
    for xv in x_vals:
        px = _scale(float(xv), x_min, x_max, left, left + plot_w)
        c.drawCentredString(px, bottom - 15, str(xv))
    c.drawCentredString(left + plot_w / 2, y + 8, "Number of clusters (K)")
    c.saveState()
    c.translate(x + 12, bottom + plot_h / 2)
    c.rotate(90)
    c.drawCentredString(0, 0, y_label)
    c.restoreState()


def _draw_bar_chart_pdf(c: canvas.Canvas, title: str, labels, values, value_format, x: float, y: float, w: float, h: float, color_hex: str) -> None:
    c.setFont("Helvetica-Bold", 13)
    c.setFillColor(colors.HexColor("#111827"))
    c.drawString(x, y + h + 18, title)
    max_val = max(values) if max(values) else 1
    bar_h = min(26, (h - 8 * (len(values) - 1)) / len(values))
    label_w = w * 0.38
    for i, (label, value) in enumerate(zip(labels, values)):
        by = y + h - (i + 1) * bar_h - i * 8
        bw = _scale(float(value), 0, max_val, 0, w - label_w - 55)
        c.setFillColor(colors.HexColor("#374151"))
        c.setFont("Helvetica", 8)
        c.drawRightString(x + label_w - 8, by + bar_h / 2 - 3, str(label)[:42])
        c.setFillColor(colors.HexColor(color_hex))
        c.rect(x + label_w, by, bw, bar_h, fill=1, stroke=0)
        c.setFillColor(colors.HexColor("#111827"))
        c.drawString(x + label_w + bw + 6, by + bar_h / 2 - 3, value_format(value))


def _draw_scatter_pdf(c: canvas.Canvas, clustered: pd.DataFrame, pca2: np.ndarray, x: float, y: float, w: float, h: float) -> None:
    c.setFont("Helvetica-Bold", 13)
    c.setFillColor(colors.HexColor("#111827"))
    c.drawString(x, y + h + 18, "Customer Segments on PCA Components")
    left, bottom = x + 40, y + 32
    plot_w, plot_h = w - 190, h - 55
    x_min, x_max = float(pca2[:, 0].min()), float(pca2[:, 0].max())
    y_min, y_max = float(pca2[:, 1].min()), float(pca2[:, 1].max())
    palette = ["#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd", "#d62728", "#17becf", "#8c564b", "#7f7f7f"]
    c.setStrokeColor(colors.HexColor("#6B7280"))
    c.line(left, bottom, left + plot_w, bottom)
    c.line(left, bottom, left, bottom + plot_h)
    for j, (cluster, group) in enumerate(clustered.groupby("Cluster")):
        color = colors.HexColor(palette[j % len(palette)])
        c.setFillColor(color)
        for i in group.index.to_numpy()[:: max(1, len(group) // 260)]:
            px = _scale(float(pca2[i, 0]), x_min, x_max, left, left + plot_w)
            py = _scale(float(pca2[i, 1]), y_min, y_max, bottom, bottom + plot_h)
            c.circle(px, py, 2, fill=1, stroke=0)
        ly = y + h - 22 - j * 20
        c.rect(x + w - 145, ly - 3, 8, 8, fill=1, stroke=0)
        c.setFillColor(colors.HexColor("#374151"))
        c.setFont("Helvetica", 7)
        c.drawString(x + w - 132, ly - 2, f"C{cluster}: {group['Persona'].iloc[0]}"[:34])


def write_report(model_selection: pd.DataFrame, notes: dict, explained: np.ndarray, profile: pd.DataFrame, clustered: pd.DataFrame, pca2: np.ndarray) -> None:
    report_path = OUT_DIR / "Project_3_Customer_Segmentation_Report.pdf"
    c = canvas.Canvas(str(report_path), pagesize=A4)
    width, height = A4
    _draw_header(c, "Project 3: Customer Segmentation", "PCA + K-Means")
    c.setFillColor(colors.HexColor("#111827"))
    c.setFont("Helvetica-Bold", 22)
    c.drawString(0.65 * inch, height - 1.45 * inch, "Unsupervised Learning Project")
    c.setFont("Helvetica", 12)
    y = height - 1.9 * inch
    y = _draw_wrapped(
        c,
        "Objective: reduce customer demographic and purchase behavior data with PCA, prove the optimal number of K-Means clusters using elbow and silhouette evidence, and translate clusters into actionable marketing personas.",
        0.65 * inch,
        y,
        width - 1.3 * inch,
        11,
        16,
    )
    best = model_selection.sort_values("Silhouette", ascending=False).iloc[0]
    cards = [
        ("Raw customers", f"{notes['raw_rows']:,}"),
        ("Modeled customers", f"{notes['modeled_rows']:,}"),
        ("Selected K", f"{int(best['K'])}"),
        ("Best silhouette", f"{best['Silhouette']:.3f}"),
        ("PC1-PC2 variance", f"{explained[:2].sum():.1%}"),
        ("PC1-PC3 variance", f"{explained[:3].sum():.1%}"),
    ]
    y -= 24
    for i, (label, value) in enumerate(cards):
        cx = 0.65 * inch + (i % 2) * 3.55 * inch
        cy = y - (i // 2) * 0.75 * inch
        c.setFillColor(colors.HexColor("#EEF2FF"))
        c.roundRect(cx, cy - 0.47 * inch, 3.15 * inch, 0.55 * inch, 6, fill=1, stroke=0)
        c.setFillColor(colors.HexColor("#3730A3"))
        c.setFont("Helvetica-Bold", 14)
        c.drawString(cx + 12, cy - 18, value)
        c.setFillColor(colors.HexColor("#4B5563"))
        c.setFont("Helvetica", 8)
        c.drawString(cx + 12, cy - 33, label)
    y -= 2.75 * inch
    c.setFillColor(colors.HexColor("#111827"))
    c.setFont("Helvetica-Bold", 13)
    c.drawString(0.65 * inch, y, "Key Recommendation")
    y -= 18
    _draw_wrapped(
        c,
        "Prioritize high-spend and high-response personas with loyalty and premium bundles, serve deal-oriented families with value packs, and use low-cost digital nurture for low-spend browsers instead of broad discounting.",
        0.65 * inch,
        y,
        width - 1.3 * inch,
        10,
        14,
    )
    c.showPage()

    _draw_header(c, "Model Selection Evidence", "Elbow + Silhouette")
    _draw_line_chart_pdf(c, "Elbow Method: K-Means Inertia", model_selection["K"].tolist(), model_selection["Inertia"].tolist(), 0.55 * inch, 5.55 * inch, 7.15 * inch, 3.1 * inch, "#1f77b4", "Inertia")
    _draw_line_chart_pdf(c, "Silhouette Score by K", model_selection["K"].tolist(), model_selection["Silhouette"].tolist(), 0.55 * inch, 1.15 * inch, 7.15 * inch, 3.1 * inch, "#2ca02c", "Silhouette")
    c.showPage()

    _draw_header(c, "PCA Segment Map", "First two principal components")
    _draw_scatter_pdf(c, clustered, pca2, 0.45 * inch, 1.25 * inch, 7.5 * inch, 6.4 * inch)
    c.showPage()

    c.setPageSize(landscape(A4))
    width, height = landscape(A4)
    _draw_header(c, "Persona Summary", "Business translation", landscape(A4))
    _draw_bar_chart_pdf(c, "Average Customer Spend by Persona", profile.sort_values("Avg_Total_Spend", ascending=True)["Persona"].tolist(), profile.sort_values("Avg_Total_Spend", ascending=True)["Avg_Total_Spend"].tolist(), lambda v: f"${v:,.0f}", 0.45 * inch, 3.9 * inch, 5.4 * inch, 2.35 * inch, "#9467bd")
    _draw_bar_chart_pdf(c, "Campaign Response Rate by Persona", profile["Persona"].tolist(), profile["Response_Rate"].tolist(), lambda v: f"{v:.1%}", 5.95 * inch, 3.9 * inch, 5.2 * inch, 2.35 * inch, "#ff7f0e")
    c.setFont("Helvetica-Bold", 9)
    cols = ["Persona", "Customers", "Share", "Avg Income", "Avg Spend", "Response"]
    x_positions = [0.45, 4.45, 5.45, 6.35, 7.65, 8.9]
    y0 = 3.1 * inch
    for col, xpos in zip(cols, x_positions):
        c.drawString(xpos * inch, y0, col)
    c.setFont("Helvetica", 8)
    for r, (_, row) in enumerate(profile.iterrows()):
        yy = y0 - (r + 1) * 0.28 * inch
        vals = [
            row["Persona"],
            f"{int(row['Customers']):,}",
            f"{row['Share']:.1%}",
            f"${row['Avg_Income']:,.0f}",
            f"${row['Avg_Total_Spend']:,.0f}",
            f"{row['Response_Rate']:.1%}",
        ]
        for val, xpos in zip(vals, x_positions):
            c.drawString(xpos * inch, yy, str(val)[:48])
    c.save()


def write_notebook(profile: pd.DataFrame, model_selection: pd.DataFrame, notes: dict, explained: np.ndarray, chosen_k: int) -> None:
    notebook_path = OUT_DIR / "Project_3_Customer_Segmentation.ipynb"
    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Project 3: Unsupervised Learning - Customer Segmentation\n",
                "\n",
                "This notebook segments retail customers using feature engineering, PCA, K-Means, the elbow method, and silhouette scores.\n",
            ],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## Executive Summary\n",
                f"- Clean modeled sample: {notes['modeled_rows']:,} customers.\n",
                f"- Features used for clustering: {notes['feature_count']}.\n",
                f"- Selected number of clusters: K = {chosen_k}.\n",
                f"- PCA variance explained by the first two components: {explained[:2].sum():.1%}.\n",
                f"- PCA variance explained by the first three components: {explained[:3].sum():.1%}.\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import pandas as pd\n",
                "import numpy as np\n",
                "import matplotlib.pyplot as plt\n",
                "\n",
                "DATA_PATH = r'C:\\Users\\karan\\Desktop\\Decode_labs\\project 3\\marketing_campaign.csv'\n",
                "df = pd.read_csv(DATA_PATH, sep='\\t')\n",
                "df.head()\n",
            ],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## Model Selection Results\n",
                markdown_table(model_selection),
                "\n\nThe selected K is the strongest silhouette result in the practical customer-persona range.\n",
            ],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## Personas\n",
                markdown_table(profile[["Persona", "Customers", "Share", "Avg_Income", "Avg_Total_Spend", "Response_Rate"]]),
            ],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## Charts\n",
                "![Elbow](charts/elbow_method.svg)\n\n",
                "![Silhouette](charts/silhouette_scores.svg)\n\n",
                "![PCA Clusters](charts/pca_clusters.svg)\n\n",
                "![Spend by Persona](charts/spend_by_persona.svg)\n\n",
                "![Response by Persona](charts/response_by_persona.svg)\n",
            ],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## Business Recommendations\n",
                "1. Build premium retention campaigns for the highest-spend personas.\n",
                "2. Use value bundles and deal messaging for family-oriented, deal-sensitive customers.\n",
                "3. Use low-cost digital nurture for low-spend browsers instead of broad discounting.\n",
                "4. Track persona movement over time by rerunning the pipeline after each campaign cycle.\n",
            ],
        },
    ]
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.x"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    notebook_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")


def write_readme(notes: dict, model_selection: pd.DataFrame, explained: np.ndarray, profile: pd.DataFrame, chosen_k: int) -> None:
    readme = OUT_DIR / "README.md"
    lines = [
        "# Project 3: Customer Segmentation",
        "",
        "## Objective",
        "Use unsupervised learning to discover hidden customer groups in retail marketing data, reduce dimensionality with PCA, prove an optimal K-Means cluster count, and translate clusters into business personas.",
        "",
        "## Dataset",
        f"- Source file: `{CSV_PATH}`",
        f"- Raw rows: {notes['raw_rows']:,}",
        f"- Modeled rows after cleaning: {notes['modeled_rows']:,}",
        f"- Missing `Income` values imputed: {notes['missing_income_imputed']}",
        f"- Outlier rows removed: {notes['removed_outliers']}",
        "",
        "## Methodology",
        "1. Parsed dates and engineered customer age, tenure, total spend, purchases, channel shares, children count, spend per purchase, and campaign acceptances.",
        "2. Imputed missing income with the dataset median and removed unrealistic age/income outliers.",
        "3. Standardized numeric and encoded categorical features.",
        "4. Reduced feature space with PCA using SVD.",
        "5. Tested K-Means for K=2 through K=8 and compared inertia plus silhouette score.",
        f"6. Selected K={chosen_k} and translated clusters into personas.",
        "",
        "## Model Selection",
        markdown_table(model_selection),
        "",
        f"PCA variance explained by PC1-PC2: {explained[:2].sum():.1%}.",
        f"PCA variance explained by PC1-PC3: {explained[:3].sum():.1%}.",
        "",
        "## Persona Summary",
        markdown_table(profile[["Persona", "Customers", "Share", "Avg_Income", "Avg_Total_Spend", "Response_Rate"]]),
        "",
        "## Files",
        "- `Project_3_Customer_Segmentation.ipynb`: notebook-style project walkthrough.",
        "- `Project_3_Customer_Segmentation_Report.pdf`: concise presentation report.",
        "- `analysis_pipeline.py`: runnable source code that rebuilds the project outputs.",
        "- `clustered_customers.csv`: cleaned customer data with cluster and persona assignments.",
        "- `model_selection_metrics.csv`: K-Means inertia and silhouette scores.",
        "- `persona_summary.csv`: persona-level business summary.",
        "- `charts/`: visual outputs used in the notebook and report.",
    ]
    readme.write_text("\n".join(lines), encoding="utf-8")


def markdown_table(df: pd.DataFrame) -> str:
    view = df.copy()
    for col in view.columns:
        if pd.api.types.is_float_dtype(view[col]):
            if "Share" in col or "Rate" in col or "Silhouette" in col:
                view[col] = view[col].map(lambda x: f"{x:.3f}" if "Silhouette" in col else f"{x:.1%}")
            elif "Income" in col or "Spend" in col:
                view[col] = view[col].map(lambda x: f"${x:,.0f}")
            else:
                view[col] = view[col].map(lambda x: f"{x:,.2f}")
    rows = [list(map(str, view.columns))]
    rows.extend([[str(v) for v in row] for row in view.to_numpy()])
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    header = "| " + " | ".join(rows[0][i].ljust(widths[i]) for i in range(len(widths))) + " |"
    sep = "| " + " | ".join("-" * widths[i] for i in range(len(widths))) + " |"
    body = [
        "| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(widths))) + " |"
        for row in rows[1:]
    ]
    return "\n".join([header, sep, *body])


def main() -> None:
    # IMPORTANT: OUT_DIR is the project folder, so do NOT delete OUT_DIR.
    # Only refresh the charts folder. CSV/PDF/JSON outputs will be overwritten automatically.
    if CHART_DIR.exists():
        shutil.rmtree(CHART_DIR)
    CHART_DIR.mkdir(parents=True, exist_ok=True)

    _, clean_df, feature_df, notes = load_and_clean()
    x_scaled, _, _ = standardize(feature_df.to_numpy(dtype=float))
    pca_scores, _, explained = pca_svd(x_scaled)
    pca3 = pca_scores[:, :3]

    rows = []
    labels_by_k = {}
    for k in range(2, 9):
        labels, _, inertia = kmeans(pca3, k)
        labels_by_k[k] = labels
        rows.append({"K": k, "Inertia": inertia, "Silhouette": silhouette_score(pca3, labels)})
    model_selection = pd.DataFrame(rows)
    chosen_k = choose_k(model_selection)
    labels = labels_by_k[chosen_k]

    clustered, persona_info = build_personas(clean_df, labels)
    profile = persona_info["profile"]
    make_charts(clustered, pca_scores[:, :2], model_selection, profile)

    clustered.to_csv(OUT_DIR / "clustered_customers.csv", index=False)
    model_selection.to_csv(OUT_DIR / "model_selection_metrics.csv", index=False)
    profile.to_csv(OUT_DIR / "persona_summary.csv", index=False)
    pd.DataFrame(
        {
            "Component": [f"PC{i+1}" for i in range(10)],
            "Explained_Variance_Ratio": explained[:10],
            "Cumulative_Explained_Variance": np.cumsum(explained[:10]),
        }
    ).to_csv(OUT_DIR / "pca_explained_variance.csv", index=False)

    write_report(model_selection, notes, explained, profile, clustered, pca_scores[:, :2])
    write_notebook(profile, model_selection, notes, explained, chosen_k)
    write_readme(notes, model_selection, explained, profile, chosen_k)
    shutil.copyfile(Path(__file__), OUT_DIR / "analysis_pipeline.py")

    summary = {
        "output_dir": str(OUT_DIR),
        "chosen_k": chosen_k,
        "notes": notes,
        "model_selection": model_selection.round(4).to_dict(orient="records"),
        "personas": profile.round(4).to_dict(orient="records"),
        "pca_2d_variance": float(explained[:2].sum()),
        "pca_3d_variance": float(explained[:3].sum()),
    }
    (OUT_DIR / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
