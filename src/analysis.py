"""
🌍 Global Air Quality & Climate Intelligence System
====================================================
End-to-end data science pipeline:
  - Synthetic dataset generation (mimicking real-world patterns)
  - Exploratory Data Analysis (EDA)
  - Feature Engineering
  - Machine Learning: AQI Category Prediction + AQI Value Regression
  - Model Evaluation & Visualization
  - Exportable reports & figures

Author: [Hiba V S]
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
import os
import joblib

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix,
                             mean_absolute_error, r2_score, mean_squared_error)
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")
np.random.seed(42)

# ─── Paths ───────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_RAW = os.path.join(BASE_DIR, "data", "raw")
DATA_PROC = os.path.join(BASE_DIR, "data", "processed")
FIGURES = os.path.join(BASE_DIR, "reports", "figures")
MODELS = os.path.join(BASE_DIR, "models")
for d in [DATA_RAW, DATA_PROC, FIGURES, MODELS]:
    os.makedirs(d, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# 1. SYNTHETIC DATA GENERATION
# ══════════════════════════════════════════════════════════════════════════════

def generate_dataset(n=5000):
    """
    Generate a realistic global air quality dataset with:
    - City, Country, Region, Climate Zone
    - Pollutants: PM2.5, PM10, NO2, SO2, CO, O3
    - Weather: temperature, humidity, wind speed, precipitation
    - Temporal: year, month, season
    - Target: AQI value + AQI category
    """
    print("📊 Generating synthetic dataset...")

    cities = {
        "Delhi":        ("India",   "Asia",    "Tropical",     200, 180),
        "Beijing":      ("China",   "Asia",    "Continental",  160, 140),
        "London":       ("UK",      "Europe",  "Oceanic",       50,  40),
        "New York":     ("USA",     "N.America","Continental",  60,  55),
        "São Paulo":    ("Brazil",  "S.America","Tropical",    100,  85),
        "Cairo":        ("Egypt",   "Africa",  "Arid",         140, 120),
        "Sydney":       ("Australia","Oceania","Oceanic",       40,  35),
        "Moscow":       ("Russia",  "Europe",  "Continental",   80,  65),
        "Lagos":        ("Nigeria", "Africa",  "Tropical",     130, 110),
        "Tokyo":        ("Japan",   "Asia",    "Humid Subtrop", 55,  50),
        "Nairobi":      ("Kenya",   "Africa",  "Tropical",      70,  60),
        "Los Angeles":  ("USA",     "N.America","Mediterranean",75,  65),
        "Paris":        ("France",  "Europe",  "Oceanic",       55,  45),
        "Karachi":      ("Pakistan","Asia",    "Arid",         175, 155),
        "Toronto":      ("Canada",  "N.America","Continental",  45,  38),
    }

    rows = []
    for _ in range(n):
        city = np.random.choice(list(cities.keys()))
        country, region, climate, base_aqi, base_pm25 = cities[city]
        year  = np.random.randint(2015, 2024)
        month = np.random.randint(1, 13)
        season = {12:"Winter",1:"Winter",2:"Winter",
                  3:"Spring",4:"Spring",5:"Spring",
                  6:"Summer",7:"Summer",8:"Summer",
                  9:"Autumn",10:"Autumn",11:"Autumn"}[month]

        # Seasonal AQI adjustment
        seasonal_mult = {"Winter":1.25,"Spring":0.95,"Summer":0.90,"Autumn":1.10}[season]
        year_trend = 1 - (year - 2015) * 0.015  # slight improvement over years

        pm25 = max(5, np.random.normal(base_pm25 * seasonal_mult * year_trend, 20))
        pm10 = pm25 * np.random.uniform(1.3, 1.8)
        no2  = max(5, np.random.normal(pm25 * 0.5, 10))
        so2  = max(1, np.random.normal(pm25 * 0.3, 8))
        co   = max(0.1, np.random.normal(pm25 * 0.05, 0.5))
        o3   = max(10, np.random.normal(60 - pm25 * 0.1, 15))

        temp_base = {"Tropical":28,"Continental":10,"Oceanic":13,
                     "Arid":25,"Humid Subtrop":20,"Mediterranean":18}[climate]
        temperature = np.random.normal(temp_base + (month - 6) * 1.5, 5)
        humidity    = np.random.uniform(30, 90)
        wind_speed  = max(0, np.random.normal(12, 5))
        precipitation = max(0, np.random.normal(50, 30))

        # AQI formula (simplified US EPA style, weighted)
        aqi = (pm25 * 1.5 + pm10 * 0.5 + no2 * 0.8 + so2 * 0.6) / 3.4
        aqi = max(5, aqi + np.random.normal(0, 10))

        # AQI category
        if   aqi <= 50:  category = "Good"
        elif aqi <= 100: category = "Moderate"
        elif aqi <= 150: category = "Unhealthy for Sensitive"
        elif aqi <= 200: category = "Unhealthy"
        elif aqi <= 300: category = "Very Unhealthy"
        else:            category = "Hazardous"

        rows.append({
            "city": city, "country": country, "region": region,
            "climate_zone": climate, "year": year, "month": month,
            "season": season, "PM2.5": round(pm25, 2), "PM10": round(pm10, 2),
            "NO2": round(no2, 2), "SO2": round(so2, 2),
            "CO": round(co, 3), "O3": round(o3, 2),
            "temperature": round(temperature, 1), "humidity": round(humidity, 1),
            "wind_speed": round(wind_speed, 1), "precipitation": round(precipitation, 1),
            "AQI": round(aqi, 1), "AQI_category": category,
        })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(DATA_RAW, "global_air_quality.csv"), index=False)
    print(f"   ✅ Dataset saved: {n} records, {df.shape[1]} features")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 2. EXPLORATORY DATA ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

def run_eda(df):
    print("\n📈 Running EDA...")

    # ── Figure 1: AQI Distribution & Category Breakdown ──────────────────────
    fig = plt.figure(figsize=(18, 10), facecolor="#0d1117")
    fig.suptitle("🌍  Global Air Quality Intelligence Dashboard",
                 fontsize=22, fontweight="bold", color="white", y=0.98)
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    palette = {"Good":"#2ecc71","Moderate":"#f1c40f",
               "Unhealthy for Sensitive":"#e67e22",
               "Unhealthy":"#e74c3c","Very Unhealthy":"#9b59b6","Hazardous":"#6c0a0a"}

    cat_order = ["Good","Moderate","Unhealthy for Sensitive",
                 "Unhealthy","Very Unhealthy","Hazardous"]

    # AQI histogram
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor("#161b22")
    ax1.hist(df["AQI"], bins=50, color="#00d4ff", edgecolor="none", alpha=0.85)
    ax1.set_title("AQI Distribution", color="white", fontsize=13, fontweight="bold")
    ax1.set_xlabel("AQI Value", color="#8b949e"); ax1.set_ylabel("Count", color="#8b949e")
    ax1.tick_params(colors="#8b949e"); [s.set_color("#30363d") for s in ax1.spines.values()]
    ax1.axvline(df["AQI"].median(), color="#ff6b6b", linestyle="--", linewidth=1.5,
                label=f'Median: {df["AQI"].median():.0f}')
    ax1.legend(facecolor="#1c2128", labelcolor="white", fontsize=9)

    # Category donut
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor("#161b22")
    counts = df["AQI_category"].value_counts()
    counts = counts.reindex([c for c in cat_order if c in counts.index])
    colors_pie = [palette[c] for c in counts.index]
    wedges, texts, autotexts = ax2.pie(
        counts, labels=None, colors=colors_pie,
        autopct="%1.1f%%", pctdistance=0.75,
        wedgeprops=dict(width=0.55, edgecolor="#0d1117", linewidth=2))
    for at in autotexts:
        at.set_color("white"); at.set_fontsize(8)
    ax2.set_title("AQI Category Split", color="white", fontsize=13, fontweight="bold")
    ax2.legend(counts.index, loc="lower center", bbox_to_anchor=(0.5, -0.15),
               ncol=2, facecolor="#1c2128", labelcolor="white", fontsize=8)

    # Mean AQI by region
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_facecolor("#161b22")
    region_aqi = df.groupby("region")["AQI"].mean().sort_values(ascending=True)
    bars = ax3.barh(region_aqi.index, region_aqi.values, color="#00d4ff",
                    edgecolor="none", alpha=0.85)
    for bar, val in zip(bars, region_aqi.values):
        ax3.text(val + 1, bar.get_y() + bar.get_height()/2,
                 f"{val:.0f}", va="center", color="white", fontsize=9)
    ax3.set_title("Avg AQI by Region", color="white", fontsize=13, fontweight="bold")
    ax3.set_xlabel("Mean AQI", color="#8b949e")
    ax3.tick_params(colors="#8b949e"); [s.set_color("#30363d") for s in ax3.spines.values()]

    # Seasonal box plots
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.set_facecolor("#161b22")
    season_order = ["Spring","Summer","Autumn","Winter"]
    season_colors = ["#2ecc71","#f39c12","#e67e22","#3498db"]
    bp = ax4.boxplot([df[df["season"]==s]["AQI"].values for s in season_order],
                     patch_artist=True, medianprops=dict(color="white", linewidth=2))
    for patch, color in zip(bp["boxes"], season_colors):
        patch.set_facecolor(color); patch.set_alpha(0.8)
    for element in ["whiskers","caps","fliers"]:
        for item in bp[element]:
            item.set_color("#8b949e")
    ax4.set_xticklabels(season_order, color="#8b949e")
    ax4.set_title("AQI by Season", color="white", fontsize=13, fontweight="bold")
    ax4.set_ylabel("AQI", color="#8b949e")
    ax4.tick_params(colors="#8b949e"); [s.set_color("#30363d") for s in ax4.spines.values()]

    # AQI trend over years
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.set_facecolor("#161b22")
    yearly = df.groupby(["year","region"])["AQI"].mean().reset_index()
    region_colors = {"Asia":"#e74c3c","Europe":"#3498db","Africa":"#f39c12",
                     "N.America":"#2ecc71","S.America":"#9b59b6","Oceania":"#1abc9c"}
    for region, grp in yearly.groupby("region"):
        ax5.plot(grp["year"], grp["AQI"], marker="o", markersize=4,
                 color=region_colors.get(region,"#888"), linewidth=1.8, label=region)
    ax5.set_title("AQI Trend by Region (2015–2023)", color="white", fontsize=13, fontweight="bold")
    ax5.set_xlabel("Year", color="#8b949e"); ax5.set_ylabel("Avg AQI", color="#8b949e")
    ax5.tick_params(colors="#8b949e"); [s.set_color("#30363d") for s in ax5.spines.values()]
    ax5.legend(facecolor="#1c2128", labelcolor="white", fontsize=8, ncol=2)

    # Correlation heatmap
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.set_facecolor("#161b22")
    cols = ["PM2.5","PM10","NO2","SO2","CO","O3","temperature","humidity","wind_speed","AQI"]
    corr = df[cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    cmap = sns.diverging_palette(220, 10, as_cmap=True)
    sns.heatmap(corr, mask=mask, cmap=cmap, center=0, ax=ax6,
                linewidths=0.5, linecolor="#0d1117",
                cbar_kws={"shrink":0.7}, annot=False)
    ax6.set_title("Feature Correlation", color="white", fontsize=13, fontweight="bold")
    ax6.tick_params(colors="#8b949e", labelsize=7)
    ax6.set_xticklabels(ax6.get_xticklabels(), rotation=45, ha="right")

    plt.savefig(os.path.join(FIGURES, "01_eda_dashboard.png"),
                dpi=150, bbox_inches="tight", facecolor="#0d1117")
    plt.close()
    print("   ✅ EDA dashboard saved")

    # ── Figure 2: City-level AQI Comparison ──────────────────────────────────
    fig2, ax = plt.subplots(figsize=(14, 7), facecolor="#0d1117")
    ax.set_facecolor("#161b22")
    city_aqi = df.groupby("city")["AQI"].mean().sort_values(ascending=False)
    bar_colors = [palette["Hazardous"] if v > 300 else
                  palette["Very Unhealthy"] if v > 200 else
                  palette["Unhealthy"] if v > 150 else
                  palette["Unhealthy for Sensitive"] if v > 100 else
                  palette["Moderate"] if v > 50 else
                  palette["Good"] for v in city_aqi.values]
    bars = ax.bar(city_aqi.index, city_aqi.values, color=bar_colors, edgecolor="none", alpha=0.9)
    for bar, val in zip(bars, city_aqi.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
                f"{val:.0f}", ha="center", va="bottom", color="white", fontsize=9, fontweight="bold")
    ax.set_title("Average AQI by City (Color = AQI Category)",
                 color="white", fontsize=15, fontweight="bold", pad=15)
    ax.set_xlabel("City", color="#8b949e", fontsize=12)
    ax.set_ylabel("Mean AQI", color="#8b949e", fontsize=12)
    ax.tick_params(colors="#8b949e", axis="both")
    ax.set_xticklabels(city_aqi.index, rotation=40, ha="right", color="white", fontsize=9)
    [s.set_color("#30363d") for s in ax.spines.values()]
    # legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=v, label=k) for k,v in palette.items()]
    ax.legend(handles=legend_elements, facecolor="#1c2128", labelcolor="white",
              fontsize=8, title="AQI Category", title_fontsize=9, loc="upper right")
    fig2.suptitle("", fontsize=1)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES, "02_city_aqi_comparison.png"),
                dpi=150, bbox_inches="tight", facecolor="#0d1117")
    plt.close()
    print("   ✅ City comparison chart saved")


# ══════════════════════════════════════════════════════════════════════════════
# 3. FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════════════

def engineer_features(df):
    print("\n🔧 Engineering features...")
    df = df.copy()

    # Pollutant composite index
    df["pollutant_load"] = df["PM2.5"] + df["PM10"] * 0.5 + df["NO2"] * 0.8 + df["SO2"] * 0.6
    df["pm_ratio"] = df["PM2.5"] / (df["PM10"] + 1e-5)
    df["temp_humidity_index"] = df["temperature"] * df["humidity"] / 100
    df["wind_dispersion"] = df["wind_speed"] * (1 / (df["PM2.5"] + 1))
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    # Encode categoricals
    le = LabelEncoder()
    for col in ["city", "country", "region", "climate_zone", "season"]:
        df[col + "_enc"] = le.fit_transform(df[col])

    df.to_csv(os.path.join(DATA_PROC, "features_engineered.csv"), index=False)
    print(f"   ✅ Features saved: {df.shape[1]} total columns")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 4. ML MODELING
# ══════════════════════════════════════════════════════════════════════════════

FEATURES = ["PM2.5","PM10","NO2","SO2","CO","O3","temperature","humidity",
            "wind_speed","precipitation","pollutant_load","pm_ratio",
            "temp_humidity_index","wind_dispersion","month_sin","month_cos",
            "year","region_enc","climate_zone_enc","season_enc"]

def train_classifier(df):
    """Random Forest → AQI Category prediction."""
    print("\n🤖 Training AQI Category Classifier (Random Forest)...")
    X = df[FEATURES]
    y = df["AQI_category"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    clf = RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=5,
                                 n_jobs=-1, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    print("\n   Classification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    joblib.dump(clf, os.path.join(MODELS, "aqi_classifier.pkl"))

    # Confusion matrix figure
    cat_order = ["Good","Moderate","Unhealthy for Sensitive",
                 "Unhealthy","Very Unhealthy","Hazardous"]
    present = [c for c in cat_order if c in y_test.unique()]
    cm = confusion_matrix(y_test, y_pred, labels=present)

    fig, ax = plt.subplots(figsize=(10, 8), facecolor="#0d1117")
    ax.set_facecolor("#161b22")
    sns.heatmap(cm, annot=True, fmt="d", cmap="YlOrRd",
                xticklabels=present, yticklabels=present, ax=ax,
                linewidths=0.5, linecolor="#0d1117",
                cbar_kws={"shrink":0.8})
    ax.set_title("Confusion Matrix — AQI Category Classifier",
                 color="white", fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Predicted", color="#8b949e", fontsize=12)
    ax.set_ylabel("Actual", color="#8b949e", fontsize=12)
    ax.tick_params(colors="white", labelsize=9)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES, "03_confusion_matrix.png"),
                dpi=150, bbox_inches="tight", facecolor="#0d1117")
    plt.close()

    # Feature importance
    fi = pd.Series(clf.feature_importances_, index=FEATURES).sort_values(ascending=True)
    fig2, ax2 = plt.subplots(figsize=(10, 8), facecolor="#0d1117")
    ax2.set_facecolor("#161b22")
    colors_fi = ["#00d4ff" if v > fi.median() else "#3a6d8c" for v in fi.values]
    ax2.barh(fi.index, fi.values, color=colors_fi, edgecolor="none")
    ax2.set_title("Feature Importance — Random Forest Classifier",
                  color="white", fontsize=14, fontweight="bold", pad=15)
    ax2.set_xlabel("Importance Score", color="#8b949e")
    ax2.tick_params(colors="#8b949e", labelsize=9)
    [s.set_color("#30363d") for s in ax2.spines.values()]
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES, "04_feature_importance.png"),
                dpi=150, bbox_inches="tight", facecolor="#0d1117")
    plt.close()

    print("   ✅ Classifier trained & saved")
    return clf


def train_regressor(df):
    """Gradient Boosting → AQI Value regression."""
    print("\n📉 Training AQI Value Regressor (Gradient Boosting)...")
    X = df[FEATURES]
    y = df["AQI"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    reg = GradientBoostingRegressor(n_estimators=200, learning_rate=0.08,
                                    max_depth=5, subsample=0.85, random_state=42)
    reg.fit(X_train, y_train)
    y_pred = reg.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    print(f"   MAE: {mae:.2f}  |  RMSE: {rmse:.2f}  |  R²: {r2:.4f}")

    joblib.dump(reg, os.path.join(MODELS, "aqi_regressor.pkl"))

    # Actual vs Predicted
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), facecolor="#0d1117")
    for ax in axes: ax.set_facecolor("#161b22")

    # Scatter
    axes[0].scatter(y_test, y_pred, alpha=0.4, s=12, color="#00d4ff", edgecolors="none")
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    axes[0].plot(lims, lims, "r--", linewidth=1.5, label="Perfect prediction")
    axes[0].set_title("Actual vs Predicted AQI", color="white", fontsize=14, fontweight="bold")
    axes[0].set_xlabel("Actual AQI", color="#8b949e"); axes[0].set_ylabel("Predicted AQI", color="#8b949e")
    axes[0].tick_params(colors="#8b949e")
    [s.set_color("#30363d") for s in axes[0].spines.values()]
    axes[0].legend(facecolor="#1c2128", labelcolor="white")
    axes[0].text(0.05, 0.92, f"R² = {r2:.3f}\nMAE = {mae:.1f}\nRMSE = {rmse:.1f}",
                 transform=axes[0].transAxes, color="white", fontsize=11,
                 bbox=dict(facecolor="#1c2128", edgecolor="#30363d", alpha=0.9, boxstyle="round,pad=0.5"))

    # Residuals
    residuals = y_test - y_pred
    axes[1].hist(residuals, bins=50, color="#00d4ff", edgecolor="none", alpha=0.8)
    axes[1].axvline(0, color="#ff6b6b", linestyle="--", linewidth=2)
    axes[1].set_title("Residuals Distribution", color="white", fontsize=14, fontweight="bold")
    axes[1].set_xlabel("Residual (Actual − Predicted)", color="#8b949e")
    axes[1].set_ylabel("Frequency", color="#8b949e")
    axes[1].tick_params(colors="#8b949e")
    [s.set_color("#30363d") for s in axes[1].spines.values()]

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES, "05_regression_results.png"),
                dpi=150, bbox_inches="tight", facecolor="#0d1117")
    plt.close()

    print("   ✅ Regressor trained & saved")
    return reg, {"MAE": round(mae,2), "RMSE": round(rmse,2), "R2": round(r2,4)}


# ══════════════════════════════════════════════════════════════════════════════
# 5. MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("  🌍 Climate & Air Quality Intelligence System")
    print("=" * 60)

    df_raw = generate_dataset(n=5000)
    run_eda(df_raw)
    df_feat = engineer_features(df_raw)
    clf = train_classifier(df_feat)
    reg, metrics = train_regressor(df_feat)

    print("\n" + "=" * 60)
    print("  ✅ Pipeline complete!")
    print(f"  📁 Figures   → reports/figures/")
    print(f"  📁 Models    → models/")
    print(f"  📁 Data      → data/")
    print(f"  📊 Regressor R²: {metrics['R2']}  |  MAE: {metrics['MAE']}")
    print("=" * 60)
