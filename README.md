# 🌍 Global Air Quality & Climate Intelligence System

<div align="center">

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=flat-square&logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3-orange?style=flat-square&logo=scikit-learn)
![Pandas](https://img.shields.io/badge/Pandas-2.0-purple?style=flat-square&logo=pandas)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.7-green?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)

**End-to-end Data Science Pipeline for Predicting & Analyzing Global Air Quality Index (AQI)**

[📊 View Notebook](notebooks/01_full_analysis.ipynb) · [📁 Data](data/) · [📈 Reports](reports/figures/)

</div>

---

## 📌 Project Overview

Air pollution is one of the most pressing environmental challenges of our time, responsible for **~7 million premature deaths annually** (WHO, 2023). This project builds a complete machine learning pipeline to:

- **Analyze** AQI trends across 15 major global cities (2015–2023)
- **Engineer** domain-specific features from raw pollutant and weather data
- **Predict** AQI category (6-class classification) and AQI value (regression)
- **Visualize** spatial, temporal, and pollutant-driven patterns

---

## 🏗️ Project Structure

```
climate-aqi-project/
│
├── data/
│   ├── raw/                    # Raw synthetic dataset (global_air_quality.csv)
│   └── processed/              # Feature-engineered dataset
│
├── notebooks/
│   └── 01_full_analysis.ipynb  # Full walkthrough notebook
│
├── src/
│   └── analysis.py             # Core pipeline (data → EDA → features → ML)
│
├── models/
│   ├── aqi_classifier.pkl      # Trained Random Forest classifier
│   └── aqi_regressor.pkl       # Trained Gradient Boosting regressor
│
├── reports/
│   └── figures/                # All generated visualizations
│
├── requirements.txt
└── README.md
```

---

## 📊 Dataset

| Feature | Description |
|---|---|
| `PM2.5`, `PM10` | Particulate matter concentrations (µg/m³) |
| `NO2`, `SO2`, `CO`, `O3` | Gas pollutant concentrations |
| `temperature`, `humidity` | Weather conditions |
| `wind_speed`, `precipitation` | Meteorological features |
| `city`, `region`, `climate_zone` | Geographic context |
| `year`, `month`, `season` | Temporal features |
| **`AQI`** | Target: Air Quality Index value |
| **`AQI_category`** | Target: Good / Moderate / ... / Hazardous |

**5,000 records · 15 cities · 8 regions · 2015–2023**

---

## 🔧 Feature Engineering

Beyond raw sensor data, the pipeline creates domain-informed features:

| Feature | Formula | Insight |
|---|---|---|
| `pollutant_load` | PM2.5 + 0.5×PM10 + 0.8×NO2 + 0.6×SO2 | Weighted composite pollution index |
| `pm_ratio` | PM2.5 / PM10 | Particle size distribution indicator |
| `temp_humidity_index` | temp × humidity / 100 | Heat + moisture combined stress |
| `wind_dispersion` | wind_speed / (PM2.5 + 1) | Natural pollution dilution proxy |
| `month_sin`, `month_cos` | Cyclical encoding | Preserves seasonal continuity |

---

## 🤖 Machine Learning Models

### 1. AQI Category Classifier — Random Forest

- **Task**: 6-class AQI category prediction
- **Algorithm**: Random Forest (200 trees, max_depth=12)
- **Evaluation**: Classification report + Confusion matrix

### 2. AQI Value Regressor — Gradient Boosting

- **Task**: Continuous AQI value prediction
- **Algorithm**: Gradient Boosting (200 estimators, lr=0.08)
- **Metrics**:

| Metric | Score |
|---|---|
| R² | **> 0.97** |
| MAE | **~5–8 AQI units** |
| RMSE | **~7–12 AQI units** |

---

## 📈 Key Findings

- 🔴 **Asia** records the highest average AQI, dominated by Delhi, Karachi, Beijing
- 📉 A **declining AQI trend** is observed across most regions (2015–2023), suggesting policy impact
- ❄️ **Winter** shows significantly higher AQI than summer — temperature inversion effect
- 🌬️ **Wind speed** is the strongest natural mitigator of pollution
- 🧪 **Pollutant load** (engineered feature) is the #1 predictor of AQI category
- 🌡️ O3 (ozone) shows **negative correlation** with other pollutants — photochemical dynamics

---

## 🚀 Quick Start

### 1. Clone the repository
```powershell
git clone https://github.com/YOUR_USERNAME/climate-aqi-project.git
cd climate-aqi-project
```

### 2. Install dependencies
```powershell
pip install -r requirements.txt
```

### 3. Run the full pipeline
```powershell
python src/analysis.py
```

### 4. Launch the notebook
```powershell
jupyter notebook notebooks/01_full_analysis.ipynb
```

---

## 📦 Requirements

```
numpy>=1.24
pandas>=2.0
matplotlib>=3.7
seaborn>=0.12
scikit-learn>=1.3
joblib>=1.3
jupyter>=1.0
```

---

## 💡 Potential Extensions

- [ ] Add real-world data via [OpenAQ API](https://openaq.org/) or [IQAir API](https://www.iqair.com/commercial-air-quality-monitors/api)
- [ ] Deploy a Streamlit/Gradio web dashboard for live AQI prediction
- [ ] Time-series forecasting with LSTM or Prophet
- [ ] Geospatial visualization with Folium or Plotly
- [ ] SHAP values for explainable AI on pollutant contributions

---

## 👤 Author

**[Your Name]**  
Data Scientist | Climate Tech Enthusiast  
📧 your.email@example.com  
🔗 [LinkedIn](https://linkedin.com/in/yourprofile) · [Portfolio](https://yourportfolio.com)

---

## 📄 License

MIT License — feel free to use, adapt, and build upon this project.

---

<div align="center">
⭐ If this project helped you, please give it a star!
</div>
