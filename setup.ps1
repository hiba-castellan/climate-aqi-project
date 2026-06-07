# ============================================================
# 🌍 Climate AQI Project — Windows Setup Script (PowerShell)
# ============================================================

Write-Host "============================================" -ForegroundColor Cyan
Write-Host "  Climate & Air Quality Intelligence System" -ForegroundColor Cyan
Write-Host "  Setup Script for Windows (PowerShell)" -ForegroundColor Cyan
Write-Host "============================================" -ForegroundColor Cyan

# Step 1: Create virtual environment
Write-Host "`n[1/4] Creating virtual environment..." -ForegroundColor Yellow
python -m venv venv
if ($LASTEXITCODE -ne 0) { Write-Error "Python not found. Install from https://python.org"; exit 1 }

# Step 2: Activate virtual environment
Write-Host "[2/4] Activating virtual environment..." -ForegroundColor Yellow
.\venv\Scripts\Activate.ps1

# Step 3: Install dependencies
Write-Host "[3/4] Installing dependencies..." -ForegroundColor Yellow
pip install --upgrade pip -q
pip install -r requirements.txt -q

# Step 4: Run the pipeline
Write-Host "[4/4] Running analysis pipeline..." -ForegroundColor Yellow
python src/analysis.py

Write-Host "`n✅ Setup complete!" -ForegroundColor Green
Write-Host "   Run notebook: jupyter notebook notebooks/01_full_analysis.ipynb" -ForegroundColor Green
Write-Host "   Figures saved to: reports/figures/" -ForegroundColor Green
