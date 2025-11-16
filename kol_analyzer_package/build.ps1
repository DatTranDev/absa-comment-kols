# Build script for Windows
# Build KOL Analyzer package

Write-Host "🔨 Building KOL Analyzer package..." -ForegroundColor Cyan

# Check if model files exist
if (-not (Test-Path "kol_analyzer\kol_data\kols.json")) {
    Write-Host "❌ Error: kols.json not found!" -ForegroundColor Red
    Write-Host "Please copy kol_detect\kols.json to kol_analyzer\kol_data\"
    exit 1
}

if (-not (Test-Path "kol_analyzer\aspect_model\best_model.pt")) {
    Write-Host "❌ Error: best_model.pt not found!" -ForegroundColor Red
    Write-Host "Please copy model_aspect\best_model.pt to kol_analyzer\aspect_model\"
    exit 1
}

if (-not (Test-Path "kol_analyzer\aspect_model\config.json")) {
    Write-Host "❌ Error: config.json not found!" -ForegroundColor Red
    Write-Host "Please copy model_aspect\config.json to kol_analyzer\aspect_model\"
    exit 1
}

# Clean previous builds
Write-Host "🧹 Cleaning previous builds..." -ForegroundColor Yellow
if (Test-Path "build") { Remove-Item -Recurse -Force "build" }
if (Test-Path "dist") { Remove-Item -Recurse -Force "dist" }
if (Test-Path "*.egg-info") { Remove-Item -Recurse -Force "*.egg-info" }

# Install build dependencies
Write-Host "📦 Installing build dependencies..." -ForegroundColor Yellow
pip install build wheel

# Build package
Write-Host "🏗️  Building package..." -ForegroundColor Yellow
python -m build

# Check build
if (Test-Path "dist\kol_analyzer-1.0.0-py3-none-any.whl") {
    Write-Host ""
    Write-Host "✅ Package built successfully!" -ForegroundColor Green
    Write-Host ""
    Write-Host "📦 Package location:"
    Write-Host "   dist\kol_analyzer-1.0.0-py3-none-any.whl"
    Write-Host ""
    Write-Host "📊 Package size:"
    Get-Item "dist\kol_analyzer-1.0.0-py3-none-any.whl" | Select-Object Name, @{Name="Size(MB)";Expression={[math]::Round($_.Length/1MB, 2)}}
    Write-Host ""
    Write-Host "🚀 To install:"
    Write-Host "   pip install dist\kol_analyzer-1.0.0-py3-none-any.whl"
    Write-Host "   python -m spacy download en_core_web_trf"
} else {
    Write-Host "❌ Build failed!" -ForegroundColor Red
    exit 1
}
