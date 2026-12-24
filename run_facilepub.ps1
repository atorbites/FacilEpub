# FacilEpub Launcher (PowerShell version)
# Ejecuta FacilEpub desde PowerShell de manera simple

param(
    [switch]$NoGui = $false  # Si pasas -NoGui, ejecuta CLI
)

# Obtener directorio actual
$projectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectDir

# Activar entorno virtual
& ".\venv\Scripts\Activate.ps1"

# Ejecutar
if ($NoGui) {
    Write-Host "Modo CLI" -ForegroundColor Green
    python -m src.main
} else {
    Write-Host "Abriendo FacilEpub..." -ForegroundColor Green
    python -m src.main --gui
}
