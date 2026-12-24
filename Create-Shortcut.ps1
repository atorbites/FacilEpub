# FacilEpub Desktop Shortcut Creator
# Crea un acceso directo en el escritorio de forma segura

Write-Host "================================" -ForegroundColor Cyan
Write-Host "FacilEpub - Creador de Acceso Directo" -ForegroundColor Cyan
Write-Host "================================" -ForegroundColor Cyan
Write-Host ""

# Obtener la ruta del proyecto
$projectPath = $PSScriptRoot
$desktopPath = [Environment]::GetFolderPath("Desktop")
$shortcutPath = Join-Path $desktopPath "FacilEpub.lnk"
$batFile = Join-Path $projectPath "run_facilepub.bat"

Write-Host "📁 Ruta del proyecto: $projectPath" -ForegroundColor White
Write-Host "📁 Escritorio: $desktopPath" -ForegroundColor White
Write-Host ""

# Verificar que el archivo batch existe
if (-not (Test-Path $batFile)) {
    Write-Host "⚠️  No se encontró run_facilepub.bat" -ForegroundColor Red
    Write-Host "Creando archivo batch..." -ForegroundColor Yellow
    $batchContent = @"
@echo off
REM FacilEpub Launcher
cd /d "%~dp0"
call venv\Scripts\activate.bat
python -m src.main --gui
pause
"@
    Set-Content -Path $batFile -Value $batchContent
    Write-Host "✅ Archivo batch creado" -ForegroundColor Green
}

# Crear el shortcut
try {
    $WshShell = New-Object -ComObject WScript.Shell
    $Shortcut = $WshShell.CreateShortcut($shortcutPath)
    # Lanzar a través de cmd.exe (binario firmado por Microsoft): así Windows no
    # muestra la advertencia de "editor desconocido" por ejecutar el .bat.
    $Shortcut.TargetPath = "$env:ComSpec"
    $Shortcut.Arguments = "/c `"`"$batFile`"`""
    $Shortcut.WorkingDirectory = $projectPath
    $Shortcut.Description = "FacilEpub - Traductor de EPUB/PDF a Español"
    $pythonExe = Join-Path $projectPath "venv\Scripts\python.exe"
    if (Test-Path $pythonExe) { $Shortcut.IconLocation = "$pythonExe,0" }
    $Shortcut.Save()
    
    Write-Host "✅ ¡Acceso directo creado exitosamente!" -ForegroundColor Green
    Write-Host ""
    Write-Host "📍 Ubicación: $shortcutPath" -ForegroundColor Green
    Write-Host ""
    Write-Host "🚀 Ahora puedes:" -ForegroundColor Cyan
    Write-Host "   1. Ir a tu escritorio" -ForegroundColor White
    Write-Host "   2. Hacer doble clic en 'FacilEpub'" -ForegroundColor White
    Write-Host "   3. ¡La aplicación se abrirá!" -ForegroundColor White
    Write-Host ""
    
    # Abrir el escritorio para mostrar el shortcut
    Write-Host "Abriendo escritorio..." -ForegroundColor Yellow
    Start-Process "explorer.exe" $desktopPath
    
} catch {
    Write-Host "❌ Error al crear el acceso directo:" -ForegroundColor Red
    Write-Host $_.Exception.Message -ForegroundColor Red
    Write-Host ""
    Write-Host "💡 Intenta manualmente:" -ForegroundColor Yellow
    Write-Host "   1. Clic derecho en run_facilepub.bat" -ForegroundColor White
    Write-Host "   2. Enviar a > Escritorio (crear acceso directo)" -ForegroundColor White
}

Write-Host ""
Write-Host "Presiona cualquier tecla para continuar..." -ForegroundColor Gray
$null = $Host.UI.RawUI.ReadKey("NoEcho,IncludeKeyDown")
