# ⚡ Guía de Acceso Directo para FacilEpub

## Opción 1: Automático (Recomendado)

### Windows PowerShell / CMD

1. Abre **PowerShell** o **CMD** como administrador
2. Navega a la carpeta del proyecto:
   ```powershell
   cd C:\Users\tuusuario\FacilEpub
   ```
3. Ejecuta:
   ```powershell
   .\create_shortcut.bat
   ```
4. ¡Verás un mensaje diciendo que el acceso directo se creó en el escritorio!

---

## Opción 2: Manual (Si el automático no funciona)

### Crear un acceso directo manualmente en Windows:

#### Método A: Desde el Explorador de Archivos

1. **Crear archivo batch simple:**
   - Clic derecho en la carpeta del proyecto
   - Nuevo → Documento de texto
   - Pega esto:
     ```batch
     @echo off
     cd /d "%~dp0"
     call venv\Scripts\activate.bat
     python -m src.main --gui
     pause
     ```
   - Guarda como `run_facilepub.bat` (cambiar tipo de archivo a "Todos")
   
2. **Crear el shortcut:**
   - Clic derecho en `run_facilepub.bat`
   - Enviar a → Escritorio (crear acceso directo)
   - ¡Listo!

#### Método B: Usando VBScript

1. Crea un archivo llamado `create_shortcut.vbs` con esto:
   ```vbscript
   Set oWS = WScript.CreateObject("WScript.Shell")
   sLinkFile = oWS.SpecialFolders("Desktop") & "\FacilEpub.lnk"
   Set oLink = oWS.CreateShortcut(sLinkFile)
   oLink.TargetPath = "C:\Users\tuusuario\FacilEpub\run_facilepub.bat"
   oLink.WorkingDirectory = "C:\Users\tuusuario\FacilEpub"
   oLink.Description = "Traductor FacilEpub"
   oLink.Save
   MsgBox "¡Acceso directo creado!", 0, "FacilEpub"
   ```

2. Reemplaza `tuusuario` con tu nombre de usuario de Windows
3. Haz doble clic en el archivo `.vbs`

#### Método C: Más Simple - Cmd Directo

```powershell
# En PowerShell, desde la carpeta del proyecto:
$ErrorActionPreference = "Continue"
$WshShell = New-Object -ComObject WScript.Shell
$Shortcut = $WshShell.CreateShortcut("$env:USERPROFILE\Desktop\FacilEpub.lnk")
$Shortcut.TargetPath = "$PSScriptRoot\run_facilepub.bat"
$Shortcut.WorkingDirectory = "$PSScriptRoot"
$Shortcut.Description = "Traductor EPUB/PDF a Español"
$Shortcut.Save()
Write-Host "Acceso directo creado en el escritorio" -ForegroundColor Green
```

---

## Opción 3: Usar Directamente el Script

Si no quieres crear acceso directo, simplemente:
1. Haz doble clic en `run_facilepub.bat` cada vez que quieras ejecutar FacilEpub

---

## ¿Necesito Compilar a .EXE?

**Respuesta: No es necesario**, pero es posible:

### Sin Compilar ✅
- Más fácil actualizar
- Más ligero de descargar
- Solo necesitas Python y el batch

### Con Compilar (PyInstaller) ❌ (Opcional)
```powershell
pip install pyinstaller
pyinstaller --onefile --windowed src\main.py
```
- Crea un `.exe` pero es más voluminoso (~100MB+)
- Más difícil de actualizar

**Recomendación:** Quédate con el método de shortcuts, es más práctico.

---

## 🎨 Personalizar el Icono (Opcional)

1. Descarga una imagen PNG/ICO para usar como icono
2. Clic derecho en el shortcut → Propiedades
3. Cambiar icono → Selecciona tu icono personalizado
4. ¡Listo!

---

## ✅ Verificación

Después de crear el acceso directo:
1. Haz doble clic en **FacilEpub** en tu escritorio
2. Debería abrirse la ventana principal
3. ¡Listo para usar!

---

¿No te funciona? 
- Asegúrate de tener Python en tu PATH
- O ejecuta `.\venv\Scripts\Activate.ps1` en PowerShell primero
- O contacta con el desarrollador
