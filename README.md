# FacilEpub
Un gestor de Traducción de Epub o PDF/Epub

---

## 🚀 Inicio Rápido

### Opción 1: Acceso Directo en el Escritorio (Recomendado) ⭐

**Primera vez solamente:**
1. Abre **PowerShell** en la carpeta del proyecto
2. Ejecuta: `.\create_shortcut.bat`
3. ¡Se creará un acceso directo **FacilEpub** en tu escritorio!

**Luego:**
- Simplemente haz **doble clic** en el icono en tu escritorio

### Opción 2: Script de Ejecución

Haz doble clic en **`run_facilepub.bat`** en la carpeta del proyecto

### Opción 3: Terminal (Avanzado)

```powershell
.\venv\Scripts\Activate.ps1
python -m src.main --gui
```

---

## 💾 Instalación Completa

```powershell
# 1. Navegar a la carpeta
cd FacilEpub

# 2. Crear entorno virtual
python -m venv venv

# 3. Activar entorno
.\venv\Scripts\Activate.ps1

# 4. Instalar dependencias
pip install -r requirements.txt
```

---

## 🎯 Características

- ✅ Traductor EPUB/PDF a Español
- ✅ Interfaz gráfica moderna (PySide6)
- ✅ Soporte **Ollama** (traducción local sin internet)
- ✅ Google Translate como fallback
- ✅ Detección automática de idioma
- ✅ Contador de caracteres
- ✅ CLI opcional para scripting

---

## 🌍 Idiomas Soportados

- English (EN) → Español ✅
- 日本語 (JA) → Español ✅
- 中文 (ZH) → Español ✅
- Y más...

---

## ⚙️ Modelos de Traducción

### Google Translate (Por defecto)
- Rápido, sin configuración
- Usa el endpoint JSON público de Google (`translate_a/single`), no requiere API key
- Límite aproximado: 5 peticiones/segundo y ~200k/día **por IP**
- Si Google responde `429`/captcha (`google.com/sorry`), el bloqueo es de la IP
  (no de tu cuenta): espera unos minutos, baja el delay, o usa Ollama/LibreTranslate

### Ollama (Local - Recomendado para mejor calidad)

1. Descarga: https://ollama.ai
2. Ejecuta: `ollama serve`
3. Descarga modelo: `ollama pull neural-chat`
4. En FacilEpub: Selecciona "Ollama"

👉 **Ver guía completa:** `OLLAMA_GUIDE.md`

---

## 📝 Uso

### GUI (Interfaz Gráfica)
```powershell
python -m src.main --gui
```

### CLI (Línea de Comandos)
```powershell
# Traducir EPUB
python -m src.main "mi_libro.epub"

# Traducir PDF
python -m src.main "documento.pdf"
```

---

## 📁 Estructura del Proyecto

```
FacilEpub/
├── src/
│   ├── main.py              # Punto de entrada
│   ├── gui_pyside.py        # Interface gráfica
│   ├── translator.py        # Motor de traducción
│   ├── ollama_translator.py # Soporte Ollama
│   ├── epub_handler.py      # Procesador EPUB
│   └── pdf_handler.py       # Procesador PDF
├── venv/                    # Entorno virtual Python
├── run_facilepub.bat        # Ejecutor rápido
├── create_shortcut.bat      # Crear shortcut
├── requirements.txt         # Dependencias
├── OLLAMA_GUIDE.md         # Guía Ollama
└── README.md               # Este archivo
```

---

## 🆘 Solución de Problemas

### "Module not found" / Módulo no encontrado
```powershell
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### PySide6 no funciona
```powershell
pip install PySide6 --upgrade
```

### Ollama no aparece en opciones
- Asegúrate de ejecutar `ollama serve` en otra terminal
- Google Translate se usa automáticamente como fallback

### Google: "You made too many requests" / 429 / captcha
Ese mensaje lo devuelve Google **por IP**, aunque no hayas usado el traductor.
Suele pasar en redes compartidas (CGNAT), VPN o si otra aplicación usó la misma IP.
1. Espera unos minutos y vuelve a intentar
2. Baja la velocidad (delay) o usa 1 hilo en Ajustes
3. Si sigue igual, usa **Ollama** (local) o **LibreTranslate**
4. Cambiar de red (datos móviles/VPN apagada) cambia la IP y suele resolverlo

### El programa se cierra al pulsar "Add Files" / "Seleccionar archivo"
Es un fallo del **diálogo nativo de Windows** con PySide6 6.10 en Windows 11:
el proceso muere en `ucrtbase.dll` (código `0xc0000409`) al abrir el explorador.
FacilEpub ya usa el diálogo propio de Qt, que no pasa por el shell de Windows.
Si reaparece tras actualizar dependencias: `pip install "PySide6<6.11"`.

### Aviso "No se pudo comprobar el editor" al abrir run_facilepub.bat
Es el aviso estándar de Windows para un `.bat` sin firma digital (marca de
Internet). No indica virus ni que el código haya cambiado. Pulsa **Ejecutar**
una vez. Para no verlo más, abre el acceso directo **FacilEpub** (ahora se
lanza a través de `cmd.exe`) o ejecuta `python -m src.main --gui`.

### La GUI no abre
1. Abre PowerShell
2. Ejecuta: `.\venv\Scripts\Activate.ps1`
3. Luego: `python -m src.main --gui`
4. Revisa los mensajes de error

---

## 📌 Tips Útiles

- **Primer uso:** Usa Google Translate para probar
- **Mejor calidad:** Prueba Ollama con `neural-chat`
- **Documentos largos:** Ollama + Mistral da mejores resultados que Google
- **Sin Internet:** Ollama funciona completamente local

---

## 🔧 Desarrollo

```powershell
# Ejecutar tests
python -m pytest

# Compilar interfaz
python -m py_compile src/*.py
```

---

Hecho con ❤️ para traducir documentos sin límites

