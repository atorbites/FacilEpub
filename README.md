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

> Requiere **Python 3.12** (probado con 3.12.10 en Windows 11). Las versiones de las
> dependencias están fijadas en `requirements.txt`; para reproducir el entorno exacto
> del autor puedes usar `pip install -r requirements.lock`.

---

## 🎯 Características

- ✅ Traductor EPUB/PDF a Español
- ✅ Interfaz gráfica moderna (PySide6)
- ✅ Soporte **Ollama** (traducción local sin internet)
- ✅ Proveedores de IA por API (DeepSeek, Gemini, Alibaba Cloud/Qwen) con claves cifradas
- ✅ **Modo novela ligera**: presets 100% Google / híbridos / 100% IA, funciones por capa, fallback y estimador/presupuesto
- ✅ Google Translate como alternativa en la nube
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
- Las peticiones se agrupan por lotes de hasta ~4.500 caracteres (varios párrafos por petición)
- Cortacircuitos: si Google encadena errores `429`/5xx, la traducción se detiene con un aviso claro en lugar de reintentar párrafo a párrafo
- Si Google responde `429`/captcha (`google.com/sorry`), el bloqueo es de la IP
  (no de tu cuenta): espera unos minutos, baja el delay, o usa Ollama/LibreTranslate

### Ollama (Local - Recomendado para mejor calidad)

1. Descarga: https://ollama.com/download
2. Ejecuta: `ollama serve`
3. Descarga modelo: `ollama pull qwen2.5:7b` (opcionalmente `qwen2.5:14b`)
4. En FacilEpub: Selecciona "Ollama" (se comprueba su estado al seleccionarlo; ya no bloquea el arranque)

👉 **Ver guía completa:** `OLLAMA_GUIDE.md`

### Proveedores de IA por API (DeepSeek, Gemini, Alibaba Cloud)

La base del modo novela ligera incluye gestión de API keys desde la interfaz:

- En la ventana principal, botón **Proveedores de IA…**.
- Permite guardar, probar y eliminar claves de **DeepSeek**, **Gemini** y **Alibaba Cloud (Qwen)**.
- Importación desde archivo: texto para DeepSeek/Gemini y CSV exportado por Alibaba (`apiKey` + `openAiCompatible`) para Alibaba. La importación y el cifrado se ejecutan en segundo plano para que la ventana no se congele; mientras se guarda una clave, el diálogo muestra «Guardando…» y no se puede cerrar hasta que termine.
- Si el guardado tarda o falla, se registra un diagnóstico local **sin claves** en `.facilepub_provider.log` (en la carpeta de datos elegida).
- **Carpeta de datos:** FacilEpub intenta escribir en la carpeta del perfil del usuario y, si Windows la bloquea, prueba `%LOCALAPPDATA%\FacilEpub`, `%APPDATA%\FacilEpub` y, como último recurso, la carpeta oculta `.facilepub-data` junto al proyecto. Usa la primera carpeta donde pueda escribir y guarda allí `.facilepub_config.json`, `.facilepub_secrets.dat` y `.facilepub_provider.log`; si usa una carpeta alternativa, lo muestra en el registro.
- Las claves se cifran con **DPAPI de Windows** y se guardan aparte (`.facilepub_secrets.dat`). No se escriben en `.facilepub_config.json`, en logs ni en informes; solo se muestra el final de la clave guardada.
- Alibaba requiere la **Base URL** del workspace (`https://ws-.../compatible-mode/v1`); el CSV la incluye.
- Modelos en el catálogo inicial: `deepseek-flash`, `deepseek-v4-pro`, Gemini 2.5/3.1/3.5 Flash-Lite, Gemini 3.8 Flash, `qwen4-35b-a3b`, `qwen3.8-flash` y `qwen3.7-flash-2026-07-15`.

> El Hito 1 deja lista esta base de claves/proveedores. El Hito 2 añade el modo novela ligera (ver abajo).

### Modo novela ligera (Hitos 2 y 4)

Con uno o más EPUB en la lista, el botón **Modo novela ligera…** abre la configuración:

- **Presets aprobados**: 100% Google, Híbrido económico/equilibrado/calidad, 100% IA económico/equilibrado/calidad y **Personalizado**. Los presets que requieren IA se deshabilitan si no hay proveedor usable; 100% Google siempre está disponible.
- **Proveedor preferido** (Alibaba, DeepSeek o Gemini; solo los usables) y **tabla por función** (análisis, clasificación, voz, narración, revisión de nombres, QA, metadatos e índice, contexto): método, modelo y fallback por función. Editar una función pasa a Personalizado.
- **Estimador** de costo total y desglose por función. **Presupuesto máximo** en USD (1.00 por defecto; también «Sin límite»). El gasto real de IA se calcula con el `usage` devuelto por la API y se controla durante la ejecución; si se supera el presupuesto, el archivo no se guarda.
- El preset **100% IA** no usa Google en ningún caso. En híbridos, la voz puede caer a Google solo si su fallback es «Usar Google»; el fallback es personalizable por función. La opción **«Sin respaldo (continuar degradado)»** no sustituye la IA por otro proveedor: si falla una función auxiliar (análisis, clasificación, contexto, revisión, QA o metadatos), se registra una advertencia y el EPUB se marca como parcial/degradado. Si fallan segmentos de traducción sin fallback, quedan sin traducir; con menos del 50 % de fallos se guarda una salida parcial y con 50 % o más no se guarda. Los fallbacks configurados (Google, reglas o conservar) se aplican cuando corresponde.
- **Columna «Respaldo»**: se aplica solo si una función usa IA y falla después de agotar los reintentos. «Sin respaldo (continuar degradado)» no sustituye la IA: para análisis y contexto es la única opción; para voz/narración deja esos segmentos sin traducir (y el resultado puede quedar parcial). «Usar Google» (voz, narración y metadatos) pasa lo fallido a Google, gratuito; «Usar reglas» (clasificación, revisión de nombres y QA) usa las reglas locales de clasificación/glosario/QA; «Conservar original» (metadatos) mantiene título e índice originales. Los presets 100% IA exigen respaldo «Sin respaldo»; para usar Google o reglas hay que elegir un preset híbrido o Personalizado.
- Se ejecutan análisis de personajes/glosario, clasificación, traducción por métodos, revisión de nombres, QA, traducción de título/índice y contexto entre capítulos. El informe de uso real por función aparece en el panel de log.
- **Reintentos y respuesta parcial**: cada llamada de traducción IA se reintenta hasta 2 veces (3 intentos por segmento) ante JSON incompleto/inválido, ids omitidos o no enviados, valores inválidos, timeout, 429/5xx y el HTTP 400 de Alibaba cuando el modelo aborta la generación del JSON. Si la respuesta llega incompleta, se **aceptan las traducciones válidas** y el siguiente intento pide **solo lo que falta**; si un lote falla o queda incompleto, los reintentos se hacen con **lotes más pequeños** (divididos por la mitad) para no repetir el mismo lote grande. En la revisión de nombres y el QA también se ignoran las entradas inválidas (por ejemplo un `null`) sin tirar el lote entero. Los errores de configuración, 401/403 y la cancelación no se reintentan. **Cada intento consume tokens y cuenta para el presupuesto**; agotados los intentos se aplica el respaldo configurado. El estimador no incluye posibles reintentos.
- **Checkpoint de traducción**: el progreso (traducciones, análisis, clasificación, contexto, revisión, QA y metadatos) se guarda en la carpeta de datos (`checkpoints/`) tras cada fase y cada lote de traducción. Si se repite la misma novela con la misma configuración, se reutilizan los lotes ya completados y se omiten las llamadas ya pagadas; si todo estaba hecho, solo se reintenta el guardado. El checkpoint se elimina al guardar el EPUB con éxito y sin lotes de traducción pendientes; si quedan lotes sin traducir, se conserva para poder reintentarlos. Si cambia el archivo o la configuración, una ejecución normal inicia de cero; el reintento selectivo (ver abajo) puede usar el checkpoint aunque se cambie de configuración.
- **Control de fallos**: al terminar con lotes de voz o narración sin traducir, se muestra un diálogo con cada fallo: función, ids afectados, motivo legible (faltan ids, ids no enviados, clave o tipo inválido, traducción vacía, JSON inválido, HTTP 400 del proveedor, timeout, autenticación, etc.), intentos y si es reintentable. Opciones: **Reintentar con la misma configuración**, **Reintentar con otra configuración…** (cambiar modelo, proveedor o respaldo en el diálogo) y **Usar Google para los fallidos** (solo los segmentos pendientes, gratuito). El reintento usa el checkpoint y **solo envía los segmentos sin traducir**; conserva análisis, clasificación, contexto, revisión de nombres, QA y metadatos ya completados (los segmentos nuevos no se vuelven a revisar con IA de nombres/QA). El botón **Reintentar fallidos** de la ventana principal queda disponible mientras exista un checkpoint reintentable. Los fallos de funciones auxiliares (QA, clasificación, etc.) se muestran como informativos (no bloquean el texto) y ya constan como advertencias. Si se cierra el diálogo se conserva el EPUB parcial.
- **Bloque japonés (Hito 4)**: las lecturas furigana (`ruby`/`rt`) se excluyen del texto que se envía a traducir y se eliminan de la salida (el texto base se conserva; es la única excepción deliberada a «no perder texto»). Las imágenes inline y gaiji (`img`, `svg`, `math`, `audio`, `video`) se representan con marcadores `[[[IMG:1]]]`, `[[[IMG:2]]]`… en su posición exacta y se restauran en el XHTML final. Si la traducción de IA o Google no conserva los marcadores (falta, sobra, se repite o cambia el orden) o deja solo marcadores sin texto, el segmento no se aplica y se reintenta o se deja sin traducir con aviso: nunca se pierde una imagen ni texto. La revisión de nombres y el QA tampoco pueden alterar los marcadores. Los estilos y las ilustraciones se conservan (incluido el `<head>` y los CSS enlazados de cada página, que antes se perdían al regenerar el XHTML). La escritura vertical se neutraliza a horizontal en el CSS y en las páginas con texto; las páginas solo-imagen no se tocan; el sentido de avance `rtl` pasa a `ltr`. El título y el índice se traducen, el idioma pasa a `es` en el OPF y en las páginas con texto, y autor, editorial y demás metadatos se conservan. Un checkpoint del Hito 2 con traducciones de gaiji sin marcadores se detecta y esas traducciones se descartan para volver a pedirlas.
- **Visor**: muestra todas las páginas con texto en el orden del libro (spine), incluidas las que no están en el TOC; excluye la navegación y las páginas solo-imagen y evita duplicar el texto de párrafos anidados.
- La salida es `<nombre>_es.epub` (misma lógica de carpetas de salida que el modo clásico), escrita en temporal, validada y reemplazada atómicamente; cancelar no guarda el libro en curso.
- **Carpetas de salida comprobadas antes de gastar IA**: se verifica que las carpetas elegidas admitan escritura y que la ruta final y el temporal quepan en Windows. Si alguna no sirve, se avisa y se omite; si ninguna sirve, se usa como respaldo la carpeta del proyecto (después la carpeta de datos) y el resultado se marca parcial. Si no hay ninguna carpeta válida y escribible, la traducción no empieza.
- Los nombres de archivo largos se eliden en la cabecera y en la lista; el nombre completo queda en el tooltip, sin ensanchar la ventana.

Limitaciones de esta fase:
- Gemini está soportado en la UI y en el motor, pero las pruebas reales de este hito se hicieron con DeepSeek y Alibaba Cloud; Gemini requiere su API key.
- No está aún «Probar un capítulo» ni la calibración fina del estimador (Hito 3).
- El marcado inline distinto de las imágenes (por ejemplo `em`, `strong` o enlaces dentro de un párrafo) se aplana al sustituir el contenido del nodo por la traducción; no se pierde texto ni imágenes, pero sí ese formato. En la página de índice interior los enlaces también se aplanan; la navegación del lector (nav/NCX) sí se regenera con los títulos traducidos.
- El Hito 4 no cambia las ilustraciones ni los estilos originales: solo neutraliza `writing-mode` vertical y actualiza idioma/metadatos. Las páginas solo-imagen se conservan byte a byte.
- La revisión de nombres y el QA por reglas son conservadores y pueden marcar avisos de falsos positivos; se ajustarán con el piloto.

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

Códigos de salida del CLI:

- `0`: traducción completa y archivo de salida verificado.
- `1`: error; no se guardó ninguna salida nueva.
- `2`: traducción parcial (salida guardada con advertencias) o uso incorrecto.

---

## 🛡️ Seguridad de datos

- **Escritura atómica y validada**: la salida se escribe primero en un archivo temporal, se valida (ZIP, manifiesto, spine, relectura con ebooklib y NCX) y solo entonces reemplaza al archivo final. Si algo falla, la traducción anterior queda intacta.
- **Cancelar no sobrescribe**: al cancelar una traducción no se guarda el archivo en curso. Si falla la mitad o más de los segmentos, no se guarda ninguna salida nueva y se informa del error; si fallan menos, se marca como traducción parcial.
- **Cierre limpio**: si cierras la ventana con una traducción en curso se pide confirmación y se cancela; la aplicación no queda trabajando en segundo plano.
- **EPUB3 sin NCX**: se añade un NCX a la salida para que el EPUB generado sea válido y se pueda releer.
- **Sin éxito falso**: la interfaz y el CLI solo anuncian éxito si el archivo de salida existe y pasó la validación.
- **API keys protegidas**: las claves de los proveedores de IA se guardan cifradas con DPAPI de Windows en `.facilepub_secrets.dat`; las claves antiguas que estuvieran en `.facilepub_config.json` se migran y se eliminan del JSON plano. No se incluyen en logs, informes ni en el repositorio.

---

## ⚡ Rendimiento

- **Google por lotes**: varios párrafos viajan en una sola petición (hasta ~4.500 caracteres con separador); la caché evita reenviar textos ya traducidos.
- **Cortacircuitos de Google**: ante errores `429`/5xx repetidos se aborta con un mensaje claro y se recuerda el bloqueo unos minutos, en vez de esperar por cada párrafo.
- **Análisis con caché**: idioma y número de caracteres se calculan en una sola lectura por archivo, en un pool de 2 hilos, y no se repiten al reordenar o refrescar la lista.
- **Arranque sin esperas**: la ventana aparece sin sondear Ollama de forma síncrona; la comprobación de Ollama es bajo demanda y en segundo plano.
- **Previsualización en segundo plano** (la extracción y la detección de idioma ya no bloquean la ventana) y **visor con una sola lectura** del EPUB.
- **Escritura más rápida**: una sola pasada de parseo por el EPUB y las imágenes se guardan sin recomprimir (el archivo de salida pesa ~5 % más, pero se escribe mucho más rápido).
- **Caché y contador con volcado diferido**: menos escrituras a disco; la caché usa LRU real y conserva lo más usado.

---

## 📁 Estructura del Proyecto

```
FacilEpub/
├── src/
│   ├── main.py              # Punto de entrada
│   ├── gui_pyside.py        # Interfaz gráfica
│   ├── translator.py        # Motor de traducción
│   ├── ollama_translator.py # Soporte Ollama
│   ├── epub_handler.py      # Procesador EPUB
│   ├── epub_viewer.py       # Visor EPUB
│   ├── results.py           # Estados y resultados de traducción
│   └── pdf_handler.py       # Procesador PDF
├── tests/                   # Pruebas automáticas
├── .github/workflows/       # Integración continua (GitHub Actions)
├── run_facilepub.bat        # Ejecutor rápido
├── create_shortcut.bat      # Crear acceso directo
├── requirements.txt         # Dependencias (versiones fijadas)
├── requirements-dev.txt     # Dependencias de desarrollo (pytest)
├── requirements.lock        # Entorno exacto reproducido
├── OLLAMA_GUIDE.md          # Guía Ollama
└── README.md                # Este archivo
```

---

## 🆘 Solución de Problemas

### "Module not found" / Módulo no encontrado
```powershell
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### PySide6 no funciona / errores raros tras actualizar
Las versiones están fijadas en `requirements.txt` (PySide6 6.10.2 es la versión
probada con el parche de diálogos de Windows 11). Reinstala las dependencias
fijadas:
```powershell
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
No uses `pip install PySide6 --upgrade`: versiones más nuevas pueden reintroducir
el fallo del diálogo nativo descrito más abajo.

### Ollama aparece como "No conectado" / falta el modelo
- Asegúrate de ejecutar `ollama serve` en otra terminal
- Descarga el modelo con `ollama pull qwen2.5:7b` (o desde el panel de Ollama)
- La interfaz no inicia la traducción con Ollama si el servidor o el modelo faltan; si no tienes Ollama, elige Google Translate en el desplegable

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
Si reaparece tras actualizar dependencias, reinstala la versión fijada: `pip install -r requirements.txt`.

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
# Instalar dependencias de desarrollo (pytest)
pip install -r requirements-dev.txt

# Ejecutar las pruebas (también se pasan con: python -m unittest discover -s tests)
python -m pytest

# Comprobar que todos los módulos compilan
python -m compileall -q src
```

Las pruebas están en `tests/` y GitHub Actions las ejecuta automáticamente en cada
push a `main` (`.github/workflows/tests.yml`).

---

## 📄 Licencia

FacilEpub está licenciado bajo la **GNU Affero General Public License v3.0 (AGPL-3.0)**.
Consulta el texto completo en [LICENSE](LICENSE).

Copyright (C) 2025-2026 atorbites.

Las dependencias mantienen sus propias licencias: PyMuPDF (AGPL-3.0 o licencia comercial de
Artifex), EbookLib (AGPL-3.0), PySide6 (LGPL-3.0) y el resto de paquetes de
`requirements.lock` (MIT/Apache-2.0).

---

Hecho con ❤️ para traducir documentos sin límites
