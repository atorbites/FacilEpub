# Usando Ollama con FacilEpub

Ollama permite traducir libros en tu propia computadora, sin enviar el texto a Internet y sin pagar API. FacilEpub lo usa con los modelos **Qwen 2.5** (7b o 14b).

## Requisitos

- Ollama instalado (Windows, macOS o Linux).
- Un modelo Qwen 2.5 descargado.
- RAM/VRAM suficiente: `qwen2.5:7b` suele necesitar ~8–10 GB de VRAM (o RAM si se ejecuta en CPU); `qwen2.5:14b`, ~16–20 GB.

## Instalación

1. Descarga Ollama desde https://ollama.com/download e instálalo.
2. Abre una terminal y ejecuta:

```bash
ollama serve
```

Esto deja Ollama escuchando en `http://localhost:11434`.

3. En otra terminal, descarga el modelo recomendado:

```bash
ollama pull qwen2.5:7b
```

Opcionalmente, para más calidad (si tu equipo lo aguanta):

```bash
ollama pull qwen2.5:14b
```

## Usar Ollama en FacilEpub

1. Abre FacilEpub.
2. En **Modelo**, selecciona **Ollama**. Está siempre en la lista; al seleccionarlo la aplicación comprueba en segundo plano si Ollama está conectado.
3. Aparecerá el panel de Ollama con el estado de `qwen2.5:7b` y `qwen2.5:14b` y botones para descargarlos si faltan.
4. Añade tu libro, elige el idioma de origen (se detecta automáticamente) y pulsa **Traducir**.

## Modelos disponibles en la interfaz

| Modelo | Tamaño aproximado | Recomendación |
|--------|-------------------|---------------|
| qwen2.5:7b | ~4,7 GB | Opción equilibrada; empieza por esta |
| qwen2.5:14b | ~9 GB | Más calidad, requiere más VRAM y es más lento |

## Comportamiento y limitaciones actuales

- La URL de Ollama es fija: `http://localhost:11434`. La ventana **Configurar traductores (⚙)** permite configurar Google y LibreTranslate, pero no cambiar la URL de Ollama.
- El CLI (`python -m src.main "libro.epub"`) usa Google por defecto; no tiene opciones `--model` ni `--ollama-url`.
- Si Ollama no está corriendo o el modelo no está descargado, la interfaz no inicia la traducción y muestra un aviso.
- La traducción con Ollama se envía por bloques de varios párrafos para dar contexto al modelo; no usa la caché de Google (esa caché es exclusiva del motor Google).
- La primera petición a un modelo puede tardar más mientras Ollama lo carga en memoria.

## Solución de problemas

### "Ollama no encontrado" / "No conectado"
- Comprueba que `ollama serve` sigue ejecutándose.
- Verifica que responde en `http://localhost:11434`.
- Vuelve a seleccionar **Ollama** en el desplegable para relanzar la comprobación.

### "No hay modelo instalado" / el botón de traducir avisa de que falta el modelo
- Descarga el modelo desde el panel de Ollama o con `ollama pull qwen2.5:7b`.
- Reinicia `ollama serve` si acabas de instalarlo.

### Traducción muy lenta
- Usa `qwen2.5:7b` en lugar de `qwen2.5:14b`.
- Cierra otros programas que consuman GPU/RAM.
- Los textos muy largos se dividen en bloques; es normal que un libro completo tarde bastante más que con Google.

### "Got no assistant response" o respuestas vacías
- Comprueba que el modelo elegido está descargado (`ollama list`).
- Reinicia `ollama serve` y vuelve a intentarlo.

## Respaldo interno

El motor de traducción tiene un respaldo a Google si detecta que Ollama no responde al iniciar una traducción. Antes de empezar, la interfaz exige que Ollama y el modelo elegido estén disponibles; si no los tienes, selecciona **Google** en el desplegable.

---

**Consejo:** si buscas velocidad y no tienes una GPU capaz, Google Translate suele ser la opción práctica; Ollama es mejor cuando priorizas privacidad o calidad y puedes esperar.
