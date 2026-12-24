# Usando Ollama con FacilEpub

Ollama permite traducir documentos sin conectarte a Internet y **completamente gratis, en tu computadora local**.

## ¿Qué es Ollama?

Ollama es un programa que ejecuta modelos de lenguaje grandes (LLMs) en tu computadora. Es ideal para:
- ✅ Traducción de alta calidad (mejor que Google Translate para textos largos)
- ✅ Privado (nada vai a internet)
- ✅ Gratis (sin APIs caras)
- ✅ Local (funciona offline)

## Instalación de Ollama

### Windows / Mac / Linux

1. Descarga Ollama desde: https://ollama.ai
2. Instálalo normalmente
3. Abre una terminal/consola y ejecuta:

```bash
ollama serve
```

¡Listo! Ollama estará ejecutándose en `http://localhost:11434`

## Descargar un modelo

En otra terminal (mientras Ollama serve está ejecutándose):

```bash
# Para inglés/español (recomendado: neural-chat, mistral, llama2)
ollama pull neural-chat

# O para mejor calidad (más lento pero mejor):
ollama pull mistral

# O experimenta con:
ollama pull llama2
ollama pull orca-mini  # Más rápido, menos recursos
```

## Usar Ollama en FacilEpub

Una vez que Ollama está ejecutándose:

1. Abre FacilEpub
2. En el selector de modelos, verás **"Ollama"** como opción
3. Selecciona "Ollama"
4. ¡Empieza a traducir!

### Ejemplo de uso

```bash
# Si usas inglés → español:
# 1. Carga un libro en inglés
# 2. Selecciona "Ollama" como modelo
# 3. Presiona "Traducir"
# 4. Obtiene traducción con Ollama ✨

# Si usas japonés → español:
# 1. Carga un libro en japonés
# 2. Selecciona "Ollama" como modelo
# 3. Presiona "Traducir"
# 4. Ollama detectará automáticamente el idioma
```

## Configuración avanzada

Si Ollama está en una URL diferente (ej: otra máquina en la red):

En el futuro, podrás pasar la URL con `--ollama-url`:

```bash
python -m src.main "archivo.epub" --ollama-url "http://otra-maquina:11434/api/generate"
```

## Modelos recomendados

| Modelo | Velocidad | Calidad | Tamaño | Recomendado para |
|--------|-----------|---------|--------|-----------------|
| orca-mini | ⚡⚡⚡ | ⭐⭐ | 1.7GB | Pruebas rápidas |
| neural-chat | ⚡⚡ | ⭐⭐⭐  | 4.1GB | Inglés/Español |
| mistral | ⚡ | ⭐⭐⭐⭐ | 4.1GB | Calidad premium |
| llama2 | ⚡ | ⭐⭐⭐⭐ | 3.8GB | Multiidioma |

## Solución de problemas

### "Ollama no encontrado"
- Asegúrate de ejecutar `ollama serve` en otra terminal
- Verifica que Ollama esté en `http://localhost:11434`

### Traducción muy lenta
- Usa un modelo más pequeño como `orca-mini`
- Cierra otros programas
- Aumenta memoria RAM disponible

### "Got no assistant response"
- Descarga el modelo: `ollama pull neural-chat`
- Reinicia `ollama serve`

## Traducción con contexto

Ollama trabaja mejor cuando le proporcionas suficiente contexto. FacilEpub ahora
agrupa automáticamente varios fragmentos de texto antes de enviarlos a Ollama, de
modo que el modelo pueda entender el tema general del libro y producir una
traducción más fluida. Si aun así notas frases cortadas, intenta usar menos
divisiones en el contenido o prueba otro modelo (por ejemplo "mistral").

Puedes también forzar una traducción completa de todo el documento en un solo
bloque estableciendo `model` a `Ollama` y usando la opción de línea de comandos:

```bash
python -m src.main "archivo.epub" --model Ollama
```

## Fallback automático

Si Ollama no está disponible, FacilEpub **automáticamente** caerá a Google Translate como opción de respaldo. Así que siempre podrás traducir.

---

**¡Disfruta traduciendo sin límites con Ollama!** 🚀
