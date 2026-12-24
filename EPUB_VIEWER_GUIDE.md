# EPUB Viewer - Guía de Uso

## ¿Qué es el EPUB Viewer?

El EPUB Viewer es una nueva funcionalidad de FacilEpub que permite **visualizar el contenido de archivos EPUB antes de traducirlos**. Esto es útil para:

- ✓ Previsualizar el contenido del libro
- ✓ Verificar la calidad y estructura del EPUB
- ✓ Decidir si traducir todo el libro o solo ciertas secciones
- ✓ Comprobar si el idioma es el esperado

## Cómo Usar

### 1. Agregar un EPUB a la Lista

1. Abre FacilEpub
2. Haz clic en **"Add Files"** o **"Add Folder"** para agregar archivos EPUB
3. Los archivos aparecerán en la lista de la derecha

### 2. Abrir el Visor EPUB

Una vez que tienes un EPUB en la lista:

1. **Selecciona** el archivo EPUB haciendo clic sobre él
2. Haz clic en el botón **📖** (o **"Ver EPUB"**) en la barra de herramientas de la derecha
3. Se abrirá una nueva ventana con el contenido del EPUB

### 3. Navegar por el EPUB

En la ventana del visor encontrarás:

- **Metadatos del libro**: Título, autor, idioma, editorial
- **Selector de capítulos**: Dropdown con la lista de todos los capítulos
- **Botones de navegación**: ← Anterior y Siguiente →
- **Área de lectura**: Muestra el contenido del capítulo actual
- **Barra de estado**: Muestra tu posición actual (ej: "Capítulo 5 de 12")

### 4. Cambiar de Capítulo

Hay varias formas de cambiar de capítulo:

- **Dropdown**: Selecciona un capítulo directamente de la lista
- **Botón Anterior**: Va al capítulo anterior (← Anterior)
- **Botón Siguiente**: Va al siguiente capítulo (Siguiente →)

## Características

### Formatos Soportados

- ✓ **EPUB2** (ePub 2.0)
- ✓ **EPUB3** (ePub 3.0)
- ✓ **Estructura jerárquica** de capítulos respetada
- ✓ **Tabla de contenidos personalizada** del libro

### Contenido Mostrado

- ✓ Títulos y encabezados (H1, H2, H3, H4, H5, H6)
- ✓ Párrafos de texto
- ✓ Citas (blockquotes)
- ✓ Listas (elementos li)
- ✓ Estructura y formato preservados

### Lo Que NO Se Muestra

- ✗ Imágenes (se omiten para performance)
- ✗ Estilos CSS avanzados (se simplifica)
- ✗ Multimedia (audio, video)
- ✗ Scripts (por seguridad)

## Limitaciones Conocidas

1. **Solo lectura**: El visor es de solo lectura, no puedes editar el contenido
2. **Sin imágenes**: Las imágenes no se muestran (solo texto)
3. **Formatos simples**: Se usa una hoja de estilos CSS básica
4. **Solo EPUB**: No puedes usar el visor con archivos PDF (crea un error informativo)

## Troubleshooting

### El botón 📖 está deshabilitado

**Causa**: No hay un EPUB seleccionado en la lista
**Solución**: 
1. Haz clic en un archivo EPUB para seleccionarlo
2. El botón se habilitará automáticamente

### "No se pudo abrir el EPUB"

**Causas posibles**:
- El archivo EPUB está corrompido
- El archivo no es un EPUB válido
- Permisos de lectura insuficientes

**Solución**: Intenta con otro EPUB o verifica que el archivo sea válido

### Algunos capítulos aparecen vacíos

**Causa**: El capítulo contiene solo imágenes o elementos no soportados
**Solución**: Es normal en EPUBs con muchas imágenes. El visor muestra el texto disponible

### El visor se ve lento

**Causa**: EPUB muy grande con muchos capítulos
**Solución**: Es normal. Navega entre capítulos usando el dropdown para mejor performance

## Técnicas Avanzadas

### Script de Prueba

Puedes probar el visor desde la línea de comandos:

```bash
python test_epub_viewer.py archivo.epub
```

Esto mostrará:
- Metadatos del libro
- Lista de todos los capítulos
- Cantidad de caracteres por capítulo
- Información sobre la estructura

### Integración con la Traducción

El visor EPUB es **independiente** del proceso de traducción:

1. Puedes abrir múltiples visores al mismo tiempo
2. Puedes abrir el visor mientras está en progreso una traducción
3. Cerrar el visor no afecta las traducciones en progreso
4. Cada visor es una ventana separada de FacilEpub

## Mejoras Futuras

Posibles mejoras para futuras versiones:

- [ ] Soporte para búsqueda de texto (Ctrl+F)
- [ ] Aumento/disminución de tamaño de fuente
- [ ] Temas oscuro/claro
- [ ] Soporte para notas y marcadores
- [ ] Exportar fragmentos de texto
- [ ] Vista previa de imágenes en miniatura

## Preguntas Frecuentes

**P: ¿Puedo editar el contenido en el visor?**
R: No, el visor es de solo lectura. Para editar, necesitas usar una herramienta de edición EPUB externa.

**P: ¿Soporta archivos PDF?**
R: No, el visor es solo para EPUB. Verás un error si intentas abrir un PDF.

**P: ¿Qué pasa si cierro el visor?**
R: La ventana se cierra sin afectar nada más. Puedes abrir otro visor después.

**P: ¿Puedo leer mientras se está traduciendo?**
R: Sí, el visor es completamente independiente del proceso de traducción.

---

*El EPUB Viewer fue diseñado para mejorar tu experiencia al trabajar con archivos EPUB en FacilEpub.*
