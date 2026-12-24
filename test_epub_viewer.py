#!/usr/bin/env python3
"""
Script de prueba para el EPUB Viewer
Demuestra cómo se extrae y visualiza el contenido de un EPUB
"""

from src.epub_viewer import extract_epub_content, get_epub_metadata
import sys
from pathlib import Path


def test_epub_viewer(epub_path):
    """Prueba el visor EPUB con un archivo específico"""
    
    file_path = Path(epub_path)
    
    if not file_path.exists():
        print(f"❌ Error: El archivo '{epub_path}' no existe")
        return False
    
    if not file_path.suffix.lower() == '.epub':
        print(f"❌ Error: El archivo no es un EPUB válido")
        return False
    
    try:
        print(f"📖 Leyendo EPUB: {file_path.name}")
        print("-" * 60)
        
        # Extraer metadatos
        metadata = get_epub_metadata(str(file_path))
        print("\n📚 METADATOS DEL LIBRO:")
        print(f"  Título:      {metadata.get('title', 'Desconocido')}")
        print(f"  Autor:       {metadata.get('author', 'Desconocido')}")
        print(f"  Idioma:      {metadata.get('language', 'Desconocido')}")
        print(f"  Editorial:   {metadata.get('publisher', 'Desconocido')}")
        
        # Extraer contenido
        print("\n📄 Extrayendo contenido...")
        book_title, chapters = extract_epub_content(str(file_path))
        
        print(f"\n✓ Se encontraron {len(chapters)} capítulos:\n")
        
        for i, (chapter_title, content) in enumerate(chapters, 1):
            content_preview = content[:100].replace('\n', ' ') if content else "[vacío]"
            char_count = len(content) if content else 0
            print(f"  {i:2d}. {chapter_title[:50]:50s} ({char_count:5d} caracteres)")
            if content_preview:
                print(f"      Vista previa: {content_preview}...")
            print()
        
        total_chars = sum(len(c[1]) if c[1] else 0 for c in chapters)
        print(f"\n✓ Total: {total_chars} caracteres en {len(chapters)} capítulos")
        print("\n✅ EPUB leído exitosamente!")
        print("-" * 60)
        
        return True
        
    except Exception as e:
        print(f"❌ Error al procesar EPUB: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    if len(sys.argv) < 2:
        print("Uso: python test_epub_viewer.py <archivo.epub>")
        print("\nEjemplo:")
        print("  python test_epub_viewer.py libro.epub")
        sys.exit(1)
    
    epub_file = sys.argv[1]
    success = test_epub_viewer(epub_file)
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
