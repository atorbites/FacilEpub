"""Configuración común de las pruebas.

Se asegura de que la raíz del proyecto esté en sys.path y de que Qt use el
backend sin ventana (offscreen) si alguna prueba llegara a instanciar widgets.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
