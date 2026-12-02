"""Preparación del entorno compartida por la aplicación web y la evaluación.

Los módulos de ``src/`` se importan como ``src.<modulo>`` y ``src/rag.py`` busca el
archivo ``.env`` en ``Path.cwd()`` en el momento de importarse. Para que todo funcione
independientemente del directorio desde el que se lance la aplicación, este módulo:

1. Calcula la raíz del proyecto a partir de su propia ubicación.
2. Añade la raíz a ``sys.path`` (para poder hacer ``import src...``).
3. Carga ``.env`` de la raíz en ``os.environ`` *antes* de importar ``src.rag``;
   así ``os.getenv("GEMINI_API_KEY")`` dentro de ``src/rag.py`` encuentra la clave
   aunque el directorio de trabajo sea otro.

No modifica ningún archivo de ``src/``.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def ensure_project_root(chdir: bool = True) -> Path:
    """Deja el proceso listo para importar ``src`` y devuelve la raíz del proyecto.

    Parameters
    ----------
    chdir:
        Si es ``True`` cambia el directorio de trabajo a la raíz. ``src/rag.py``
        calcula ``ROOT = Path.cwd()`` y lo imprime; con esto el valor es coherente.
    """
    root_str = str(ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    if chdir and Path.cwd() != ROOT:
        os.chdir(ROOT)
    env_path = ROOT / ".env"
    if env_path.exists():
        try:
            from dotenv import load_dotenv

            load_dotenv(env_path, override=False)
        except ImportError:  # python-dotenv está en requirements, pero no es crítico
            pass
    return ROOT


def gemini_key_configured() -> bool:
    """Indica si hay una API key de Gemini disponible (nunca devuelve su valor)."""
    return bool(os.getenv("GEMINI_API_KEY"))
