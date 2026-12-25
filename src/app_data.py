"""Localización de una carpeta de datos escribible para FacilEpub.

La carpeta del perfil del usuario puede no admitir escritura (por ejemplo, por
una política de seguridad o por la confinación de la sesión). En ese caso la
aplicación busca alternativas antes de rendirse: la carpeta de datos local de
Windows y, como último recurso, una carpeta oculta junto al proyecto.

La comprobación de escritura es directa y acotada: se intenta crear un archivo
temporal diminuto y se elimina. No se usa ``tempfile.mkstemp`` porque en
Windows puede reintentar millones de veces si el directorio rechaza la
escritura pero ``os.access`` informa que es escribible.
"""
from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Iterable, List, Optional

CONFIG_FILENAME = ".facilepub_config.json"
SECRETS_FILENAME = ".facilepub_secrets.dat"
PROVIDER_LOG_FILENAME = ".facilepub_provider.log"
PROJECT_DATA_DIR_NAME = ".facilepub-data"
APP_DIR_NAME = "FacilEpub"
ENV_DATA_DIR = "FACILEPUB_DATA_DIR"


def project_data_dir() -> Path:
    """Carpeta de datos de último recurso, dentro del proyecto."""
    return Path(__file__).resolve().parents[1] / PROJECT_DATA_DIR_NAME


def default_candidate_dirs() -> List[Path]:
    """Candidatos en orden de preferencia, sin duplicados."""
    candidates: List[Path] = []
    override = os.environ.get(ENV_DATA_DIR, "").strip()
    if override:
        candidates.append(Path(override).expanduser())
    try:
        candidates.append(Path.home())
    except RuntimeError:
        pass
    local = os.environ.get("LOCALAPPDATA", "").strip()
    if local:
        candidates.append(Path(local) / APP_DIR_NAME)
    roaming = os.environ.get("APPDATA", "").strip()
    if roaming:
        candidates.append(Path(roaming) / APP_DIR_NAME)
    candidates.append(project_data_dir())

    deduped: List[Path] = []
    seen = set()
    for candidate in candidates:
        key = os.path.normcase(os.path.abspath(str(candidate)))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(candidate)
    return deduped


def is_writable_directory(path: Path) -> bool:
    """Crea y borra un archivo de prueba; no deja restos si todo va bien."""
    path = Path(path).expanduser()
    probe = path / (
        f".facilepub_write_probe_{os.getpid()}_{uuid.uuid4().hex}.tmp"
    )
    try:
        path.mkdir(parents=True, exist_ok=True)
        fd = os.open(probe, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except OSError:
        return False
    try:
        os.close(fd)
    except OSError:
        pass
    try:
        os.unlink(probe)
    except OSError:
        pass
    return True


def resolve_app_data_dir(candidates: Optional[Iterable[Path]] = None) -> Path:
    """Devuelve la primera carpeta candidata en la que se pueda escribir.

    Si ninguna lo permite, devuelve la carpeta de datos del proyecto para que
    los errores se muestren de forma explícita en lugar de colgar la interfaz.
    """
    iterable = default_candidate_dirs() if candidates is None else candidates
    for candidate in iterable:
        candidate_path = Path(candidate).expanduser()
        if is_writable_directory(candidate_path):
            return candidate_path
    return project_data_dir()
