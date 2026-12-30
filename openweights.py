#!/usr/bin/env python3
"""Keep an offline copy of open-weight models and the software to run them.

Run it without arguments for the menu, or with --help for the command line.
Needs Python 3.9 or newer and nothing else.
"""

import argparse
import concurrent.futures
import contextlib
import ctypes
import functools
import hashlib
import html
import http.client
import json
import locale
import math
import os
import platform
import re
import shutil
import socket
import ssl
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
import zipfile
from datetime import datetime, timezone
from pathlib import Path

try:
    import fcntl
except ImportError:             # Windows
    fcntl = None
    import msvcrt

VERSION = "1.0.0"
HF = "https://huggingface.co"
GITHUB_API = "https://api.github.com"
USER_AGENT = f"open-weights-archive/{VERSION}"
CACHE_HOURS = 12
CHUNK = 1024 * 1024
MAX_RETRIES = 6
GIB = 1024 ** 3
MANIFEST = "archive.json"
SOURCES = (HF + "/", "https://github.com/")      # the only sites files are downloaded from
SYSTEMS = ["darwin-arm64", "darwin-x64", "windows-x64", "windows-arm64", "linux-x64", "linux-arm64"]

# --------------------------------------------------------------------------
# Settings. Every key can be changed from the menu or with `config KEY VALUE`.
# --------------------------------------------------------------------------

DEFAULTS = {
    "folder": "~/open-weights-archive",
    "language": "auto",            # auto, en, es
    "memory_gb": 0,                # 0 = detect
    "quality": "balanced",         # compact, balanced, high
    "results": 8,                  # models shown per list
    "keep_free_gb": 20,            # disk space never touched
    "vision": True,                # also download the image module (mmproj)
    "max_age_months": 12,          # hide chat models older than this
    "publishers": ["unsloth", "ggml-org", "lmstudio-community"],
    "pinned": [],                  # repositories always included
    "systems": ["this"],           # systems to keep apps for: this, all, or names from SYSTEMS
    "apps": ["llamacpp", "jan"],   # apps kept in the archive
    "originals": False,            # also keep original weights, for conversion or fine-tuning
    "exclude": ["uncensored", "abliterated", "heretic", "medical"],
}
CHOICES = {"language": ["auto", "en", "es"], "quality": ["compact", "balanced", "high"]}

KINDS = {
    "chat": {"text-generation", "image-text-to-text", "any-to-any"},
    "embeddings": {"feature-extraction", "sentence-similarity"},
    "speech": {"automatic-speech-recognition"},
}

# --------------------------------------------------------------------------
# Software. `assets` maps "system-arch" to a pattern matched against the files
# of the latest GitHub release, so new versions need no change here.
# --------------------------------------------------------------------------

SOFTWARE = [
    {"id": "lmstudio", "name": "LM Studio", "url": "https://lmstudio.ai/download",
     "en": "Desktop app: chat and local API. Easiest start",
     "es": "App de escritorio: chat y API local. Lo más fácil para empezar"},
    {"id": "jan", "name": "Jan", "repo": "janhq/jan",
     "en": "Open-source desktop chat", "es": "Chat de escritorio de código abierto",
     "assets": {"darwin-arm64": r"_universal\.dmg$", "darwin-x64": r"_universal\.dmg$",
                "windows-x64": r"_x64-setup\.exe$", "windows-arm64": r"_arm64-setup\.exe$",
                "linux-x64": r"_amd64\.AppImage$"}},
    {"id": "ollama", "name": "Ollama", "repo": "ollama/ollama",
     "en": "Runs models as a background service", "es": "Ejecuta modelos como servicio en segundo plano",
     "assets": {"darwin-arm64": r"^Ollama\.dmg$", "darwin-x64": r"^Ollama\.dmg$",
                "windows-x64": r"^OllamaSetup\.exe$", "windows-arm64": r"^ollama-windows-arm64\.zip$",
                "linux-x64": r"^ollama-linux-amd64\.tar\.zst$",
                "linux-arm64": r"^ollama-linux-arm64\.tar\.zst$"}},
    {"id": "llamacpp", "name": "llama.cpp", "repo": "ggml-org/llama.cpp", "tag_file": "nightly-tag.txt",
     "en": "The engine behind most of these apps", "es": "El motor que usan casi todas estas apps",
     "assets": {"darwin-arm64": r"-bin-macos-arm64\.tar\.gz$",
                "windows-x64": r"-bin-win-vulkan-x64\.zip$", "windows-arm64": r"-bin-win-vulkan-arm64\.zip$",
                "linux-x64": r"-bin-ubuntu-vulkan-x64\.tar\.gz$",
                "linux-arm64": r"-bin-ubuntu-vulkan-arm64\.tar\.gz$"}},
    {"id": "koboldcpp", "name": "KoboldCpp", "repo": "LostRuins/koboldcpp",
     "en": "Single executable, no installation", "es": "Un solo ejecutable, sin instalación",
     "assets": {"darwin-arm64": r"^koboldcpp-mac-arm64$", "windows-x64": r"^koboldcpp\.exe$",
                "linux-x64": r"^koboldcpp-linux-x64$"}},
    {"id": "unsloth", "name": "Unsloth Desktop", "repo": "unslothai/unsloth",
     "en": "Run and fine-tune models", "es": "Ejecuta y ajusta (fine-tuning) modelos",
     "assets": {"darwin-arm64": r"-MacOS\.dmg$", "windows-x64": r"-Windows-x64\.exe$",
                "windows-arm64": r"-Windows-ARM64\.exe$", "linux-x64": r"-Linux\.AppImage$",
                "linux-arm64": r"-Ubuntu-ARM64\.deb$"}},
    {"id": "anythingllm", "name": "AnythingLLM", "repo": "Mintplex-Labs/anything-llm",
     "en": "Chat with your own documents", "es": "Chatea con tus propios documentos",
     "assets": {"darwin-arm64": r"-Silicon\.dmg$", "darwin-x64": r"^AnythingLLMDesktop\.dmg$",
                "windows-x64": r"^AnythingLLMDesktop\.exe$", "windows-arm64": r"-Arm64\.exe$",
                "linux-x64": r"^AnythingLLMDesktop\.AppImage$", "linux-arm64": r"-Arm64\.AppImage$"}},
    {"id": "opencode", "name": "OpenCode", "repo": "anomalyco/opencode",
     "en": "Coding agent that works with local models", "es": "Agente de código que funciona con modelos locales",
     "assets": {"darwin-arm64": r"-desktop-mac-arm64\.dmg$", "darwin-x64": r"-desktop-mac-x64\.dmg$",
                "windows-x64": r"-desktop-win-x64\.exe$", "windows-arm64": r"-desktop-win-arm64\.exe$",
                "linux-x64": r"-desktop-linux-x86_64\.AppImage$",
                "linux-arm64": r"-desktop-linux-arm64\.AppImage$"}},
    {"id": "llamaswap", "name": "llama-swap", "repo": "mostlygeek/llama-swap",
     "en": "Switches between models on demand", "es": "Cambia de modelo bajo demanda",
     "assets": {"darwin-arm64": r"_darwin_arm64\.tar\.gz$", "darwin-x64": r"_darwin_amd64\.tar\.gz$",
                "windows-x64": r"_windows_amd64\.zip$", "linux-x64": r"_linux_amd64\.tar\.gz$",
                "linux-arm64": r"_linux_arm64\.tar\.gz$"}},
    {"id": "openwebui", "name": "Open WebUI", "command": "pip install open-webui && open-webui serve",
     "en": "Web chat for several users", "es": "Chat web para varios usuarios"},
    {"id": "mlx", "name": "MLX LM", "command": "pip install mlx-lm", "only": ["darwin-arm64"],
     "en": "Apple's engine for Apple Silicon", "es": "El motor de Apple para Apple Silicon"},
    {"id": "vllm", "name": "vLLM", "command": "pip install vllm", "only": ["linux-x64", "linux-arm64"],
     "en": "Server for many simultaneous requests", "es": "Servidor para muchas peticiones a la vez"},
]

# --------------------------------------------------------------------------
# Text: key -> (English, Spanish)
# --------------------------------------------------------------------------

TEXT = {
    "tagline": ("Your own offline copy of open-weight models", "Tu propia copia sin conexión de modelos de pesos abiertos"),
    "m_create": ("Create my archive", "Crear mi archivo"),
    "m_update": ("Update my archive (new and withdrawn models)", "Actualizar mi archivo (modelos nuevos y retirados)"),
    "m_check": ("Check my archive", "Comprobar mi archivo"),
    "m_use": ("Use a model from my archive (no internet)", "Usar un modelo de mi archivo (sin internet)"),
    "m_copy": ("Second copy: make it or restore from it", "Segunda copia: crearla o recuperar desde ella"),
    "m_add": ("Add something by hand", "Añadir algo a mano"),
    "m_list": ("What is in my archive", "Qué hay en mi archivo"),
    "back": ("Back", "Volver"),
    "holds": ("Archive: {models} models, {size}", "Archivo: {models} modelos, {size}"),
    "ask_folder": ("Folder or external disk (Enter = {d})", "Carpeta o disco externo (Intro = {d})"),
    "ask_budget": ("Space to use, e.g. 500 GB or 2 TB (available: {free}; Enter = {d})",
                   "Espacio que quieres dedicar, p. ej. 500 GB o 2 TB (disponible: {free}; Intro = {d})"),
    "ask_originals": ("Also keep original weights? Only needed to convert or fine-tune, and much larger [y/N]",
                      "¿Guardar también los pesos originales? Solo hacen falta para convertir o ajustar, y ocupan mucho más [s/N]"),
    "bad_size": ("I did not understand that size.", "No he entendido ese tamaño."),
    "planning": ("Choosing a balanced collection for {size}...", "Eligiendo una colección equilibrada para {size}..."),
    "plan_title": ("Proposed collection", "Colección propuesta"),
    "plan_empty": ("Nothing new fits in the space left ({size}).", "No hay nada nuevo que quepa en el espacio que queda ({size})."),
    "h_role": ("Purpose", "Para qué"),
    "r_tier": ("{n} GB computers", "Equipos de {n} GB"), "r_code": ("Writing code", "Programar"),
    "r_embeddings": ("Search documents", "Buscar en documentos"), "r_speech": ("Speech to text", "Voz a texto"),
    "r_original": ("Original weights", "Pesos originales"), "r_app": ("Software", "Software"),
    "r_pinned": ("Pinned by you", "Fijado por ti"), "r_manual": ("Added by hand", "Añadido a mano"),
    "plan_total": ("Total: {size} of {budget}", "Total: {size} de {budget}"),
    "ask_plan": ("Enter to continue, numbers to leave out (e.g. 3 5), q to cancel",
                 "Intro para continuar, números para dejar fuera (p. ej. 3 5), q para cancelar"),
    "bad_record": ("{f} is damaged and has no usable backup. Nothing was changed. Copy that file from your second copy of "
                   "the archive, or rename it and its .bak file to start a new record.",
                   "{f} está dañado y no tiene una copia de seguridad válida. No se ha cambiado nada. Copia ese fichero desde "
                   "tu segunda copia del archivo, o cambia el nombre de ese fichero y del .bak para empezar un registro nuevo."),
    "old_record": ("The record of the archive was damaged; using its backup. Check the archive.",
                   "El registro del archivo estaba dañado; se usa su copia de seguridad. Comprueba el archivo."),
    "bad_entries": ("{n} entries in the record of the archive are not valid and were ignored. Restore them from a second copy.",
                    "{n} entradas del registro del archivo no son válidas y se han ignorado. Recupéralas desde una segunda copia."),
    "busy": ("Another window is already working on this archive. Wait for it to finish.",
             "Otra ventana ya está trabajando en este archivo. Espera a que termine."),
    "differs": ("Not copied, because each copy has a different version: {f}",
                "No se copia porque cada copia tiene una versión distinta: {f}"),
    "kept": ("The published file changed; yours was kept: {f}", "El fichero publicado ha cambiado; se conserva el tuyo: {f}"),
    "no_software": ("The software is not included: {e} Add it later with: software llamacpp",
                    "El software no se incluye: {e} Añádelo más tarde con: software llamacpp"),
    "inside": ("This copy of the script always uses the archive it is in: {f}",
               "Esta copia del script siempre usa el archivo en el que está: {f}"),
    "small_files": ("and {n} small files (licenses, model cards)", "y {n} ficheros pequeños (licencias, fichas)"),
    "fat": ("This disk is FAT32, which cannot hold files over 4 GB. Format it as exFAT (this erases it) or use another one.",
            "Este disco es FAT32 y no admite ficheros de más de 4 GB. Formatéalo como exFAT (se borrará) o usa otro."),
    "open_index": ("Open {f} to see what you have and how to use it.", "Abre {f} para ver qué tienes y cómo usarlo."),
    "advise": ("Next: test that it works, and make a second copy on another disk.",
               "Ahora conviene probar que funciona y hacer una segunda copia en otro disco."),
    "no_archive": ("There is no archive in {f}.", "No hay ningún archivo en {f}."),
    "checking_online": ("Checking which of your models are still published...", "Comprobando cuáles de tus modelos siguen publicados..."),
    "vanished": ("No longer publicly available: {n}. Your copy may be hard to replace: make sure you have a second one.",
                 "Ya no está disponible públicamente: {n}. Tu copia puede ser difícil de reemplazar: asegúrate de tener otra."),
    "all_online": ("All your models are still published.", "Todos tus modelos siguen publicados."),
    "no_model": ("There are no complete chat models in this archive.", "No hay modelos de chat completos en este archivo."),
    "which_model": ("There is no model matching {n} in this archive.", "No hay ningún modelo que coincida con {n} en este archivo."),
    "no_engine": ("The archive has no llama.cpp for this system. Add it with: software llamacpp",
                  "El archivo no tiene llama.cpp para este sistema. Añádelo con: software llamacpp"),
    "engine_bad": ("The archived llama.cpp is damaged. Run a check and restore it.",
                   "El llama.cpp archivado está dañado. Comprueba el archivo y recupéralo."),
    "starting": ("Loading {n}. Large models can take minutes...", "Cargando {n}. Los modelos grandes pueden tardar minutos..."),
    "ready": ("Ready: {url}   Press Ctrl+C to stop.", "Listo: {url}   Pulsa Ctrl+C para detenerlo."),
    "start_failed": ("The model did not start. Last messages:", "El modelo no ha arrancado. Últimos mensajes:"),
    "test_ok": ("It works. {n} answered using only the archive:", "Funciona. {n} ha respondido usando solo el archivo:"),
    "ask_check": ("1 = verify every file, 2 = test that a model runs, Enter to go back",
                  "1 = verificar todos los ficheros, 2 = probar que un modelo funciona, Intro para volver"),
    "ask_copy": ("1 = copy my archive to another disk, 2 = restore missing or damaged files from another copy, Enter to go back",
                 "1 = copiar mi archivo a otro disco, 2 = recuperar ficheros que faltan o están dañados desde otra copia, Intro para volver"),
    "ask_other": ("Folder of the other copy", "Carpeta de la otra copia"),
    "same_folder": ("Both folders are the same.", "Las dos carpetas son la misma."),
    "up_to_date": ("Nothing to copy. To find damaged files, check the archive first.",
                   "Nada que copiar. Para detectar ficheros dañados, comprueba antes el archivo."),
    "source_bad": ("The source file is damaged or cannot be read: {f}", "El fichero de origen está dañado o no se puede leer: {f}"),
    "copied": ("Copied {n} files to {f}", "Copiados {n} ficheros a {f}"),
    "ask_delete": ("Numbers to delete from the archive, Enter to go back", "Números para borrar del archivo, Intro para volver"),
    "sure": ("Delete {n} from the disk? This cannot be undone [y/N]", "¿Borrar {n} del disco? No se puede deshacer [s/N]"),
    "deleted": ("Deleted.", "Borrado."),
    "gone": ("withdrawn online", "retirado de internet"),
    "gated_original": ("{repo}: the original weights need permission (HF_TOKEN) and were left out.",
                       "{repo}: los pesos originales requieren permiso (HF_TOKEN) y se han dejado fuera."),
    "s_systems": ("Keep apps for (this, all or names)", "Guardar apps para (this, all o nombres)"),
    "s_apps": ("Apps to keep", "Apps que se guardan"),
    "s_originals": ("Include original weights", "Incluir pesos originales"),
    "status": ("Memory for models: {mem} GB{auto}   Free disk: {free}   Folder: {folder}",
               "Memoria para modelos: {mem} GB{auto}   Disco libre: {free}   Carpeta: {folder}"),
    "detected": (" (detected)", " (detectada)"),
    "m_chat": ("Recommended models for this computer", "Modelos recomendados para este equipo"),
    "m_other": ("Models for another amount of memory", "Modelos para otra cantidad de memoria"),
    "m_emb": ("Embedding models (search in documents)", "Modelos de embeddings (buscar en documentos)"),
    "m_speech": ("Speech-to-text models", "Modelos de voz a texto"),
    "m_search": ("Search Hugging Face", "Buscar en Hugging Face"),
    "m_soft": ("Apps to run the models", "Aplicaciones para ejecutar los modelos"),
        "m_conf": ("Settings", "Ajustes"),
    "m_exit": ("Exit", "Salir"),
    "m_resume": ("Resume unfinished downloads ({n})", "Reanudar descargas sin terminar ({n})"),
    "choose": ("Choose an option", "Elige una opción"),
    "bad_choice": ("That option does not exist.", "Esa opción no existe."),
    "bye": ("Bye!", "¡Hasta luego!"),
    "loading": ("Checking the latest models on Hugging Face...", "Consultando los modelos más recientes en Hugging Face..."),
    "none_found": ("No models found that fit in {mem} GB.", "No hay modelos que quepan en {mem} GB."),
    "h_model": ("Model", "Modelo"), "h_disk": ("Download", "Descarga"), "h_mem": ("Memory", "Memoria"),
    "h_quant": ("Version", "Versión"), "h_date": ("Date", "Fecha"), "h_lic": ("License", "Licencia"),
    "custom": ("custom*", "propia*"),
    "custom_note": ("* Custom license: read it on the model page before commercial use.",
                    "* Licencia propia: léela en la página del modelo antes de un uso comercial."),
    "tight": ("! Does not fit comfortably in {mem} GB: it will be slow or fail to load.",
              "! No cabe con holgura en {mem} GB: irá lento o no cargará."),
    "pick": ("Numbers to download (e.g. 1 3), a number followed by v to choose version (1v), Enter to go back",
             "Números a descargar (p. ej. 1 3), un número seguido de v para elegir versión (1v), Intro para volver"),
    "pick_simple": ("Numbers to download (e.g. 1 3), Enter to go back", "Números a descargar (p. ej. 1 3), Intro para volver"),
    "pick_version": ("Version number, Enter to go back", "Número de versión, Intro para volver"),
    "versions_of": ("Versions of {repo}", "Versiones de {repo}"),
    "bad_pick": ("I did not understand the selection.", "No he entendido la selección."),
    "ask_mem": ("Memory in GB (8, 16, 32, 64...)", "Memoria en GB (8, 16, 32, 64...)"),
    "ask_search": ("Model name", "Nombre del modelo"),
    "no_results": ("Nothing found.", "No se ha encontrado nada."),
    "summary": ("To download", "Para descargar"),
    "done_already": ("already downloaded", "ya descargado"),
    "need": ("Download: {need}   Free disk: {free}   Free afterwards: {left}",
             "Descarga: {need}   Disco libre: {free}   Quedarán libres: {left}"),
    "no_space": ("Not enough space: {missing} short (keeping {keep} GB free). Use less space or another folder.",
                 "No hay espacio: faltan {missing} (reservando {keep} GB libres). Dedica menos espacio o usa otra carpeta."),
    "confirm": ("Start? [Y/n]", "¿Empezar? [S/n]"),
    "cancelled": ("Cancelled.", "Cancelado."),
    "paused": ("Paused. What was downloaded is kept; choose Resume to continue.",
               "En pausa. Lo descargado se conserva; elige Reanudar para continuar."),
    "retry": ("Connection lost, retrying in {s} s...", "Conexión perdida, reintento en {s} s..."),
    "checksum_bad": ("Checksum does not match; the file was discarded: {f}",
                     "La suma de comprobación no coincide; se ha descartado el fichero: {f}"),
    "failed": ("Could not download {f}: {e}", "No se ha podido descargar {f}: {e}"),
    "finished": ("Done. Files in {folder}", "Listo. Ficheros en {folder}"),
    "finished_errors": ("Finished with {n} file(s) missing. Choose Resume to try again.",
                        "Terminado, pero faltan {n} fichero(s). Elige Reanudar para reintentarlo."),
    "run_with": ("To use it with llama.cpp:", "Para usarlo con llama.cpp:"),
    "run_lms": ("In LM Studio, set the models folder to {folder}", "En LM Studio, pon como carpeta de modelos {folder}"),
    "installers": ("Installers are only downloaded; open them yourself to install.",
                   "Los instaladores solo se descargan; ábrelos tú para instalarlos."),
    "no_checksum": ("(published without checksum, not verified)", "(publicado sin suma de comprobación, sin verificar)"),
    "no_build": ("no build for this system", "sin versión para este sistema"),
    "get_at": ("get it at {url}", "descárgalo en {url}"),
    "run_cmd": ("install with: {cmd}", "se instala con: {cmd}"),
    "empty": ("Nothing downloaded yet.", "Todavía no hay descargas."),
    "complete": ("complete", "completo"), "partial": ("unfinished", "sin terminar"), "missing": ("missing", "falta"),
    "make_exec": ("Before opening it: {cmd}", "Antes de abrirlo: {cmd}"),
    "unknown": ("unknown", "desconocido"),
    "skipped": ("{repo} has no usable GGUF files and was skipped.", "{repo} no tiene ficheros GGUF utilizables y se ha omitido."),
    "not_here": ("{n} is not available for this system.", "{n} no está disponible para este sistema."),
    "verifying": ("Verifying", "Verificando"), "ok": ("OK", "OK"), "bad": ("DAMAGED", "DAÑADO"),
    "verify_ok": ("All files are correct.", "Todos los ficheros son correctos."),
    "verify_bad": ("{n} file(s) damaged, missing or unfinished. Choose Resume to download them again, or restore them from a second copy.",
                   "{n} fichero(s) dañados, ausentes o sin terminar. Elige Reanudar para volver a descargarlos, o recupéralos desde una segunda copia."),
    "ask_setting": ("Number to change, Enter to go back", "Número que quieres cambiar, Intro para volver"),
    "ask_value": ("New value for {k} (now: {v})", "Nuevo valor de {k} (ahora: {v})"),
    "options": ("Options: {o}", "Opciones: {o}"),
    "clear_list": ("Separate with commas. Type - to leave it empty.", "Separa con comas. Escribe - para dejarlo vacío."),
    "saved": ("Saved.", "Guardado."),
    "bad_value": ("Invalid value for {k}.", "Valor no válido para {k}."),
    "no_net": ("Could not reach {host}. Check your connection.", "No se puede conectar con {host}. Revisa la conexión."),
    "bad_cert": ("Could not verify the certificate of {host}. With Python from python.org on macOS, run "
                 "'Install Certificates.command' in its Applications folder. A proxy or a wrong clock also cause this.",
                 "No se puede verificar el certificado de {host}. Con el Python de python.org en macOS, ejecuta "
                 "'Install Certificates.command' en su carpeta de Aplicaciones. También ocurre con un proxy o el reloj mal puesto."),
    "http_401": ("{repo} does not exist or needs access. If it needs access, accept its terms on Hugging Face and set HF_TOKEN.",
                 "{repo} no existe o requiere acceso. Si lo requiere, acepta sus condiciones en Hugging Face y define HF_TOKEN."),
    "http_429": ("Too many requests to {host}. Wait a few minutes.", "Demasiadas peticiones a {host}. Espera unos minutos."),
    "http_err": ("{host} answered with error {c}.", "{host} ha respondido con el error {c}."),
    "bad_repo": ("Not a valid repository name: {repo}", "Nombre de repositorio no válido: {repo}"),
    "no_gguf": ("{repo} has no GGUF files.", "{repo} no tiene ficheros GGUF."),
    "no_version": ("{repo} has no version {q}. Available: {a}", "{repo} no tiene la versión {q}. Disponibles: {a}"),
    "unknown_soft": ("Unknown app: {n}. Available: {a}", "Aplicación desconocida: {n}. Disponibles: {a}"),
    "total": ("total", "total"),
    "s_folder": ("Download folder", "Carpeta de descargas"), "s_language": ("Language", "Idioma"),
    "s_memory_gb": ("Memory in GB (0 = detect)", "Memoria en GB (0 = detectar)"),
    "s_quality": ("Quality (larger or smaller files)", "Calidad (ficheros más o menos grandes)"),
    "s_results": ("Models per list", "Modelos por lista"),
    "s_keep_free_gb": ("Disk space to keep free (GB)", "Espacio de disco que se reserva (GB)"),
    "s_vision": ("Include image support", "Incluir soporte de imágenes"),
    "s_max_age_months": ("Maximum model age (months)", "Antigüedad máxima (meses)"),
    "s_publishers": ("Trusted publishers", "Publicadores de confianza"),
    "s_pinned": ("Pinned repositories", "Repositorios fijados"),
    "s_exclude": ("Hide names or tags containing", "Ocultar nombres o etiquetas con"),
}


class AppError(Exception):
    """An error with a message ready to show to the user."""


class HttpError(AppError):
    def __init__(self, message, code=0, limited=False):
        super().__init__(message)
        self.code, self.limited = code, limited


LANG = "en"


def t(key, **values):
    text = TEXT[key][1 if LANG == "es" else 0]
    return text.format(**values) if values else text


def set_language(value):
    global LANG
    if value == "auto":
        code = os.environ.get("LC_ALL") or os.environ.get("LC_MESSAGES") or os.environ.get("LANG") or ""
        if not code:
            try:
                code = locale.getlocale()[0] or ""
            except ValueError:
                code = ""
        value = "es" if code.lower().startswith(("es", "spanish")) else "en"
    LANG = value


# --------------------------------------------------------------------------
# Files on this computer
# --------------------------------------------------------------------------

def app_dir(kind):
    """Folder for our own files; kind is 'config' or 'cache'."""
    override = os.environ.get("OPENWEIGHTS_HOME")
    if override:
        return Path(override) / kind
    if os.name == "nt":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "open-weights" / kind
    base = os.environ.get(f"XDG_{kind.upper()}_HOME")
    return Path(base or Path.home() / f".{kind}") / "open-weights"


def read_json(path, default):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return data if isinstance(data, type(default)) else default
    except (OSError, ValueError):
        return default


def flush(stream):
    """Make sure the data is on the disk before a file is given its final name."""
    stream.flush()
    with contextlib.suppress(OSError):       # some disks and network folders do not support it
        os.fsync(stream.fileno())


def write_json(path, data, backup=None):
    """Replace a JSON file safely, keeping the previous one as a backup if asked."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as out:
        json.dump(data, out, indent=2, ensure_ascii=False)
        flush(out)
    if backup and path.exists():
        os.replace(path, backup)
    os.replace(tmp, path)


_locked = set()


@contextlib.contextmanager
def lock(folder):
    """Allow only one running script to change an archive. The system releases it if the script dies."""
    name = hashlib.sha256(str(Path(folder).resolve()).encode()).hexdigest()[:32]
    if name in _locked:
        yield
        return
    path = app_dir("cache") / "locks" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+b") as f:
        try:
            if fcntl:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            else:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise AppError(t("busy")) from None
        _locked.add(name)
        try:
            yield
        finally:
            _locked.discard(name)
            if not fcntl:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


def locked(function):
    """For functions whose first argument is the configuration."""
    @functools.wraps(function)
    def wrapper(config, *args, **kwargs):
        with lock(config.folder):
            return function(config, *args, **kwargs)
    return wrapper


def parse_setting(key, value):
    """Convert text to the type of the setting. Raises AppError if invalid."""
    default = DEFAULTS[key]
    try:
        if isinstance(default, bool):
            if isinstance(value, bool):
                return value
            low = str(value).strip().lower()
            if low in ("1", "true", "yes", "y", "on", "si", "sí", "s"):
                return True
            if low in ("0", "false", "no", "n", "off"):
                return False
            raise ValueError
        if isinstance(default, int):
            number = int(value)
            if number < 0 or (key in ("results", "max_age_months") and number == 0):
                raise ValueError
            return number
        if isinstance(default, list):
            items = value if isinstance(value, list) else re.split(r"[,\s]+", str(value))
            items = [str(i).strip() for i in items if str(i).strip() not in ("", "-")]
            if key == "publishers" and not items:
                raise ValueError
            if key == "systems" and (not items or set(items) - {"this", "all", *SYSTEMS}):
                raise ValueError
            if key == "apps" and set(items) - {a["id"] for a in SOFTWARE if "repo" in a}:
                raise ValueError
            return items
        value = str(value).strip()
        if key == "folder":
            value = value.strip("\"'")
            if value and not value.startswith("~"):
                value = str(Path(value).absolute())
        if not value or (key in CHOICES and value not in CHOICES[key]):
            raise ValueError
        return value
    except (TypeError, ValueError):
        raise AppError(t("bad_value", k=t("s_" + key))) from None


class Config:
    def __init__(self):
        self.path = app_dir("config") / "config.json"
        self.saved = {}
        for key, value in read_json(self.path, {}).items():
            if key in DEFAULTS:
                try:
                    self.saved[key] = parse_setting(key, value)
                except AppError:
                    pass
        self.override = {}

    def __getitem__(self, key):
        return self.override.get(key, self.saved.get(key, DEFAULTS[key]))

    def set(self, key, value):
        self.saved[key] = parse_setting(key, value)
        self.override.pop(key, None)
        write_json(self.path, self.saved)

    @property
    def folder(self):
        here = Path(__file__).resolve().parent
        if "folder" not in self.override and any((here / n).exists() for n in (MANIFEST, MANIFEST + ".bak")):
            return here          # the copy of this script that lives inside an archive
        return Path(self["folder"]).expanduser().absolute()

    def remember_folder(self):
        """So that later commands find an archive created with --folder."""
        if self.saved.get("folder") != self["folder"]:
            self.saved["folder"] = self["folder"]
            write_json(self.path, self.saved)

    @property
    def systems(self):
        names = self["systems"]
        return SYSTEMS if "all" in names else [system_key() if n == "this" else n for n in names]

    @property
    def memory(self):
        return self["memory_gb"] or detect_memory()


_memory = None


def detect_memory():
    """GB usable by models: NVIDIA video memory if there is any, otherwise RAM."""
    global _memory
    if _memory is None:
        _memory = max(1, round(_gpu_bytes() / GIB) or round(_ram_bytes() / GIB))
    return _memory


def _gpu_bytes():
    if platform.system() == "Darwin" or not shutil.which("nvidia-smi"):
        return 0
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10, check=True).stdout
        return sum(int(x) for x in out.split() if x.isdigit()) * 1024 ** 2
    except (OSError, subprocess.SubprocessError):
        return 0


def _ram_bytes():
    try:
        if platform.system() == "Darwin":
            return int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True,
                                      text=True, timeout=10, check=True).stdout)
        if os.name == "nt":
            class Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                    (n, ctypes.c_ulonglong) for n in ("total", "avail", "a", "b", "c", "d", "e")]
            status = Status()
            status.length = ctypes.sizeof(Status)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
            return status.total
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (OSError, ValueError, subprocess.SubprocessError):
        return 8 * GIB


def system_key():
    machine = platform.machine().lower()
    arch = "arm64" if machine in ("arm64", "aarch64") else "x64"
    return f"{platform.system().lower()}-{arch}"


def free_bytes(folder):
    folder = Path(folder)
    while not folder.exists() and folder != folder.parent:
        folder = folder.parent
    return shutil.disk_usage(folder).free


def is_fat(folder):
    """True on FAT32 disks, common in USB drives, which cannot hold files of 4 GB or more."""
    folder = Path(folder).absolute()
    while not folder.exists() and folder != folder.parent:
        folder = folder.parent
    folder = folder.resolve()
    try:
        if os.name == "nt":
            kind = ctypes.create_unicode_buffer(64)
            ctypes.windll.kernel32.GetVolumeInformationW(folder.anchor, None, 0, None, None, None, kind, 64)
            return kind.value.upper().startswith("FAT")
        if platform.system() == "Darwin":
            out = subprocess.run(["mount"], capture_output=True, text=True, timeout=10, check=True).stdout
            disks = re.findall(r" on (.+) \((\w+)", out)
        else:
            lines = Path("/proc/mounts").read_text(encoding="utf-8").splitlines()
            disks = [(x.split()[1].replace("\\040", " "), x.split()[2]) for x in lines]
        inside = [d for d in disks if folder == Path(d[0]) or Path(d[0]) in folder.parents]
        return bool(inside) and max(inside, key=lambda d: len(d[0]))[1] in ("msdos", "vfat")
    except (OSError, IndexError, subprocess.SubprocessError):
        return False


def check_disk(folder, sizes, need, config):
    """Raise AppError when the files will not fit in the folder."""
    free, keep = free_bytes(folder), config["keep_free_gb"] * 1e9
    print("\n" + t("need", need=human(need), free=human(free), left=human(max(0, free - need))))
    if need and need + keep > free:
        raise AppError(t("no_space", missing=human(need + keep - free), keep=config["keep_free_gb"]))
    if any(size >= 4 * GIB for size in sizes) and is_fat(folder):
        raise AppError(t("fat"))


def safe_path(root, relative):
    """Join a path that came from the network, refusing anything outside root."""
    parts = str(relative).split("/")
    if any(p in ("", ".", "..") or re.search(r'[\\:*?"<>|$`\x00-\x1f\x7f-\x9f]', p) for p in parts):
        raise AppError(t("failed", f=clean(relative), e="unsafe path"))
    return Path(root).joinpath(*parts)


# --------------------------------------------------------------------------
# Network
# --------------------------------------------------------------------------

class SafeRedirect(urllib.request.HTTPRedirectHandler):
    """Never send the token to another host, and never leave HTTPS."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None:
            old_url, new_url = urllib.parse.urlsplit(req.full_url), urllib.parse.urlsplit(newurl)
            if old_url.scheme == "https" and new_url.scheme != "https":
                raise urllib.error.URLError("insecure redirect")
            if old_url.netloc != new_url.netloc:
                new.remove_header("Authorization")
        return new


OPENER = urllib.request.build_opener(SafeRedirect)


def open_url(url, headers=None):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    token = os.environ.get("HF_TOKEN", "").strip()
    if token and url.startswith(HF + "/"):
        request.add_header("Authorization", f"Bearer {token}")
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if token and url.startswith(GITHUB_API + "/"):
        request.add_header("Authorization", f"Bearer {token}")
    return OPENER.open(request, timeout=60)


def explain(error, url, repo=""):
    host = urllib.parse.urlsplit(url).hostname
    if isinstance(error, urllib.error.HTTPError):
        code = error.code
        error.close()
        if repo and code in (401, 403, 404):
            return HttpError(t("http_401", repo=repo), code)
        if code == 429 or (code == 403 and "github" in host):
            return HttpError(t("http_429", host=host), code, limited=True)
        return HttpError(t("http_err", host=host, c=code), code)
    if isinstance(getattr(error, "reason", error), ssl.SSLCertVerificationError):
        return HttpError(t("bad_cert", host=host))
    return HttpError(t("no_net", host=host))


_refreshed = set()      # addresses already asked for in this run


def fetch(url, repo="", refresh=False):
    """GET with a cache on disk. Returns text."""
    refresh = refresh and url not in _refreshed
    _refreshed.add(url)
    cached = app_dir("cache") / (hashlib.sha256(url.encode()).hexdigest()[:32] + ".json")
    try:
        if not refresh and 0 <= time.time() - cached.stat().st_mtime < CACHE_HOURS * 3600:
            return cached.read_text(encoding="utf-8")
    except OSError:
        pass
    try:
        with open_url(url) as response:
            body = response.read().decode("utf-8")
    except (OSError, ValueError, http.client.HTTPException) as error:
        problem = explain(error, url, repo)
        if problem.limited and cached.exists():      # better an old answer than none
            return cached.read_text(encoding="utf-8")
        raise problem from None
    try:
        cached.parent.mkdir(parents=True, exist_ok=True)
        tmp = cached.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(body, encoding="utf-8")
        os.replace(tmp, cached)
    except OSError:
        pass
    return body


def fetch_json(url, repo="", refresh=False):
    try:
        return json.loads(fetch(url, repo, refresh))
    except ValueError:
        raise explain(None, url) from None


# --------------------------------------------------------------------------
# Catalog
# --------------------------------------------------------------------------

FIELDS = ("sha", "gated", "downloads", "createdAt", "pipeline_tag", "tags", "gguf", "trendingScore")
QUANT = re.compile(r"(?:^|[-_.])((?:UD-)?(?:I?Q\d(?:_[A-Z0-9]+)*|MXFP4|BF16|F16|F32))$", re.I)
SPLIT = re.compile(r"-(\d{5})-of-(\d{5})$")
HELPER = re.compile(r"(^|/)(mtp|dflash|dspark|draft|imatrix|engram)[-_./]", re.I)
DOCS = re.compile(r"^(README|LICEN[SC]E|NOTICE|USAGE_POLICY)[\w-]*(\.(md|txt))?$", re.I)
MIN_DOWNLOADS = 20000      # monthly; the archive skips models that hardly anyone uses
CODE = re.compile(r"cod(e|er|ing)\b|devstral|laguna", re.I)
LORA = re.compile(r"(^|[-_./])lora([-_./]|$)", re.I)
LINK = re.compile(r"(https?://)?(www\.)?(huggingface\.co|hf\.co)/", re.I)
REPO = re.compile(r"^[A-Za-z0-9][\w.-]*/[A-Za-z0-9_][\w.-]*$")


def check_repo(repo):
    repo = repo.strip()
    link = LINK.match(repo)
    if link:
        repo = "/".join(re.split(r"[?#]", repo[link.end():])[0].split("/")[:2])
    if not REPO.match(repo) or ".." in repo:
        raise AppError(t("bad_repo", repo=clean(repo)))
    return repo


def quant_bits(label):
    if label == "MXFP4":
        return 4
    found = re.search(r"Q(\d)|F(16|32)", label)
    return int(found.group(1) or found.group(2)) if found else 0


def to_files(tree):
    """Large files are published with their SHA-256; small ones with their git hash."""
    return [{"path": f["path"], "size": f.get("size", 0), "sha256": (f.get("lfs") or {}).get("oid"),
             "git": None if f.get("lfs") else f.get("oid")} for f in tree if f.get("type") == "file"]


def parse_variants(tree):
    """Group the files of a repository into downloadable versions."""
    files = to_files(tree)
    # Some models carry a large lookup table that engines read from disk, not memory.
    # The table is also published on its own, so a part of about the same size is that table.
    tables = [f["size"] for f in files if "engram" in f["path"].lower() and f["size"] > 4e9]
    groups, vision = {}, []
    for f in files:
        if not f["path"].lower().endswith(".gguf"):
            continue
        name = f["path"].rsplit("/", 1)[-1][:-5]
        if "mmproj" in name.lower():
            vision.append(f)
            continue
        if HELPER.search(f["path"]) or LORA.search(f["path"]):
            continue
        split = SPLIT.search(name)
        stem = SPLIT.sub("", name)
        group = groups.setdefault(stem, {"files": [], "parts": int(split.group(2)) if split else 1})
        group["files"].append(f)
    variants = {}
    for stem, group in groups.items():
        if len(group["files"]) != group["parts"]:
            continue
        found = QUANT.search(stem)
        label = found.group(1).upper() if found else clean(stem)
        bits = quant_bits(label) if found else 0
        if label in variants:        # two models in one repository
            label = clean(stem)
        group["files"].sort(key=lambda f: f["path"])
        size = sum(f["size"] for f in group["files"])
        table = max((f["size"] for f in group["files"][1:]
                     if any(abs(f["size"] - s) < s * 0.001 for s in tables)), default=0)
        variants.setdefault(label, {"label": label, "bits": bits, "size": size,
                                    "memory": size - table, "files": group["files"]})
    return sorted(variants.values(), key=lambda v: v["size"]), pick_vision(vision)


def pick_vision(files):
    for wanted in (r"[-_]F16$", r"BF16$", r"Q8_0$"):
        for f in files:
            if re.search(wanted, f["path"][:-5], re.I):
                return f
    return min(files, key=lambda f: f["size"]) if files else None


def memory_budget(memory_gb):
    """Bytes for the model itself; the rest is for its context and the system."""
    return memory_gb * GIB * 0.75


def pick_variant(variants, budget, quality, params):
    """Best version that fits, as close as possible to the target precision.

    Under 4 bits the loss is only acceptable in very large models.
    """
    minimum = 3 if params > 60e9 else 4
    if quality == "high":
        target = 8
    elif quality == "compact":
        target = 4
    else:
        target = 6 if params < 10e9 else 5 if params < 40e9 else 4
    usable = [v for v in variants if v["bits"] >= minimum and v["memory"] <= budget]
    below = [v for v in usable if v["bits"] <= target]
    if below:
        return max(below, key=lambda v: (v["bits"], v["size"]))
    return min(usable, key=lambda v: (v["bits"], v["size"])) if usable else None


def to_model(raw):
    gguf = raw.get("gguf") or {}
    tags = raw.get("tags") or []
    name = re.sub(r"[-_.]gguf$", "", raw["id"].split("/")[1], flags=re.I)
    base = next((x.split(":")[-1] for x in tags if x.startswith("base_model:")), "")
    base = base if REPO.match(base) and ".." not in base else ""
    return {
        "repo": raw["id"], "name": name, "sha": raw.get("sha") or "main",
        "downloads": raw.get("downloads") or 0, "trending": raw.get("trendingScore") or 0,
        "created": raw.get("createdAt") or "", "task": raw.get("pipeline_tag"),
        "chat": bool(gguf.get("chat_template")), "params": gguf.get("total") or 0, "context": gguf.get("context_length") or 0,
        "license": next((x[8:] for x in tags if x.startswith("license:")), "?"),
        "base": base, "lab": (base or raw["id"]).split("/")[0].lower(), "gated": bool(raw.get("gated")),
        "tags": tags, "family": re.sub(r"[-_](mtp|qat|i?q\d_).*$|[-_]\d{4}$", "", name.lower()),
    }


def age_months(model):
    try:
        created = datetime.fromisoformat(model["created"][:10]).replace(tzinfo=timezone.utc)
    except ValueError:
        return 0
    return max(0, (datetime.now(timezone.utc) - created).days / 30.4)


def list_models(refresh=False, **query):
    params = [("filter", "gguf"), ("direction", "-1")] + list(query.items()) + [("expand[]", f) for f in FIELDS]
    return [to_model(m) for m in fetch_json(f"{HF}/api/models?{urllib.parse.urlencode(params)}", refresh=refresh)]


def load_details(model, refresh=False):
    """Add the list of files. The commit is pinned so files cannot change midway."""
    repo = model["repo"]
    url = f"{HF}/api/models/{repo}/tree/{model['sha']}?recursive=true"
    tree = fetch_json(url, repo, refresh)
    model["variants"], model["mmproj"] = parse_variants(tree)
    model["files"] = to_files(tree)
    return model


def get_model(repo, refresh=False):
    repo = check_repo(repo)
    query = urllib.parse.urlencode([("expand[]", f) for f in FIELDS])
    return load_details(to_model(fetch_json(f"{HF}/api/models/{repo}?{query}", repo, refresh)), refresh)


def score(model, budget):
    """Popular now, recent, and making good use of the available memory."""
    fill = min(1, model["params"] * 0.6 / budget) if model["task"] not in KINDS["embeddings"] | KINDS["speech"] else 0
    return (math.log10(model["downloads"] + 1) + 0.7 * math.log10(model["trending"] + 1)
            - 0.12 * age_months(model) + 4 * fill)


def recommend(config, memory_gb, kind="chat", refresh=False, limit=None, pinned=True):
    limit = limit or config["results"]
    budget = memory_budget(memory_gb)
    publishers = config["publishers"]
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        lists = list(pool.map(lambda p: list_models(refresh, author=p, sort="downloads", limit=200), publishers))
        best = {}
        for found in lists:
            local = {}
            for m in found:
                if not _wanted(m, kind, config, budget):
                    continue
                current = local.get(m["family"])
                if current is None or m["downloads"] > current["downloads"]:
                    local[m["family"]] = m
            for family, m in local.items():       # earlier publishers win
                best.setdefault(family, m)
        ranked = sorted(best.values(), key=lambda m: score(m, budget), reverse=True)
        result = _detailed(pool, [{"repo": r} for r in config["pinned"]] if kind == "chat" and pinned else [],
                           lambda m: get_model(m["repo"], refresh))
        for m in result:
            m["choice"] = choose(m, config, memory_gb) or closest(m)
            if not m["choice"]:
                print(yellow(t("skipped", repo=m["repo"])), file=sys.stderr)
        result = [m for m in result if m["choice"]]
        seen = {m["repo"] for m in result}
        ranked = [m for m in ranked if m["repo"] not in seen]
        # File lists are requested in small batches until there are enough models.
        while ranked and len(result) < limit:
            batch, ranked = ranked[:limit], ranked[limit:]
            for m in _detailed(pool, batch, lambda m: load_details(m, refresh)):
                m["choice"] = choose(m, config, memory_gb)
                if m["choice"] and len(result) < limit:
                    result.append(m)
    return result


def _wanted(m, kind, config, budget):
    labels = " ".join([m["repo"], *m["tags"]]).lower()
    if any(word.lower() in labels for word in config["exclude"]):
        return False
    if kind != "chat":
        return m["task"] in KINDS[kind]
    if m["task"] is not None and m["task"] not in KINDS["chat"]:
        return False
    # 0.45 bytes per parameter is about 3 bits; the margin covers on-disk tables.
    return m["chat"] and bool(m["context"]) and age_months(m) <= config["max_age_months"] and m["params"] * 0.45 <= budget * 1.5


def _detailed(pool, models, function):
    """Run function on each model; skip broken repositories, stop if offline."""
    done = []
    for future in [pool.submit(function, m) for m in models]:
        try:
            done.append(future.result())
        except HttpError as error:
            if error.code not in (401, 403, 404):
                raise
        except AppError:
            pass
    return done


def choose(model, config, memory_gb):
    budget = memory_budget(memory_gb)
    if config["vision"] and model["mmproj"]:
        budget -= model["mmproj"]["size"]
    return pick_variant(model["variants"], budget, config["quality"], model["params"])


def closest(model):
    """When nothing fits: the smallest version of reasonable quality."""
    good = [v for v in model["variants"] if v["bits"] >= 4] or model["variants"]
    return good[0] if good else None


# --------------------------------------------------------------------------
# Downloads
# --------------------------------------------------------------------------

class Library:
    """The archive: a folder with files and a record of what each one is."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.path = self.folder / MANIFEST
        self.backup = self.folder / (MANIFEST + ".bak")
        data, self.recovered = self._read(self.path), False
        if data is None and (self.path.exists() or self.backup.exists()):
            data, self.recovered = self._read(self.backup), True
            if data is None:
                raise AppError(t("bad_record", f=self.path))
            print(yellow(t("old_record")), file=sys.stderr)
        data = data or {"files": {}, "models": {}}
        self.files = {p: e for p, e in data["files"].items() if self._valid(p, e)}
        self.models = {k: m for k, m in data["models"].items() if self._valid_model(m)}
        # Entries that are not valid are never used, but they are kept: they may be the only trace of a file.
        self.other_files = {p: e for p, e in data["files"].items() if p not in self.files}
        self.other_models = {k: m for k, m in data["models"].items() if k not in self.models}
        self.ignored = len(self.other_files) + len(self.other_models)
        budget = data.get("budget")
        self.budget = budget if isinstance(budget, (int, float)) and budget > 0 else 0

    @staticmethod
    def _read(path):
        """Contents of a record, or None if it is missing or damaged."""
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data["files"], dict) and isinstance(data["models"], dict) else None
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def _valid(self, path, entry):
        """The record may come from a disk that is not ours, so nothing in it is trusted."""
        try:
            safe_path(self.folder, path)
            return (path.startswith(("models/", "software/")) and entry["path"] == path
                    and isinstance(entry["size"], int) and entry["size"] >= 0 and entry["url"].startswith(SOURCES)
                    and all(x is None or re.fullmatch(r"[0-9a-f]{40,64}", x) for x in (entry["sha256"], entry.get("git"))))
        except (AppError, AttributeError, KeyError, TypeError):
            return False

    @staticmethod
    def _valid_model(m):
        return (isinstance(m, dict) and all(isinstance(m.get(k), str) for k in ("name", "repo", "kind", "version", "license"))
                and isinstance(m.get("memory"), (int, float)) and isinstance(m.get("files"), list)
                and all(isinstance(m.get(k, ""), str) for k in ("family", "lab"))
                and isinstance(m.get("role"), list) and len(m["role"]) == 2 and isinstance(m["role"][0], str)
                and all(isinstance(p, str) for p in m["files"]))

    def add(self, items):
        for item in items:
            if self.changed(item):       # what was downloaded belongs to another version
                part_path(safe_path(self.folder, item["path"])).unlink(missing_ok=True)
            self.files[item["path"]] = {**item, "done": False}
        self.save()

    def changed(self, item):
        """True if the record is about different contents than the item."""
        old = self.files.get(item["path"])
        if not old:
            return False
        for kind in ("sha256", "git"):
            if item.get(kind) and old.get(kind):
                return old[kind] != item[kind]
        return False

    def save(self):
        write_json(self.path, {"format": 1, "budget": self.budget, "models": {**self.other_models, **self.models},
                               "files": {**self.other_files, **self.files}},
                   None if self.recovered else self.backup)      # never replace a good backup with a damaged record
        self.recovered = False

    def state(self, path):
        entry = self.files.get(path)
        if not entry:
            return "missing"
        if not entry.get("done"):
            return "partial"
        try:
            return "complete" if safe_path(self.folder, path).stat().st_size == entry["size"] else "missing"
        except OSError:
            return "missing"

    def is_whole(self, model):
        return all(self.state(p) == "complete" for p in model["files"])

    def unrecorded(self):
        """Files that belong to a model but are not in the record."""
        return sorted({p for m in self.models.values() for p in m["files"] if p not in self.files})

    def pending(self):
        return [f for p, f in self.files.items() if self.state(p) == "partial"]

    def is_complete(self, item):
        return item["path"] in self.files and not self.changed(item) and self.state(item["path"]) == "complete"

    def remaining(self, item):
        if self.is_complete(item):
            return 0
        if self.changed(item):
            return item["size"]
        part = part_path(safe_path(self.folder, item["path"]))
        return max(0, item["size"] - (part.stat().st_size if part.exists() else 0))

    def size(self):
        return sum(f["size"] for f in self.files.values())

    def delete(self, keys):
        """Delete models, or software files, from the disk. Files shared with other models stay."""
        paths = {p for k in keys for p in (self.models.pop(k)["files"] if k in self.models else [k])}
        used = {p for m in self.models.values() for p in m["files"]}
        for path in sorted(paths - used):
            if self.files.pop(path, None):
                target = safe_path(self.folder, path)
                target.unlink(missing_ok=True)
                part_path(target).unlink(missing_ok=True)
        self.save()


def part_path(target):
    return target.with_name(target.name + ".part")


def hub_item(repo, sha, f):
    return {"path": f"models/{repo}/{f['path']}", "size": f["size"], "sha256": f["sha256"], "git": f["git"],
            "url": f"{HF}/{repo}/resolve/{sha}/{urllib.parse.quote(f['path'])}"}


def make_pick(model, variant, config, role="r_manual", kind="chat", **values):
    """Everything that goes into the archive for one model."""
    files = list(variant["files"])
    vision = model["mmproj"] if config["vision"] else None
    if vision:
        files.append(vision)
    docs = [hub_item(model["repo"], model["sha"], f) for f in model["files"] if DOCS.match(f["path"])]
    items = [hub_item(model["repo"], model["sha"], f) for f in files] + docs
    if model["base"] and model["base"] != model["repo"]:
        try:                      # the license is often only in the original repository
            base = get_model(model["base"])
            items += [hub_item(base["repo"], base["sha"], f) for f in base["files"] if DOCS.match(f["path"])]
        except AppError:
            pass
    prefix = f"models/{model['repo']}/"
    record = {"name": clean(model["name"]), "repo": model["repo"], "kind": kind, "version": variant["label"],
              "license": clean(model["license"]), "created": model["created"][:10], "family": model["family"],
              "lab": model["lab"], "memory": needed_memory(model, variant, config), "role": [role, values],
              "main": prefix + variant["files"][0]["path"], "vision": prefix + vision["path"] if vision else None,
              "files": [i["path"] for i in items]}
    return {"key": f"{model['repo']}@{variant['label']}", "record": record, "items": items}


def original_pick(model):
    """The original weights a model was made from, without duplicated formats."""
    if not model["base"]:
        return None
    try:
        base = get_model(model["base"])
    except AppError:
        return None
    if base["gated"] and not os.environ.get("HF_TOKEN"):
        print(yellow(t("gated_original", repo=base["repo"])), file=sys.stderr)
        return None
    names = [f["path"] for f in base["files"]]
    split = any(re.match(r"model.*\.safetensors$", n) for n in names)
    files = [f for f in base["files"] if not re.match(r"(original|metal|onnx|\.)", f["path"])
             and not re.search(r"\.(gguf|pth|bin|onnx|h5|msgpack|png|jpe?g|gif|mp4|pdf)$", f["path"], re.I)
             and not (split and f["path"].startswith("consolidated"))]
    if not any(f["path"].endswith(".safetensors") for f in files):
        return None
    items = [hub_item(base["repo"], base["sha"], f) for f in files]
    record = {"name": clean(base["repo"].split("/")[1]), "repo": base["repo"], "kind": "original", "version": "safetensors",
              "license": clean(base["license"]), "created": base["created"][:10], "family": model["family"],
              "lab": model["lab"], "memory": 0, "role": ["r_original", {}], "main": None, "vision": None,
              "files": [i["path"] for i in items]}
    return {"key": f"{base['repo']}@original", "record": record, "items": items}


def place(picks, library):
    """If a published file changed, keep both: the new one goes to a folder named after its revision."""
    placed = []
    for pick in picks:
        moved, record, items = {}, pick["record"], pick["items"]
        groups = {}                 # the parts of a model stay together; each document goes on its own
        for item in items:
            repo, name = repo_of(item), item["path"].rsplit("/", 1)[-1]
            if repo:
                groups.setdefault((repo, name if DOCS.match(name) else ""), []).append(item)
        for (repo, _), group in groups.items():
            if not any(library.changed(i) for i in group):
                continue
            prefix = f"models/{repo}/"

            def inside(item, folder, prefix=prefix):
                return {**item, "path": prefix + folder + item["path"][len(prefix):]}
            stored = sorted({p[len(prefix):].split("/")[0] + "/" for p in library.files if p.startswith(prefix + "rev-")})
            same = [f for f in stored if all(inside(i, f)["path"] in library.files and not library.changed(inside(i, f))
                                             for i in group)]
            folder = same[0] if same else f"rev-{group[0]['url'][len(HF) + 1:].split('/')[3][:8]}/"
            moved.update({i["path"]: inside(i, folder)["path"] for i in group})
        if moved:
            items = [{**i, "path": moved.get(i["path"], i["path"])} for i in items]
            record = {**record, "files": [i["path"] for i in items],
                      **{k: moved.get(record[k], record[k]) for k in ("main", "vision")}}
            if record["main"] != pick["record"]["main"]:
                pick = {**pick, "key": f"{pick['key']}@{record['main'].split('/')[3]}"}
        placed.append({**pick, "items": items, "record": record})
    return placed


class Progress:
    """One line with the current file and the total."""

    def __init__(self, total, count):
        self.total, self.count = max(total, 1), count
        self.received = 0
        self.tty = sys.stdout.isatty()
        self.samples = []
        self.last = 0

    def start(self, index, name, size, have):
        self.index, self.name, self.size, self.have = index, name.rsplit("/", 1)[-1], max(size, 1), have
        self.last = 0
        self.step = -1

    def advance(self, amount):
        self.have += amount
        self.received += amount
        self.draw()

    def draw(self, force=False):
        now = time.monotonic()
        if not force and now - self.last < 0.2:
            return
        self.last = now
        self.samples = [s for s in self.samples if now - s[0] < 10] + [(now, self.received)]
        span = now - self.samples[0][0]
        speed = (self.received - self.samples[0][1]) / span if span > 0.5 else 0
        part = min(1, self.have / self.size)
        left = human_time((self.total - self.received) / speed) if speed else "--:--"
        text = (f"{part:4.0%}  {human(self.have)}/{human(self.size)}  {human(speed)}/s  "
                f"{t('total')} {min(1, self.received / self.total):.0%}, {left}")
        head = f"[{self.index}/{self.count}] "
        if not self.tty:
            if int(part * 10) > self.step:
                self.step = int(part * 10)
                print(f"{head}{self.name} {text}", flush=True)
            return
        width = shutil.get_terminal_size((80, 24)).columns - 1
        room = width - len(head) - len(text) - 2
        bar_width = min(24, max(0, room - 13))
        name_width = max(0, room - bar_width - 1)
        name = shorten(self.name, name_width).ljust(name_width)
        filled = int(part * bar_width)
        line = f"{head}{name} {'█' * filled}{'░' * (bar_width - filled)} {text}"
        sys.stdout.write("\r" + line[:width].ljust(width))
        sys.stdout.flush()

    def end(self):
        self.draw(force=True)
        if self.tty:
            print()


class Digest:
    """SHA-256 of a file and, when it is what was published, also its git hash."""

    def __init__(self, item):
        self.sha256 = hashlib.sha256()
        self.git = hashlib.sha1(b"blob %d\0" % item["size"]) if item.get("git") else None  # noqa: S324
        self.item = item

    def update(self, block):
        self.sha256.update(block)
        if self.git:
            self.git.update(block)

    def matches(self):
        if self.item["sha256"]:
            return self.sha256.hexdigest() == self.item["sha256"]
        return not self.git or self.git.hexdigest() == self.item["git"]


def hash_file(path, digest):
    with open(path, "rb") as f:
        while True:
            block = f.read(CHUNK)
            if not block:
                return digest
            digest.update(block)


def download_file(item, target, progress):
    """Download one file, resuming and verifying it. Returns its SHA-256. Raises AppError or OSError."""
    part = part_path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    digest, have = Digest(item), 0
    if part.exists():
        have = part.stat().st_size
        if have > item["size"]:
            part.unlink()
            have = 0
        elif have:
            hash_file(part, digest)
    failures = 0
    with open(part, "ab") as out:       # outside the retries: a local error is not a network error
        while have < item["size"]:
            before = have
            try:
                headers = {"Range": f"bytes={have}-"} if have else {}
                with open_url(item["url"], headers) as response:
                    if have and response.status != 206:      # the server ignored the range
                        progress.total += have
                        progress.have -= have
                        digest, have = Digest(item), 0
                        out.truncate(0)
                    while have <= item["size"]:
                        block = response.read(CHUNK)
                        if not block:
                            break
                        try:
                            out.write(block)
                            out.flush()
                        except OSError as error:
                            raise AppError(str(error)) from None
                        digest.update(block)
                        have += len(block)
                        progress.advance(len(block))
                if have < item["size"]:
                    raise ConnectionError("incomplete")
            except AppError:
                raise
            except Exception as error:  # urllib can raise many types when a connection drops
                code = getattr(error, "code", None)
                if code is not None and code < 500 and code not in (408, 416, 429):
                    raise explain(error, item["url"], repo_of(item)) from None
                failures = 1 if have > before else failures + 1
                if failures >= MAX_RETRIES or isinstance(getattr(error, "reason", None), ssl.SSLCertVerificationError):
                    raise explain(error, item["url"]) from None
                wait = min(30, 2 ** failures)
                print("\n" + t("retry", s=wait))
                time.sleep(wait)
        flush(out)
    if have != item["size"] or not digest.matches():
        part.unlink()
        raise AppError(t("checksum_bad", f=clean(item["path"])))
    os.replace(part, target)
    return digest.sha256.hexdigest()


def repo_of(item):
    return "/".join(item["url"][len(HF) + 1:].split("/")[:2]) if item["url"].startswith(HF + "/") else ""


def download(items, config, ask=True, models=None, brief=False):
    with lock(config.folder):
        return _download(items, config, ask, models, brief)


def _download(items, config, ask=True, models=None, brief=False):
    """Show the summary, check the space, and download. Returns True if all went well."""
    library = Library(config.folder)
    items = list({i["path"]: i for i in items}.values())
    for item in [i for i in items if library.changed(i) and library.state(i["path"]) == "complete"]:
        print(yellow(t("kept", f=clean(item["path"]))))
        items.remove(item)
    if not brief:
        print(f"\n{bold(t('summary'))}")
        for item in items:
            if item["size"] < 1e6 and len(items) > 1:
                continue
            note = f"  ({t('done_already')})" if library.is_complete(item) else ""
            note += "" if item["sha256"] or item.get("git") else "  " + t("no_checksum")
            print(f"  {human(item['size']):>9}  {clean(item['path'])}{note}")
        small = sum(i["size"] < 1e6 for i in items) if len(items) > 1 else 0
        if small:
            print(dim(f"  {'':>9}  {t('small_files', n=small)}"))
    todo = [i for i in items if not library.is_complete(i)]
    need = sum(library.remaining(i) for i in todo)
    check_disk(config.folder, [i["size"] for i in todo], need, config)
    if todo and ask and not yes(t("confirm"), default=True):
        print(t("cancelled"))
        return False
    for key, record in (models or {}).items():
        library.models[key] = {"added": datetime.now().strftime("%Y-%m-%d"), "online": True, **record}
    library.add(todo)
    progress, errors = Progress(need, len(todo)), 0
    try:
        for index, item in enumerate(todo, 1):
            target = safe_path(config.folder, item["path"])
            progress.start(index, clean(item["path"]), item["size"], item["size"] - library.remaining(item))
            try:
                sha256 = download_file(item, target, progress)
                progress.end()
                library.files[item["path"]].update(done=True, sha256=sha256)
                library.save()
            except (AppError, OSError) as error:
                errors += 1
                print("\n" + red(t("failed", f=clean(item["path"]), e=error)))
    except KeyboardInterrupt:
        print("\n" + yellow(t("paused")))
        return False
    finally:
        write_index(library)
    if errors:
        print("\n" + yellow(t("finished_errors", n=errors)))
        return False
    print("\n" + green(t("finished", folder=config.folder)))
    print(t("open_index", f=INDEX))
    return True


def sync(source, target_folder, config, ask=True):
    """Copy to another archive the files it lacks, checking each one as it is read."""
    source, target_folder = Path(source), Path(target_folder)
    if source.resolve() == target_folder.resolve():
        raise AppError(t("same_folder"))
    with lock(target_folder):
        return _sync(Library(source), Library(target_folder), config, ask)


def _sync(source, target, config, ask):
    if not source.files:
        raise AppError(t("no_archive", f=source.folder))
    todo, bad = [], source.ignored
    if bad:
        print(red(t("bad_entries", n=bad)))
    for path in source.unrecorded():
        bad += 1
        print(red(t("source_bad", f=clean(path))))
    for path, entry in source.files.items():
        if path in target.files and target.changed(entry):
            bad += 1                     # never mix versions, not even to repair
            print(yellow(t("differs", f=clean(path))))
        elif target.state(path) != "complete":
            if source.state(path) == "complete" and entry["sha256"]:
                todo.append(entry)
            else:
                bad += 1
                print(red(t("source_bad", f=clean(path))))
    new_models = {k: m for k, m in source.models.items() if k not in target.models}
    need = sum(e["size"] for e in todo)
    if todo:
        check_disk(target.folder, [e["size"] for e in todo], need, config)
        if ask and not yes(t("confirm"), default=True):
            print(t("cancelled"))
            return False
    # Everything is recorded before copying, so an interrupted copy knows what it lacks.
    target.models.update(new_models)
    for path, entry in source.files.items():
        target.files.setdefault(path, {**entry, "done": False})
    target.budget = target.budget or source.budget
    target.save()
    if not todo:
        write_index(target)
        print(yellow(t("up_to_date")) if bad else green(t("up_to_date")))
        return not bad
    progress, done = Progress(need, len(todo)), 0
    try:
        for index, entry in enumerate(todo, 1):
            progress.start(index, clean(entry["path"]), entry["size"], 0)
            good = copy_file(entry, source.folder, target.folder, progress)
            progress.end()
            if good:
                target.files[entry["path"]] = dict(entry)
                target.save()
                done += 1
            else:
                bad += 1
                print(red(t("source_bad", f=clean(entry["path"]))))
    except KeyboardInterrupt:
        print("\n" + yellow(t("cancelled")))
        return False
    finally:
        write_index(target)
    print("\n" + (yellow if bad else green)(t("copied", n=done, f=target.folder)))
    return not bad


def copy_file(entry, source, target, progress):
    """Copy one file. Returns False if the source is unreadable or is not what it should be."""
    goal = safe_path(target, entry["path"])
    part = goal.with_name(goal.name + ".copy")       # leaves an interrupted download alone
    goal.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    try:
        reader = open(safe_path(source, entry["path"]), "rb")
    except OSError:
        return False
    try:
        with reader, open(part, "wb") as out:
            while True:
                try:
                    block = reader.read(CHUNK)
                except OSError:                 # an unreadable sector
                    return False
                if not block:
                    break
                out.write(block)
                digest.update(block)
                progress.advance(len(block))
            flush(out)
        if digest.hexdigest() != entry["sha256"]:
            return False
        os.replace(part, goal)
        return True
    finally:
        part.unlink(missing_ok=True)


def looks_finished(library, entry):
    try:
        size = safe_path(library.folder, entry["path"]).stat().st_size
    except OSError:
        return False
    return size == entry["size"] and bool(entry["sha256"] or entry.get("git"))


@locked
def verify(config):
    """Compare every file with its checksum. An unreadable file counts as damaged and does not stop the check."""
    library = Library(config.folder)
    if not library.files:
        raise AppError(t("no_archive", f=config.folder))
    bad = library.ignored
    if bad:
        print(red(t("bad_entries", n=bad)))
    for path in library.unrecorded():
        print(f"{clean(path)}: {red(t('missing'))}")
        bad += 1
    marked = False
    try:
        for path, entry in library.files.items():
            if not entry.get("done") and not looks_finished(library, entry):
                print(f"{clean(path)}: {yellow(t('partial'))}")
                bad += 1
                continue
            print(f"{t('verifying')} {clean(path)}... ", end="", flush=True)
            again = not entry.get("done")       # it failed before, perhaps only because of a bad cable
            state = "complete" if again else library.state(path)
            if state == "complete":
                try:
                    digest = hash_file(safe_path(config.folder, path),
                                       Digest({**entry, "git": None if entry["sha256"] else entry.get("git")}))
                    state = "ok" if digest.matches() else "bad"
                except OSError:
                    state = "bad"
            elif safe_path(config.folder, path).exists():
                state = "bad"                   # the size is wrong
            print((green if state == "ok" else red)(t(state)))
            if state != "ok":
                bad += 1
            if state == "ok" and again:
                entry.update(done=True, sha256=digest.sha256.hexdigest())
                marked = True
            elif state != "ok" and not again:
                entry["done"] = False
                marked = True
    finally:
        if marked:
            try:
                library.save()
                write_index(library)
            except OSError as error:            # for example, a write-protected disk
                print(yellow(error), file=sys.stderr)
    print(yellow(t("verify_bad", n=bad)) if bad else green(t("verify_ok")))
    return not bad


# --------------------------------------------------------------------------
# The archive: what to keep, and how to find it again without internet
# --------------------------------------------------------------------------

INDEX = "START-HERE.html"
TIERS = [8, 16, 32, 64, 128, 256, 512]
ROUNDS = 4


def plan(config, budget, library, refresh=False):
    """Choose a balanced collection for a disk budget in bytes. Returns a list of picks.

    Models for the memory of this computer go first, then for the others: hardware
    changes, and what is not saved now may not be available later.
    """
    left = [budget - library.size()]
    picks = []
    families = {m.get("family") for m in library.models.values()}
    labs = [m.get("lab") for m in library.models.values() if m["kind"] == "chat"]
    kinds = {m.get("kind") for m in library.models.values()}
    roles = {tuple(m["role"])[0] for m in library.models.values() if isinstance(m.get("role"), list) and m["role"]}

    def take(model, role, kind="chat", **values):
        pick = make_pick(model, model["choice"], config, role, kind, **values)
        size = sum(i["size"] for i in pick["items"])
        if size > left[0]:
            return False
        left[0] -= size
        picks.append({**pick, "model": model, "size": size})
        families.add(model["family"])
        if kind == "chat":
            labs.append(model["lab"])
        return True

    def best(models, limit):
        """Best ranked model, giving way to labs that are not represented yet."""
        fits = [m for m in models if m["family"] not in families and needed_disk(m, m["choice"], config) <= limit]
        return min(fits, key=lambda m: fits.index(m) + labs.count(m["lab"]) / 2) if fits else None

    def get_apps():
        try:
            return software_pick(config, budget, refresh)
        except HttpError as error:
            if not error.limited:
                raise
            print(yellow(t("no_software", e=error)), file=sys.stderr)
            return []

    software = [] if library.files else get_apps()
    left[0] -= sum(i["size"] for i in software)
    tiers = {}
    for gb in TIERS:
        if gb * GIB * 0.3 <= left[0]:
            found = recommend(config, gb, refresh=refresh, limit=12, pinned=False)
            # What needs under 40% of the memory already belongs to a smaller tier.
            tiers[gb] = [m for m in found if m["downloads"] >= MIN_DOWNLOADS
                         and (gb == TIERS[0] or needed_memory(m, m["choice"], config) > gb * GIB * 0.4)]
    for repo in config["pinned"]:
        try:
            model = get_model(repo, refresh)
        except HttpError as error:
            if error.code not in (401, 403, 404):
                raise
            continue
        model["choice"] = choose(model, config, config.memory) or closest(model)
        if model["choice"] and model["family"] not in families:
            take(model, "r_pinned")
    first = best(tiers.get(TIERS[0], []), left[0])
    if first and not library.models:
        take(first, "r_tier", n=TIERS[0])
    for kind in ("embeddings", "speech"):
        if kind not in kinds:
            model = best(recommend(config, 16, kind, refresh, limit=6), left[0] * 0.1)
            if model:
                take(model, "r_" + kind, kind)
    order = sorted(tiers, key=lambda gb: abs(math.log2(gb / config.memory)))
    for number in range(ROUNDS):
        for gb in order:
            model = best(tiers[gb], min(left[0], budget * 0.5))
            if model:
                take(model, "r_tier", n=gb)
        if number == 0:
            if "r_code" not in roles:
                coders = [m for gb in order for m in tiers[gb] if CODE.search(m["name"])]
                model = best(coders, min(left[0], budget * 0.3))
                if model:
                    take(model, "r_code")
            if config["originals"]:
                for pick in [p for p in picks if p["record"]["kind"] == "chat"]:
                    original = original_pick(pick["model"])
                    size = sum(i["size"] for i in original["items"]) if original else 0
                    if original and size <= min(left[0], budget * 0.25):
                        left[0] -= size
                        picks.append({**original, "size": size})
    if picks and library.files:              # new models often need a newer engine
        software = [i for i in get_apps() if not library.is_complete(i)]
        if sum(i["size"] for i in software) > left[0]:
            software = [i for i in software if "/llamacpp/" in i["path"]]
    if software:
        picks.append({"key": None, "record": None, "items": software, "size": sum(i["size"] for i in software)})
    return picks


def software_pick(config, budget, refresh=False):
    """llama.cpp for every system, so the archive works on other computers, and the chosen apps."""
    items = []
    for app in SOFTWARE:
        if app["id"] not in config["apps"]:
            continue
        for system in SYSTEMS if app["id"] == "llamacpp" else config.systems:
            item = find_release(app, refresh, system)
            if item and (app["id"] == "llamacpp" or item["size"] < budget * 0.05):
                items.append(item)
    return list({i["path"]: i for i in items}.values())


def role_name(record):
    if not record:
        return t("r_app")
    try:
        key, values = record["role"]
        return t(key, **values)
    except (KeyError, TypeError, ValueError):
        return ""


def print_plan(picks, total, budget):
    width = max(18, min(44, shutil.get_terminal_size((100, 24)).columns - 58))
    print(f"\n{bold(t('plan_title'))}\n")
    print(bold(f"  #  {t('h_role'):<21} {t('h_model'):<{width}} {t('h_disk'):>9} {t('h_mem'):>9}  {t('h_lic')}"))
    for number, p in enumerate(picks, 1):
        record = p["record"]
        apps = ", ".join(sorted({i["path"].split("/")[1] for i in p["items"]})) if not record else ""
        name = record["name"] if record else apps
        memory = human(record["memory"]) if record and record["memory"] else "-"
        license_name = record["license"] if record else ""
        row = f" {number:>2}  {role_name(record):<21} "
        if len(name) > width:
            print(row + name)
            row, name = " " * len(row), ""
        print(f"{row}{name:<{width}} {human(p['size']):>9} {memory:>9}  "
              f"{t('custom') if license_name in ('other', '?') else license_name}")
    if any(p["record"] and p["record"]["license"] in ("other", "?") for p in picks):
        print(dim(t("custom_note")))
    print("\n" + t("plan_total", size=human(total), budget=human(budget)))


def save_picks(picks, config, ask=True, brief=False):
    picks = place(picks, Library(config.folder))
    items = [i for p in picks for i in p["items"]]
    return download(items, config, ask, {p["key"]: p["record"] for p in picks if p["key"]}, brief)


@locked
def create(config, budget, ask=True, dry_run=False, refresh=False, remember=True):
    """Propose a collection, let the user trim it, and download it."""
    library = Library(config.folder)
    print("\n" + dim(t("planning", size=human(budget))))
    picks = plan(config, budget, library, refresh)
    if not any(p["record"] for p in picks):
        print(t("plan_empty", size=human(max(0, budget - library.size()))))
        return not dry_run and bool(library.files)
    while True:
        print_plan(picks, library.size() + sum(p["size"] for p in picks), budget)
        if dry_run:
            return True
        if not ask:
            break
        answer = prompt("\n" + t("ask_plan"))
        if not answer:
            break
        if answer.lower() in ("q", "0"):
            print(t("cancelled"))
            return False
        numbers = parse_selection(answer, len(picks))
        if not numbers:
            print(yellow(t("bad_pick")))
            continue
        picks = [p for n, p in enumerate(picks, 1) if n not in numbers]
        if not picks:
            print(t("cancelled"))
            return False
    # The space is checked before anything is written.
    library = Library(config.folder)
    picks = place(picks, library)
    items = [i for p in picks for i in p["items"]]
    check_disk(config.folder, [i["size"] for i in items], sum(library.remaining(i) for i in items), config)
    library.budget = budget
    library.save()
    if remember:
        config.remember_folder()
    good = save_picks(picks, config, ask=False, brief=True)
    if good:
        print(t("advise"))
    return good


def check_online(library):
    """Mark the models that can no longer be downloaded. Returns their names."""
    def is_online(model):
        try:
            fetch_json(f"{HF}/api/models/{check_repo(model['repo'])}", refresh=True)
            return True
        except HttpError as error:
            if error.code in (401, 403, 404, 410):
                return False
            raise
    models = [m for m in library.models.values() if m.get("repo")]
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        for model, online in zip(models, list(pool.map(is_online, models))):
            model["online"] = online
    library.save()
    return sorted({m["name"] for m in models if not m["online"]})


@locked
def update(config, ask=True, budget=None):
    """Report withdrawn models and add new ones. Nothing archived is replaced or deleted."""
    library = Library(config.folder)
    if not library.files:
        raise AppError(t("no_archive", f=config.folder))
    print("\n" + dim(t("checking_online")))
    gone = check_online(library)
    print(yellow(t("vanished", n=", ".join(gone))) if gone else green(t("all_online")))
    write_index(library)
    current = library.budget or library.size()
    if ask and not budget:
        available = max(0, free_bytes(config.folder) - config["keep_free_gb"] * 1e9) + library.size()
        answer = prompt(t("ask_budget", free=human(available), d=human(current)))
        budget = parse_size(answer) if answer else current
        if not budget:
            raise AppError(t("bad_size"))
    return create(config, budget or current, ask, refresh=True, remember=False)


def write_index(library):
    """Write the page, the checksums and a copy of this script, so the folder explains itself."""
    if not library.files or not library.folder.exists():
        return
    try:
        (library.folder / INDEX).write_text(index_html(library), encoding="utf-8")
        done = [e for p, e in sorted(library.files.items()) if e.get("done") and e["sha256"]]
        sums = "".join(f"{e['sha256']}  {e['path']}\n" for e in done)
        (library.folder / "SHA256SUMS").write_bytes(sums.encode("utf-8"))
        if library._read(library.path):          # leave the backup up to date
            write_json(library.backup, read_json(library.path, {}))
        copy = library.folder / "openweights.py"
        if copy.resolve() != Path(__file__).resolve():
            shutil.copyfile(__file__, copy)
    except OSError as error:
        print(yellow(error), file=sys.stderr)


INDEX_TEXT = {
    "title": ("Offline model archive", "Archivo de modelos sin conexión"),
    "intro": ("Everything here works without internet.", "Todo lo que hay aquí funciona sin internet."),
    "how": ("How to use a model", "Cómo usar un modelo"),
    "easy": ("With Python 3.9 or newer, open a terminal in this folder and run <code>python3 openweights.py run</code> "
             "(on Windows, <code>py openweights.py run</code>).",
             "Con Python 3.9 o posterior, abre una terminal en esta carpeta y ejecuta <code>python3 openweights.py run</code> "
             "(en Windows, <code>py openweights.py run</code>)."),
    "manual": ("Without Python:", "Sin Python:"),
    "step1": ("Unpack the llama.cpp file for your system. It is listed under Software.",
              "Descomprime el fichero de llama.cpp para tu sistema. Está en la lista de Software."),
    "step2": ("Open a terminal in this folder and type the path of the unpacked <code>llama-server</code> "
              "followed by the options shown next to the model.",
              "Abre una terminal en esta carpeta y escribe la ruta del <code>llama-server</code> descomprimido "
              "seguida de las opciones que aparecen junto al modelo."),
    "step3": ("Open <code>http://127.0.0.1:8080</code> in a browser.", "Abre <code>http://127.0.0.1:8080</code> en un navegador."),
    "choose": ("Choose a model that needs less memory than your computer has, with some to spare.",
               "Elige un modelo que necesite menos memoria de la que tiene tu equipo, con algo de margen."),
    "models": ("Models", "Modelos"), "software": ("Software", "Software"), "options": ("Options", "Opciones"),
    "check": ("Checking the files", "Comprobar los ficheros"),
    "check_text": ("Run <code>python3 openweights.py verify</code>, or <code>shasum -a 256 -c SHA256SUMS</code> on macOS and "
                   "<code>sha256sum -c SHA256SUMS</code> on Linux.",
                   "Ejecuta <code>python3 openweights.py verify</code>, o <code>shasum -a 256 -c SHA256SUMS</code> en macOS y "
                   "<code>sha256sum -c SHA256SUMS</code> en Linux."),
}


def index_html(library):
    def tr(key):
        return INDEX_TEXT[key][1 if LANG == "es" else 0]

    def link(path, text):
        return f'<a href="{html.escape(urllib.parse.quote(path))}">{html.escape(clean(text))}</a>'

    rows = []
    for m in sorted(library.models.values(), key=lambda m: m.get("memory") or 0):
        paths = m["files"]
        if not paths or not library.is_whole(m):
            continue
        docs = [p for p in paths if DOCS.match(p.rsplit("/", 1)[-1])]
        options = f'-m "{m["main"]}"' if m.get("main") in paths and m.get("kind") == "chat" else ""
        if options and m.get("vision") in paths:
            options += f' --mmproj "{m["vision"]}"'
        note = "" if m.get("online", True) else f"<br><strong>{t('gone')}</strong>"
        rows.append(
            f"<tr><td><strong>{html.escape(clean(m['name']))}</strong><br>{html.escape(role_name(m))}{note}</td>"
            f"<td>{human(sum(library.files[p]['size'] for p in paths))}</td>"
            f"<td>{human(m['memory']) if m.get('memory') else '-'}</td>"
            f"<td>{html.escape(clean(m.get('license', '')))}<br>{' '.join(link(p, p.rsplit('/', 1)[-1]) for p in docs)}</td>"
            f"<td>{f'<code>{html.escape(clean(options))}</code>' if options else '-'}</td></tr>")
    apps = [f"<li>{link(p, p[9:])} ({human(e['size'])})</li>" for p, e in sorted(library.files.items())
            if p.startswith("software/") and library.state(p) == "complete"]
    return f"""<!DOCTYPE html>
<html lang="{LANG}">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width">
<title>{tr('title')}</title>
<style>
:root {{ color-scheme: light dark }}
body {{ font: 16px/1.5 system-ui, sans-serif; max-width: 70rem; margin: 2rem auto; padding: 0 1rem }}
.wide {{ overflow-x: auto }}
table {{ border-collapse: collapse; width: 100% }}
th, td {{ text-align: left; vertical-align: top; padding: .5rem .75rem .5rem 0; border-bottom: 1px solid #8886 }}
code {{ font-size: .85em; overflow-wrap: anywhere }}
</style>
<h1>{tr('title')}</h1>
<p>{tr('intro')}</p>
<h2>{tr('how')}</h2>
<p>{tr('easy')}</p>
<p>{tr('manual')}</p>
<ol><li>{tr('step1')}</li><li>{tr('step2')}</li><li>{tr('step3')}</li></ol>
<h2>{tr('models')}</h2>
<p>{tr('choose')}</p>
<div class="wide"><table>
<tr><th>{t('h_model')}</th><th>{t('h_disk')}</th><th>{t('h_mem')}</th><th>{t('h_lic')}</th><th>{tr('options')}</th></tr>
{chr(10).join(rows)}
</table></div>
<h2>{tr('software')}</h2>
<ul>{''.join(apps)}</ul>
<h2>{tr('check')}</h2>
<p>{tr('check_text')}</p>
</html>
"""


# --------------------------------------------------------------------------
# Using the archive without internet
# --------------------------------------------------------------------------

def usable_models(library):
    models = [m for m in library.models.values()
              if m["kind"] == "chat" and m.get("main") in m["files"] and library.is_whole(m)]
    if not models:
        raise AppError(t("no_model"))
    return sorted(models, key=lambda m: m["memory"])


def unpack(archive, folder):
    """Extract a .tar.gz or .zip, refusing members that point outside."""
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                safe_path(folder, name.rstrip("/"))
            z.extractall(folder)
        return
    with tarfile.open(archive) as tar:
        members = tar.getmembers()
        for m in members:
            safe_path(folder, m.name[2:] if m.name.startswith("./") else m.name)
            inside = m.issym() and "/" not in m.linkname and m.linkname not in ("", ".", "..")
            if not (m.isfile() or m.isdir() or inside):
                raise AppError(t("failed", f=clean(m.name), e="unsafe member"))
        if hasattr(tarfile, "data_filter"):
            tar.extractall(folder, members, filter="data")
        else:
            tar.extractall(folder, members)


def find_engine(library):
    """Path of llama-server, unpacked from the newest archived llama.cpp for this system."""
    pattern = next(a for a in SOFTWARE if a["id"] == "llamacpp")["assets"].get(system_key())
    found = [p for p in library.files if p.startswith("software/llamacpp/") and pattern
             and re.search(pattern, p) and library.state(p) == "complete"]
    if not found:
        raise AppError(t("no_engine"))
    path = max(found, key=lambda p: [int(x) for x in re.findall(r"\d+", p.split("/")[2])])
    entry, archive = library.files[path], safe_path(library.folder, path)
    folder = app_dir("cache") / "engine" / entry["sha256"][:16]
    name = "llama-server.exe" if os.name == "nt" else "llama-server"
    # Checked every time: what matters is that the archived file still works, not a copy of it.
    if not hash_file(archive, Digest({**entry, "git": None})).matches():
        raise AppError(t("engine_bad"))
    if not folder.exists():
        folder.parent.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(dir=folder.parent))
        try:
            unpack(archive, work)
            os.replace(work, folder)
        finally:
            shutil.rmtree(work, ignore_errors=True)
    server = next(folder.rglob(name), None)
    if not server:
        raise AppError(t("no_engine"))
    return server


class Server:
    """llama-server on this computer only, stopped on exit."""

    def __init__(self, library, model):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.url = f"http://127.0.0.1:{self.port}"
        command = [str(find_engine(library)), "-m", str(safe_path(library.folder, model["main"])),
                   "--host", "127.0.0.1", "--port", str(self.port), "-c", "8192"]
        if model.get("vision") in library.files:
            command += ["--mmproj", str(safe_path(library.folder, model["vision"]))]
        self.log = tempfile.TemporaryFile()
        print(t("starting", n=clean(model["name"])))
        self.process = subprocess.Popen(command, stdout=self.log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.process.terminate()
        try:
            self.process.wait(10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.log.close()

    def request(self, path, data=None, timeout=5):
        body = json.dumps(data).encode() if data else None
        request = urllib.request.Request(self.url + path, body, {"Content-Type": "application/json"})
        # Ignore any proxy: this never leaves the computer.
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=timeout) as response:
            return json.loads(response.read())

    def wait(self):
        while self.process.poll() is None:
            try:
                self.request("/health")
                return
            except (OSError, ValueError, http.client.HTTPException):
                time.sleep(0.5)
        self.log.seek(0)
        last = self.log.read().decode("utf-8", "replace").splitlines()[-8:]
        raise AppError(t("start_failed") + "\n" + "\n".join(clean(x) for x in last))


def pick_model(config, name):
    library = Library(config.folder)
    models = usable_models(library)
    if name:
        models = [m for m in models if name.lower() in m["name"].lower()]
        if not models:
            raise AppError(t("which_model", n=name))
    return library, models


def use_model(config, model):
    """Chat with a model in the browser until Ctrl+C."""
    if model["memory"] > memory_budget(config.memory):
        print(yellow(t("tight", mem=config.memory)))
    with Server(Library(config.folder), model) as server:
        try:
            server.wait()
            print(green(t("ready", url=server.url)))
            webbrowser.open(server.url)
            server.process.wait()
        except KeyboardInterrupt:
            print()
    return True


def test_model(config, name=None):
    """Start a model from the archive and ask it something: the smallest, or the one named."""
    library, models = pick_model(config, name)
    with Server(library, models[0]) as server:
        server.wait()
        answer = server.request("/v1/chat/completions", {"max_tokens": 200, "messages": [
            {"role": "user", "content": "Say hello in five words."}],
            "chat_template_kwargs": {"enable_thinking": False}}, timeout=600)
    message = answer["choices"][0]["message"]
    text = (message.get("content") or message.get("reasoning_content") or "").strip()
    if not text:
        raise AppError(t("start_failed"))
    print(green(t("test_ok", n=clean(models[0]["name"]))) + f"\n  {shorten(clean(text), 200)}")
    return True


# --------------------------------------------------------------------------
# Software
# --------------------------------------------------------------------------

def find_release(app, refresh=False, system=None):
    """File of the latest release for a system, or None. Its folder is named after the version."""
    pattern = app["assets"].get(system or system_key())
    if not pattern:
        return None
    base = f"{GITHUB_API}/repos/{app['repo']}/releases"
    release = fetch_json(f"{base}/latest", refresh=refresh)
    if app.get("tag_file"):       # the release only points to the tag that has the files
        pointer = next((a for a in release.get("assets", []) if a["name"] == app["tag_file"]), None)
        if pointer:
            tag = fetch(pointer["browser_download_url"], refresh=refresh).strip()
            release = fetch_json(f"{base}/tags/{urllib.parse.quote(tag, safe='')}", refresh=refresh)
    version = re.sub(r"[^\w.-]", "_", str(release.get("tag_name"))).strip(".") or "latest"
    for asset in release.get("assets", []):
        if re.search(pattern, asset["name"]):
            digest = asset.get("digest") or ""
            return {"path": f"software/{app['id']}/{version}/{asset['name']}", "size": asset["size"],
                    "sha256": digest[7:] if digest.startswith("sha256:") else None,
                    "url": asset["browser_download_url"]}
    return None


def available_software():
    return [a for a in SOFTWARE if system_key() in a.get("only", [system_key()])]


def get_software(apps, config, ask=True, refresh=False):
    """Download apps for the configured systems."""
    items = []
    print()
    for app in apps:
        if "url" in app:
            print(f"{app['name']}: {t('get_at', url=app['url'])}")
        elif "command" in app:
            print(f"{app['name']}: {t('run_cmd', cmd=app['command'])}")
        else:
            found = [i for i in (find_release(app, refresh, system) for system in config.systems) if i]
            items += found
            if not found:
                print(f"{app['name']}: {t('no_build')} (https://github.com/{app['repo']}/releases)")
    if not items:
        return True
    good = download(items, config, ask)
    if good:
        print(t("installers"))
        for item in items:
            if os.name != "nt" and re.search(r"\.AppImage$|/koboldcpp-[^/]+$", item["path"]):
                print(t("make_exec", cmd=f'chmod +x "{safe_path(config.folder, item["path"])}"'))
    return good


# --------------------------------------------------------------------------
# Terminal
# --------------------------------------------------------------------------

def color(code):
    def paint(text):
        if not sys.stdout.isatty() or os.environ.get("NO_COLOR"):
            return str(text)
        return f"\033[{code}m{text}\033[0m"
    return paint


bold, dim, red, green, yellow = color(1), color(2), color(31), color(32), color(33)


def clean(text):
    """Remove control characters from text that came from the network."""
    return re.sub(r"[\x00-\x1f\x7f-\x9f]", "", str(text))


def shorten(text, width):
    if len(text) <= width:
        return text
    if width < 4:
        return text[:width]
    half = (width - 1) // 2
    return text[:width - 1 - half] + "…" + (text[-half:] if half else "")


def human(size):
    for unit, digits in (("B", 0), ("KB", 0), ("MB", 0), ("GB", 1), ("TB", 2)):
        if abs(size) < 1000 or unit == "TB":
            return f"{size:.{digits}f} {unit}"
        size /= 1000


def human_time(seconds):
    seconds = int(min(seconds, 359999))
    hours, rest = divmod(seconds, 3600)
    return f"{hours}:{rest // 60:02}:{rest % 60:02}" if hours else f"{rest // 60}:{rest % 60:02}"


def prompt(text):
    return input(f"{text}: ").strip()


def yes(text, default=False):
    answer = prompt(text).lower()
    return default if not answer else answer in ("y", "yes", "s", "si", "sí")


def parse_size(text):
    """'500', '500 GB' or '1.5 TB' -> bytes. None if it is not valid."""
    found = re.fullmatch(r"(\d+(?:[.,]\d+)?)\s*(gb|g|tb|t)?", text.strip().lower())
    if not found:
        return None
    size = float(found.group(1).replace(",", ".")) * (1e12 if (found.group(2) or "g")[0] == "t" else 1e9)
    return size or None


def parse_selection(text, maximum):
    """'1 3, 5-7' -> [1, 3, 5, 6, 7]. Returns None if it is not valid."""
    chosen = []
    for token in re.split(r"[,\s]+", text.strip()):
        found = re.fullmatch(r"(\d+)(?:-(\d+))?", token)
        if not found:
            return None
        first, last = int(found.group(1)), int(found.group(2) or found.group(1))
        if not 1 <= first <= last <= maximum:
            return None
        chosen += [n for n in range(first, last + 1) if n not in chosen]
    return chosen


def needed_memory(model, variant, config):
    extra = model["mmproj"]["size"] if config["vision"] and model.get("mmproj") else 0
    return variant["memory"] + extra


def needed_disk(model, variant, config):
    extra = model["mmproj"]["size"] if config["vision"] and model.get("mmproj") else 0
    return variant["size"] + extra


def print_models(models, config, memory_gb):
    width = shutil.get_terminal_size((100, 24)).columns
    name_width = max(18, min(44, width - 60))
    print("\n" + bold(f"  #  {t('h_model'):<{name_width}} {t('h_disk'):>9} {t('h_mem'):>9}  "
                      f"{t('h_quant'):<12} {t('h_date'):<8} {t('h_lic')}"))
    custom = tight = False
    for number, m in enumerate(models, 1):
        v = m["choice"]
        license_name = clean(m["license"])
        if license_name in ("other", "?"):
            license_name, custom = t("custom"), True
        memory = needed_memory(m, v, config)
        mark = " "
        if memory > memory_budget(memory_gb):
            mark, tight = "!", True
        name = clean(m["name"])
        if len(name) > name_width:       # never cut a name: give it its own line
            print(f"{mark}{number:>2}  {name}")
            mark, number, name = " ", "", ""
        print(f"{mark}{number:>2}  {name:<{name_width}} "
              f"{human(needed_disk(m, v, config)):>9} {human(memory):>9}  "
              f"{shorten(clean(v['label']), 12):<12} {m['created'][:7]:<8} {license_name}")
    if custom:
        print(dim(t("custom_note")))
    if tight:
        print(yellow(t("tight", mem=memory_gb)))


def choose_version(model, config, memory_gb):
    print("\n" + bold(t("versions_of", repo=model["repo"])))
    for number, v in enumerate(model["variants"], 1):
        memory = needed_memory(model, v, config)
        mark = "!" if memory > memory_budget(memory_gb) else " "
        print(f"{mark}{number:>2}  {clean(v['label']):<16} {human(needed_disk(model, v, config)):>9} {human(memory):>9}")
    picked = parse_selection(prompt(t("pick_version")) or "x", len(model["variants"]))
    return model["variants"][picked[0] - 1] if picked and len(picked) == 1 else None


def offer(models, config, memory_gb, kind="chat"):
    """List models, let the user choose and download them."""
    while True:
        print_models(models, config, memory_gb)
        answer = prompt("\n" + t("pick"))
        if not answer:
            return
        single = re.fullmatch(r"(\d+)\s*v", answer.lower())
        if single and 1 <= int(single.group(1)) <= len(models):
            model = models[int(single.group(1)) - 1]
            variant = choose_version(model, config, memory_gb)
            if not variant:
                continue
            chosen = [(model, variant)]
        else:
            numbers = parse_selection(answer, len(models))
            if not numbers:
                print(yellow(t("bad_pick")))
                continue
            chosen = [(models[n - 1], models[n - 1]["choice"]) for n in numbers]
        try:
            save_picks([make_pick(m, v, config, kind=kind) for m, v in chosen], config)
            return
        except AppError as error:
            print(red(error))


def search(text, config, memory_gb, refresh=False):
    if REPO.match(text) or LINK.match(text):
        found = [get_model(text, refresh)]
    else:
        listed = list_models(refresh, search=text, sort="downloads", limit=config["results"])
        with concurrent.futures.ThreadPoolExecutor(8) as pool:
            found = _detailed(pool, listed, lambda m: load_details(m, refresh))
    for m in found:
        m["name"] = m["repo"]
        m["choice"] = choose(m, config, memory_gb) or closest(m)
    return [m for m in found if m["choice"]]


def menu_models(config, kind="chat", memory_gb=None):
    memory_gb = memory_gb or config.memory
    print("\n" + dim(t("loading")))
    models = recommend(config, memory_gb, kind)
    if models:
        offer(models, config, memory_gb, kind)
    else:
        print(t("none_found", mem=memory_gb))


def menu_memory(config):
    answer = re.sub(r"\s*gb$", "", prompt(t("ask_mem")).lower())
    if answer.isdecimal() and int(answer) > 0:
        menu_models(config, memory_gb=int(answer))


def menu_search(config):
    text = prompt(t("ask_search"))
    if not text:
        return
    models = search(text, config, config.memory)
    if models:
        offer(models, config, config.memory)
    else:
        print(t("no_results"))


def menu_software(config):
    apps = available_software()
    print()
    for number, app in enumerate(apps, 1):
        print(f" {number:>2}  {app['name']:<16} {app[LANG]}")
    answer = prompt("\n" + t("pick_simple"))
    if answer:
        numbers = parse_selection(answer, len(apps))
        if numbers:
            get_software([apps[n - 1] for n in numbers], config)
        else:
            print(yellow(t("bad_pick")))


def version_name(model):
    """Version and, when several revisions are stored, which one it is."""
    revision = re.search(r"/(rev-[^/]+)/", model.get("main") or "")
    return clean(model["version"]) + (f" {revision.group(1)}" if revision else "")


def print_archive(library):
    """List models and software. Returns the key of each row."""
    rows = [(k, m["name"], version_name(m), m["files"],
             "" if m.get("online", True) else t("gone")) for k, m in library.models.items()]
    used = {p for m in library.models.values() for p in m["files"]}
    rows += [(p, p, "", [p], "") for p in library.files if p not in used]
    print()
    for number, (_, name, version, files, note) in enumerate(rows, 1):
        states = {library.state(p) for p in files}
        state = next((x for x in ("missing", "partial") if x in states), "complete")
        print(f" {number:>2}  {human(sum(library.files[p]['size'] for p in files if p in library.files)):>9}  {t(state):<13} "
              f"{clean(name)} {dim(clean(version))} {yellow(note) if note else ''}")
    return [r[0] for r in rows]


def menu_archive(config):
    library = Library(config.folder)
    if not library.files:
        print("\n" + t("empty"))
        return
    keys = print_archive(library)
    answer = prompt("\n" + t("ask_delete"))
    if not answer:
        return
    numbers = parse_selection(answer, len(keys))
    if not numbers:
        print(yellow(t("bad_pick")))
    elif yes(t("sure", n=", ".join(clean(keys[n - 1]) for n in numbers))):
        with lock(config.folder):
            library = Library(config.folder)
            library.delete([keys[n - 1] for n in numbers])
            write_index(library)
        print(green(t("deleted")))


def menu_create(config):
    folder = prompt("\n" + t("ask_folder", d=config.folder))
    if folder:
        config.set("folder", folder)
        config.override["folder"] = config["folder"]
    available = max(0, free_bytes(config.folder) - config["keep_free_gb"] * 1e9)
    if available < 1e9:
        raise AppError(t("no_space", missing=human(1e9 - available), keep=config["keep_free_gb"]))
    default = min(200e9, available // 1e9 * 1e9)
    answer = prompt(t("ask_budget", free=human(available), d=human(default)))
    budget = parse_size(answer) if answer else default
    if not budget:
        raise AppError(t("bad_size"))
    config.override["originals"] = yes(t("ask_originals"))
    create(config, budget)


def menu_check(config):
    answer = prompt("\n" + t("ask_check"))
    if answer == "1":
        print()
        verify(config)
    elif answer == "2":
        test_model(config)


def menu_use(config):
    models = usable_models(Library(config.folder))
    print()
    for number, m in enumerate(models, 1):
        mark = "!" if m["memory"] > memory_budget(config.memory) else " "
        print(f"{mark}{number:>2}  {clean(m['name']):<40} {human(m['memory']):>9}  {version_name(m)}")
    if any(m["memory"] > memory_budget(config.memory) for m in models):
        print(yellow(t("tight", mem=config.memory)))
    picked = parse_selection(prompt("\n" + t("choose")) or "x", len(models))
    if picked:
        use_model(config, models[picked[0] - 1])


def menu_copy(config):
    answer = prompt("\n" + t("ask_copy"))
    if answer in ("1", "2"):
        other = prompt(t("ask_other"))
        if other:
            other = Path(parse_setting("folder", other)).expanduser()
            sync(*((config.folder, other) if answer == "1" else (other, config.folder)), config)


def menu_add(config):
    choose_option(config, lambda: [
        ("m_chat", menu_models), ("m_other", menu_memory), ("m_emb", lambda c: menu_models(c, "embeddings")),
        ("m_speech", lambda c: menu_models(c, "speech")), ("m_search", menu_search), ("m_soft", menu_software)],
        "back", once=True)


def show(value):
    if isinstance(value, bool):
        return ("sí" if value else "no") if LANG == "es" else ("yes" if value else "no")
    return ", ".join(value) or "-" if isinstance(value, list) else str(value)


def menu_settings(config):
    keys = list(DEFAULTS)
    while True:
        print()
        for number, key in enumerate(keys, 1):
            print(f" {number:>2}  {t('s_' + key):<40} {show(config[key])}")
        picked = parse_selection(prompt("\n" + t("ask_setting")) or "x", len(keys))
        if not picked:
            return
        key = keys[picked[0] - 1]
        if key in CHOICES:
            print(t("options", o=", ".join(CHOICES[key])))
        elif isinstance(DEFAULTS[key], list) and key != "publishers":
            print(t("clear_list"))
        value = prompt(t("ask_value", k=t("s_" + key), v=show(config[key])))
        if not value:
            continue
        try:
            config.set(key, value)
            set_language(config["language"])
            print(green(t("saved")))
            if key == "folder" and config.folder != Path(config["folder"]).expanduser():
                print(yellow(t("inside", f=config.folder)))
        except AppError as error:
            print(red(error))


def resume(config, ask=True):
    pending = Library(config.folder).pending()
    return download(pending, config, ask) if pending else True


def free_text(folder):
    try:
        return human(free_bytes(folder))
    except OSError:
        return t("unknown")


def choose_option(config, get_options, leave, header=None, once=False):
    while True:
        if header:
            header()
        options = get_options()
        print()
        for number, (key, _) in enumerate(options, 1):
            print(f"  {number}  {t(key, n=len(Library(config.folder).pending())) if key == 'm_resume' else t(key)}")
        print(f"  0  {t(leave)}")
        answer = prompt("\n" + t("choose"))
        if answer in ("0", "q") or (once and not answer):
            return
        if not answer:
            continue
        if not answer.isdecimal() or not 1 <= int(answer) <= len(options):
            print(yellow(t("bad_choice")))
            continue
        try:
            options[int(answer) - 1][1](config)
        except (AppError, OSError) as error:
            print("\n" + red(error))
        if once:
            return


def menu(config):
    print("\n" + bold("open-weights-archive") + dim(f" {VERSION}") + "\n" + t("tagline"))

    def header():
        auto = t("detected") if not config["memory_gb"] else ""
        print("\n" + dim(t("status", mem=config.memory, auto=auto, free=free_text(config.folder), folder=config.folder)))
        try:
            library = Library(config.folder)
        except AppError as error:
            print("\n" + red(error))
            return
        if library.models:
            print(dim(t("holds", models=len(library.models), size=human(library.size()))))

    def options():
        try:
            library = Library(config.folder)
        except AppError:
            return [("m_conf", menu_settings)]
        result = [("m_update", update), ("m_check", menu_check), ("m_use", menu_use), ("m_copy", menu_copy),
                  ("m_list", menu_archive)] if library.files else [("m_create", menu_create), ("m_copy", menu_copy)]
        result += [("m_add", menu_add), ("m_conf", menu_settings)]
        return ([("m_resume", resume)] if library.pending() else []) + result

    choose_option(config, options, "m_exit", header)
    print(t("bye"))


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------

def build_parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--folder", default=argparse.SUPPRESS, help="archive folder for this run")
    common.add_argument("--memory", type=int, default=argparse.SUPPRESS, help="memory in GB for this run")
    common.add_argument("--quality", choices=CHOICES["quality"], default=argparse.SUPPRESS)
    common.add_argument("--language", choices=CHOICES["language"], default=argparse.SUPPRESS)
    common.add_argument("--refresh", action="store_true", default=argparse.SUPPRESS,
                        help=f"ignore the {CACHE_HOURS}-hour cache")
    parser = argparse.ArgumentParser(prog="openweights.py", parents=[common],
                                     description="Keep an offline copy of open-weight models and the software to run "
                                                 "them. Without a command it opens the menu.")
    parser.add_argument("--version", action="version", version=VERSION)
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")

    def add(name, text, confirm=False):
        p = commands.add_parser(name, parents=[common], help=text, description=text)
        if confirm:
            p.add_argument("--yes", action="store_true", help="do not ask for confirmation")
        return p

    p = add("create", "create an archive of a given size", True)
    p.add_argument("size", help="space to use, e.g. 500GB or 2TB")
    p.add_argument("--originals", action="store_true", help="also keep original weights")
    p.add_argument("--dry-run", action="store_true", help="only show the proposal")
    p = add("update", "report withdrawn models and add new ones", True)
    p.add_argument("--size", help="new total size of the archive")
    add("status", "show what is in the archive")
    add("verify", "check every file against its checksum")
    p = add("test", "check that a model from the archive runs")
    p.add_argument("name", nargs="?", help="part of the model name; the smallest by default")
    p = add("run", "chat with a model from the archive in the browser")
    p.add_argument("name", nargs="?", help="part of the model name")
    p = add("copy", "copy the archive to another disk", True)
    p.add_argument("other", help="folder of the other copy")
    p = add("restore", "recover missing or damaged files from another copy", True)
    p.add_argument("other", help="folder of the other copy")
    add("resume", "resume unfinished downloads", True)
    p = add("list", "list recommended models for this computer")
    p.add_argument("--kind", choices=list(KINDS), default="chat")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p = add("search", "search Hugging Face")
    p.add_argument("text")
    p = add("files", "show the versions of a repository")
    p.add_argument("repo")
    p = add("get", "add one or more repositories to the archive", True)
    p.add_argument("repo", nargs="+")
    p.add_argument("--version", dest="variant", metavar="NAME", help="version to download, e.g. UD-Q4_K_XL")
    p = add("software", "list apps, or add the ones you name", True)
    p.add_argument("name", nargs="*")
    p = add("config", "show settings, or change one")
    p.add_argument("key", nargs="?", choices=list(DEFAULTS), metavar="KEY")
    p.add_argument("value", nargs="?")
    return parser


def run(args, config):
    refresh = getattr(args, "refresh", False)
    ask = not getattr(args, "yes", False)
    memory = config.memory
    if args.command is None:
        menu(config)
    elif args.command in ("create", "update"):
        size = parse_size(args.size) if args.size else None
        if args.size and not size:
            raise AppError(t("bad_size"))
        if args.command == "update":
            return update(config, ask, size)
        if args.originals:
            config.override["originals"] = True
        return create(config, size, ask, args.dry_run, refresh)
    elif args.command == "status":
        library = Library(config.folder)
        if not library.files:
            raise AppError(t("no_archive", f=config.folder))
        print_archive(library)
        print("\n" + t("holds", models=len(library.models), size=human(library.size())))
    elif args.command == "verify":
        return verify(config)
    elif args.command == "test":
        return test_model(config, args.name)
    elif args.command == "run":
        if args.name:
            return use_model(config, pick_model(config, args.name)[1][0])
        menu_use(config)
    elif args.command in ("copy", "restore"):
        other = Path(parse_setting("folder", args.other)).expanduser()
        return sync(*((config.folder, other) if args.command == "copy" else (other, config.folder)), config, ask)
    elif args.command == "resume":
        return resume(config, ask)
    elif args.command == "list":
        models = recommend(config, memory, args.kind, refresh)
        if args.json:
            print(json.dumps([{"repo": m["repo"], "version": m["choice"]["label"],
                               "download_bytes": needed_disk(m, m["choice"], config),
                               "memory_bytes": needed_memory(m, m["choice"], config),
                               "license": m["license"], "created": m["created"][:10]} for m in models], indent=2))
        elif models:
            print_models(models, config, memory)
        else:
            print(t("none_found", mem=memory))
        return bool(models)
    elif args.command == "search":
        models = search(args.text, config, memory, refresh)
        if not models:
            print(t("no_results"))
            return False
        print_models(models, config, memory)
    elif args.command == "files":
        model = get_model(args.repo, refresh)
        for v in model["variants"]:
            print(f"{v['label']:<16} {human(needed_disk(model, v, config)):>9} {human(needed_memory(model, v, config)):>9}")
        return bool(model["variants"])
    elif args.command == "get":
        picks = []
        for repo in args.repo:
            model = get_model(repo, refresh)
            if not model["variants"]:
                raise AppError(t("no_gguf", repo=model["repo"]))
            if args.variant:
                variant = next((v for v in model["variants"] if v["label"].upper() == args.variant.upper()), None)
                if not variant:
                    raise AppError(t("no_version", repo=model["repo"], q=args.variant,
                                     a=", ".join(v["label"] for v in model["variants"])))
            else:
                variant = choose(model, config, memory) or closest(model)
            if needed_memory(model, variant, config) > memory_budget(memory):
                print(yellow(f"{model['repo']}: " + t("tight", mem=memory)))
            kind = next((k for k, tasks in KINDS.items() if model["task"] in tasks), "chat")
            picks.append(make_pick(model, variant, config, kind=kind))
        return save_picks(picks, config, ask)
    elif args.command == "software":
        apps = available_software()
        if not args.name:
            for app in apps:
                print(f"{app['id']:<12} {app['name']:<16} {app[LANG]}")
            return True
        by_id = {a["id"]: a for a in apps}
        for name in args.name:
            if name.lower() not in by_id and name.lower() in {a["id"] for a in SOFTWARE}:
                raise AppError(t("not_here", n=name))
            if name.lower() not in by_id:
                raise AppError(t("unknown_soft", n=name, a=", ".join(by_id)))
        return get_software([by_id[n.lower()] for n in args.name], config, ask, refresh)
    elif args.command == "config":
        if args.key and args.value is not None:
            config.set(args.key, args.value)
            if args.key == "folder" and config.folder != Path(config["folder"]).expanduser():
                print(yellow(t("inside", f=config.folder)))
        for key in [args.key] if args.key else DEFAULTS:
            print(f"{key:<16} {show(config[key])}")
    return True


def main(argv=None):
    if os.name == "nt":
        os.system("")            # turns on colors in the Windows console
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    config = Config()
    try:
        for option, key in (("folder", "folder"), ("memory", "memory_gb"), ("quality", "quality"), ("language", "language")):
            if hasattr(args, option):
                config.override[key] = parse_setting(key, getattr(args, option))
        set_language(config["language"])
        return 0 if run(args, config) else 1
    except (AppError, OSError) as error:
        print(red(error), file=sys.stderr)
        return 1
    except (KeyboardInterrupt, EOFError):
        print()
        return 130


if __name__ == "__main__":
    sys.exit(main())
