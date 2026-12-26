#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ -f "venv/bin/activate" ]; then
    echo "Activando entorno virtual..."
    source venv/bin/activate
else
    echo "Error: No se encontró 'venv/bin/activate'. Crea el entorno virtual primero (python3 -m venv venv)."
    exit 1
fi

# Asegurar carpetas de trabajo
mkdir -p input output masks models

# Aviso no bloqueante si ffmpeg no está en PATH (opcional para audio en videos)
if ! command -v ffmpeg >/dev/null 2>&1; then
    echo "Aviso: ffmpeg no se encontró en PATH. Las fotos funcionarán normal, pero los videos exportados no conservarán audio."
fi

echo "Iniciando LaMa Watermark Cleaner Studio en http://127.0.0.1:7860 ..."
python app.py
