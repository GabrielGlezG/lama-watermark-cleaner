# LaMa Watermark Cleaner Studio

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-6.0%2B-F97316?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-22C55E?style=flat-square)

Aplicación web local en Python (**Gradio 6 + PyTorch + Big-LaMa**) para eliminar marcas de agua repetitivas en **lotes de fotografías y videos** 100% en local, preservando el detalle original de la imagen.

Combina **Alpha Unblending** (optimización matemática directa en PyTorch) con **inpainting selectivo mediante Big-LaMa** (*Fast Fourier Convolutions* + *Multi-Scale Feature Refinement*) para limpiar logos semitransparentes, textos finos y sellos opacos sin deformar rostros ni zonas sanas.

---

## Cómo funciona

```mermaid
flowchart LR
    A["Lote en input/"] --> B["Paso 1: Alpha Unblending (PyTorch)"]
    B --> C["Paso 2: Máscara selectiva + Big-LaMa"]
    C --> D["Estabilización / Face Shield"]
    D --> E["Resultados limpios en output/"]
```

- **Paso 1 (Extracción matemática):** agrupa automáticamente las imágenes por resolución (respetando orientación EXIF), estima la huella estática de la marca y optimiza los mapas `alpha` y `W` en GPU/CPU. Incluye *pooling* de resoluciones hermanas para grupos pequeños y suavizado de artefactos chroma JPG.
- **Paso 2 (Retoque selectivo con IA):** aplica **Big-LaMa** solo sobre trazos finos y residuos reales que sobrevivieron al Paso 1, incorporando refinamiento multiescala (*Feature Refinement*) y protección automática de rostros (*Face Shield*).
- **Videos:** ejecuta el mismo motor fotograma a fotograma con histéresis temporal, estabilización por flujo óptico (*Optical Flow*) y re-empaquetado del audio original mediante `ffmpeg`.

---

## Interfaz y modos de uso

La interfaz oscura minimalista de Gradio 6 se organiza en 4 pestañas:

| Pestaña | Cuándo usarla | Qué ofrece |
| :--- | :--- | :--- |
| **`Fotos`** | Lotes de fotografías con marca de agua repetitiva | Subida directa, cálculo/carga de modelo `.npz`, comparador interactivo Antes/Después, procesamiento de grupo o carpeta completa y panel desplegable `Ajustes avanzados`. |
| **`Videos`** | Videos con marca estática | Previsualización de 1 cuadro, limpieza completa con estabilización anti-flicker y conservación de pista de audio original. |
| **`Retoque manual`** | Detalles puntuales sobre fotos ya procesadas | Editor con pincel sobre archivos de `output/`, dilatación ajustable y sobrescritura directa. |
| **`Plantillas`** | Fotos individuales o marcas fijas personalizadas | Sub-pestañas `Crear plantilla` (guarda máscaras en `masks/`) y `Lote con plantilla` (con o sin Paso 1 previo). |

---

## Requisitos previos

- **Python 3.10 o superior**
- **GPU NVIDIA con CUDA** *(recomendada para lotes y videos; incluye respaldo automático en CPU)*
- **`ffmpeg`** *(opcional, necesario únicamente para conservar el audio original al exportar videos)*

---

## Instalación

### Windows (PowerShell)

```powershell
# 1. Clonar el repositorio
git clone https://github.com/GabrielGlezG/lama-watermark-cleaner.git
cd lama-watermark-cleaner

# 2. Crear y activar el entorno virtual
python -m venv venv
.\venv\Scripts\Activate.ps1

# 3. Instalar PyTorch (elige una opción)
# Opción A: GPU NVIDIA (CUDA 12.4 - recomendado)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Opción B: Solo CPU
# pip install torch torchvision

# 4. Instalar dependencias del proyecto
pip install -r requirements.txt
```

### Linux / macOS

```bash
# 1. Clonar el repositorio
git clone https://github.com/GabrielGlezG/lama-watermark-cleaner.git
cd lama-watermark-cleaner

# 2. Crear y activar el entorno virtual
python3 -m venv venv
source venv/bin/activate

# 3. Instalar PyTorch (GPU CUDA o CPU / Apple Silicon)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
# (o: pip install torch torchvision)

# 4. Instalar dependencias del proyecto
pip install -r requirements.txt
```

---

## Inicio rápido

### 1. Arranca el servidor local

- **Windows (PowerShell):**
  ```powershell
  .\run.ps1
  ```
- **Linux / macOS:**
  ```bash
  chmod +x run.sh
  ./run.sh
  ```

Abre **`http://127.0.0.1:7860`** en tu navegador.

> [!NOTE]
> La primera vez que se ejecuta el inpainting, `simple-lama-inpainting` descarga automáticamente los pesos preentrenados `big-lama.pt` (~200 MB) en caché local.

### 2. Limpia tu primer lote en 3 pasos

1. **Agrega tus fotos:** pulsa **Subir fotos** en la pestaña `Fotos` o copia tus imágenes directamente en `input/`.
2. **Previsualiza:** elige un grupo de resolución, pulsa **Calcular** (si aún no existe modelo en `models/`) y luego **Aplicar limpieza** para revisar el comparador Antes/Después.
3. **Procesa el lote:** pulsa **Limpiar toda la carpeta input/** (o **Procesar solo este grupo**) para exportar los resultados en `output/` conservando nombre y resolución originales.

> [!TIP]
> El motor matemático del Paso 1 obtiene sus mejores resultados con **5 o más fotos** que compartan la misma marca de agua estática. Para fotos sueltas o marcas en posiciones distintas, usa **`Retoque manual`** o **`Plantillas`**.

---

## Configuración y evaluación

### Variables de entorno

| Variable | Obligatoria | Por defecto | Descripción |
| :--- | :---: | :--- | :--- |
| `GRADIO_SERVER_PORT` | No | `7860` | Puerto local donde escucha la interfaz web en `127.0.0.1`. |

### Evaluación automatizada (sin interfaz)

Para medir métricas de calidad y detectar regresiones sobre muestras locales de `input/` (generando paneles comparativos en `debug_eval/`, ignorado por Git):

```bash
python eval_pipeline.py
```

---

## Estructura del proyecto

```text
lama-watermark-cleaner/
├── app.py                     # Interfaz web Gradio 6 (4 pestañas Studio)
├── alpha_unblending.py        # Motor matemático de Alpha Unblending (PyTorch) y detector Paso 2
├── lama_service.py            # Wrapper singleton Big-LaMa + Multi-Scale Feature Refinement
├── video_service.py           # Pipeline de video + histéresis temporal + flujo óptico + ffmpeg
├── eval_pipeline.py           # Script headless de evaluación y métricas de calidad
├── synthetic_benchmarks.py    # Generador de pruebas sintéticas de marcas de agua
├── requirements.txt           # Dependencias Python
├── run.ps1 / run.sh           # Scripts de inicio rápido (Windows / Linux-macOS)
├── .agents/skills/            # Skills técnicas del repositorio (Gradio y LaMa)
├── input/                     # Fotos y videos originales (ignorado por git)
├── output/                    # Resultados limpios (ignorado por git)
├── masks/                     # Plantillas de máscaras manuales (ignorado por git)
└── models/                    # Modelos matemáticos .npz por resolución (ignorado por git)
```

---

## Notas y limitaciones

- **Privacidad total:** todo el procesamiento corre en tu equipo; ninguna foto ni video se envía a servidores externos.
- **Rostros y texto del sujeto:** Big-LaMa fue entrenado en escenas generales (*Places365*), por lo que el pipeline aplica protección automática de rostros y umbrales estrictos de contraste para evitar alterar sujetos.
- **Videos sin `ffmpeg`:** si `ffmpeg` no está en `PATH`, la app procesará y exportará los videos igualmente, pero sin pista de audio.

---

## Créditos y licencia

- Inpainting basado en [LaMa: Resolution-robust Large Mask Inpainting with Fourier Convolutions](https://github.com/advimman/lama) (Suvorov et al.) mediante `simple-lama-inpainting`.
- Interfaz construida con [Gradio](https://www.gradio.app/).
- Distribuido bajo licencia **MIT** — consulta [LICENSE](LICENSE).
