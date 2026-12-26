# LaMa Watermark Cleaner Studio

Aplicación web local en Python (**Gradio 6 + PyTorch + Big-LaMa**) para eliminar marcas de agua repetitivas en **lotes de fotografías y videos** preservando el detalle original de la imagen.

Combina un motor matemático de **Alpha Unblending** (optimización directa en PyTorch) con **inpainting quirúrgico mediante Big-LaMa** (*Fast Fourier Convolutions* + *Multi-Scale Feature Refinement*), logrando una limpieza consistente tanto en logos semitransparentes como en textos finos y sellos opacos.

---

## Características principales

- **Flujo Automático de 2 Pasos para Fotos (`Fotos`):**
  - **Paso 1 (Extracción Matemática / Alpha Unblending):** Agrupa automáticamente las fotos por resolución (respetando orientación EXIF), estima la huella fija de la marca de agua y calcula los mapas `alpha` y `W` mediante optimización en PyTorch. Incluye *pooling* de resoluciones hermanas para grupos pequeños y suavizado de artefactos chroma JPG.
  - **Paso 2 (Retoque Quirúrgico con Big-LaMa):** Detecta únicamente los textos finos y residuos reales que sobrevivieron al Paso 1 (sin alterar zonas sanas ni bordes fuertes del sujeto). Incorpora protección automática de rostros (*Face Shield*) y refinamiento multiescala (*Feature Refinement*).
  - **Procesamiento por lotes en 1 clic:** Permite procesar todo un grupo o toda la carpeta `input/` guardando resultados en `output/` con su resolución y nombre original.
- **Limpieza de Videos (`Videos`):**
  - Aplica el mismo motor híbrido fotograma a fotograma con histéresis temporal y estabilización por flujo óptico (*Optical Flow*) para evitar parpadeos (*flicker*).
  - Re-empaqueta el audio original automáticamente si `ffmpeg` está instalado en el sistema.
- **Retoque Manual con Pincel (`Retoque manual`):**
  - Editor interactivo para repasar detalles puntuales sobre cualquier foto ya procesada en `output/` y sobrescribir la versión final.
- **Plantillas Manuales (`Plantillas`):**
  - Permite crear plantillas reutilizables (`vertical`, `horizontal` o personalizadas) en `masks/` y ejecutar lotes con o sin Paso 1 previo.
- **Interfaz oscura minimalista (Gradio 6):** Diseño tipo estudio centrado en la imagen, con comparador interactivo Antes/Después y panel desplegable de `Ajustes avanzados`.
- **Aceleración automática GPU/CPU:** Detecta automáticamente GPU NVIDIA CUDA si está disponible y funciona también en CPU.

---

## Requisitos previos

- **Python 3.10 o superior**
- **GPU NVIDIA con CUDA** (muy recomendada para velocidad en lotes y videos; también funciona en CPU)
- **`ffmpeg`** *(opcional, recomendado para conservar el audio original al exportar videos)*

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

# 3. Instalar PyTorch (GPU CUDA o CPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
# (o `pip install torch torchvision` para CPU / Apple Silicon)

# 4. Instalar dependencias del proyecto
pip install -r requirements.txt
```

---

## Inicio rápido

### 1. Inicia la aplicación

- **Windows (PowerShell):**
  ```powershell
  .\run.ps1
  ```
- **Linux / macOS:**
  ```bash
  chmod +x run.sh
  ./run.sh
  ```

Abre tu navegador en **`http://127.0.0.1:7860`**.

> La primera vez que ejecutes LaMa, se descargará automáticamente el peso preentrenado `big-lama.pt` (~200 MB) en caché local.

### 2. Limpia tus fotos en 3 pasos

1. **Agrega tus fotos:** Usa el botón **"Subir fotos"** en la pestaña `Fotos` o copia directamente tus imágenes a la carpeta `input/` (idealmente 5 o más fotos del mismo tamaño/marca de agua).
2. **Calcula y previsualiza:** Selecciona el grupo de resolución, pulsa **"Calcular"** (si aún no existe modelo) y luego **"Aplicar limpieza"**. Revisa el resultado en las sub-pestañas (*Comparación*, *Máscara*, *Solo Paso 1*, *Mapas del modelo*).
3. **Procesa el lote:** Pulsa **"Limpiar toda la carpeta input/"** (o **"Procesar solo este grupo"**) para guardar las versiones limpias en `output/`.

---

## Estructura del proyecto

```text
water-mark/
├── app.py                  # Interfaz web Gradio 6 (4 pestañas Studio)
├── alpha_unblending.py     # Motor matemático de Alpha Unblending (PyTorch) y detector Paso 2
├── lama_service.py         # Wrapper singleton Big-LaMa + Multi-Scale Feature Refinement
├── video_service.py        # Pipeline de limpieza de video + estabilización temporal
├── eval_pipeline.py        # Script headless de evaluación y métricas de calidad
├── requirements.txt        # Dependencias Python
├── run.ps1 / run.sh        # Scripts de inicio rápido (Windows / Linux-macOS)
├── input/                  # Coloca aquí tus fotos y videos originales (ignorado por git)
├── output/                 # Resultados limpios (ignorado por git)
├── masks/                  # Plantillas de máscaras manuales (ignorado por git)
└── models/                 # Modelos matemáticos .npz cacheados por resolución (ignorado por git)
```

---

## Notas y limitaciones

- **Privacidad:** Todo el procesamiento se ejecuta **100% en local**; tus fotos y videos nunca salen de tu equipo.
- **Cantidad de muestras:** El motor matemático de Paso 1 funciona mejor con lotes de **5 o más fotos** que compartan la misma marca de agua estática. Para fotos individuales o marcas en posición variable, utiliza la pestaña **`Retoque manual`** o **`Plantillas`**.
- **Rostros y texto del sujeto:** Big-LaMa fue entrenado en escenas generales (*Places365*), por lo que el pipeline incluye protección automática de rostros y umbrales estrictos de contraste para evitar deformar sujetos.

---

## Créditos y Licencia

- Motor de inpainting basado en [LaMa: Resolution-robust Large Mask Inpainting with Fourier Convolutions](https://github.com/advimman/lama) (Suvorov et al.) vía `simple-lama-inpainting`.
- Interfaz construida con [Gradio](https://www.gradio.app/).
- Distribuido bajo licencia **MIT** — consulta [LICENSE](LICENSE) para más detalles.
