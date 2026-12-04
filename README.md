# PSIB2026Q2-TPI-Grupo14-Dimentstein Grin Pérez Raffo

**Segmentación de tumores cerebrales en MRI FLAIR guiada por mapas de características**

Trabajo Práctico de Imágenes (TPI) de 16.63 Procesamiento de Señales e Imágenes Biomédicas (ITBA, 2C 2026), Grupo 14, **ampliado para el final de la materia**.

Integrantes: Nicolás Dimentstein, Ramiro Grin y Joaquín Hernán Pérez Raffo.

## Descripción

El proyecto estudia qué mapas de características (intensidad, estadísticos locales, gradientes, textura, wavelets y asimetría entre hemisferios) discriminan el tumor en cortes FLAIR de gliomas de bajo grado, y cuánto mejoran la segmentación frente a una línea base simple.

Se comparan tres métodos:

1. **Línea base:** umbral de Otsu dentro del cerebro.
2. **k-means:** agrupamiento sobre los mapas seleccionados por su poder discriminante.
3. **k-means + Chan-Vese:** el resultado del k-means con el borde refinado por un contorno activo de Chan-Vese.

La segmentación se valida contra las máscaras manuales con Dice, IoU, sensibilidad y especificidad, incluye un estudio de ablación por familia de mapas y termina con la extracción de descriptores morfológicos y de intensidad del tumor.

### Ampliación para el final

Para el final se agregan clasificadores supervisados por píxel, una wavelet multiescala y una validación más exigente:

- **Validación cruzada por paciente** (5 folds, `GroupKFold`) sobre **todos** los cortes (3929 cortes de 110 pacientes, con y sin tumor). Ningún paciente está en train y test a la vez.
- **Métrica principal: Dice 3D por paciente.** Se suman los píxeles de intersección, predichos y reales de todos los cortes del paciente y se calcula un único Dice, como en BraTS. El Dice por corte promediado premiaba descartar tumores chicos, porque cada corte sano vale 1 o 0. Las métricas secundarias son el Dice en cortes con tumor y el % de cortes sanos con falsos positivos.
- **20 mapas por píxel:** los 12 del TPI más 8 de una wavelet estacionaria 2D (`pywt.swt2`, Haar, niveles 1 a 4). Son la aproximación y la magnitud del detalle de cada nivel.
- **Modelos supervisados:** Random Forest y MLP. Se entrenan con píxeles muestreados de los pacientes de train. El umbral de probabilidad y el área mínima por corte se eligen en una validación interna por paciente (20 % del train).

| Experimento | Método | Script |
|---|---|---|
| E0 | Otsu (línea base) | `etapa5_final.py` |
| E1 | Multi-Otsu con 3 y 4 clases (solo intensidad) | `etapa5_multiotsu.py` |
| E2 | k-means + Chan-Vese (método del TPI) | `etapa5_final.py` |
| E3 | Random Forest con los 12 mapas del TPI | `etapa7_modelos.py` |
| E4 | Random Forest con los 20 mapas | `etapa7_modelos.py` |
| E5 | MLP con los 20 mapas | `etapa7_modelos.py` |
| E6 | Random Forest solo con la aproximación wavelet vs. solo con el detalle wavelet | `etapa7_modelos.py` |
| E7 | Importancia por permutación agrupada por familia de mapas (sobre E4) y ablation | script listo (`etapa9_importancia.py`), falta correrlo con los modelos definitivos |

Comparaciones estadísticas planificadas: Wilcoxon pareado por paciente con corrección de Holm (E0–E2, E1–E2, E2–E4, E3–E4, E4–E5 y E6 aproximación–detalle) e IC 95 % por bootstrap de pacientes (1000 remuestreos).

## Dataset

Se usa el *LGG Segmentation Dataset* (Buda et al.), disponible en Kaggle:
<https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation>

Contenido:

- 110 pacientes de la colección TCGA-LGG.
- Una carpeta por paciente con pares `TCGA_..._<corte>.tif` (256 × 256, 3 canales: pre-contraste, FLAIR y post-contraste; se usa solo el FLAIR) y `TCGA_..._<corte>_mask.tif` (máscara manual del tumor).
- `data.csv` con datos clínicos y genómicos por paciente.

**Ubicación.** El dataset está incluido en el repositorio, en `data/`. Si se trabaja con una copia sin él, hay que descargarlo y descomprimirlo de modo que las carpetas de pacientes y `data.csv` queden directamente dentro de `data/`:

```
data/
├── data.csv
├── TCGA_CS_4941_19960909/
│   ├── TCGA_CS_4941_19960909_1.tif
│   ├── TCGA_CS_4941_19960909_1_mask.tif
│   └── ...
└── ...
```

## Estructura del repositorio

| Archivo | Contenido |
|---|---|
| `etapa0_datos.py` | Carga del FLAIR y de las máscaras, índice de cortes (`build_index`), unión con `data.csv` y análisis exploratorio. |
| `etapa1_preprocesamiento.py` | Máscara de cerebro, comparación de filtros (mediana, gaussiano, bilateral, NLM), z-score, `preprocess` y análisis de compresión JPEG. |
| `etapa2_mapas.py` | `compute_features`: 12 mapas por píxel (intensidad, media y desvío locales, entropía, Sobel, Laplaciano, LBP, 3 Gabor, wavelet y asimetría). `features_wavelet`: 8 mapas de la SWT (niveles 1–4). `compute_all_features`: los 20 mapas. `ALL_FEATURE_NAMES` y `FAMILIAS` (región, textura, gradientes, wavelet_aprox, wavelet_detalle). |
| `etapa3_seleccion.py` | AUC de cada mapa (tumor vs. cerebro sano), filtro por AUC mínimo, eliminación de mapas redundantes y `SELECTED_FEATURES`. |
| `etapa4_segmentacion.py` | `segment_baseline` (Otsu), `segment_multiotsu`, `segment` (k-means), `postprocess` (morfología) y `refine_chan_vese` (refinamiento del borde). |
| `etapa5_validacion.py` | `evaluate` (Dice, IoU, sensibilidad, especificidad), comparación de los tres métodos, ablation y Dice por subgrupo clínico (validación del TPI). |
| `etapa5_final.py` | E0 y E2 sobre todos los cortes con folds por paciente -> `results/final/metricas_por_corte_baselines.csv`. |
| `etapa5_multiotsu.py` | E1 (Multi-Otsu 3 y 4 clases) sobre todos los cortes -> `results/final/metricas_por_corte_multiotsu.csv`. |
| `utils_cv.py` | `folds_por_paciente` (los mismos 5 folds para todos los experimentos), `fold_de_cada_corte` y `por_paciente`. |
| `etapa6_descriptores.py` | `compute_descriptors`: forma e intensidad del tumor con la máscara real y la predicha, y su concordancia. |
| `etapa7_modelos.py` | Modelos supervisados (E3–E6): caché de mapas por corte (`armar_cache`, en paralelo), muestreo de píxeles, `entrenar_rf`, `entrenar_mlp`, elección de umbral y área mínima, predicción por fold, `conteos` y `dice_3d`. |
| `etapa9_importancia.py` | E7: importancia por permutación de cada familia de mapas en el RF de E4 (carga `E4_rf_fold{k}.joblib`, sin reentrenar) y, con `ablacion`, RF reentrenado sin cada familia. Métricas por píxel sobre los pacientes de test de cada fold: caída del AUC y del Dice por píxel. |
| `etapa8_resultados.py` | Estadística y figuras del final: Dice 3D por paciente, Dice en cortes con tumor y % de cortes sanos con FP, IC 95 % por bootstrap de pacientes, Wilcoxon pareado con Holm, boxplot, Dice 3D por tercil de volumen tumoral, FP en cortes sanos y casos visuales. |
| `figuras_informe.py` | Tests de Wilcoxon, análisis por tamaño de tumor y figuras del informe. |
| `interfaz/` | Interfaz gráfica (ver [`interfaz/README.md`](interfaz/README.md)). |
| `results/` | Tablas (CSV) y figuras generadas por cada etapa. Las de la validación final están en `results/final/`. |

Cada etapa es un único archivo `.py` con sus funciones y un bloque `if __name__ == "__main__"` que corre una demo y guarda sus resultados en `results/`. Las etapas se importan entre sí por nombre (por ejemplo, `from etapa0_datos import load_flair`).

## Instalación

Requiere Python 3.10 o superior.

```bash
python -m venv .venv
source .venv/bin/activate          # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Ejecución

Todos los comandos se corren **desde la raíz del repositorio**, porque las rutas `data/` y `results/` son relativas.

```bash
python etapa0_datos.py             # análisis exploratorio            -> results/eda/
python etapa1_preprocesamiento.py  # filtros y compresión             -> results/etapa1_*
python etapa2_mapas.py             # mapas de un corte de ejemplo     -> results/etapa2_*
python etapa3_seleccion.py         # ranking y selección de mapas     -> results/etapa3_*
python etapa4_segmentacion.py      # ejemplo de segmentación          -> results/etapa4_*
python etapa5_validacion.py        # validación y ablation            -> results/etapa5_*
python etapa6_descriptores.py      # descriptores del tumor           -> results/etapa6_*
python figuras_informe.py          # tests y figuras del informe      -> results/informe/
```

### Validación final (ampliación)

```bash
python etapa5_final.py               # E0 y E2, 5 folds, en paralelo (~35 min) -> results/final/*_baselines.*
python etapa5_multiotsu.py           # E1, 5 folds (~2 h)                      -> results/final/*_multiotsu.*
python etapa7_modelos.py demo        # prueba chica (fold 0, 11 pacientes, ~7 min)
python etapa7_modelos.py cache       # solo arma el caché de 20 mapas de todos los cortes, en paralelo
python etapa7_modelos.py completo    # E3-E6, 5 folds (varias horas)           -> results/final/metricas_por_corte_modelos.csv
python etapa7_modelos.py final       # modelos entrenados con todos los pacientes, para la interfaz
python etapa8_resultados.py          # estadística y figuras                   -> results/final/resultados/
python etapa9_importancia.py ablacion # E7: permutación + ablation por familia   -> results/final/importancia/
```

`completo` y `final` arman primero el caché que falte (igual que `cache`). `python etapa8_resultados.py demo` prueba la estadística con los CSV de la demo y guarda en `results/final/resultados_demo/`. `etapa9_importancia.py` necesita los `E4_rf_fold{k}.joblib` de `completo` (están en `.gitignore`, así que se corre en la misma máquina); sin `ablacion` solo hace la permutación. `python etapa9_importancia.py demo ablacion` lo prueba con el modelo de la demo.

Todos los CSV de `results/final/metricas_por_corte_*.csv` tienen el mismo formato: `metodo, patient, slice, fold, has_tumor, Dice, IoU, sensibilidad, especificidad, inter, n_pred, n_gt`. Las columnas `inter`, `n_pred` y `n_gt` permiten calcular el Dice 3D con `dice_3d(df, ["metodo"])` de `etapa7_modelos.py`.

`etapa7_modelos.py` guarda en `results/final/cache/mapas_F20/` los mapas de cada corte la primera vez que los calcula, y en `results/final/modelos/` los modelos entrenados (`<metodo>_fold<k>.joblib` y `<metodo>_final.joblib`). Las dos carpetas están en `.gitignore`: pesan cientos de MB y se regeneran corriendo el script.

**Orden obligatorio.** `etapa3_seleccion.py` tiene que correrse antes que las etapas 5 y 6 y que la interfaz, porque guarda en `results/etapa3_ranking.csv` la lista de mapas seleccionados que esas etapas leen. Si ese archivo no existe, se usan los 12 mapas.

Tiempos aproximados: la etapa 3 tarda alrededor de 1 minuto, la 5 (100 cortes) alrededor de 1 minuto y la 6 (200 cortes) algunos minutos más. El resto tarda segundos.

## Interfaz gráfica

```bash
python interfaz/main_window.py
```

Permite elegir paciente y corte (o abrir un `.tif`), preprocesar, visualizar los mapas (20 con la wavelet), segmentar con los tres métodos del TPI y con los modelos supervisados (selector de modelo y pestaña de probabilidad) y calcular métricas y descriptores, con exportación a CSV. Para usar los modelos supervisados hay que correr antes `python etapa7_modelos.py final`. Los detalles están en [`interfaz/README.md`](interfaz/README.md).

## Resultados principales

### TPI

Sobre 100 cortes con tumor (57 pacientes):

| Método | Dice (media ± desvío) | Sensibilidad | Especificidad |
|---|---|---|---|
| Otsu | 0,521 ± 0,379 | 0,720 | 0,953 |
| k-means | 0,590 ± 0,372 | 0,628 | 0,990 |
| k-means + Chan-Vese | 0,602 ± 0,376 | 0,642 | 0,991 |

Mapas seleccionados: media local, intensidad y asimetría hemisférica. El refinamiento con Chan-Vese mejora significativamente al k-means (Wilcoxon, p < 0,001) y a la línea base (p = 0,027). El análisis completo está en el informe.

### Final

Pendiente: la corrida definitiva con 20 mapas y 5 folds. Las tablas y figuras van a quedar en `results/final/`.

## Reproducibilidad

Las semillas aleatorias del TPI están fijadas en 42. En `etapa7_modelos.py` el muestreo de cada fold usa como semilla el número de fold, y los modelos usan `random_state=0`.
