# PSIB2026Q2-FINAL-Grupo14-Dimentstein Grin Pérez Raffo

**Segmentación de gliomas de bajo grado en MRI FLAIR: mapas de características, wavelet multiescala y clasificadores supervisados por píxel**

Trabajo final de 16.63 Procesamiento de Señales e Imágenes Biomédicas (ITBA, 2C 2026), Grupo 14. Amplía el Trabajo Práctico de Imágenes (TPI) de la cursada.

- **Integrantes:** Nicolás Dimentstein, Ramiro Grin y Joaquín Hernán Pérez Raffo.
- **Docentes:** Roberto Sebastián Tomás, Lucila Capurro, Victoria Reppucci y Francisco Joaquín Tassara.
- **Informe:** `PSIB2026Q2-FINAL-Dimentstein_Grin_PerezRaffo.pdf`, entregado por mail junto con la presentación.

## Descripción

El pipeline segmenta el tumor en cortes FLAIR, desde el acondicionamiento de la imagen hasta una interfaz gráfica:

1. **Acondicionamiento:** máscara de cerebro, reducción de ruido con non-local means y normalización z-score.
2. **Mapas de características:** 20 mapas por píxel. Son 12 clásicos de región, textura y gradiente, más 8 de una transformada wavelet estacionaria 2D (`pywt.swt2`, Haar, niveles 1 a 4): la aproximación y la magnitud del detalle de cada nivel.
3. **Segmentación:** métodos no supervisados (Otsu, Multi-Otsu y k-means con Chan-Vese) y dos clasificadores supervisados por píxel (Random Forest y perceptrón multicapa).
4. **Validación:** por paciente (5 folds, `GroupKFold`) sobre **todos** los cortes: 3929 cortes de 110 pacientes, con y sin tumor. Ningún paciente está en entrenamiento y evaluación a la vez.
5. **Interfaz gráfica:** ejecuta el pipeline sobre un corte, con selector de modelo.

La **métrica principal es el Dice 3D por paciente**: se suman la intersección, los píxeles predichos y los reales de todos los cortes del paciente y se calcula un único Dice, como en BraTS. Las métricas secundarias son el Dice en los cortes con tumor (calidad del borde) y el porcentaje de cortes sanos con algún píxel marcado (falsos positivos). Las diferencias entre métodos se evalúan con el test de Wilcoxon pareado por paciente, con corrección de Holm, y con IC 95 % por bootstrap de pacientes (1000 remuestreos).

| Experimento | Método | Script |
|---|---|---|
| E0 | Otsu (línea base) | `etapa5_final.py` |
| E1 | Multi-Otsu con 3 y 4 clases, solo intensidad | `etapa5_multiotsu.py` |
| E2 | k-means + Chan-Vese (método del TPI) | `etapa5_final.py` |
| E3 | Random Forest con los 12 mapas clásicos | `etapa7_modelos.py` |
| E4 | Random Forest con los 20 mapas (también con el borde refinado por Chan-Vese) | `etapa7_modelos.py` |
| E5 | Perceptrón multicapa con los 20 mapas (también con Chan-Vese) | `etapa7_modelos.py` |
| E6 | Random Forest solo con la aproximación wavelet, y solo con el detalle | `etapa7_modelos.py` |
| E7 | Importancia por permutación y ablation de cada familia de mapas, sobre E4 | `etapa9_importancia.py` |

## Resultados principales

Validación por paciente, 110 pacientes y 5 folds. Fuente: `results/final/resultados/resumen_metodos.csv` y `wilcoxon_holm.csv`.

| Método | Dice 3D por paciente [IC 95 %] | Dice en cortes con tumor | Cortes sanos con FP |
|---|---|---|---|
| E0 Otsu | 0.230 [0.195, 0.267] | 0.478 | 98 % |
| E1 Multi-Otsu, 3 clases | 0.391 [0.350, 0.430] | 0.572 | 97 % |
| E1 Multi-Otsu, 4 clases | 0.419 [0.379, 0.458] | 0.521 | 94 % |
| E2 k-means + Chan-Vese | 0.356 [0.317, 0.393] | 0.608 | 98 % |
| E3 Random Forest, 12 mapas | 0.564 [0.517, 0.608] | 0.542 | 22 % |
| E4 Random Forest, 20 mapas | 0.553 [0.507, 0.596] | 0.540 | 24 % |
| E5 MLP, 20 mapas | 0.563 [0.516, 0.607] | 0.530 | 20 % |
| E4 + Chan-Vese | 0.535 | 0.558 | 24 % |
| E5 + Chan-Vese | 0.554 | 0.549 | 20 % |
| E6 solo aproximación wavelet | 0.389 | 0.508 | 46 % |
| E6 solo detalle wavelet | 0.301 | 0.370 | 44 % |

- Los clasificadores superan a k-means + Chan-Vese en Dice 3D (+0.197, significativo), sobre todo porque reconocen los cortes sin tumor. En el borde de los cortes con tumor, k-means + Chan-Vese sigue siendo el mejor.
- La wavelet no mejoró al Random Forest (E3 contra E4, sin diferencia significativa), y el Random Forest y el MLP no se diferenciaron.
- La aproximación wavelet supera al detalle (significativo): el tumor en FLAIR es información de baja frecuencia.
- E7: la familia que más usa el modelo es la de región (caída del AUC por píxel de 0.180 al permutarla), seguida por la aproximación wavelet (0.070), la textura (0.037), el detalle wavelet (0.013) y los gradientes (≈ 0).

## Dataset

*LGG Segmentation Dataset* (Buda et al., 2019), derivado de TCGA-LGG y disponible en Kaggle:
<https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation>

- 110 pacientes con glioma de bajo grado y 3929 cortes axiales de 256 × 256 píxeles. 1373 cortes tienen tumor y 2556 no.
- Cada corte es un `.tif` de 3 canales (pre-contraste, FLAIR y post-contraste; **se usa solo el FLAIR**) con su máscara manual `_mask.tif`.
- `data.csv` tiene datos clínicos y genómicos por paciente.

El dataset está incluido en el repositorio, en `data/`. Si se trabaja con una copia sin él, hay que descargarlo de Kaggle y descomprimirlo para que las carpetas de pacientes y `data.csv` queden directamente dentro de `data/`:

```
data/
├── data.csv
├── TCGA_CS_4941_19960909/
│   ├── TCGA_CS_4941_19960909_1.tif
│   ├── TCGA_CS_4941_19960909_1_mask.tif
│   └── ...
└── ...
```

## Instalación

Requiere Python 3.10 o superior (se probó con 3.12). Desde la raíz del repositorio:

```bash
python -m venv .venv
source .venv/bin/activate          # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Interfaz gráfica

La interfaz (PySide6 y pyqtgraph) ejecuta el pipeline sobre un corte: carga, acondicionamiento, mapas, segmentación con los métodos no supervisados y con el modelo supervisado elegido, y cálculo de métricas y descriptores, con exportación a CSV.

### 1. Entrenar los modelos de la interfaz (una sola vez)

Los modelos supervisados no están en el repositorio, porque pesan varios cientos de MB. Hay que entrenarlos una vez con todos los pacientes:

```bash
python etapa7_modelos.py final
```

Tarda unos 30 minutos con 8 hilos. Primero arma el caché de los 20 mapas de todos los cortes (unos 5 minutos) y después entrena E3, E4, E5 y los dos E6. Los modelos se guardan en `results/final/modelos/<método>_final.joblib`.

Este paso es opcional. Sin los modelos, la interfaz funciona igual con Otsu, k-means y k-means + Chan-Vese, y el selector de modelo queda desactivado.

### 2. Abrir la interfaz

Desde la raíz del repositorio:

```bash
python interfaz/main_window.py
```

### 3. Usarla

1. Elegir un **paciente** y un **corte** en las listas. La casilla **Solo cortes con tumor** filtra las listas. También se puede abrir un `.tif` suelto con **Abrir corte**: la máscara `_mask.tif` se busca en la misma carpeta.
2. **Preprocesar:** máscara de cerebro, non-local means y z-score.
3. **Calcular mapas:** los 20 mapas por píxel; se recorren con la lista desplegable.
4. Elegir el **modelo supervisado** (E3, E4, E5 o E6) y **Segmentar**. Segmenta a la vez con Otsu, k-means, k-means + Chan-Vese y el modelo elegido. La pestaña **Probabilidad** muestra el mapa de probabilidad de tumor del modelo.
5. **Calcular métricas:** Dice, IoU, sensibilidad, especificidad y descriptores del tumor. **Exportar CSV** las guarda en `results/`.

Los modelos de la interfaz se entrenan con todos los pacientes, así que sus métricas sobre cortes del dataset son optimistas: los valores válidos son los de la validación por paciente. Los detalles de cada widget están en [`interfaz/README.md`](interfaz/README.md).

## Reproducir los resultados

Todos los comandos se corren **desde la raíz del repositorio**, porque las rutas `data/` y `results/` son relativas.

### Corrida completa del final

```bash
python etapa5_final.py         # E0 y E2, 5 folds, en paralelo (~35 min)  -> results/final/*_baselines.*
python etapa5_multiotsu.py     # E1, 5 folds (~2 h)                       -> results/final/*_multiotsu.*
python correr_definitiva.py    # E3-E7, estadística y modelos de la interfaz (~3.7 h)
```

`correr_definitiva.py` corre en orden, y se detiene si un paso falla:

1. `etapa7_modelos.py completo`: caché de mapas y E3 a E6 con sus variantes con Chan-Vese, 5 folds → `results/final/metricas_por_corte_modelos.csv`.
2. `etapa9_importancia.py ablacion`: E7 → `results/final/importancia/`.
3. `etapa8_resultados.py`: Dice 3D, bootstrap, Wilcoxon con Holm y figuras → `results/final/resultados/`.
4. `etapa7_modelos.py final`: modelos de la interfaz.

Todo lo que imprime queda en `results/final/corrida_definitiva.log`. Los pasos también se pueden correr uno por uno. Para probar que todo funciona sin esperar horas, hay una versión chica (fold 0, 11 pacientes, unos 7 minutos):

```bash
python etapa7_modelos.py demo
python etapa8_resultados.py demo            # -> results/final/resultados_demo/
python etapa9_importancia.py demo ablacion  # -> results/final/importancia_demo/
```

### Etapas del TPI

```bash
python etapa0_datos.py             # análisis exploratorio            -> results/eda/
python etapa1_preprocesamiento.py  # filtros y compresión JPEG        -> results/etapa1_*
python etapa2_mapas.py             # mapas de un corte de ejemplo     -> results/etapa2_*
python etapa3_seleccion.py         # AUC y selección de mapas         -> results/etapa3_*
python etapa4_segmentacion.py      # ejemplo de segmentación          -> results/etapa4_*
python etapa5_validacion.py        # validación del TPI y ablation    -> results/etapa5_*
python etapa6_descriptores.py      # descriptores del tumor           -> results/etapa6_*
python figuras_informe.py          # tests y figuras del TPI          -> results/informe/
```

`etapa3_seleccion.py` guarda en `results/etapa3_ranking.csv` los mapas seleccionados que usan las etapas 5 y 6 y la interfaz. Ese archivo ya está en el repositorio; si no existiera, se usan los 12 mapas.

### Archivos que no están en el repositorio

`results/final/cache/` (mapas de cada corte) y `results/final/modelos/` (modelos entrenados) están en `.gitignore` porque pesan varios GB. Se regeneran con los comandos de arriba. Los modelos `.joblib` hay que cargarlos con la misma versión de scikit-learn con la que se entrenaron.

## Estructura del repositorio

| Archivo | Contenido |
|---|---|
| `etapa0_datos.py` | Carga del FLAIR y de las máscaras, índice de cortes (`build_index`), unión con `data.csv` y análisis exploratorio. |
| `etapa1_preprocesamiento.py` | Máscara de cerebro, comparación de filtros (mediana, gaussiano, bilateral y NLM), z-score, `preprocess` y análisis de compresión JPEG. |
| `etapa2_mapas.py` | `compute_features` (12 mapas clásicos), `features_wavelet` (8 mapas de la SWT), `compute_all_features` (los 20), `ALL_FEATURE_NAMES` y `FAMILIAS` (región, textura, gradientes, wavelet_aprox y wavelet_detalle). |
| `etapa3_seleccion.py` | AUC de cada mapa (tumor contra cerebro sano), correlaciones y `SELECTED_FEATURES`. |
| `etapa4_segmentacion.py` | Otsu, Multi-Otsu, k-means, posprocesamiento morfológico y `refine_chan_vese`. |
| `etapa5_validacion.py` | `evaluate` (Dice, IoU, sensibilidad y especificidad) y validación del TPI. |
| `etapa5_final.py`, `etapa5_multiotsu.py` | E0, E1 y E2 con validación por paciente sobre todos los cortes. |
| `etapa6_descriptores.py` | Descriptores de forma e intensidad del tumor. |
| `etapa7_modelos.py` | Caché de mapas, muestreo de píxeles, Random Forest, MLP, elección de umbral y área mínima, predicción por fold (E3 a E6 y variantes con Chan-Vese), `dice_3d` y modelos para la interfaz. |
| `etapa8_resultados.py` | Dice 3D por paciente, bootstrap, Wilcoxon con Holm y figuras de resultados. |
| `etapa9_importancia.py` | E7: importancia por permutación y ablation por familia de mapas. |
| `utils_cv.py` | Folds por paciente (los mismos 5 para todos los experimentos) y agregación de métricas. |
| `correr_definitiva.py` | Corrida completa del final, de punta a punta. |
| `figuras_informe.py` | Tests y figuras del TPI. |
| `interfaz/` | Interfaz gráfica: `main_window.py` (lógica), `ventana.ui` (diseño de Qt Designer) y `ui_ventana.py` (código generado). |
| `results/` | Tablas (CSV) y figuras de cada etapa. Las del final están en `results/final/`. |

Cada etapa es un único archivo `.py` con sus funciones y un bloque `if __name__ == "__main__"`. Las etapas se importan entre sí por nombre (por ejemplo, `from etapa0_datos import load_flair`).

Los CSV `results/final/metricas_por_corte_*.csv` tienen todos el mismo formato: `metodo, patient, slice, fold, has_tumor, Dice, IoU, sensibilidad, especificidad, inter, n_pred, n_gt`. Con `inter`, `n_pred` y `n_gt` se calcula el Dice 3D (`dice_3d(df, ["metodo"])` de `etapa7_modelos.py`).

Los archivos `*_demo.csv` y las carpetas `*_demo/` son de la versión chica: solo prueban que el código funciona y no se usan en el informe.

## Reproducibilidad

Los folds son siempre los de `folds_por_paciente(indice, 5)` de `utils_cv.py`, así todos los experimentos usan los mismos pacientes de prueba. Las semillas del TPI están fijadas en 42. En `etapa7_modelos.py` el muestreo de cada fold usa como semilla el número de fold, y los modelos usan `random_state=0`.
