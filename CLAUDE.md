# CLAUDE.md

Contexto para sesiones de Claude Code. La descripción del proyecto, la estructura de archivos y cómo se ejecuta cada etapa están en [README.md](README.md): leelo primero.

## Qué es

TPI de 16.63 Procesamiento de Señales e Imágenes Biomédicas (ITBA, 2C 2026), Grupo 14: segmentación de gliomas en MRI FLAIR (LGG Segmentation Dataset, 110 pacientes). Ya se entregó el TPI (E0 Otsu y E2 k-means + Chan-Vese). Ahora se **amplía para el final**: modelos supervisados por píxel, wavelet multiescala y validación por paciente sobre todos los cortes.

Integrantes: Nicolás Dimentstein (Nico), Ramiro Grin (Rama) y Joaquín Pérez Raffo (coordina el final).

## Convenciones

- Código, comentarios, nombres de variables, commits e informe **en español**.
- Cada etapa es un único `etapaN_*.py` con funciones y un `if __name__ == "__main__"`. Las etapas se importan por nombre. Se corre todo desde la raíz del repo.
- Estilo: comentarios que explican el porqué, `matplotlib.use("Agg")`, sin `plt.show`. Las salidas van a `results/` y las del final a `results/final/`.
- **No cambiar `FEATURE_NAMES` ni `compute_features`** (los 12 mapas del TPI): los usan las etapas 3, 5 y 6, `figuras_informe.py` y la interfaz. Los 20 mapas están en `ALL_FEATURE_NAMES` y `compute_all_features`.
- Folds: siempre `folds_por_paciente(indice, 5)` de `utils_cv.py`, para que todos los experimentos usen los mismos pacientes de test.
- Los CSV por corte tienen el formato `metodo, patient, slice, fold, has_tumor, Dice, IoU, sensibilidad, especificidad, inter, n_pred, n_gt`.
- `results/final/cache/` y `results/final/modelos/` están en `.gitignore` (pesan GB). El resto de `results/final/` sí se sube (CSV y figuras de los experimentos).
- Los resultados de la demo de etapa7 (`*_demo.csv` y las `grilla_umbral_*.png`) están subidos solo como prueba de que el código funciona: no usarlos en el informe. La corrida definitiva (`completo`) los reemplaza: las grillas se pisan y los CSV sin `_demo` son los que valen.
- Se trabaja sobre `main`. En esta PC con Windows, `git pull` y `git push` fallan por el certificado SSL: usar `git -c http.sslBackend=schannel pull` (o `push`).

## Decisiones tomadas

- **Métrica principal: Dice 3D por paciente** (`dice_3d` en `etapa7_modelos.py`). Secundarias: Dice en cortes con tumor y % de cortes sanos con falsos positivos.
- Umbral de probabilidad: se elige por Dice en cortes con tumor. Área mínima: por Dice 3D, en una validación interna por paciente (20 % del train). Con 12 mapas el área mínima quedó estable en 750 px en los 5 folds.
- `FAMILIAS` (en `etapa2_mapas.py`): region = intensidad, media_local, asimetria; textura = desvio_local, entropia_local, lbp, 3 Gabor y el `wavelet_detalle` del TPI; gradientes = sobel, laplaciano; wavelet_aprox = columnas 12–15; wavelet_detalle = columnas 16–19. El `wavelet_detalle` viejo va en textura para que E6 compare 4 mapas contra 4.
- La aproximación y el detalle de la SWT se dividen por 2^nivel para que queden en la escala de la intensidad normalizada.

## Plan (meta: terminar el domingo 6/12; lunes y martes quedan de margen)

| Cuándo | Quién | Qué | Estado |
|---|---|---|---|
| Viernes 4/12 | Rama | Wavelet (`features_wavelet`, `compute_all_features`, `FAMILIAS`) y `entrenar_rf` con E3, E4 y E6 en `ESPEC` | ✅ Hecho (commit `ab833d5`), probado con la demo |
| Viernes 4/12 | Nico | Agregar `**conteos(pred, gt)` en `etapa5_final.py` y `etapa5_multiotsu.py`, volver a correrlos y subir los CSV (Dice 3D para E0, E1 y E2) | Pendiente |
| Sábado mañana | Joaquín | Corrida definitiva: `python etapa7_modelos.py completo` (20 mapas, RF y MLP, 5 folds) | Pendiente |
| Sábado | Joaquín | Variante "modelo + Chan-Vese": el modelo detecta y Chan-Vese ajusta el borde | Pendiente |
| Sábado tarde | Rama | **E7**: importancia por permutación agrupada por familia con `results/final/modelos/E4_rf_fold{k}.joblib` y los píxeles de test de cada fold (`muestrear_cortes(indice, te)`), sin otra pasada completa. Si hay tiempo, ablation: sacar una familia y reentrenar | Pendiente |
| Sábado tarde | Nico | Estadística (paso 9, en `utils_cv.py` o `etapa8_resultados.py`): Wilcoxon pareado por paciente con Holm en E0–E2, E1–E2, E2–E4, E3–E4, E4–E5 y E6 aprox–detalle, más IC 95 % por bootstrap de pacientes (1000). Figuras: boxplot de Dice 3D por método, Dice por tercil de tamaño de tumor, FP en cortes sanos y 3 casos visuales | Pendiente |
| Sábado noche y domingo | Todos | Informe y presentación. Rama: Desarrollo (acondicionamiento, mapas, wavelet, RF). Nico: Estado del arte, Problemática (con el link de Kaggle) y Resultados | Pendiente |

## Resultados provisorios

- Con 12 mapas (Joaquín, 5 folds): el MLP detecta mucho mejor los cortes sanos que E2 (FP 20 % vs 98 %), pero en cortes con tumor segmenta peor (Dice 0.555 vs 0.625) porque se queda corto en el borde. Por eso se propone "modelo + Chan-Vese".
- Demo con 20 mapas (fold 0, 8 pacientes de train y 3 de test, solo sirve para comprobar que el código funciona), Dice 3D por paciente: E3_rf 0.491, E4_rf 0.448, E5_mlp 0.515, E6_rf_aprox 0.331, E6_rf_detalle 0.193.
- Cada RF pesa 20–35 MB con unas 45 000 filas. Con 200 000 filas, 5 folds y 4 RF, `results/final/modelos/` puede llegar a varios GB, y la predicción de los RF tarda más que la del MLP.

## Último mensaje de Rama al grupo (viernes 4/12)

> Subí wavelet + RF a main (ab833d5). 20 mapas, `FAMILIAS` con region/textura/gradientes/wavelet_aprox/wavelet_detalle (el `wavelet_detalle` viejo del TPI quedó en textura para que E6 compare 4 vs 4). ESPEC tiene E3_rf, E4_rf, E5_mlp, E6_rf_aprox y E6_rf_detalle. La demo corre bien en 7 min. Ojo Joaquín: cada RF pesa 20–35 MB con la demo, con 200k filas y 5 folds la carpeta de modelos puede pesar varios GB, y la predicción de los RF va a tardar más que la del MLP. Si `git pull` falla por SSL: `git -c http.sslBackend=schannel pull`.

Actualizar la tabla del plan y esta sección a medida que se avance.
