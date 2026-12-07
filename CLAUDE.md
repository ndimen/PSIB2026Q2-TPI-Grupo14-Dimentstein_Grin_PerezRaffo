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
| Viernes 4/12 | Nico (lo hizo Rama) | Agregar `**conteos(pred, gt)` en `etapa5_final.py` y `etapa5_multiotsu.py`, volver a correrlos y subir los CSV (Dice 3D para E0, E1 y E2) | ✅ Hecho. `etapa5_final.py` ahora corre en paralelo por corte (~35 min en vez de ~6 h, mismo resultado) |
| Sábado mañana | Joaquín | Corrida definitiva: `python etapa7_modelos.py completo` (20 mapas, RF y MLP, 5 folds), después `final` para la interfaz | ✅ Hecho (commit `2e7b262`, `correr_definitiva.py`, 3,7 h en total). Log en `results/final/corrida_definitiva.log` |
| Sábado | Joaquín | Variante "modelo + Chan-Vese": el modelo detecta y Chan-Vese ajusta el borde | ✅ Hecho: `E4_rf_cv` y `E5_mlp_cv` (`MODELOS_CON_CV` en etapa7); Chan-Vese solo en cortes donde el modelo detectó tumor |
| Sábado tarde | Rama | **E7**: importancia por permutación agrupada por familia con `results/final/modelos/E4_rf_fold{k}.joblib` y los píxeles de test de cada fold (`muestrear_cortes(indice, te)`), sin otra pasada completa. Si hay tiempo, ablation: sacar una familia y reentrenar | ✅ Script listo (`etapa9_importancia.py`), probado con la demo. Corrido por Joaquín: `results/final/importancia/` |
| Sábado tarde | Nico | Estadística (paso 9): Wilcoxon pareado por paciente con Holm en E0–E2, E1–E2, E2–E4, E3–E4, E4–E5 y E6 aprox–detalle, más IC 95 % por bootstrap de pacientes (1000). Figuras: boxplot de Dice 3D por método, Dice por tercil de tamaño de tumor, FP en cortes sanos y 3 casos visuales | ✅ Script listo (`etapa8_resultados.py`, lo hizo Rama). Corrido con los datos definitivos (commit `3769dc2`, que agrega la figura `cortes_sanos.png`): `results/final/resultados/` |
| Sábado noche y domingo | Todos | Informe y presentación. Rama: Desarrollo (acondicionamiento, mapas, wavelet, RF). Nico: Estado del arte, Problemática (con el link de Kaggle) y Resultados | ✅ Hechos. Desde el lunes 7/12 se están afinando |

## Notas para la corrida definitiva (Joaquín)

- `completo` y `final` arman primero, en paralelo, el caché de mapas que falte (`armar_cache`). También se puede armar solo con `python etapa7_modelos.py cache`. El caché depende de la máquina: no está en git.
- Probado el viernes: `demo` completo; `final` sobre los 11 pacientes de la demo, con los `*_final.joblib` cargados en la interfaz (segmenta con E4, E5 y E6 sin errores).
- Tiempo estimado de `completo`: varias horas (unas 4–6 h). La predicción de un RF tarda ~0,17 s por corte con `n_jobs=-1`, y por fold se predicen ~600 cortes de validación y ~800 de test con 4 RF; además el ajuste del umbral y el entrenamiento con 200 000 filas.
- Disco: cada RF de fold con 200 000 filas puede pesar ~100 MB; con 4 RF y 5 folds son unos 2 GB en `results/final/modelos/`.
- Si se agrega la variante "modelo + Chan-Vese", sumarla a `COMPARACIONES` y `METODOS_CASOS` en `etapa8_resultados.py`. El script toma solo cualquier método nuevo del CSV para las tablas y figuras.
- Después de `completo`, correr `python etapa9_importancia.py ablacion` (E7) en la misma máquina, porque usa los `E4_rf_fold{k}.joblib`, que no están en git. Estimado: menos de 1 h (la permutación solo predice; la ablation reentrena 5 RF por fold). Subir `results/final/importancia/`.
- En `etapa8_resultados.py` el tercil se calcula sobre el volumen tumoral del paciente (suma de `n_gt`), para que coincida con la unidad del Dice 3D. Los casos visuales son el mejor, el mediano y el peor paciente según `E4_rf`, en el corte con más tumor.

## Resultados definitivos (110 pacientes, 5 folds, 20 mapas)

Fuente: `results/final/resultados/resumen_metodos.csv` y `wilcoxon_holm.csv`. Dice 3D medio por paciente [IC 95 %] / Dice en cortes con tumor / % cortes sanos con FP:

- E3_rf (12 mapas) 0.564 [0.517, 0.608] / 0.542 / 22 %
- E4_rf (20 mapas) 0.553 [0.507, 0.596] / 0.540 / 24 %; E4_rf_cv 0.535 / 0.558 / 24 %
- E5_mlp 0.563 [0.516, 0.607] / 0.530 / 20 %; E5_mlp_cv 0.554 / 0.549 / 20 %
- E6_rf_aprox 0.389 / 0.508 / 46 %; E6_rf_detalle 0.301 / 0.370 / 44 %
- Baselines (corrida del viernes 4/12, son los definitivos), Dice 3D medio por paciente [IC 95 %]: E0_otsu 0.230 [0.195, 0.267]; E1_multiotsu3 0.391 [0.350, 0.430]; E1_multiotsu4 0.419 [0.379, 0.458]; E2_kmeans_chanvese 0.356 [0.317, 0.393]. Dice en cortes con tumor: 0.478 / 0.572 / 0.521 / 0.608. Cortes sanos con FP: 98 % / 97 % / 94 % / 98 %.
- **Ojo para el informe:** en Dice 3D, Multi-Otsu de 3 clases supera a E2 (diferencia −0.035, IC [−0.051, −0.019], Wilcoxon + Holm significativo), aunque E2 segmenta mejor los cortes con tumor (0.608 vs 0.572). Esto sugiere que la ventaja de E2 en el borde se pierde por los falsos positivos en cortes sanos. E0 < E2 también es significativo.


Comparaciones (Wilcoxon + Holm): E2 < E4 significativo (+0.197); E3 vs E4 y E4 vs E5 **no** significativos (los wavelet no mejoran al RF de 12 mapas); E6 aprox > detalle significativo; Chan-Vese **empeora** el Dice 3D de E4 (−0.018, significativo) aunque sube el Dice en cortes con tumor; en E5 la caída no es significativa.
E7 (caída de AUC por píxel al permutar / al sacar la familia): región 0.180 / 0.015 > wavelet_aprox 0.070 / 0.007 > textura 0.037 / 0.006 > wavelet_detalle 0.013 / 0.003 > gradientes ≈ 0.
Modelos para la interfaz (`final`, todos los pacientes): umbral 0.60–0.65 en RF, 0.55 en MLP, área mínima 500 px. Los `*_final.joblib` están solo en la PC de Joaquín (no van a git).

## Resultados provisorios (anteriores a la corrida definitiva; no usar en el informe)

- La corrida nueva de E0/E2 coincide con la anterior salvo en 14 cortes de E2 y 18 de Multi-Otsu, casi todas mínimas. No se verificó la causa: probablemente redondeos de k-means con otra cantidad de hilos y el arreglo de `preprocess` del commit 7c0751b.
- Con 12 mapas (Joaquín, 5 folds): el MLP detecta mucho mejor los cortes sanos que E2 (FP 20 % vs 98 %), pero en cortes con tumor segmenta peor (Dice 0.555 vs 0.625) porque se queda corto en el borde. Por eso se propone "modelo + Chan-Vese".
- Demo con 20 mapas (fold 0, 8 pacientes de train y 3 de test, solo sirve para comprobar que el código funciona), Dice 3D por paciente: E3_rf 0.491, E4_rf 0.448, E5_mlp 0.515, E6_rf_aprox 0.331, E6_rf_detalle 0.193.
- E7 en la demo (solo prueba que funciona): la familia que más pesa es región (caída del AUC por píxel 0.24 al permutarla, 0.04 al sacarla), después textura y wavelet aproximación; gradientes casi no aporta. La ablation reproduce exactamente el RF de etapa7 (mismos píxeles y semilla).
- Cada RF pesa 20–35 MB con unas 45 000 filas. Con 200 000 filas, 5 folds y 4 RF, `results/final/modelos/` puede llegar a varios GB, y la predicción de los RF tarda más que la del MLP.

## Último mensaje de Rama al grupo (viernes 4/12)

> Subí wavelet + RF a main (ab833d5). 20 mapas, `FAMILIAS` con region/textura/gradientes/wavelet_aprox/wavelet_detalle (el `wavelet_detalle` viejo del TPI quedó en textura para que E6 compare 4 vs 4). ESPEC tiene E3_rf, E4_rf, E5_mlp, E6_rf_aprox y E6_rf_detalle. La demo corre bien en 7 min. Ojo Joaquín: cada RF pesa 20–35 MB con la demo, con 200k filas y 5 folds la carpeta de modelos puede pesar varios GB, y la predicción de los RF va a tardar más que la del MLP. Si `git pull` falla por SSL: `git -c http.sslBackend=schannel pull`.

Actualizar la tabla del plan y esta sección a medida que se avance.
