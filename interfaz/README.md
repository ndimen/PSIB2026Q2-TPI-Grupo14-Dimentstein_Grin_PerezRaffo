# Interfaz gráfica – Segmentación de tumores en MRI FLAIR

Interfaz gráfica hecha con **PySide6** y **pyqtgraph** para ejecutar el pipeline sobre un corte: cargar un FLAIR, preprocesarlo, calcular los 20 mapas de características, segmentar el tumor con la línea base (Otsu), con k-means, con k-means refinado con Chan-Vese y con el modelo supervisado elegido (Random Forest o MLP), y calcular métricas y descriptores.

> La interfaz no reimplementa nada: llama a las funciones de las etapas que están en la raíz del repo, con los mismos parámetros que la validación (`etapa5_final.py` para los métodos no supervisados y `etapa7_modelos.py` para los modelos).

## Requisitos

- Python 3.10 o superior
- Las dependencias de `requirements.txt` (incluye `PySide6` y `pyqtgraph`)
- La carpeta `data/` en la raíz del repo, para navegar el dataset desde las listas. Sin ella, se puede abrir un `.tif` suelto con "Abrir corte".
- `results/etapa3_ranking.csv`, con los mapas que usa k-means. Ya está en el repo; se regenera con `python etapa3_seleccion.py`. Sin ese archivo se usan todos.
- Para el selector de modelo: los modelos `results/final/modelos/*_final.joblib`, que no están en el repo por su tamaño. Se entrenan una sola vez con `python etapa7_modelos.py final` (unos 30 minutos). Sin ellos, el selector queda desactivado y la interfaz funciona con los métodos no supervisados.

## Ejecución

Desde la raíz del repo:

```bash
python interfaz/main_window.py
```

## Archivos

| Archivo | Descripción |
|---|---|
| `ventana.ui` | Diseño de la interfaz, editable con Qt Designer. |
| `ui_ventana.py` | Código Python generado a partir del `.ui`. **No editar a mano**: se sobrescribe al regenerarlo. |
| `main_window.py` | Lógica de la ventana: conexión de botones y llamadas a las etapas del pipeline. |

## Editar la interfaz

```bash
pyside6-designer                                         # Archivo > Abrir > interfaz/ventana.ui (Ctrl+R: vista previa)
pyside6-uic interfaz/ventana.ui -o interfaz/ui_ventana.py   # regenerar después de cada cambio
```

## Organización de la ventana

- **Panel izquierdo:** controles en cinco etapas, en el orden del pipeline. Cada botón se habilita recién cuando se completó el paso anterior.
- **Panel derecho:** pestañas con las imágenes y las tablas.
- **Parte inferior:** registro de eventos y barra de progreso.

Menú **Archivo** (Abrir, Exportar CSV, Salir) y menú **Ayuda** (Acerca de).

### Panel de controles

| Etapa | Widget | Nombre de objeto | Función |
|---|---|---|---|
| 1. Carga de datos | Botón "Abrir corte (.tif)..." | `btnAbrir` | Abre un corte; la máscara `_mask.tif` se busca en la misma carpeta. |
| | Etiqueta | `lblArchivo` | Nombre del corte cargado. |
| | Lista desplegable | `comboPaciente` | Pacientes encontrados en `data/` (`build_index`). |
| | Lista desplegable | `comboCorte` | Cortes del paciente, con el área del tumor; al elegir uno se carga. |
| | Casilla | `chkSoloTumor` | Filtra las listas a cortes con tumor. |
| 2. Preprocesamiento | Botón "Preprocesar" | `btnPreprocesar` | Máscara de cerebro, NLM y z-score (`etapa1`). |
| 3. Mapas | Botón "Calcular mapas" | `btnMapas` | Los 20 mapas: 12 clásicos y 8 wavelet (`etapa2`, mismo cálculo que `etapa7_modelos.py`). |
| | Lista desplegable | `comboMapa` | Mapa a visualizar; marca los elegidos en la etapa 3. |
| 4. Segmentación | Lista desplegable "Modelo supervisado" | `comboModelo` | Modelo de `results/final/modelos/` (E3, E4, E5 o E6), o "(ninguno)". Al cambiarlo se vuelve a segmentar. |
| | Botón "Segmentar (métodos básicos y modelo)" | `btnSegmentar` | Línea base, k-means y k-means + Chan-Vese (`etapa4`) y el modelo elegido, con su umbral de probabilidad y área mínima (`etapa7`). |
| 5. Resultados | Botón "Calcular métricas" | `btnMetricas` | Dice, IoU, sensibilidad y especificidad de cada método, incluido el modelo (`etapa5`), y descriptores (`etapa6`). |
| | Botón "Exportar CSV" | `btnExportar` | Guarda métricas y descriptores del corte en `results/`. |

### Pestañas de visualización

Las vistas son `GraphicsLayoutWidget` de pyqtgraph: se puede hacer zoom con la rueda y desplazar arrastrando. En la pestaña Segmentación, los cuatro paneles se mueven juntos.

| Pestaña | Nombre de objeto | Contenido |
|---|---|---|
| Original | `vistaOriginal` | FLAIR crudo con el contorno de la máscara real (rojo). |
| Preprocesada | `vistaPre` | Máscara de cerebro e imagen preprocesada. |
| Mapas | `vistaMapa` | Mapa elegido (colormap viridis) con el contorno real. |
| Segmentación | `vistaSegmentacion` | GT (rojo), Otsu (amarillo), k-means (verde), k-means + Chan-Vese (celeste) y el modelo supervisado (magenta), siempre con el contorno real en rojo. |
| Probabilidad | `vistaProb` | Probabilidad de tumor por píxel del modelo elegido, con su umbral y área mínima. |
| Métricas | `tablaMetricas` | Métricas de cada método (una columna por método). |
| Descriptores | `tablaDescriptores` | Descriptores con la máscara real, con la de k-means + Chan-Vese y con la del modelo. |

### Parte inferior

`txtLog` (registro de eventos, solo lectura) y `barraProgreso` (avance por etapa del pipeline).

## Flujo de uso

1. Elegir **paciente y corte** en las listas (o **Abrir corte**).
2. **Preprocesar**.
3. **Calcular mapas** y recorrerlos con la lista.
4. Elegir el **modelo supervisado** y **Segmentar** (todos los métodos a la vez). La pestaña **Probabilidad** muestra el mapa del modelo.
5. **Calcular métricas** y, si se quiere, **Exportar CSV**.

## Notas

- Los parámetros (filtro, ventanas de los mapas, cantidad de clusters, radio del posprocesamiento, iteraciones de Chan-Vese, umbral y área mínima de cada modelo) **no se eligen desde la interfaz**: son los definidos en cada etapa o guardados con el modelo.
- Los modelos de la interfaz se entrenan con todos los pacientes, así que sus métricas sobre cortes del dataset son optimistas. Los valores válidos son los de la validación por paciente (`results/final/resultados/`).
- Las features del k-means son `SELECTED_FEATURES` de `etapa3_seleccion.py`. El cluster tumor se elige con el mapa de intensidad, y Chan-Vese refina el borde sobre ese mismo mapa, igual que en la validación.
- Si se renombra un widget en Designer, hay que actualizarlo también en `main_window.py`.
