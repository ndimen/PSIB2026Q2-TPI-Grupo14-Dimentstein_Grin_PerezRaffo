# etapa4_segmentacion.py - Etapa 4: segmentar el tumor (línea base con Otsu y método propuesto con k-means)
# Uso (desde la raíz del repo):  python etapa4_segmentacion.py
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # backend sin ventanas: solo guardamos archivos
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu, threshold_multiotsu
from skimage.morphology import disk
from skimage.segmentation import morphological_chan_vese
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from etapa0_datos import load_flair, load_mask, build_index  
from etapa1_preprocesamiento import brain_mask, preprocess          

SEED = 42          # semilla fija para k-means
N_CLUSTERS = 3     # 3 grupos: tejido oscuro, parénquima normal e hiperintenso (tumor/edema)
INTENSITY_IDX = 0  # índice de la feature de intensidad dentro del array de features


def simple_features(img):
    """Features provisorias (H, W, 2): intensidad preprocesada y media local."""
    # TODO: reemplazar por compute_features de etapa2_mapas y SELECTED_FEATURES de etapa3_seleccion
    # Solo features de REGIÓN (homogéneas dentro de un tejido). Las de BORDE (Sobel, desvío local) valen mucho
    # en cualquier límite (cráneo/fondo, contorno del tumor) y poco en el interior del tumor: k-means termina
    # agrupando bordes en vez de tejidos y elige el anillo del cráneo como "tumor".
    pre = preprocess(img)                                          # z-score dentro del cerebro, fondo en 0
    mean = ndi.uniform_filter(pre, size=7)                         # media local 7x7: intensidad suavizada
    return np.stack([pre, mean], axis=-1)


def segment_baseline(img):
    """Línea base: umbral de Otsu calculado solo con los píxeles del cerebro."""
    brain = brain_mask(img)                     # sin esto, Otsu separaría cerebro de fondo y no tumor de tejido
    return (img > threshold_otsu(img[brain])) & brain


def segment_multiotsu(img_z, brain, classes=3):
    """Multi-Otsu con `classes` clases sobre los píxeles del cerebro; el tumor es la clase más brillante."""
    vals = img_z[brain]                                       # umbrales calculados SOLO con píxeles del cerebro
    # sin al menos `classes` valores distintos threshold_multiotsu falla (cortes casi vacíos): predicción vacía
    if vals.size == 0 or np.unique(vals).size < classes:
        return np.zeros(brain.shape, dtype=bool)
    t = threshold_multiotsu(vals, classes=classes)            # classes-1 umbrales ordenados de menor a mayor
    return (img_z > t[-1]) & brain                            # en FLAIR el tumor es la clase de mayor intensidad


def segment(features, brain=None, n_clusters=N_CLUSTERS, ref=None):
    """K-means sobre las features dentro del cerebro; el tumor es el cluster de mayor intensidad media.
    ref: mapa 2D (H, W) con el que se elige el cluster tumor; si es None se usa la columna INTENSITY_IDX."""
    if brain is None:
        brain = features[..., INTENSITY_IDX] != 0
    X = StandardScaler().fit_transform(features[brain])
    labels = KMeans(n_clusters, n_init=10, random_state=SEED).fit_predict(X)
    vals = X[:, INTENSITY_IDX] if ref is None else ref[brain]
    means = np.bincount(labels, weights=vals) / np.bincount(labels)
    mask = np.zeros(brain.shape, dtype=bool)
    mask[brain] = labels == np.argmax(means)
    return mask


def postprocess(mask, radius=2):
    """Apertura, cierre, relleno de huecos y componente conexa más grande."""
    se = disk(radius)                                  # elemento estructurante circular
    m = ndi.binary_opening(mask, structure=se)         # saca píxeles sueltos y puentes finos
    m = ndi.binary_closing(m, structure=se)            # cierra grietas pequeñas en el borde del tumor
    m = ndi.binary_fill_holes(m)                       # rellena huecos internos (necrosis, ruido)
    lab, n = ndi.label(m)                              # etiquetamos componentes conexas
    if n == 0:                                         # nada segmentado: devolvemos la máscara vacía
        return m
    return lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1  # nos quedamos con la más grande


def refine_chan_vese(img, mask, brain, margin=15, n_iter=50, smoothing=1):
    """Refina el borde de mask con Chan-Vese morfológico en una ventana alrededor de la máscara inicial."""
    if not mask.any():                                  # nada que refinar
        return mask
    # Región de trabajo: la máscara dilatada 'margin' px, dentro del cerebro. Chan-Vese es un modelo de
    # 2 fases (adentro/afuera) que compara las intensidades medias: en toda la imagen separaría cualquier
    # tejido brillante (sustancia gris) del resto. En una ventana local, "afuera" es el tejido que rodea al tumor.
    roi = ndi.binary_dilation(mask, structure=disk(margin)) & brain
    sl = ndi.find_objects(roi.astype(np.uint8))[0]      # rectángulo que contiene la región (para no procesar todo)
    sub = img[sl].astype(float)
    # Arranca desde la máscara de k-means y mueve el borde minimizando la energía de Chan-Vese:
    # sum (I - c_adentro)² + sum (I - c_afuera)², más un término de suavidad del contorno
    ls = morphological_chan_vese(sub, n_iter, init_level_set=mask[sl], smoothing=smoothing).astype(bool)
    if sub[ls].mean() < sub[~ls].mean():                # por las dudas: la fase "tumor" es la más brillante
        ls = ~ls
    out = np.zeros_like(mask, dtype=bool)
    out[sl] = ls & roi[sl]                              # no se permite crecer fuera de la ventana ni del cerebro
    out = ndi.binary_fill_holes(out)
    lab, n = ndi.label(out)                             # componente más grande, como en postprocess
    return lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1 if n else out


if __name__ == "__main__":
    out = Path("results")
    out.mkdir(exist_ok=True)
    idx = build_index()

    # Corte de demo: el de área de tumor mediana (ni el más fácil ni el más difícil)
    con_tumor = idx[idx["has_tumor"]].sort_values("tumor_area")
    fila = con_tumor.iloc[len(con_tumor) // 2]
    img, gt = load_flair(fila["img_path"]), load_mask(fila["mask_path"]).astype(bool)

    # Aplicamos el mismo posprocesamiento a ambos para que la diferencia venga solo de las features
    base = postprocess(segment_baseline(img))
    feats = simple_features(img)
    prop = postprocess(segment(feats))
    # Chan-Vese sobre la intensidad preprocesada (columna 0), arrancando desde la máscara de k-means
    cv = refine_chan_vese(feats[..., 0], prop, brain_mask(img))

    # Dice rápido solo para el título; la métrica oficial es evaluate() de la etapa 5
    dice = lambda p: 2 * (p & gt).sum() / (p.sum() + gt.sum() + 1e-8)

    fig, ax = plt.subplots(1, 5, figsize=(20, 4))
    paneles = [(None, "FLAIR"), (gt, "Ground truth"),
               (base, f"Línea base (Otsu) | Dice {dice(base):.2f}"),
               (prop, f"Propuesto (k-means) | Dice {dice(prop):.2f}"),
               (cv, f"k-means + Chan-Vese | Dice {dice(cv):.2f}")]
    for a, (m, titulo) in zip(ax, paneles):
        a.imshow(img, cmap="gray")
        if m is not None:
            a.contour(m, levels=[0.5], colors="r")   # borde de la máscara en rojo
        a.set_title(titulo, fontsize=10)
        a.axis("off")
    fig.suptitle(f"{fila['patient']} corte {fila['slice']}")
    plt.savefig(out / "etapa4_segmentacion.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"{fila['patient']} corte {fila['slice']} | Dice base: {dice(base):.3f} | "
          f"Dice propuesto: {dice(prop):.3f} | Dice + Chan-Vese: {dice(cv):.3f}")
    print(f"Figura guardada en {out / 'etapa4_segmentacion.png'}")