"""Validación final de los métodos sin aprendizaje (E0 y E2) sobre TODOS los cortes, con fold por paciente."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # backend sin ventanas: solo se guardan archivos, nunca plt.show
import matplotlib.pyplot as plt

from etapa0_datos import build_index, load_flair, load_mask
from etapa1_preprocesamiento import brain_mask, preprocess
from etapa2_mapas import compute_features, FEATURE_NAMES
from etapa3_seleccion import SELECTED_FEATURES
from etapa4_segmentacion import segment_baseline, segment, postprocess, refine_chan_vese
from etapa5_validacion import evaluate, INTENSITY_COL  # misma métrica que el TPI (maneja cortes sanos)
from utils_cv import folds_por_paciente, fold_de_cada_corte, por_paciente

# carpeta de salida de tablas y figuras de la validación final
OUT = "results/final"
METRICAS = ["Dice", "IoU", "sensibilidad", "especificidad"]
# cortes con menos píxeles de cerebro que esto se consideran en blanco (predicción vacía)
MIN_PIXELS_CEREBRO = 100


def pred_e0(raw):
    """E0: Otsu de 2 clases sobre la imagen cruda + el mismo posprocesado que el método propuesto."""
    # igual que la línea base de etapa5: Otsu sobre raw y posprocesado
    return postprocess(segment_baseline(raw))


def pred_e2(feats, brain, idx_sel):
    """E2: k-means con SELECTED_FEATURES + posprocesado + refinamiento Chan-Vese (igual que etapa5)."""
    # el mapa de intensidad completo se usa para elegir el cluster tumor
    ref = feats[..., INTENSITY_COL]
    # k-means de 3 clusters sobre los mapas seleccionados dentro del cerebro, y posprocesado
    prop = postprocess(segment(feats[..., idx_sel], brain=brain, ref=ref))
    # si k-means no dejó nada no hay contorno inicial para Chan-Vese
    if not prop.any():
        return prop
    # refinamiento del borde partiendo de la máscara de k-means
    return refine_chan_vese(ref, prop, brain)


def validar_baselines(indice, fold_corte):
    """Recorre todos los cortes una sola vez, aplica E0 y E2 y devuelve un DataFrame largo."""
    # posiciones de las columnas de los mapas seleccionados
    idx_sel = [FEATURE_NAMES.index(n) for n in SELECTED_FEATURES]
    filas = []
    for n, r in enumerate(indice.itertuples()):
        # lectura del corte y de su máscara real (binarizada)
        raw = load_flair(r.img_path)
        gt = load_mask(r.mask_path) > 0
        # máscara del cerebro: se calcula una vez por corte
        brain = brain_mask(raw)
        if brain.sum() < MIN_PIXELS_CEREBRO:
            # corte en blanco: no hay cerebro, ambos métodos predicen vacío (evita Otsu/k-means sobre nada)
            vacio = np.zeros_like(gt, dtype=bool)
            preds = {"E0_otsu": vacio, "E2_kmeans_chanvese": vacio}
        else:
            # mapas calculados UNA vez por corte y reutilizados por ambos métodos
            feats = compute_features(preprocess(raw))
            preds = {"E0_otsu": pred_e0(raw),
                     "E2_kmeans_chanvese": pred_e2(feats, brain, idx_sel)}
        # un registro por (método, corte) con su paciente y su fold
        for metodo, pred in preds.items():
            filas.append(dict(metodo=metodo, patient=r.patient, slice=r.slice,
                              fold=int(fold_corte.iloc[n]), has_tumor=bool(r.has_tumor),
                              **evaluate(pred, gt)))
        # progreso cada 200 cortes
        if n % 200 == 0:
            print(f"{n}/{len(indice)} cortes", flush=True)
    return pd.DataFrame(filas)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)

    # índice con TODOS los cortes (con y sin tumor); reset_index para que posición e índice coincidan
    indice = build_index().reset_index(drop=True)
    # indice = indice.iloc[::40].reset_index(drop=True)  # PRUEBA rápida: descomentar para ~100 cortes

    # folds por paciente: los mismos que usarán RF y MLP en etapa7
    folds = folds_por_paciente(indice, n_splits=5)
    fold_corte = fold_de_cada_corte(indice, folds)

    # métricas por corte, con paciente y fold, para comparar luego en los mismos folds
    res = validar_baselines(indice, fold_corte)
    res.to_csv(f"{OUT}/metricas_por_corte_baselines.csv", index=False)

    # agregación por paciente: cada paciente pesa igual sin importar su cantidad de cortes
    pac = por_paciente(res)
    pac.to_csv(f"{OUT}/metricas_por_paciente_baselines.csv")

    # resumen: media y desvío entre pacientes de cada métrica
    resumen = pac.groupby("metodo")[METRICAS].agg(["mean", "std"])
    # Dice solo en cortes con tumor, para poder compararlo con el TPI
    resumen[("Dice_cortes_con_tumor", "mean")] = res[res.has_tumor].groupby("metodo")["Dice"].mean()
    resumen.to_csv(f"{OUT}/resumen_baselines.csv")
    print(resumen.round(3))

    # boxplot del Dice medio por paciente, un cajón por método
    d = pac["Dice"].unstack("metodo")
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.boxplot([d[c].dropna() for c in d.columns])
    ax.set_xticklabels(d.columns)
    ax.set_ylabel("Dice medio por paciente")
    ax.set_title("E0 vs E2 (CV por paciente, todos los cortes)")
    fig.tight_layout()
    fig.savefig(f"{OUT}/dice_por_paciente_baselines.png", dpi=150)
    plt.close(fig)