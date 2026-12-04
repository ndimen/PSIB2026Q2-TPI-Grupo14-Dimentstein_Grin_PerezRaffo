"""E1: Multi-Otsu con 3 y 4 clases sobre TODOS los cortes, con folds por paciente (esquema de utils_cv)."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # backend sin ventanas: solo se guardan archivos, nunca plt.show
import matplotlib.pyplot as plt

from etapa0_datos import build_index, load_flair, load_mask
from etapa1_preprocesamiento import brain_mask, preprocess
from etapa4_segmentacion import segment_baseline, segment_multiotsu, postprocess
from etapa5_validacion import evaluate  # misma métrica que el TPI (maneja cortes sanos)
from etapa7_modelos import conteos, dice_3d  # píxeles por corte para el Dice 3D por paciente
from utils_cv import folds_por_paciente, fold_de_cada_corte, por_paciente

# carpeta de salida de tablas y figuras de la validación final
OUT = "results/final"
METRICAS = ["Dice", "IoU", "sensibilidad", "especificidad"]
# cortes con menos píxeles de cerebro que esto se consideran en blanco (predicción vacía)
MIN_PIXELS_CEREBRO = 100
# configuraciones de E1: nombre del método -> número de clases de Multi-Otsu
CONFIGS = {"E1_multiotsu3": 3, "E1_multiotsu4": 4}

# ¿POR QUÉ E1 RESPONDE "cuánto de la ventaja de k-means se debe a usar 3 clases"?
# k-means (E2) se diferencia de Otsu (E0) en DOS cosas a la vez: (a) usa 3 clases en vez de 2 y
# (b) trabaja con mapas (media_local, intensidad, asimetría) y refina con Chan-Vese. Con solo E0 y E2
# no se puede separar cuál de las dos causas explica la mejora.
# Multi-Otsu es el eslabón intermedio: usa 3 (o 4) clases pero SOLO con la intensidad, sin mapas
# ni Chan-Vese, y con el mismo posprocesado. Entonces:
#   - E1 vs E0 aísla el efecto de tener más clases (misma información, distinto número de clases).
#   - E2 vs E1 (3 clases) aísla el efecto de los mapas + Chan-Vese (mismo número de clases).
# Si E1(3) ya se acerca a E2, la ventaja venía de las 3 clases; si queda cerca de E0, venía de los mapas.
# E1 con 4 clases muestra además si agregar clases sigue ayudando o solo parte el tejido de más.


def pred_e1(img_z, brain, classes):
    """E1: Multi-Otsu sobre el corte preprocesado + el mismo posprocesado que los demás métodos."""
    # umbrales calculados solo con el cerebro del propio corte (no aprende nada de otros pacientes)
    return postprocess(segment_multiotsu(img_z, brain, classes=classes))


def validar_multiotsu(indice, fold_corte):
    """Recorre todos los cortes una vez, aplica Multi-Otsu 3 y 4 clases y devuelve un DataFrame largo."""
    filas = []
    for n, r in enumerate(indice.itertuples()):
        # lectura del corte y de su máscara real (binarizada)
        raw = load_flair(r.img_path)
        gt = load_mask(r.mask_path) > 0
        # máscara del cerebro: se calcula una vez por corte
        brain = brain_mask(raw)
        if brain.sum() < MIN_PIXELS_CEREBRO:
            # corte en blanco: no hay cerebro, todas las configuraciones predicen vacío
            preds = {m: np.zeros_like(gt, dtype=bool) for m in CONFIGS}
        else:
            # el preprocesamiento se hace UNA vez y se reutiliza en las dos configuraciones
            img_z = preprocess(raw)
            preds = {m: pred_e1(img_z, brain, c) for m, c in CONFIGS.items()}
        # un registro por (método, corte) con su paciente y su fold
        for metodo, pred in preds.items():
            filas.append(dict(metodo=metodo, patient=r.patient, slice=r.slice,
                              fold=int(fold_corte.iloc[n]), has_tumor=bool(r.has_tumor),
                              **evaluate(pred, gt), **conteos(pred, gt)))
        # progreso cada 200 cortes
        if n % 200 == 0:
            print(f"{n}/{len(indice)} cortes", flush=True)
    return pd.DataFrame(filas)


def figura_demo(indice, ruta):
    """Figura de un corte con tumor (área mediana): FLAIR, GT, Otsu, Multi-Otsu 3 y 4 clases."""
    # corte de área de tumor mediana, igual criterio que la figura de la etapa 4
    con_tumor = indice[indice["has_tumor"]].sort_values("tumor_area")
    fila = con_tumor.iloc[len(con_tumor) // 2]
    raw, gt = load_flair(fila["img_path"]), load_mask(fila["mask_path"]) > 0
    brain, img_z = brain_mask(raw), preprocess(raw)
    # Otsu (E0) sobre la imagen cruda y Multi-Otsu (E1) sobre la preprocesada
    paneles = [(None, "FLAIR"), (gt, "Ground truth"),
               (postprocess(segment_baseline(raw)), "Otsu (2 clases)"),
               (pred_e1(img_z, brain, 3), "Multi-Otsu 3 clases"),
               (pred_e1(img_z, brain, 4), "Multi-Otsu 4 clases")]
    fig, ax = plt.subplots(1, 5, figsize=(20, 4))
    for i, (a, (m, titulo)) in enumerate(zip(ax, paneles)):
        a.imshow(raw, cmap="gray")
        if m is not None:
            a.contour(m, levels=[0.5], colors="r")  # borde de la máscara en rojo
            # Dice del corte en el título (métrica oficial: evaluate); el panel 1 es el GT
            if i > 1:
                titulo += f" | Dice {evaluate(m, gt)['Dice']:.2f}"
        a.set_title(titulo, fontsize=10)
        a.axis("off")
    fig.suptitle(f"{fila['patient']} corte {fila['slice']}")
    fig.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)

    # índice con TODOS los cortes (con y sin tumor); mismo reset_index y mismos folds que etapa5_final
    indice = build_index().reset_index(drop=True)
    # indice = indice.iloc[::40].reset_index(drop=True)  # PRUEBA rápida: descomentar para ~100 cortes
    folds = folds_por_paciente(indice, n_splits=5)
    fold_corte = fold_de_cada_corte(indice, folds)

    # métricas por corte con paciente y fold
    res = validar_multiotsu(indice, fold_corte)
    res.to_csv(f"{OUT}/metricas_por_corte_multiotsu.csv", index=False)

    # agregación por paciente y resumen (media y desvío entre pacientes)
    pac = por_paciente(res)
    pac.to_csv(f"{OUT}/metricas_por_paciente_multiotsu.csv")
    resumen = pac.groupby("metodo")[METRICAS].agg(["mean", "std"])
    # Dice solo en cortes con tumor, comparable con el TPI
    resumen[("Dice_cortes_con_tumor", "mean")] = res[res.has_tumor].groupby("metodo")["Dice"].mean()
    # métrica principal del final: Dice 3D por paciente (media y desvío entre pacientes)
    d3 = dice_3d(res, ["metodo"]).groupby("metodo")
    resumen[("Dice_3D", "mean")], resumen[("Dice_3D", "std")] = d3.mean(), d3.std()
    resumen.to_csv(f"{OUT}/resumen_multiotsu.csv")
    print(resumen.round(3))

    # figura cualitativa de un corte con tumor
    figura_demo(indice, f"{OUT}/multiotsu_demo.png")