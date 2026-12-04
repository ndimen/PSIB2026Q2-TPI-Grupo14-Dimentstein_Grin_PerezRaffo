"""Etapa 9 (E7): ¿qué familia de mapas usa el Random Forest con los 20 mapas (E4)?

1) Importancia por permutación agrupada por familia (siempre): para cada fold se carga el RF ya
   entrenado por etapa7 (results/final/modelos/E4_rf_fold{k}.joblib) y se evalúa sobre píxeles de los
   pacientes de test de ese fold. Se mezclan juntas todas las columnas de una familia y se mide cuánto
   empeora la clasificación. No reentrena nada: solo predice.
2) Ablation (opcional, argumento "ablacion"): se reentrena el RF sin una familia, con los mismos píxeles
   de entrenamiento que usó etapa7, y se compara contra el RF completo sobre los mismos píxeles de test.

Uso (desde la raíz del repo, después de etapa7_modelos.py):
    python etapa9_importancia.py                 -> 5 folds, solo permutación
    python etapa9_importancia.py ablacion        -> 5 folds, permutación + ablation (reentrena 25 RF)
    python etapa9_importancia.py demo [ablacion] -> con el modelo del fold 0 de la demo de etapa7

Las métricas son a nivel píxel (no Dice 3D), porque la permutación cambia la entrada de cada píxel:
- AUC ROC: no depende de un umbral ni de la proporción de clases del muestreo (métrica principal).
- Dice por píxel con el umbral que etapa7 eligió para ese fold (umbrales_por_fold.csv).
"""
import os
import sys
import time
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")  # backend sin ventanas: solo se guardan archivos, nunca plt.show
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

from etapa0_datos import build_index
from etapa2_mapas import ALL_FEATURE_NAMES, FAMILIAS
from etapa7_modelos import (DIR_MODELOS, OUT, NOMBRES, armar_cache, entrenar_rf,
                            muestrear_cortes, recortar)
from utils_cv import folds_por_paciente

METODO = "E4_rf"  # RF con los 20 mapas: el único que ve todas las familias
N_REPETICIONES = 5  # permutaciones por familia y fold (promedia el azar de la mezcla)
MAX_FILAS_TEST = 150_000  # tope de píxeles de test por fold, para que cada predicción tarde segundos
COLOR = "#257de0"  # un solo tono: la familia se lee en el eje, no en el color
# nombres para las figuras (las claves de FAMILIAS quedan como en el código)
ETIQUETAS = {"region": "región", "textura": "textura", "gradientes": "gradientes",
             "wavelet_aprox": "wavelet aproximación", "wavelet_detalle": "wavelet detalle"}


def metricas(y, prob, umbral):
    """AUC ROC y Dice por píxel (con el umbral del fold) de un conjunto de píxeles."""
    pred = prob > umbral
    inter = (pred & y).sum()
    return dict(AUC=roc_auc_score(y, prob), Dice_pixel=2 * inter / (pred.sum() + y.sum()))


def permutar_familias(modelo, X, y, umbral, rng, n_rep=N_REPETICIONES):
    """Importancia de cada familia = métrica original - métrica con la familia permutada.
    Las columnas de una familia se mezclan con la MISMA permutación de filas: así se rompe su relación con
    la etiqueta pero se conserva la correlación entre los mapas de la familia (que son parecidos entre sí)
    y el modelo no puede reemplazar un mapa permutado por su vecino de la misma familia."""
    base = metricas(y, modelo.predict_proba(X)[:, 1], umbral)
    filas = []
    for familia, cols in FAMILIAS.items():
        for rep in range(n_rep):
            Xp = X.copy()
            Xp[:, cols] = X[rng.permutation(len(X))][:, cols]
            m = metricas(y, modelo.predict_proba(Xp)[:, 1], umbral)
            filas.append(dict(familia=familia, rep=rep, **m,
                              caida_AUC=base["AUC"] - m["AUC"],
                              caida_Dice_pixel=base["Dice_pixel"] - m["Dice_pixel"]))
    return base, filas


def ablation(X_tr, y_tr, X_te, y_te, umbral, seed):
    """Reentrena el RF sin cada familia (mismos píxeles y semilla que etapa7) y evalúa en test."""
    filas = []
    for familia, cols in FAMILIAS.items():
        resto = [c for c in range(X_tr.shape[1]) if c not in cols]
        t0 = time.time()
        m = entrenar_rf(X_tr, y_tr, resto, seed=0)  # misma semilla que el RF de etapa7
        prob = m.predict_proba(X_te[:, resto])[:, 1]
        filas.append(dict(familia=familia, **metricas(y_te, prob, umbral)))
        print(f"    sin {familia}: AUC {filas[-1]['AUC']:.4f} ({time.time() - t0:.0f} s)", flush=True)
    return filas


def umbral_del_fold(sufijo, k):
    """Umbral de probabilidad que etapa7 eligió para E4 en ese fold (0.5 si no está el CSV)."""
    ruta = f"{OUT}/umbrales_por_fold{sufijo}.csv"
    if os.path.exists(ruta):
        u = pd.read_csv(ruta).query("metodo == @METODO and fold == @k")["umbral"]
        if len(u):
            return float(u.iloc[0])
    print(f"AVISO: sin umbral de {METODO} para el fold {k} en {ruta}; se usa 0.5")
    return 0.5


def resumir(df, columna):
    """Media y desvío entre folds (o entre repeticiones si hay un solo fold), por familia."""
    por = "fold" if df["fold"].nunique() > 1 else "rep"
    g = df.groupby(["familia", por])[columna].mean().groupby("familia")
    return pd.DataFrame({"media": g.mean(), "desvio": g.std().fillna(0)}).sort_values("media")


def graficar(res, titulo, xlabel, ruta):
    """Barras horizontales (familia más importante arriba) con el desvío como barra de error."""
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.barh([ETIQUETAS.get(f, f) for f in res.index], res["media"], xerr=res["desvio"], color=COLOR,
            height=0.6, error_kw=dict(ecolor="#555555", elinewidth=1, capsize=3))
    ax.axvline(0, color="#999999", linewidth=0.8)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.grid(axis="x", color="#e5e5e5", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel)
    ax.set_title(titulo, fontsize=10)
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    demo = "demo" in sys.argv[1:]
    con_ablation = "ablacion" in sys.argv[1:]
    sufijo = "_demo" if demo else ""
    dir_out = f"{OUT}/importancia{sufijo}"
    os.makedirs(dir_out, exist_ok=True)
    assert len(NOMBRES) == len(ALL_FEATURE_NAMES), "etapa7 tiene que estar usando los 20 mapas"

    indice = build_index().reset_index(drop=True)
    folds = folds_por_paciente(indice, n_splits=5)  # los mismos folds que etapa7
    pac = indice["patient"].to_numpy()
    if demo:
        # mismo subconjunto que el modo demo de etapa7: 8 pacientes de train y 3 de test del fold 0
        tr, te = folds[0]
        tr = tr[np.isin(pac[tr], list(dict.fromkeys(pac[tr]))[:8])]
        te = te[np.isin(pac[te], list(dict.fromkeys(pac[te]))[:3])]
        folds = [(tr, te)]
    else:
        armar_cache(indice)  # no hace nada si etapa7 ya lo armó en esta máquina

    t0 = time.time()
    filas_perm, filas_base, filas_abl = [], [], []
    for k, (tr, te) in enumerate(folds):
        ruta = f"{DIR_MODELOS}/{METODO}_fold{k}.joblib"
        if not os.path.exists(ruta):
            print(f"AVISO: falta {ruta} (¿se corrió etapa7_modelos.py?); se saltea el fold {k}")
            continue
        modelo = joblib.load(ruta)
        umbral = umbral_del_fold(sufijo, k)
        # píxeles de los pacientes de test del fold: el modelo nunca los vio
        X_te, y_te, _ = muestrear_cortes(indice, te, seed=k)
        X_te, y_te = recortar(X_te, y_te, MAX_FILAS_TEST, seed=k)
        base, filas = permutar_familias(modelo, X_te, y_te, umbral, np.random.default_rng(k))
        filas_base.append(dict(fold=k, umbral=umbral, n_pixeles=len(y_te),
                               frac_tumor=y_te.mean(), **base))
        filas_perm += [dict(fold=k, **f) for f in filas]
        print(f"fold {k}: {len(y_te)} píxeles de test | AUC {base['AUC']:.4f} | "
              f"Dice píxel {base['Dice_pixel']:.4f} | {time.time() - t0:.0f} s", flush=True)

        if con_ablation:
            # mismos píxeles de entrenamiento que correr_fold de etapa7 (misma semilla k y mismo tope)
            X, y, _ = muestrear_cortes(indice, tr, seed=k)
            X_tr, y_tr = recortar(X, y, seed=k)
            filas_abl += [dict(fold=k, **f, caida_AUC=base["AUC"] - f["AUC"],
                               caida_Dice_pixel=base["Dice_pixel"] - f["Dice_pixel"])
                          for f in ablation(X_tr, y_tr, X_te, y_te, umbral, k)]

    if not filas_perm:
        sys.exit("No hay ningún modelo de E4 para evaluar.")
    base = pd.DataFrame(filas_base)
    perm = pd.DataFrame(filas_perm)
    base.to_csv(f"{dir_out}/metricas_base.csv", index=False)
    perm.to_csv(f"{dir_out}/permutacion_por_familia.csv", index=False)
    por = "folds" if perm["fold"].nunique() > 1 else "repeticiones"
    tabla = pd.concat({m: resumir(perm, f"caida_{m}") for m in ("AUC", "Dice_pixel")}, axis=1)
    tabla.to_csv(f"{dir_out}/resumen_permutacion.csv")
    print("\nImportancia por permutación (caída de la métrica al mezclar la familia):")
    print(tabla.sort_values(("AUC", "media"), ascending=False).round(4))
    graficar(resumir(perm, "caida_AUC"),
             f"Importancia por permutación de cada familia ({METODO})",
             f"caída del AUC por píxel en test\n(media ± desvío entre {por})",
             f"{dir_out}/permutacion_familias.png")

    if filas_abl:
        abl = pd.DataFrame(filas_abl)
        abl.to_csv(f"{dir_out}/ablation_por_familia.csv", index=False)
        # en la ablation hay una sola corrida por fold: el desvío es entre folds (0 con un solo fold)
        tabla = pd.concat({m: resumir(abl.assign(rep=0), f"caida_{m}") for m in ("AUC", "Dice_pixel")},
                          axis=1)
        tabla.to_csv(f"{dir_out}/resumen_ablation.csv")
        print("\nAblation (caída de la métrica al reentrenar sin la familia):")
        print(tabla.sort_values(("AUC", "media"), ascending=False).round(4))
        graficar(resumir(abl.assign(rep=0), "caida_AUC"),
                 f"Ablation: RF reentrenado sin cada familia ({METODO})",
                 "caída del AUC por píxel en test" + ("\n(media ± desvío entre folds)"
                                                      if abl["fold"].nunique() > 1 else ""),
                 f"{dir_out}/ablation_familias.png")
    print(f"\nGuardado en {dir_out}/ ({(time.time() - t0) / 60:.1f} min)")
