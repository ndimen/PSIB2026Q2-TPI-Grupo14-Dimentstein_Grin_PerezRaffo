"""Etapa 8: estadística y figuras de la validación final (paso 9).

Lee los CSV por corte de todos los métodos (mismo formato y mismos folds por paciente) y calcula:
  - Métrica principal: Dice 3D por paciente (dice_3d de etapa7).
  - Secundarias: Dice medio en cortes con tumor y % de cortes sanos con falsos positivos, por paciente.
  - Media e IC 95 % por bootstrap de pacientes (1000 remuestreos) de cada métrica y método.
  - Wilcoxon pareado por paciente del Dice 3D, con corrección de Holm, en las comparaciones de COMPARACIONES.
  - Figuras: boxplot del Dice 3D por método, Dice 3D por tercil de volumen tumoral,
    % de cortes sanos con FP y 3 casos visuales.

Uso:
    python etapa8_resultados.py         -> con results/final/metricas_por_corte_modelos.csv (corrida completa)
    python etapa8_resultados.py demo    -> con metricas_por_corte_modelos_demo.csv (solo para probar el script)
"""
import os
import re
import sys
from types import SimpleNamespace

import joblib
import matplotlib
matplotlib.use("Agg")  # backend sin ventanas: solo se guardan archivos, nunca plt.show
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from etapa0_datos import build_index, load_flair, load_mask
from etapa1_preprocesamiento import brain_mask, preprocess
from etapa2_mapas import compute_features, FEATURE_NAMES
from etapa3_seleccion import SELECTED_FEATURES
from etapa4_segmentacion import refine_chan_vese
from etapa7_modelos import COLS_TPI, DIR_MODELOS, FAMILIAS, IDX_INT, dice_3d, mapas_de_corte, probabilidad, segmentar

OUT = "results/final"
SEED = 42
N_BOOT = 1000
ALFA = 0.05

# Comparaciones pareadas (Wilcoxon + Holm). E1 se compara con 3 clases: es el eslabón entre E0 y E2
# (mismo número de clases que k-means, pero solo con la intensidad).
COMPARACIONES = [
    ("E0_otsu", "E2_kmeans_chanvese"),
    ("E1_multiotsu3", "E2_kmeans_chanvese"),
    ("E2_kmeans_chanvese", "E4_rf"),
    ("E3_rf", "E4_rf"),
    ("E4_rf", "E5_mlp"),
    ("E6_rf_aprox", "E6_rf_detalle"),
    # variante "modelo + Chan-Vese": ¿refinar el borde mejora al modelo? ¿y supera a E2?
    ("E4_rf", "E4_rf_cv"),
    ("E5_mlp", "E5_mlp_cv"),
    ("E2_kmeans_chanvese", "E4_rf_cv"),
]
# métodos que se muestran en los casos visuales (los que no tengan predicción disponible se omiten)
METODOS_CASOS = ["E0_otsu", "E2_kmeans_chanvese", "E4_rf", "E4_rf_cv", "E5_mlp"]
# modelo con el que se eligen los casos visuales (mejor, mediano y peor paciente)
REF_CASOS = "E4_rf"

# colores: un solo tono para las marcas por método (el método ya está en el eje x) y una rampa
# ordinal de un solo tono para los terciles (chico -> grande, de claro a oscuro)
AZUL = "#257de0"
GRIS = "#9c9c9c"
TERCILES = ["chico", "medio", "grande"]
COLOR_TERCIL = ["#84b9f3", "#257de0", "#0f4a96"]
COLOR_GT, COLOR_PRED = "#ec4647", "#00b894"


# ---------------------------------------------------------------- carga

def cargar(modo):
    """Concatena los CSV por corte de todos los métodos que existan."""
    sufijo = "_demo" if modo == "demo" else ""
    rutas = [f"{OUT}/metricas_por_corte_baselines.csv", f"{OUT}/metricas_por_corte_multiotsu.csv",
             f"{OUT}/metricas_por_corte_modelos{sufijo}.csv"]
    partes = []
    for r in rutas:
        if not os.path.exists(r):
            print(f"AVISO: falta {r}, se sigue sin esos métodos")
            continue
        d = pd.read_csv(r)
        if "inter" not in d:
            print(f"AVISO: {r} no tiene las columnas inter/n_pred/n_gt (sin Dice 3D): se omite")
            continue
        partes.append(d)
    df = pd.concat(partes, ignore_index=True)
    if modo == "demo":
        # en la demo los modelos solo se evaluaron en unos pocos pacientes: se comparan solo esos
        pacs = df.loc[df.metodo.str.match(r"E[3-9]"), "patient"].unique()
        df = df[df.patient.isin(pacs)]
    return df


def orden_metodos(metodos):
    """Ordena por número de experimento (E0, E1, ...) y después por nombre."""
    return sorted(metodos, key=lambda m: (int(re.match(r"E(\d+)", m).group(1)) if re.match(r"E\d+", m) else 99, m))


def tabla_por_paciente(df):
    """Una fila por (método, paciente): Dice 3D, Dice en cortes con tumor, % de cortes sanos con FP y volumen."""
    t = pd.DataFrame({"Dice_3D": dice_3d(df, ["metodo"])})
    t["Dice_cortes_con_tumor"] = df[df.has_tumor].groupby(["metodo", "patient"])["Dice"].mean()
    # un corte sano tiene FP si el método predijo algún píxel (equivale a Dice < 1 en ese corte)
    sanos = df[~df.has_tumor]
    t["FP_cortes_sanos"] = (sanos.n_pred > 0).groupby([sanos.metodo, sanos.patient]).mean()
    t["volumen_tumor"] = df.groupby(["metodo", "patient"])["n_gt"].sum()
    t["fold"] = df.groupby(["metodo", "patient"])["fold"].first()
    return t


# ---------------------------------------------------------------- estadística

def bootstrap_ic(x, n_boot=N_BOOT, seed=SEED):
    """IC 95 % percentil de la media remuestreando pacientes con reposición."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    medias = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(axis=1)
    return tuple(np.percentile(medias, [2.5, 97.5]))


def resumen_metodos(t):
    """Media, desvío e IC 95 % por bootstrap de cada métrica, por método."""
    filas = []
    for m in orden_metodos(t.index.get_level_values("metodo").unique()):
        d = t.loc[m]
        fila = {"metodo": m, "n_pacientes": len(d)}
        for c in ["Dice_3D", "Dice_cortes_con_tumor", "FP_cortes_sanos"]:
            lo, hi = bootstrap_ic(d[c])
            fila.update({f"{c}_media": d[c].mean(), f"{c}_desvio": d[c].std(),
                         f"{c}_IC_inf": lo, f"{c}_IC_sup": hi})
        filas.append(fila)
    return pd.DataFrame(filas)


def holm(p):
    """Corrección de Holm-Bonferroni: p ajustados (monótonos y acotados en 1)."""
    p = np.asarray(p, float)
    orden = np.argsort(p)
    m = len(p)
    ajust = np.maximum.accumulate((m - np.arange(m)) * p[orden])
    out = np.empty(m)
    out[orden] = np.minimum(ajust, 1)
    return out


def comparaciones(t, pares=COMPARACIONES, metrica="Dice_3D"):
    """Wilcoxon pareado por paciente (solo pacientes evaluados con ambos métodos) + Holm + IC de la diferencia."""
    tabla = t[metrica].unstack("metodo")
    filas = []
    for a, b in pares:
        if a not in tabla or b not in tabla:
            print(f"AVISO: comparación {a} vs {b} omitida (falta algún método)")
            continue
        d = tabla[[a, b]].dropna()
        dif = d[b] - d[a]  # positivo = b mejor que a
        lo, hi = bootstrap_ic(dif)
        # sin diferencias distintas de cero Wilcoxon no está definido
        p = wilcoxon(d[a], d[b]).pvalue if len(d) >= 2 and (dif != 0).any() else np.nan
        filas.append(dict(metodo_a=a, metodo_b=b, n_pacientes=len(d),
                          media_a=d[a].mean(), media_b=d[b].mean(),
                          dif_media=dif.mean(), dif_mediana=dif.median(),
                          dif_IC_inf=lo, dif_IC_sup=hi, p=p))
    res = pd.DataFrame(filas)
    if len(res):
        validos = res.p.notna()
        res["p_holm"] = np.nan
        res.loc[validos, "p_holm"] = holm(res.loc[validos, "p"])
        res["significativo"] = res.p_holm < ALFA
    return res


# ---------------------------------------------------------------- figuras

def estilo(ax):
    """Grilla y ejes discretos: el dato es lo que se tiene que ver."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)


def fig_boxplot(t, metodos, ruta):
    """Boxplot del Dice 3D por paciente, un cajón por método, con los pacientes como puntos."""
    datos = [t.loc[m, "Dice_3D"].dropna() for m in metodos]
    fig, ax = plt.subplots(figsize=(max(6, 1.1 * len(metodos)), 4.5))
    ax.boxplot(datos, widths=0.5, showfliers=False,
               medianprops=dict(color=AZUL, linewidth=2), boxprops=dict(color="#555555"),
               whiskerprops=dict(color="#555555"), capprops=dict(color="#555555"))
    rng = np.random.default_rng(SEED)
    for i, d in enumerate(datos, start=1):
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(d)), d, s=10, color=GRIS, alpha=0.6, zorder=3)
        ax.scatter(i, d.mean(), marker="D", s=30, color=AZUL, zorder=4)  # media
    ax.set_xticks(range(1, len(metodos) + 1), metodos, rotation=30, ha="right")
    ax.set_ylabel("Dice 3D por paciente")
    ax.set_ylim(0, 1)
    ax.set_title("Dice 3D por paciente (línea: mediana, rombo: media)")
    estilo(ax)
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def fig_terciles(t, metodos, ruta):
    """Dice 3D medio (IC 95 %) por tercil del volumen tumoral del paciente, para cada método."""
    vol = t.groupby("patient")["volumen_tumor"].first()
    tercil = pd.qcut(vol, 3, labels=TERCILES)
    fig, ax = plt.subplots(figsize=(max(6, 1.1 * len(metodos)), 4.5))
    ancho = 0.26
    for j, (nombre, color) in enumerate(zip(TERCILES, COLOR_TERCIL)):
        pacs = tercil.index[tercil == nombre]
        medias, errs = [], [[], []]
        for m in metodos:
            d = t.loc[m, "Dice_3D"].reindex(pacs).dropna()
            lo, hi = bootstrap_ic(d)
            medias.append(d.mean())
            errs[0].append(d.mean() - lo if not np.isnan(lo) else 0)
            errs[1].append(hi - d.mean() if not np.isnan(hi) else 0)
        x = np.arange(len(metodos)) + (j - 1) * ancho
        rango = f"{int(vol[pacs].min())}–{int(vol[pacs].max())} px"
        ax.bar(x, medias, ancho * 0.92, color=color, label=f"{nombre} ({rango})")
        ax.errorbar(x, medias, yerr=errs, fmt="none", ecolor="#333333", elinewidth=1, capsize=2)
    ax.set_xticks(range(len(metodos)), metodos, rotation=30, ha="right")
    ax.set_ylabel("Dice 3D medio (IC 95 %)")
    ax.set_ylim(0, 1)
    ax.set_title("Dice 3D por tercil del volumen tumoral del paciente")
    ax.legend(title="Tercil de volumen", frameon=False, fontsize=8)
    estilo(ax)
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def fig_fp(resumen, ruta):
    """% de cortes sanos con falsos positivos (media entre pacientes e IC 95 %)."""
    r = resumen.dropna(subset=["FP_cortes_sanos_media"])
    fig, ax = plt.subplots(figsize=(max(6, 1.1 * len(r)), 4.5))
    medias = 100 * r.FP_cortes_sanos_media.to_numpy()
    err = 100 * np.vstack([r.FP_cortes_sanos_media - r.FP_cortes_sanos_IC_inf,
                           r.FP_cortes_sanos_IC_sup - r.FP_cortes_sanos_media]).clip(0)
    x = np.arange(len(r))
    ax.bar(x, medias, 0.6, color=AZUL)
    ax.errorbar(x, medias, yerr=np.nan_to_num(err), fmt="none", ecolor="#333333", elinewidth=1, capsize=3)
    # el valor va arriba del intervalo, para no taparlo
    for xi, v, e in zip(x, medias, np.nan_to_num(err[1])):
        ax.text(xi, v + e + 2, f"{v:.0f} %", ha="center", fontsize=8)
    ax.set_xticks(x, r.metodo, rotation=30, ha="right")
    ax.set_ylabel("% de cortes sanos con FP (IC 95 %)")
    ax.set_ylim(0, 110)
    ax.set_title("Falsos positivos en cortes sin tumor")
    estilo(ax)
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- casos visuales

def columnas_de(metodo):
    """Columnas de mapas que usa cada modelo (las mismas que en el ESPEC de etapa7)."""
    if metodo.startswith("E3"):
        return COLS_TPI
    if metodo.startswith("E6") and "aprox" in metodo:
        return FAMILIAS["wavelet_aprox"]
    if metodo.startswith("E6") and "detalle" in metodo:
        return FAMILIAS["wavelet_detalle"]
    return None  # los 20 mapas


def predecir_corte(metodo, r, fold, umbrales):
    """Recalcula la predicción de un método en un corte (no se guardan las máscaras en la corrida)."""
    if metodo.endswith("_cv"):
        # variante "modelo + Chan-Vese": la máscara del modelo base con el borde refinado, igual que en etapa7
        pred = predecir_corte(metodo[:-3], r, fold, umbrales)
        if pred is None or not pred.any():
            return pred
        b, F = mapas_de_corte(r)
        ref = np.zeros(b.shape, np.float32)
        ref[b] = F[:, IDX_INT]
        return refine_chan_vese(ref, pred, b)
    raw = load_flair(r.img_path)
    brain = brain_mask(raw)
    if metodo in ("E0_otsu", "E2_kmeans_chanvese") or metodo.startswith("E1_multiotsu"):
        from etapa5_final import pred_e0, pred_e2
        from etapa5_multiotsu import pred_e1
        if metodo == "E0_otsu":
            return pred_e0(raw)
        if metodo.startswith("E1_multiotsu"):
            return pred_e1(preprocess(raw), brain, int(metodo[-1]))
        idx_sel = [FEATURE_NAMES.index(n) for n in SELECTED_FEATURES]
        return pred_e2(compute_features(preprocess(raw)), brain, idx_sel)
    # modelo supervisado: el del fold en que este paciente fue test, con su umbral y área mínima
    ruta = f"{DIR_MODELOS}/{metodo}_fold{fold}.joblib"
    u = umbrales[(umbrales.metodo == metodo) & (umbrales.fold == fold)]
    if not os.path.exists(ruta) or u.empty:
        return None
    b, F = mapas_de_corte(r)
    prob = probabilidad(joblib.load(ruta), columnas_de(metodo), b, F)
    return segmentar(prob, float(u.umbral.iloc[0]), int(u.area_min.iloc[0]))


def fig_casos(df, t, modo, ruta):
    """3 pacientes (mejor, mediano y peor Dice 3D de REF_CASOS); en cada uno, su corte con más tumor."""
    if REF_CASOS not in t.index.get_level_values("metodo"):
        print(f"AVISO: sin {REF_CASOS}, se omiten los casos visuales")
        return
    sufijo = "_demo" if modo == "demo" else ""
    ruta_u = f"{OUT}/umbrales_por_fold{sufijo}.csv"
    umbrales = pd.read_csv(ruta_u) if os.path.exists(ruta_u) else pd.DataFrame(columns=["metodo", "fold"])
    ref = t.loc[REF_CASOS, "Dice_3D"].sort_values()
    pacs = {"peor": ref.index[0], "mediano": ref.index[len(ref) // 2], "mejor": ref.index[-1]}
    indice = build_index().set_index(["patient", "slice"])
    metodos = [m for m in METODOS_CASOS if m in t.index.get_level_values("metodo")]

    fig, axs = plt.subplots(3, len(metodos) + 1, figsize=(3 * (len(metodos) + 1), 9.4), squeeze=False)
    for i, (etiqueta, pac) in enumerate(pacs.items()):
        cortes = df[(df.patient == pac) & (df.metodo == REF_CASOS)]
        c = cortes.loc[cortes.n_gt.idxmax()]
        # objeto con atributos, como las filas de itertuples que usan mapas_de_corte y compañía
        rr = SimpleNamespace(patient=pac, slice=c.slice, **indice.loc[(pac, c.slice)].to_dict())
        raw, gt = load_flair(rr.img_path), load_mask(rr.mask_path) > 0
        axs[i, 0].imshow(raw, cmap="gray")
        axs[i, 0].contour(gt, levels=[0.5], colors=COLOR_GT, linewidths=1)
        axs[i, 0].set_title(f"{etiqueta}: {pac}\ncorte {c.slice} (GT en rojo)", fontsize=8)
        for j, m in enumerate(metodos, start=1):
            ax = axs[i, j]
            ax.imshow(raw, cmap="gray")
            ax.contour(gt, levels=[0.5], colors=COLOR_GT, linewidths=1)
            pred = predecir_corte(m, rr, int(c.fold), umbrales)
            if pred is None:
                ax.set_title(f"{m}\n(sin modelo guardado)", fontsize=8)
            else:
                if pred.any():
                    ax.contour(pred, levels=[0.5], colors=COLOR_PRED, linewidths=1)
                d3 = t.loc[(m, pac), "Dice_3D"] if (m, pac) in t.index else np.nan
                ax.set_title(f"{m}\nDice 3D paciente {d3:.2f}", fontsize=8)
    for ax in axs.ravel():
        ax.axis("off")
    fig.suptitle(f"Casos según el Dice 3D de {REF_CASOS} (rojo: GT, verde: predicción)", fontsize=10)
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def fig_cortes_sanos(df, modo, ruta, n=3):
    """Cortes SIN tumor donde E2 marca algo y E4 no: muestra la diferencia de detección entre ambos enfoques.
    Se toman n cortes típicos, de pacientes distintos."""
    sufijo = "_demo" if modo == "demo" else ""
    ruta_u = f"{OUT}/umbrales_por_fold{sufijo}.csv"
    umbrales = pd.read_csv(ruta_u) if os.path.exists(ruta_u) else pd.DataFrame(columns=["metodo", "fold"])
    sanos = df[~df.has_tumor.astype(bool)]
    px = sanos.pivot_table(index=["patient", "slice"], columns="metodo", values="n_pred")
    if "E2_kmeans_chanvese" not in px or REF_CASOS not in px:
        print("AVISO: faltan métodos, se omite la figura de cortes sanos")
        return
    cand = px[(px["E2_kmeans_chanvese"] > 0) & (px[REF_CASOS] == 0)]
    # casos TÍPICOS, no extremos: los cortes cuya cantidad de píxeles marcados por E2 está más cerca de la mediana
    # (los extremos son cortes de ruido o cortes altos donde falla la máscara de cerebro)
    cand = cand.assign(dist=(cand["E2_kmeans_chanvese"] - cand["E2_kmeans_chanvese"].median()).abs())
    elegidos = cand.sort_values("dist").reset_index().drop_duplicates("patient").head(n)
    metodos = [m for m in ["E0_otsu", "E2_kmeans_chanvese", "E4_rf", "E5_mlp"] if m in px]
    fold_de = sanos.drop_duplicates("patient").set_index("patient")["fold"]
    indice = build_index().set_index(["patient", "slice"])
    fig, axs = plt.subplots(len(elegidos), len(metodos) + 1, figsize=(3 * (len(metodos) + 1), 3.1 * len(elegidos)),
                            squeeze=False)
    for i, c in enumerate(elegidos.itertuples()):
        rr = SimpleNamespace(patient=c.patient, slice=c.slice, **indice.loc[(c.patient, c.slice)].to_dict())
        raw = load_flair(rr.img_path)
        axs[i, 0].imshow(raw, cmap="gray")
        axs[i, 0].set_title(f"{c.patient}, corte {c.slice}\n(sin tumor)", fontsize=8)
        for j, m in enumerate(metodos, start=1):
            ax = axs[i, j]
            ax.imshow(raw, cmap="gray")
            pred = predecir_corte(m, rr, int(fold_de[c.patient]), umbrales)
            if pred is None:
                ax.set_title(f"{m}\n(sin modelo guardado)", fontsize=8)
                continue
            if pred.any():
                ax.contour(pred, levels=[0.5], colors=COLOR_PRED, linewidths=1)
            ax.set_title(f"{m}\n{int(pred.sum())} px marcados", fontsize=8)
    for ax in axs.ravel():
        ax.axis("off")
    fig.suptitle("Cortes sin tumor: los métodos no supervisados marcan algo, el Random Forest no (verde: predicción)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- main

if __name__ == "__main__":
    modo = sys.argv[1] if len(sys.argv) > 1 else "completo"
    dir_out = f"{OUT}/resultados" + ("_demo" if modo == "demo" else "")
    os.makedirs(dir_out, exist_ok=True)

    df = cargar(modo)
    t = tabla_por_paciente(df)
    metodos = orden_metodos(t.index.get_level_values("metodo").unique())
    t.to_csv(f"{dir_out}/metricas_por_paciente.csv")

    resumen = resumen_metodos(t)
    resumen.to_csv(f"{dir_out}/resumen_metodos.csv", index=False)
    print(resumen[["metodo", "n_pacientes", "Dice_3D_media", "Dice_3D_IC_inf", "Dice_3D_IC_sup",
                   "Dice_cortes_con_tumor_media", "FP_cortes_sanos_media"]].round(3).to_string(index=False))

    comp = comparaciones(t)
    comp.to_csv(f"{dir_out}/wilcoxon_holm.csv", index=False)
    print("\nWilcoxon pareado por paciente (Dice 3D), corrección de Holm:")
    print(comp.round(4).to_string(index=False))

    fig_boxplot(t, metodos, f"{dir_out}/boxplot_dice3d.png")
    fig_terciles(t, metodos, f"{dir_out}/dice3d_por_tercil.png")
    fig_fp(resumen, f"{dir_out}/fp_cortes_sanos.png")
    fig_casos(df, t, modo, f"{dir_out}/casos_visuales.png")
    fig_cortes_sanos(df, modo, f"{dir_out}/cortes_sanos.png")
    print(f"\nGuardado en {dir_out}/")
