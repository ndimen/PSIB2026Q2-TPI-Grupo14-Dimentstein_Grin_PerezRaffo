"""Etapa 7: clasificación supervisada por píxel (Random Forest y MLP) con validación por paciente.

Uso:
    python etapa7_modelos.py demo       -> prueba chica (pocos pacientes del fold 0)
    python etapa7_modelos.py completo   -> los 5 folds sobre todos los cortes (correr de noche)
    python etapa7_modelos.py final      -> modelos con todos los pacientes, para la interfaz
    python etapa7_modelos.py cache      -> solo arma el caché de mapas de todos los cortes (en paralelo)
"""
import os
import sys
import time
import numpy as np
import pandas as pd
import joblib
from joblib import Parallel, delayed
import matplotlib
matplotlib.use("Agg")  # backend sin ventanas: solo se guardan archivos, nunca plt.show
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit

from etapa0_datos import build_index, load_flair, load_mask
from etapa1_preprocesamiento import brain_mask, preprocess
from etapa4_segmentacion import postprocess, refine_chan_vese
from etapa5_validacion import evaluate
from utils_cv import folds_por_paciente, por_paciente

# si Rama ya agregó la wavelet multiescala se usan los 20 mapas; si no, los 12 del TPI
try:
    from etapa2_mapas import compute_all_features as calcular_features, ALL_FEATURE_NAMES as NOMBRES
    from etapa2_mapas import FAMILIAS
except ImportError:
    from etapa2_mapas import compute_features as calcular_features, FEATURE_NAMES as NOMBRES
    FAMILIAS = {}

# carpetas de salida
OUT = "results/final"
DIR_MODELOS = f"{OUT}/modelos"
# un caché por cantidad de mapas: si cambia el set de mapas (12 -> 20) se arma otro automáticamente
DIR_CACHE_MAPAS = f"{OUT}/cache/mapas_F{len(NOMBRES)}"
# mismo criterio que etapa5_final: cortes con menos cerebro que esto se consideran en blanco
MIN_PIXELS_CEREBRO = 100
# las 12 columnas del TPI van primero (compute_all_features concatena 12 + wavelet)
COLS_TPI = list(range(12))
# mapa de intensidad: guía de Chan-Vese, igual que en E2
IDX_INT = NOMBRES.index("intensidad")
# modelos a los que también se les refina el borde con Chan-Vese: el modelo decide si hay tumor y dónde,
# Chan-Vese ajusta el borde (con 12 mapas el MLP se quedaba corto en el borde: sensibilidad baja)
MODELOS_CON_CV = {"E4_rf", "E5_mlp"}
# grilla para elegir umbral de probabilidad y área mínima en validación interna
GRID_UMBRAL = np.round(np.arange(0.30, 0.91, 0.05), 2)
GRID_AREA = [0, 25, 50, 100, 150, 200, 300, 500, 750, 1000, 1500, 2000]

# ---------------------------------------------------------------- mapas (calculados UNA vez por corte)

def mapas_de_corte(r):
    """Máscara de cerebro (H, W) y mapas de sus píxeles (n_cerebro, F) en float16, cacheados en disco.
    Los mapas son lo más caro del pipeline: se calculan una sola vez por corte y los reusan
    el muestreo, la elección del umbral y la predicción de todos los folds y modelos."""
    ruta = f"{DIR_CACHE_MAPAS}/{r.patient}_{r.slice}.npz"
    if os.path.exists(ruta):
        d = np.load(ruta)
        return d["brain"], d["feats"]
    raw = load_flair(r.img_path)
    brain = brain_mask(raw)
    if brain.sum() < MIN_PIXELS_CEREBRO:
        # corte en blanco: sin cerebro no hay píxeles para clasificar (predicción vacía)
        brain = np.zeros_like(brain)
        feats = np.zeros((0, len(NOMBRES)), np.float16)
    else:
        # solo se guardan los píxeles del cerebro (en orden de filas, igual que img[brain])
        feats = calcular_features(preprocess(raw))[brain].astype(np.float16)
    os.makedirs(DIR_CACHE_MAPAS, exist_ok=True)
    np.savez(ruta, brain=brain, feats=feats)
    return brain, feats


def armar_cache(indice, n_jobs=-1):
    """Calcula en paralelo los mapas de los cortes que todavía no están en el caché.
    Cada corte se guarda en su propio archivo, así que los procesos no se pisan; los modelos después
    leen del caché. Con todos los núcleos tarda minutos en vez de ~1 h en serie."""
    faltan = [r for r in indice.itertuples()
              if not os.path.exists(f"{DIR_CACHE_MAPAS}/{r.patient}_{r.slice}.npz")]
    print(f"caché de mapas: faltan {len(faltan)} de {len(indice)} cortes", flush=True)
    if faltan:
        os.makedirs(DIR_CACHE_MAPAS, exist_ok=True)
        # se descarta lo que devuelve: solo interesa que quede guardado en disco
        Parallel(n_jobs=n_jobs, verbose=2)(delayed(mapas_de_corte)(r) for r in faltan)


# ---------------------------------------------------------------- muestreo de píxeles

def muestrear_cortes(indice, posiciones, max_tumor=300, max_sano=300,
                     max_sano_corte_sano=100, seed=0):
    """Muestrea píxeles de cerebro de los cortes indicados; devuelve X (n, F), y (n,) y el paciente de cada fila."""
    rng = np.random.default_rng(seed)
    Xs, ys, pacs = [], [], []
    for r in indice.iloc[posiciones].itertuples():
        brain, F = mapas_de_corte(r)
        if len(F) == 0:
            continue
        # etiqueta de cada píxel del cerebro (mismo orden que las filas de F)
        y_cerebro = (load_mask(r.mask_path) > 0)[brain]
        tumor = np.flatnonzero(y_cerebro)
        sano = np.flatnonzero(~y_cerebro)
        # en cortes con tumor se muestrean ambas clases; en cortes sanos, solo cerebro (clase 0)
        cupo_sano = max_sano if r.has_tumor else max_sano_corte_sano
        sel_t = rng.choice(tumor, min(len(tumor), max_tumor), replace=False) if r.has_tumor else tumor[:0]
        sel_s = rng.choice(sano, min(len(sano), cupo_sano), replace=False)
        sel = np.concatenate([sel_t, sel_s])
        Xs.append(F[sel])
        ys.append(np.r_[np.ones(len(sel_t), bool), np.zeros(len(sel_s), bool)])
        pacs.append(np.full(len(sel), r.patient, dtype=object))
    return np.vstack(Xs).astype(np.float32), np.concatenate(ys), np.concatenate(pacs)


def recortar(X, y, max_filas=200_000, seed=0):
    """Tope de filas por submuestreo aleatorio, para que el entrenamiento tarde minutos y no horas."""
    if len(y) <= max_filas:
        return X, y
    keep = np.random.default_rng(seed).choice(len(y), max_filas, replace=False)
    return X[keep], y[keep]


def muestrear_fold(indice, idx_train, max_filas=200_000, seed=0, **kw):
    """Muestreo de entrenamiento de un fold (solo pacientes de train), con tope de filas."""
    X, y, _ = muestrear_cortes(indice, idx_train, seed=seed, **kw)
    return recortar(X, y, max_filas, seed)


# ---------------------------------------------------------------- modelos

def entrenar_rf(X, y, columnas=None, seed=0):
    """Random Forest por píxel (paso 5): 200 árboles, sin escalado (un árbol solo compara umbrales)."""
    cols = slice(None) if columnas is None else columnas
    # min_samples_leaf=5: hojas con al menos 5 píxeles, para no memorizar ruido de píxeles sueltos.
    # class_weight="balanced_subsample": repesa las clases en cada muestra bootstrap de cada árbol,
    # por si el muestreo deja más píxeles sanos que de tumor (cortes sanos aportan solo clase 0)
    modelo = RandomForestClassifier(n_estimators=200, min_samples_leaf=5,
                                    class_weight="balanced_subsample", n_jobs=-1, random_state=seed)
    modelo.fit(X[:, cols], y)
    return modelo


def entrenar_mlp(X, y, columnas=None, seed=0):
    """Red neuronal MLP por píxel (paso 6): escalado + 2 capas ocultas, con early stopping."""
    cols = slice(None) if columnas is None else columnas
    modelo = Pipeline([
        # el escalado va dentro del pipeline: media y desvío se ajustan SOLO con entrenamiento.
        # Una red es sensible a la escala de las entradas (gradiente); un árbol no, porque solo compara umbrales
        ("esc", StandardScaler()),
        # 2 capas ocultas (64 y 32 neuronas, ReLU); alpha = regularización L2 de los pesos.
        # early_stopping separa 10 % de las filas y corta cuando la exactitud de validación deja de mejorar.
        # Ese 10 % son píxeles al azar (no pacientes): solo decide cuándo parar, no se reporta como resultado
        ("mlp", MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu", alpha=1e-4,
                              batch_size=512, learning_rate_init=1e-3, max_iter=200,
                              early_stopping=True, validation_fraction=0.1,
                              n_iter_no_change=10, random_state=seed)),
    ])
    modelo.fit(X[:, cols], y)
    return modelo


def probabilidad(modelo, columnas, brain, feats):
    """Probabilidad de tumor por píxel (H, W); fuera del cerebro vale 0."""
    cols = slice(None) if columnas is None else columnas
    prob = np.zeros(brain.shape, np.float32)
    if len(feats):
        # solo se clasifican los píxeles del cerebro, igual que en el muestreo
        prob[brain] = modelo.predict_proba(feats[:, cols].astype(np.float32))[:, 1]
    return prob


def segmentar(prob, umbral, area_min):
    """Máscara final: umbral -> posprocesado del TPI -> si queda menos de area_min px, el corte es 'sin tumor'."""
    binaria = prob > umbral
    if not binaria.any():
        return binaria
    pred = postprocess(binaria).astype(bool)
    # regla de cortes sanos: una detección muy chica se descarta (casi siempre es un falso positivo)
    return pred if pred.sum() >= area_min else np.zeros_like(pred)


# ---------------------------------------------------------------- umbral y predicción (paso 7)
def conteos(pred, gt):
    """Píxeles de intersección, predichos y reales de un corte (para el Dice 3D por paciente)."""
    return dict(inter=int((pred & gt).sum()), n_pred=int(pred.sum()), n_gt=int(gt.sum()))


def dice_3d(df, claves):
    """Dice volumétrico por paciente: suma los píxeles de todos sus cortes y calcula un solo Dice.
    Cada error pesa según su tamaño (una mancha chica en un corte sano cuesta poco, perder un tumor cuesta mucho)."""
    s = df.groupby(claves + ["patient"])[["inter", "n_pred", "n_gt"]].sum()
    den = s["n_pred"] + s["n_gt"]
    # paciente sin tumor y sin predicción: acierto perfecto
    return (2 * s["inter"] / den).where(den > 0, 1.0)

def dividir_por_paciente(indice, idx_train, frac_val=0.2, seed=0):
    """Separa los cortes de train en ajuste y validación interna, por paciente."""
    gss = GroupShuffleSplit(n_splits=1, test_size=frac_val, random_state=seed)
    a, v = next(gss.split(idx_train, groups=indice["patient"].to_numpy()[idx_train]))
    return idx_train[a], idx_train[v]


def elegir_umbral(modelo, columnas, indice, idx_val):
    """Elige umbral y área mínima en validación interna, cada uno con su propio criterio.
    Se usan SOLO pacientes de validación (parte del train): elegirlos con test sería fuga de información."""
    # probabilidades UNA vez por corte de validación; la grilla se evalúa sobre ellas
    cortes = []
    for r in indice.iloc[idx_val].itertuples():
        brain, F = mapas_de_corte(r)
        cortes.append((r.patient, bool(r.has_tumor), load_mask(r.mask_path) > 0,
                       probabilidad(modelo, columnas, brain, F)))
    filas = []
    for u in GRID_UMBRAL:
        for pac, tumor, gt, prob in cortes:
            # el posprocesado depende solo del umbral: se calcula una vez y se prueban todas las áreas
            base = segmentar(prob, u, 0)
            vacio = np.zeros_like(base)
            for a in GRID_AREA:
                pred = base if base.sum() >= a else vacio
                filas.append(dict(umbral=u, area_min=a, patient=pac, has_tumor=tumor,
                                  Dice=evaluate(pred, gt)["Dice"], **conteos(pred, gt)))
    df = pd.DataFrame(filas)
    # 1) umbral = calidad del borde: Dice por paciente solo en cortes CON tumor y sin regla de área
    seg = (df[df.has_tumor & (df.area_min == 0)].groupby(["umbral", "patient"])["Dice"].mean()
           .groupby("umbral").mean())
    u = seg.idxmax()
    # 2) área mínima = detección de cortes sanos: con ese umbral fijo, Dice 3D medio por paciente
    tabla = dice_3d(df, ["umbral", "area_min"]).groupby(["umbral", "area_min"]).mean()
    a = tabla.loc[u].idxmax()
    return float(u), int(a), tabla


def predecir_fold(modelos, indice, idx_test, fold):
    """Pasada única: mapas UNA vez por corte de test y predicción con todos los modelos del fold.
    modelos = {nombre: dict(modelo, columnas, umbral, area_min)}. A los de MODELOS_CON_CV se les agrega
    la variante '<nombre>_cv': misma detección (umbral y área del modelo) con el borde refinado por Chan-Vese."""
    filas = []
    for n, r in enumerate(indice.iloc[idx_test].itertuples()):
        brain, F = mapas_de_corte(r)
        gt = load_mask(r.mask_path) > 0
        # intensidad preprocesada como imagen completa (fuera del cerebro vale 0), igual que el ref de E2
        ref = np.zeros(brain.shape, np.float32)
        if len(F):
            ref[brain] = F[:, IDX_INT]

        def fila(metodo, pred):
            """Registro de un corte con el mismo formato que los CSV de etapa5_final."""
            return dict(metodo=metodo, patient=r.patient, slice=r.slice, fold=fold,
                        has_tumor=bool(r.has_tumor), **evaluate(pred, gt), **conteos(pred, gt))

        for nombre, m in modelos.items():
            prob = probabilidad(m["modelo"], m["columnas"], brain, F)
            pred = segmentar(prob, m["umbral"], m["area_min"])
            filas.append(fila(nombre, pred))
            if nombre in MODELOS_CON_CV:
                # Chan-Vese solo donde el modelo detectó tumor: los cortes declarados sanos quedan vacíos,
                # así la tasa de falsos positivos en cortes sanos es la misma y solo cambia el borde
                pred_cv = refine_chan_vese(ref, pred, brain) if pred.any() else pred
                filas.append(fila(f"{nombre}_cv", pred_cv))
        if n % 200 == 0:
            print(f"  fold {fold}: {n}/{len(idx_test)} cortes de test", flush=True)
    return pd.DataFrame(filas)


def correr_fold(indice, tr, te, k, especificaciones):
    """Entrena, elige umbral y predice todos los modelos de un fold.
    especificaciones = {nombre: (funcion_de_entrenamiento, columnas)}."""
    aj, val = dividir_por_paciente(indice, tr)
    pac = indice["patient"].to_numpy()
    # controles de fuga: ningún paciente se repite entre ajuste, validación y test
    assert not set(pac[aj]) & set(pac[val]), "fuga entre ajuste y validación"
    assert not set(pac[tr]) & set(pac[te]), "fuga entre train y test"

    # muestreo una sola vez sobre todo el train; el de ajuste es el subconjunto de sus pacientes
    X, y, pacs = muestrear_cortes(indice, tr, seed=k)
    en_aj = np.isin(pacs, np.unique(pac[aj]))
    X_aj, y_aj = recortar(X[en_aj], y[en_aj], seed=k)
    X_tr, y_tr = recortar(X, y, seed=k)
    print(f"fold {k}: filas ajuste {len(y_aj)} | filas train {len(y_tr)} | "
          f"cortes val {len(val)} | cortes test {len(te)}", flush=True)

    os.makedirs(DIR_MODELOS, exist_ok=True)
    modelos, umbrales = {}, []
    for nombre, (entrenar, cols) in especificaciones.items():
        t0 = time.time()
        # 1) modelo entrenado solo con ajuste -> umbral y área mínima en validación interna
        u, a, tabla = elegir_umbral(entrenar(X_aj, y_aj, cols), cols, indice, val)
        # 2) modelo final del fold con TODO el train, usando el umbral ya elegido
        m = entrenar(X_tr, y_tr, cols)
        joblib.dump(m, f"{DIR_MODELOS}/{nombre}_fold{k}.joblib", compress=3)
        modelos[nombre] = dict(modelo=m, columnas=cols, umbral=u, area_min=a)
        umbrales.append(dict(metodo=nombre, fold=k, umbral=u, area_min=a,
                             dice_val=float(tabla.loc[(u, a)]), segundos=round(time.time() - t0)))
        print(f"  {nombre}: umbral {u} | área mínima {a} px | Dice val {tabla.loc[(u, a)]:.3f}", flush=True)
        if k == 0:
            graficar_grilla(tabla, f"{OUT}/grilla_umbral_{nombre}.png", nombre)
    return predecir_fold(modelos, indice, te, k), pd.DataFrame(umbrales)

def entrenar_finales(indice, especificaciones):
    """Modelos para la interfaz: umbral y área en validación interna (20 % de pacientes) y modelo con TODOS."""
    todos = np.arange(len(indice))
    aj, val = dividir_por_paciente(indice, todos)
    X, y, pacs = muestrear_cortes(indice, todos, seed=99)
    en_aj = np.isin(pacs, np.unique(indice["patient"].to_numpy()[aj]))
    X_aj, y_aj = recortar(X[en_aj], y[en_aj])
    X_tr, y_tr = recortar(X, y)
    os.makedirs(DIR_MODELOS, exist_ok=True)
    for nombre, (entrenar, cols) in especificaciones.items():
        u, a, _ = elegir_umbral(entrenar(X_aj, y_aj, cols), cols, indice, val)
        m = entrenar(X_tr, y_tr, cols)
        # se guarda todo lo que necesita la interfaz para reproducir la segmentación
        joblib.dump(dict(modelo=m, columnas=cols, umbral=u, area_min=a, n_mapas=len(NOMBRES)),
                    f"{DIR_MODELOS}/{nombre}_final.joblib", compress=3)
        print(f"{nombre}: umbral {u} | área mínima {a} px | guardado para la interfaz")

def graficar_grilla(tabla, ruta, nombre):
    """Mapa de calor del Dice de validación según umbral y área mínima."""
    g = tabla.unstack("area_min")
    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(g.values, aspect="auto", cmap="viridis", origin="lower")
    ax.set_xticks(range(len(g.columns)), g.columns)
    ax.set_yticks(range(len(g.index)), g.index)
    ax.set_xlabel("área mínima (px)")
    ax.set_ylabel("umbral de probabilidad")
    ax.set_title(f"Dice 3D medio por paciente en validación ({nombre})")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- main

if __name__ == "__main__":
    modo = sys.argv[1] if len(sys.argv) > 1 else "demo"
    os.makedirs(OUT, exist_ok=True)
    # modelos a comparar: E3 = RF con los 12 mapas del TPI, E4 = RF con los 20, E5 = MLP con los 20,
    # E6 = RF solo con la aproximación o solo con el detalle de la wavelet
    ESPEC = {
        "E3_rf": (entrenar_rf, COLS_TPI),
        "E4_rf": (entrenar_rf, None),
        "E5_mlp": (entrenar_mlp, None),
    }
    if FAMILIAS:  # solo si están los 20 mapas
        ESPEC["E6_rf_aprox"] = (entrenar_rf, FAMILIAS["wavelet_aprox"])
        ESPEC["E6_rf_detalle"] = (entrenar_rf, FAMILIAS["wavelet_detalle"])

    indice = build_index().reset_index(drop=True)
    folds = folds_por_paciente(indice, n_splits=5)  # mismos folds que etapa5_final
    pac = indice["patient"].to_numpy()
    print(f"mapas: {len(NOMBRES)} | caché: {DIR_CACHE_MAPAS}")
    t0 = time.time()
    if modo in ("completo", "final", "cache"):
        # primero todos los mapas en paralelo; el resto del script ya los encuentra calculados
        armar_cache(indice)
        if modo == "cache":
            sys.exit()
    if modo == "final":
        entrenar_finales(indice, ESPEC)
        sys.exit()

    if modo == "demo":
        # subconjunto chico del fold 0: 8 pacientes de train y 3 de test
        tr, te = folds[0]
        tr = tr[np.isin(pac[tr], list(dict.fromkeys(pac[tr]))[:8])]
        te = te[np.isin(pac[te], list(dict.fromkeys(pac[te]))[:3])]
        res, umb = correr_fold(indice, tr, te, 0, ESPEC)
        sufijo = "_demo"
    else:
        partes = [correr_fold(indice, tr, te, k, ESPEC) for k, (tr, te) in enumerate(folds)]
        res = pd.concat([p[0] for p in partes], ignore_index=True)
        umb = pd.concat([p[1] for p in partes], ignore_index=True)
        sufijo = ""

    res.to_csv(f"{OUT}/metricas_por_corte_modelos{sufijo}.csv", index=False)
    umb.to_csv(f"{OUT}/umbrales_por_fold{sufijo}.csv", index=False)

    # comparación por paciente con E0/E2 de Nico en los MISMOS pacientes (si ya existe su CSV)
    ruta_base = f"{OUT}/metricas_por_corte_baselines.csv"
    if os.path.exists(ruta_base):
        base = pd.read_csv(ruta_base)
        res = pd.concat([res, base[base.patient.isin(res.patient.unique())]], ignore_index=True)
    tabla = por_paciente(res)["Dice"].unstack("metodo")
    tabla.to_csv(f"{OUT}/dice_por_paciente_modelos{sufijo}.csv")
    print(tabla.round(3))
    print("Dice medio por paciente:")
    print(tabla.mean().round(3))
    # separar los dos efectos: segmentación en cortes con tumor y falsos positivos en cortes sanos
    con = res[res.has_tumor].groupby("metodo")["Dice"].mean()
    fp = res[~res.has_tumor].groupby("metodo")["Dice"].apply(lambda d: (d < 1).mean())
    print(pd.DataFrame({"Dice_cortes_con_tumor": con, "FP_en_cortes_sanos": fp}).round(3))
    # Dice 3D por paciente (métrica principal), solo para los métodos que tienen los conteos
    con_conteos = res.dropna(subset=["inter"]) if "inter" in res else res.iloc[:0]
    if len(con_conteos):
        print("Dice 3D medio por paciente:")
        print(dice_3d(con_conteos, ["metodo"]).groupby("metodo").mean().round(3))
    print(f"tiempo total: {(time.time() - t0) / 60:.1f} min")
