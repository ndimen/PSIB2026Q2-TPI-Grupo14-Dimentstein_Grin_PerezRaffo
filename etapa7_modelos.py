"""Etapa 7: clasificación supervisada por píxel (Random Forest y MLP) con validación por paciente."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # backend sin ventanas: solo se guardan archivos, nunca plt.show
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_auc_score

from etapa0_datos import build_index, load_flair, load_mask
from etapa1_preprocesamiento import brain_mask, preprocess
from utils_cv import folds_por_paciente

# si Rama ya agregó la wavelet multiescala se usan los 20 mapas; si no, los 12 del TPI
try:
    from etapa2_mapas import compute_all_features as calcular_features, ALL_FEATURE_NAMES as NOMBRES
except ImportError:
    from etapa2_mapas import compute_features as calcular_features, FEATURE_NAMES as NOMBRES

# carpetas de salida
OUT = "results/final"
DIR_MODELOS = f"{OUT}/modelos"
DIR_CACHE = f"{OUT}/cache"
# mismo criterio que etapa5_final: cortes con menos cerebro que esto se consideran en blanco
MIN_PIXELS_CEREBRO = 100


# ---------------------------------------------------------------- mapas y muestreo

def mapas_de_corte(raw):
    """Calcula UNA vez la máscara de cerebro y los mapas (H, W, F) de un corte."""
    brain = brain_mask(raw)
    if brain.sum() < MIN_PIXELS_CEREBRO:
        # corte en blanco: sin cerebro no hay píxeles para clasificar
        return brain, None
    return brain, calcular_features(preprocess(raw))


def muestrear_cortes(indice, posiciones, max_tumor=300, max_sano=300,
                     max_sano_corte_sano=100, seed=0):
    """Muestrea píxeles de cerebro de los cortes indicados; devuelve X (n, F), y (n,) y el paciente de cada fila."""
    rng = np.random.default_rng(seed)
    Xs, ys, pacs = [], [], []
    for pos in posiciones:
        r = indice.iloc[pos]
        raw = load_flair(r.img_path)
        gt = load_mask(r.mask_path) > 0
        brain, feats = mapas_de_corte(raw)
        if feats is None:
            continue
        # se trabaja con los píxeles aplanados: cada fila de F es un píxel y cada columna un mapa
        F = feats.reshape(-1, feats.shape[-1])
        tumor = np.flatnonzero(gt & brain)
        sano = np.flatnonzero(brain & ~gt)
        # en cortes con tumor se muestrean ambas clases; en cortes sanos, solo cerebro (clase 0)
        cupo_sano = max_sano if r.has_tumor else max_sano_corte_sano
        sel_t = rng.choice(tumor, min(len(tumor), max_tumor), replace=False) if r.has_tumor else tumor[:0]
        sel_s = rng.choice(sano, min(len(sano), cupo_sano), replace=False)
        sel = np.concatenate([sel_t, sel_s])
        Xs.append(F[sel])
        ys.append(np.r_[np.ones(len(sel_t), bool), np.zeros(len(sel_s), bool)])
        pacs.append(np.full(len(sel), r.patient, dtype=object))
    return np.vstack(Xs).astype(np.float32), np.concatenate(ys), np.concatenate(pacs)


def muestrear_fold(indice, idx_train, max_filas=200_000, seed=0, **kw):
    """Muestreo de entrenamiento de un fold (solo pacientes de train), con tope de filas.
    TODO (Rama, paso 4): guardar/cargar el resultado en DIR_CACHE/fold_k.npz para no recalcular."""
    X, y, pacs = muestrear_cortes(indice, idx_train, seed=seed, **kw)
    # tope de filas para que el entrenamiento tarde minutos y no horas
    if len(y) > max_filas:
        keep = np.random.default_rng(seed).choice(len(y), max_filas, replace=False)
        X, y, pacs = X[keep], y[keep], pacs[keep]
    return X, y, pacs


# ---------------------------------------------------------------- modelos

def entrenar_rf(X, y, columnas=None):
    """Random Forest por píxel (paso 5). TODO (Rama)."""
    raise NotImplementedError("Lo completa Rama en el paso 5")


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


def mapa_probabilidad(modelo, columnas, feats, brain):
    """Probabilidad de tumor por píxel (H, W); fuera del cerebro vale 0."""
    cols = slice(None) if columnas is None else columnas
    prob = np.zeros(brain.shape, np.float32)
    # solo se clasifican los píxeles del cerebro, igual que en el muestreo
    prob[brain] = modelo.predict_proba(feats[brain][:, cols])[:, 1]
    return prob


# ---------------------------------------------------------------- umbral y predicción (paso 7)

def dividir_por_paciente(indice, idx_train, frac_val=0.2, seed=0):
    """Separa los cortes de train en ajuste y validación interna, por paciente."""
    gss = GroupShuffleSplit(n_splits=1, test_size=frac_val, random_state=seed)
    a, v = next(gss.split(idx_train, groups=indice["patient"].to_numpy()[idx_train]))
    return idx_train[a], idx_train[v]


def elegir_umbral(modelo, columnas, indice, idx_val):
    """Elige (umbral, area_min) maximizando el Dice medio por paciente en validación. TODO (Joaco, paso 7)."""
    raise NotImplementedError


def predecir_fold(modelos, indice, idx_test, fold):
    """Pasada única: mapas UNA vez por corte de test y predicción con todos los modelos. TODO (Joaco, paso 7)."""
    raise NotImplementedError


# ---------------------------------------------------------------- demo

if __name__ == "__main__":
    # DEMO del MLP con pocos pacientes de un fold, sin esperar el muestreo completo
    N_PAC_TRAIN, N_PAC_TEST = 4, 2
    out_demo = f"{OUT}/demo_mlp"
    os.makedirs(out_demo, exist_ok=True)

    indice = build_index().reset_index(drop=True)
    tr, te = folds_por_paciente(indice, n_splits=5)[0]  # mismos folds que etapa5_final

    # subconjunto chico de pacientes de train y de test del fold 0
    pac = indice["patient"].to_numpy()
    p_tr = list(dict.fromkeys(pac[tr]))[:N_PAC_TRAIN]
    p_te = list(dict.fromkeys(pac[te]))[:N_PAC_TEST]
    pos_tr = tr[np.isin(pac[tr], p_tr)]
    pos_te = te[np.isin(pac[te], p_te)]
    assert not set(p_tr) & set(p_te), "fuga: paciente en train y test"
    print(f"mapas: {len(NOMBRES)} | cortes train {len(pos_tr)} | cortes test {len(pos_te)}")

    # muestreo de entrenamiento y de test (el de test solo sirve para medir AUC por píxel)
    X, y, _ = muestrear_fold(indice, pos_tr)
    Xt, yt, _ = muestrear_cortes(indice, pos_te, seed=1)
    print(f"filas train {len(y)} ({y.mean():.1%} tumor) | filas test {len(yt)} ({yt.mean():.1%} tumor)")

    mlp = entrenar_mlp(X, y)
    red = mlp.named_steps["mlp"]
    print(f"iteraciones: {red.n_iter_}")
    print(f"AUC por píxel en pacientes de test: {roc_auc_score(yt, mlp.predict_proba(Xt)[:, 1]):.3f}")

    # curva de pérdida (train) y exactitud de la validación interna de early stopping
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(red.loss_curve_, label="pérdida (train)")
    ax.set_xlabel("época")
    ax.set_ylabel("log-loss")
    ax2 = ax.twinx()
    ax2.plot(red.validation_scores_, color="C1", label="exactitud (validación)")
    ax2.set_ylabel("exactitud")
    fig.legend(loc="upper center", ncol=2, frameon=False)
    fig.subplots_adjust(top=0.85)
    fig.savefig(f"{out_demo}/curva_perdida_mlp.png", dpi=150)
    plt.close(fig)

    # mapa de probabilidad en el corte de test con más tumor, para ver que tiene sentido
    pos = pos_te[np.argmax(indice["tumor_area"].to_numpy()[pos_te])]
    r = indice.iloc[pos]
    raw = load_flair(r.img_path)
    brain, feats = mapas_de_corte(raw)
    prob = mapa_probabilidad(mlp, None, feats, brain)
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.5))
    axs[0].imshow(raw, cmap="gray"); axs[0].set_title("FLAIR")
    axs[1].imshow(load_mask(r.mask_path) > 0, cmap="gray"); axs[1].set_title("GT")
    im = axs[2].imshow(prob, cmap="viridis", vmin=0, vmax=1); axs[2].set_title("P(tumor) MLP")
    fig.colorbar(im, ax=axs[2], fraction=0.046)
    for a in axs:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(f"{out_demo}/prob_mlp_ejemplo.png", dpi=150)
    plt.close(fig)
    print(f"figuras en {out_demo}/")
