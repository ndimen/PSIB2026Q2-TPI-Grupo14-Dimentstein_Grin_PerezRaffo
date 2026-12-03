"""Utilidades de validación cruzada por paciente y agregación de métricas."""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

# nombres de las métricas que se agregan por paciente
METRICAS = ["Dice", "IoU", "sensibilidad", "especificidad"]


def folds_por_paciente(indice, n_splits=5):
    """GroupKFold por paciente sobre todos los cortes; devuelve [(idx_train, idx_test)] posicionales."""
    # GroupKFold reparte pacientes completos: ningún paciente queda en train y test a la vez
    gkf = GroupKFold(n_splits=n_splits)
    # X es solo un relleno, GroupKFold usa únicamente los grupos para armar los folds
    X = np.zeros(len(indice))
    # el grupo de cada corte es su paciente (se incluyen cortes con y sin tumor)
    grupos = indice["patient"].to_numpy()
    # se devuelven posiciones (0..N-1), no etiquetas del índice: usar iloc después
    return [(tr, te) for tr, te in gkf.split(X, groups=grupos)]


def fold_de_cada_corte(indice, folds):
    """Devuelve una Serie con el número de fold en el que cada corte es test."""
    # se inicializa en -1 para detectar cualquier corte que no quede asignado
    fold = np.full(len(indice), -1)
    # cada corte aparece como test en exactamente un fold
    for k, (_, te) in enumerate(folds):
        fold[te] = k
    return pd.Series(fold, index=indice.index, name="fold")


def por_paciente(resultados):
    """Media de las métricas por (metodo, patient); conserva el fold del paciente si está."""
    # se promedian solo las métricas (no 'slice'); los NaN se ignoran en la media
    agg = {c: "mean" for c in METRICAS if c in resultados.columns}
    # el fold es constante dentro de un paciente, alcanza con tomar el primero
    if "fold" in resultados.columns:
        agg["fold"] = "first"
    # cada paciente pesa igual sin importar cuántos cortes tenga
    return resultados.groupby(["metodo", "patient"]).agg(agg)


if __name__ == "__main__":
    # autotest con un índice sintético de 20 pacientes con distinta cantidad de cortes
    rng = np.random.default_rng(0)
    idx = pd.DataFrame({"patient": np.repeat([f"P{i}" for i in range(20)],
                                             rng.integers(10, 40, 20))})
    folds = folds_por_paciente(idx, 5)
    # chequeo 1: ningún paciente aparece en train y test del mismo fold
    for k, (tr, te) in enumerate(folds):
        p_tr, p_te = set(idx.patient.iloc[tr]), set(idx.patient.iloc[te])
        assert not (p_tr & p_te), "paciente repetido entre train y test"
        print(f"fold {k}: {len(p_te)} pacientes test, {len(te)} cortes test")
    # chequeo 2: cada corte es test exactamente una vez
    assert sorted(np.concatenate([te for _, te in folds])) == list(range(len(idx)))
    print("OK: cada corte es test exactamente una vez, sin fuga de pacientes")