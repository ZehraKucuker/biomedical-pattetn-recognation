import hashlib
import itertools
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_selection import f_classif
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from pipeline.data import DEVELOPMENT, EXTERNAL
from pipeline.features import DEEP_MODELS

SEED = 20261209
K = 20
REPEATS = 50
C_GRID = (0.01, 0.1, 1.0)
CONDITIONS = ("all", "mrmr", "stable_mrmr")
FCQ_CORRELATION_FLOOR = 1e-6


def grouped_mean(values, y, groups):
    keys, inv = np.unique(groups, return_inverse=True)
    v = np.asarray(values)
    target = np.zeros(len(keys), dtype=int)
    target[inv] = y
    if np.any(target[inv] != y):
        raise ValueError("Bir değerlendirme birimine birden fazla sınıf etiketi verildiği belirlendi.")
    sums = np.zeros((len(keys), *v.shape[1:]), dtype=np.float64)
    np.add.at(sums, inv, v)
    counts = np.bincount(inv).reshape((len(keys),) + (1,) * (v.ndim - 1))
    return sums / counts, target, keys


def mrmr_fcq(x, y, k):
    """İlk öznitelik F skoruyla, sonraki öznitelikler FCQ ile seçilir (Ding ve Peng, 2005)."""
    valid = np.flatnonzero(x.std(axis=0) > 1e-12)
    if len(valid) < k:
        raise ValueError(f"mRMR-FCQ için {k} değişken öznitelik beklenir. {len(valid)} öznitelik bulundu.")
    x = x[:, valid]
    relevance, _ = f_classif(x, y)
    relevance = np.maximum(0.0, np.nan_to_num(relevance, nan=0.0, posinf=1e12))
    centered = x - x.mean(axis=0)
    unit = np.ascontiguousarray(centered / np.linalg.norm(centered, axis=0))
    remaining = np.ones(len(valid), dtype=bool)
    redundancy_sum = np.zeros(len(valid))
    chosen = []
    for i in range(k):
        score = relevance if i == 0 else relevance / np.maximum(
            redundancy_sum / i, FCQ_CORRELATION_FLOOR
        )
        step = int(np.argmax(np.where(remaining, score, -np.inf)))
        redundancy_sum += np.abs(unit.T @ unit[:, step])
        remaining[step] = False
        chosen.append(step)
    return valid[chosen]


def choices(x, y, groups, seed, repeats):
    xx, yy, _ = grouped_mean(x, y, groups)
    one = mrmr_fcq(xx, yy, K)
    rng = np.random.default_rng(seed)
    classes = [np.flatnonzero(yy == c) for c in (0, 1)]
    counts = np.zeros(x.shape[1], dtype=int)
    ranks = np.zeros(x.shape[1], dtype=int)
    masks = []
    for _ in range(repeats):
        sampled = np.concatenate([rng.choice(ids, size=len(ids), replace=True) for ids in classes])
        selected = mrmr_fcq(xx[sampled], yy[sampled], K)
        counts[selected] += 1
        ranks[selected] += np.arange(1, K + 1)
        masks.append(set(selected))
    mean_rank = np.divide(ranks, counts, out=np.full(len(counts), np.inf), where=counts != 0)
    consensus = np.lexsort((np.arange(len(counts)), mean_rank, -counts))[:K]
    idx = {"all": np.arange(x.shape[1]), "mrmr": one, "stable_mrmr": consensus}
    return idx, counts / repeats, jaccard(masks)


def jaccard(sets):
    similarities = [len(a & b) / len(a | b) for a, b in itertools.combinations(sets, 2)]
    return float(np.mean(similarities)) if similarities else float("nan")


def train(x, y, groups, columns, c):
    scaler = StandardScaler()
    # Ölçeklemede hasta başına eşit toplam ağırlık verilir.
    _, inv, counts = np.unique(groups, return_inverse=True, return_counts=True)
    patient_weights = 1.0 / counts[inv]
    masses = np.bincount(y, weights=patient_weights, minlength=2)
    weights = patient_weights * (len(y) / (2 * masses[y]))
    scaled = scaler.fit_transform(x[:, columns], sample_weight=patient_weights)
    clf = SVC(C=c, kernel="linear", cache_size=100, random_state=SEED)
    clf.fit(scaled, y, sample_weight=weights)
    return scaler, clf


def decision_score(fitted, x, columns):
    scaler, classifier = fitted
    return classifier.decision_function(scaler.transform(x[:, columns]))


def internal_splits(y, groups, seed):
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
    for tr, va in splitter.split(np.zeros(len(y)), y, groups):
        if set(groups[tr]) & set(groups[va]) or len(np.unique(y[va])) != 2:
            raise ValueError("İç doğrulamada hasta ayrıklığı veya iki sınıfın varlığı doğrulanamadı.")
        yield tr, va


def choose_operating_point(y, score):
    fpr, tpr, thresholds = roc_curve(y, score, drop_intermediate=False)
    finite = np.flatnonzero(np.isfinite(thresholds))
    return float(thresholds[finite[np.argmax((tpr - fpr)[finite])]])


def fit_conditions(x, y, groups, seed, repeats):
    """Her temsilin C değeri, tüm özniteliklerle iç doğrulamada belirlenir."""
    columns = np.arange(x.shape[1])
    splits = list(internal_splits(y, groups, seed))
    baseline_oof = {}
    auc_by_c = {}
    for c in C_GRID:
        oof = np.full(len(y), np.nan)
        fold_auc = []
        for tr, va in splits:
            fitted = train(x[tr], y[tr], groups[tr], columns, c)
            oof[va] = decision_score(fitted, x[va], columns)
            score, target, _ = grouped_mean(oof[va], y[va], groups[va])
            fold_auc.append(roc_auc_score(target, score))
        baseline_oof[c] = oof
        auc_by_c[c] = float(np.mean(fold_auc))
    c = max(C_GRID, key=lambda value: (auc_by_c[value], -value))
    inner_predictions = {"all": baseline_oof[c]}
    inner_predictions.update({key: np.full(len(y), np.nan) for key in CONDITIONS[1:]})
    for i, (tr, va) in enumerate(splits):
        inner, _, _ = choices(x[tr], y[tr], groups[tr], seed + i + 1, repeats)
        for key in CONDITIONS[1:]:
            fitted = train(x[tr], y[tr], groups[tr], inner[key], c)
            inner_predictions[key][va] = decision_score(fitted, x[va], inner[key])
    selection, frequencies, within = choices(x, y, groups, seed, repeats)
    for key in CONDITIONS:
        val, target, _ = grouped_mean(inner_predictions[key], y, groups)
        cutoff = choose_operating_point(target, val)
        fitted = train(x, y, groups, selection[key], c)
        yield key, fitted, cutoff, selection[key], c, frequencies, within


def metrics(y, score, predicted):
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return dict(
        roc_auc=float(roc_auc_score(y, score)),
        balanced_accuracy=float(balanced_accuracy_score(y, predicted)),
        sensitivity=float(tp / (tp + fn)), specificity=float(tn / (tn + fp)),
        f1=float(f1_score(y, predicted, zero_division=0)),
        tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp), n=int(len(y)),
    )


def evaluate(data_dir, output):
    manifest_path = data_dir / "manifest.csv"
    settings = json.loads((data_dir / "feature_config.json").read_text(encoding="utf-8"))
    if settings["manifest_sha256"] != hashlib.sha256(manifest_path.read_bytes()).hexdigest():
        raise ValueError("Öznitelik matrisi mevcut analiz listesiyle eşleşmedi. ROI ve özniteliklerin yeniden üretilmesi gerekir.")
    data = pd.read_csv(manifest_path, keep_default_na=False)
    features = pd.read_csv(data_dir / "features.csv").set_index("sample_id")
    if not features.index.is_unique or set(data.sample_id) != set(features.index):
        raise ValueError("Öznitelik matrisi ile analiz listesinin örnek kimlikleri eşleştirilemedi.")
    features = features.loc[data.sample_id].drop(columns="roi_file")
    matrices = {"texture_frequency": features}
    for name in DEEP_MODELS:
        with np.load(data_dir / f"embeddings_{name}_full.npz", allow_pickle=False) as z:
            if (json.loads(str(z["feature_config"])) != settings
                    or not np.array_equal(z["sample_id"], data.sample_id)):
                raise ValueError(f"Derin temsil dosyası mevcut özniteliklerle eşleştirilemedi: {name}")
            matrices[name] = pd.DataFrame(z["vectors"], columns=[
                f"embedding_{i:03d}" for i in range(z["vectors"].shape[1])
            ])
    development = data.dataset.eq(DEVELOPMENT).to_numpy()
    y = data.label.to_numpy(dtype=int)
    groups = np.where(data.patient_id.ne(""), data.patient_id, data.sample_id)
    folds = pd.to_numeric(data.fold, errors="coerce").to_numpy()
    rows, predictions, selections, frequency_rows = [], [], [], []
    model_dir = output / "fitted_models"
    model_dir.mkdir(parents=True, exist_ok=True)
    for representation, frame in matrices.items():
        x = frame.to_numpy()
        for fold in [1, 2, 3, 4, 5, 0]:
            tr = development & ((folds != fold) if fold else True)
            if fold and set(groups[tr]) & set(groups[development & (folds == fold)]):
                raise ValueError("Aynı hasta dış katın hem eğitim hem test bölümünde bulundu.")
            for condition, fitted, threshold, selected, c, freq, within in fit_conditions(
                x[tr], y[tr], groups[tr], SEED + fold * 100, REPEATS
            ):
                tag = dict(model="SVM", representation=representation, selection=condition, fold=fold)
                for f in frame.columns[selected]:
                    selections.append({**tag, "feature": f})
                if condition == "stable_mrmr":
                    for f, val in zip(frame.columns, freq):
                        frequency_rows.append(dict(
                            representation=representation, fold=fold, feature=f,
                            bootstrap_frequency=val, bootstrap_single_mrmr_jaccard=within,
                        ))
                if fold == 0:
                    scaler, classifier = fitted
                    joblib.dump(dict(
                        scaler=scaler, classifier=classifier, threshold=threshold,
                        feature_names=list(frame.columns[selected]), class_order=[0, 1],
                        representation=representation, selection=condition, C=c,
                        selection_method="mrmr_fcq" if condition != "all" else "none",
                    ), model_dir / f"{representation}__{condition}.joblib", compress=3)
                for dataset in ([DEVELOPMENT] if fold else EXTERNAL):
                    test = (data.dataset == dataset).to_numpy()
                    if fold:
                        test &= folds == fold
                    if not test.any():
                        continue
                    raw = decision_score(fitted, x[test], selected)
                    score, target, units = grouped_mean(raw, y[test], groups[test])
                    pred = (score >= threshold).astype(int)
                    meta = {**tag, "dataset": dataset}
                    rows.append({**meta, "C": c, "threshold": threshold, "k": len(selected),
                                 "images": int(test.sum()), **metrics(target, score, pred)})
                    predictions.extend({**meta, "unit": unit, "target": int(t),
                                        "score": float(s), "prediction": int(q)}
                                       for unit, t, s, q in zip(units, target, score, pred))
            stage = f"{fold}. dış kat" if fold else "dış veri setleri"
            print(f"{representation} | {stage} için değerlendirme tamamlandı.", flush=True)
    pd.DataFrame(rows).to_csv(output / "metrics_by_fold.csv", index=False)
    pd.DataFrame(predictions).to_csv(output / "predictions.csv", index=False)
    pd.DataFrame(selections).to_csv(output / "selected_features.csv", index=False)
    pd.DataFrame(frequency_rows).to_csv(output / "bootstrap_selection_frequency.csv", index=False)
    (output / "experiment_config.json").write_text(json.dumps({
        "k": K, "bootstrap_repeats": REPEATS, "C_grid": C_GRID, "seed": SEED,
        "shared_svm": True,
        "selector": "mRMR-FCQ",
        "fcq_correlation_floor": FCQ_CORRELATION_FLOOR,
        "exploratory_after_initial_external_test": True,
        "manifest_sha256": settings["manifest_sha256"],
    }, indent=2), encoding="utf-8")
    print(f"{len(rows)} değerlendirme satırı kaydedildi: {output}", flush=True)
