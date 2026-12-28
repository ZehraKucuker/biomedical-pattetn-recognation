import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

METRICS = ["roc_auc", "balanced_accuracy", "sensitivity", "specificity", "f1"]


def paired_score_auc(a, b, rng, repeats=2000):
    """Sabit model skorları için eşleştirilmiş, sınıf katmanlı bootstrap aralığı hesaplanır."""
    kinds = ["unit", "target", "score"]
    a, b = a[kinds], b[kinds]
    both = a.merge(b, on=["unit", "target"], suffixes=("_a", "_b"), validate="one_to_one")
    if len(a) != len(b) or len(a) != len(both):
        raise ValueError("Eşleştirilmiş karşılaştırma için değerlendirme birimleri eşleştirilemedi.")
    target, s1, s0 = (both[key].to_numpy() for key in ["target", "score_a", "score_b"])
    cases = [np.flatnonzero(target == y) for y in (0, 1)]
    n_negative, n_positive = map(len, cases)
    idx = np.concatenate([
        rng.choice(group, size=(repeats, len(group)), replace=True) for group in cases
    ], axis=1)
    # Her bootstrap satırında pozitif örnekler sonda sıralanır. Eşit skorlara ortalama sıra atanır.
    aucs = np.column_stack([
        (rankdata(scores[idx], axis=1)[:, n_negative:].sum(axis=1)
         - n_positive * (n_positive + 1) / 2) / (n_negative * n_positive)
        for scores in (s1, s0)
    ])
    delta = aucs[:, 0] - aucs[:, 1]
    return dict(
        n=len(target), bootstrap_repeats=repeats, variant_auc=roc_auc_score(target, s1),
        baseline_auc=roc_auc_score(target, s0),
        auc_difference=roc_auc_score(target, s1) - roc_auc_score(target, s0),
        ci_low=float(np.quantile(delta, 0.025)), ci_high=float(np.quantile(delta, 0.975)),
        variant_auc_ci_low=float(np.quantile(aucs[:, 0], 0.025)),
        variant_auc_ci_high=float(np.quantile(aucs[:, 0], 0.975)),
        baseline_auc_ci_low=float(np.quantile(aucs[:, 1], 0.025)),
        baseline_auc_ci_high=float(np.quantile(aucs[:, 1], 0.975)),
    )


def markdown(frame):
    table = [list(map(str, frame.columns)), *[
        [f"{v:.3f}" if isinstance(v, float) else str(v) for v in row]
        for row in frame.itertuples(index=False, name=None)
    ]]
    return "\n".join(
        "| " + " | ".join(row) + " |"
        for row in [table[0], ["---"] * len(table[0]), *table[1:]]
    )
