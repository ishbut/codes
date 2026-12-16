"""Table IV diagnostics on regional score streams."""
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

METRICS = ("F1", "Accuracy", "Precision", "Recall", "AUC-PR", "AUC-ROC")


def diagnostic_metrics(labels, scores):
    """Reproduce the paper's test-label Best-F1 diagnostic per region."""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    p, r = precision[:-1], recall[:-1]
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=p + r > 0)
    best = np.argmax(f1)  # First maximum selects the lowest tied threshold.
    accuracy = np.mean((scores >= thresholds[best]) == labels)
    return (f1[best], accuracy, p[best], r[best],
            average_precision_score(labels, scores), roc_auc_score(labels, scores))


def evaluate_regions(labels, scores):
    if scores.shape != labels.shape or not np.isfinite(scores).all():
        raise ValueError("Expected finite scores aligned with regional labels")
    if any(np.unique(y).size != 2 for y in labels):
        raise ValueError("Each region needs both normal and anomalous samples")
    regions = [diagnostic_metrics(y, s) for y, s in zip(labels, scores)]
    return dict(zip(METRICS, np.mean(regions, axis=0).tolist()))
