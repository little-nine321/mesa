import numpy as np
from scipy.special import softmax
from sklearn.metrics import f1_score, roc_auc_score


def eval_micro_f1(label, pred):
    """Micro-averaged F1 score."""
    return f1_score(y_true=label.cpu().numpy(), y_pred=pred.cpu().numpy(), average='micro')


def eval_macro_f1_per_class(label, pred):
    """Macro-averaged F1 score and per-class F1 scores."""
    label_np = label.cpu().numpy()
    pred_np = pred.cpu().numpy()
    per_class_f1 = f1_score(y_true=label_np, y_pred=pred_np, average=None)
    macro_f1 = f1_score(y_true=label_np, y_pred=pred_np, average='macro')
    return macro_f1, per_class_f1


def eval_roc_auc_ovo(label, score):
    """Multi-class ROC-AUC score using One-vs-One strategy."""
    label_np = label.cpu().numpy()
    score_np = score.cpu().numpy()

    if score_np.ndim != 2 or score_np.shape[1] < 2:
        raise ValueError(f"Score must be 2D with >= 2 classes, got shape {score_np.shape}")

    row_sums = np.sum(score_np, axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-3):
        score_np = softmax(score_np, axis=1)

    return roc_auc_score(y_true=label_np, y_score=score_np, average="macro", multi_class='ovo')
