from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix

def calculate_metrics(y_true, y_pred, class_names):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "weighted_precision": float(precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)[0]),
        "weighted_recall": float(precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)[1]),
        "weighted_f1": float(precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)[2]),
        "report": classification_report(y_true, y_pred, labels=list(range(len(class_names))), target_names=class_names, digits=4, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(len(class_names)))),
    }
