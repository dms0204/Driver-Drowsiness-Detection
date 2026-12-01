import numpy as np

def compute_classification_metrics(y_true, y_pred, target_names=None):
    """
    Computes Accuracy, Precision, Recall, F1-score per class, Macro F1, and Confusion Matrix.
    
    Args:
        y_true (list or np.array): True integer labels.
        y_pred (list or np.array): Predicted integer labels.
        target_names (list of str): Class names.
        
    Returns:
        dict: Detailed metrics summary dictionary.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # Size by the declared classes, not by those present: a subset may contain only one class.
    if target_names is None:
        num_classes = int(max(y_true.max(), y_pred.max())) + 1
        target_names = [f"Class_{i}" for i in range(num_classes)]
    num_classes = len(target_names)
        
    # Accuracy
    accuracy = float(np.mean(y_true == y_pred))
    
    # Confusion Matrix
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
        
    per_class_metrics = {}
    f1_list = []
    
    for i, name in enumerate(target_names):
        tp = cm[i, i]
        fp = np.sum(cm[:, i]) - tp
        fn = np.sum(cm[i, :]) - tp
        tn = np.sum(cm) - (tp + fp + fn)
        
        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        
        f1_list.append(f1)
        per_class_metrics[name] = {
            'precision': round(precision, 4),
            'recall': round(recall, 4),
            'f1_score': round(f1, 4),
            'support': int(tp + fn)
        }
        
    macro_f1 = float(np.mean(f1_list))
    
    return {
        'accuracy': round(accuracy, 4),
        'macro_f1': round(macro_f1, 4),
        'per_class_metrics': per_class_metrics,
        'confusion_matrix': cm.tolist()
    }
