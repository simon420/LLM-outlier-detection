import numpy as np
from sklearn.metrics import f1_score
from matplotlib import pyplot as plt
from sklearn.metrics import roc_curve, auc
from sklearn.metrics import f1_score


def normalize_rescale(ts, bounds=[10, 110]):
    ts = (ts - ts.min()) / (ts.max() - ts.min()) * (bounds[1] - bounds[0]) + bounds[0]
    ts = ts.astype(int)
    return ts

#Riceve vettori etichetta veri e predetti e restituisce area sottesa alla curva
def compute_AUC(y_true, y_pred, plot=False):
    if np.sum(y_true) == 0:
        # Nessun positivo reale → AUC indefinito
        return 0.5  # valore neutro

    fpr, tpr, _ = roc_curve(y_true, y_pred)
    roc_auc = auc(fpr, tpr)
    if plot:
        plt.title(f"AUC = {roc_auc}")
        plt.plot(fpr, tpr)
        plt.show()
    return roc_auc

#Riceve i vettori etichetta veri e gli errori restituisce f1pa
def compute_F1pa(y_true, errors):
    n = len(y_true)

    best_f1 = 0

    start = np.zeros(n, dtype=np.bool)
    stop = np.zeros(n, dtype=np.bool)

    start[0] = y_true[0] == 1
    start[1:n] = y_true[0:n - 1] < y_true[1:n]
    start = np.where(start)[0]
    stop[-1] = y_true[-1] == 1
    stop[0:n - 1] = y_true[0:n - 1] > y_true[1:n]
    stop = np.where(stop)[0] + 1

    for i, thres in enumerate(errors):

        tp = 0
        fn = 0
        fp = np.sum((1 - y_true)[errors >= thres])

        for j in range(len(start)):

            if np.sum(errors[start[j]:stop[j]] >= thres) > 0:
                tp += stop[j] - start[j]
            else:
                fn += stop[j] - start[j]
        # precision
        if tp + fp > 0:
            p = tp / (tp + fp)
        else:
            p=0.0
        #recall
        if tp + fn > 0:
            r = tp / (tp + fn)
        else:
            r=0.0
        #f1
        if p+r > 0:
            f1 = (2 * r * p) / (r + p)
        else:
            f1=0.0

        if f1 > best_f1:
            best_f1 = f1

    return best_f1


def compute_delayed_F1(y_true, errors, delay):
    n = len(y_true)

    best_f1 = 0
    best_p = 0
    best_r = 0

    start = np.zeros(n, dtype=np.bool)
    stop = np.zeros(n, dtype=np.bool)

    start[0] = y_true[0] == 1
    start[1:n] = y_true[0:n - 1] < y_true[1:n]
    start = np.where(start)[0]
    stop[-1] = y_true[-1] == 1
    stop[0:n - 1] = y_true[0:n - 1] > y_true[1:n]
    stop = np.where(stop)[0] + 1

    for i, thres in enumerate(errors):

        tp = 0
        fn = 0
        fp = np.sum((1 - y_true)[errors >= thres])

        for j in range(len(start)):

            if np.sum(errors[start[j]:start[j] + delay] >= thres) > 0:
                tp += stop[j] - start[j]
            else:
                fn += stop[j] - start[j]

        p = tp / (tp + fp)
        r = tp / (tp + fn)
        f1 = (2 * r * p) / (r + p)

        if f1 > best_f1:
            best_f1 = f1
            best_r = r
            best_p = p

    return best_p, best_r, best_f1

def compute_F1(y_true, y_pred):
    y_pred = np.asarray(y_pred)
    thresholds = np.unique(y_pred)  # Evaluate only unique thresholds

    best_f1 = 0

    for thres in thresholds:
        preds = y_pred >= thres
        f1 = f1_score(y_true, preds)
        if f1 > best_f1:
            best_f1 = f1

    return best_f1


def evaluate(timeseries, reconstruction, error, y, num_an=0, l=10, u=110):
    n = len(timeseries)
    top_k = error.argsort()[-num_an:]

    plt.plot(timeseries,    label="GT",   color="green",  lw = 3.5, ls = "-")#,  marker = "o", markersize = "10", mec = "darkgreen", mfc = "darkgreen" )
    plt.plot(reconstruction, label="PRED", color="orange", lw = 3.5, ls ="--")#, marker = "o", markersize = "10", mec = "darkorange", mfc = "darkorange" )

    plt.plot(np.arange(n)[y == 1],   timeseries[y == 1], "bo", label="TRUE ANOMALIES")#, markersize = "10")
    plt.plot(np.arange(0, n)[top_k], timeseries[top_k],  "r*", label="TOP k ANOMALIES")#, markersize = "10")
    plt.xlim(0,128)
    plt.ylim(l-10, u+10)
    plt.legend(loc = "lower left")
    plt.grid()
    plt.show()

    return