"""Genera la matriz de confusión de la variante 5 gaussianas por gesto + TSK.

Reproduce exactamente la ablación de src/03_evaluar.py (L97-116) y guarda:
  outputs/metrics/matriz_confusion_gaussiana.csv
  outputs/metrics/reporte_clasificacion_gaussiana.csv
  outputs/figures/12_matriz_confusion_gaussiana.png
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from config import CLASSES, DATA_PROCESSED, FIGURES, METRICS
from fuzzy_model import TSKClassifier


def main():
    d = np.load(DATA_PROCESSED / "ventanas_features.npz", allow_pickle=True)
    Xtr, Xte, ytr, yte = d["X_train"], d["X_test"], d["y_train"], d["y_test"]

    prototipos = np.stack([Xtr[ytr == j].mean(axis=0) for j in range(len(CLASSES))])
    varianzas = np.maximum(
        np.stack([Xtr[ytr == j].var(axis=0) for j in range(len(CLASSES))]), 0.2
    )

    def gaussianas_por_gesto(X):
        z = -0.5 * np.sum((X[:, None, :] - prototipos) ** 2 / varianzas, axis=2)
        z -= z.max(axis=1, keepdims=True)
        g = np.exp(z)
        return g / g.sum(axis=1, keepdims=True)

    Utr, Ute = gaussianas_por_gesto(Xtr), gaussianas_por_gesto(Xte)
    tsk = TSKClassifier().fit(Xtr, d["Y_train"], Utr, m=1.0)
    pred = tsk.predict(Xte, Ute)

    acc = accuracy_score(yte, pred)
    cm = confusion_matrix(yte, pred)
    pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(
        METRICS / "matriz_confusion_gaussiana.csv"
    )
    reporte = classification_report(
        yte, pred, target_names=CLASSES, output_dict=True, zero_division=0
    )
    pd.DataFrame(reporte).T.to_csv(
        METRICS / "reporte_clasificacion_gaussiana.csv"
    )

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=20, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    ax.set_xlabel("predicho")
    ax.set_ylabel("real")
    ax.set_title(f"Matriz de confusión — 5 gaussianas + TSK ({acc * 100:.2f}%)")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(FIGURES / "12_matriz_confusion_gaussiana.png", dpi=150)
    plt.close(fig)

    print(f"Exactitud: {acc * 100:.2f}%")
    print(cm)
    print(classification_report(yte, pred, target_names=CLASSES, zero_division=0, digits=4))


if __name__ == "__main__":
    main()
