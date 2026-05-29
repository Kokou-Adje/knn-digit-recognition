"""
Handwritten digit recognition with a from-scratch K-Nearest Neighbors classifier.
Author: Kokou Adje

Loads the scikit-learn digits dataset (8x8 grayscale images, 10 classes),
chooses k by cross-validation, then evaluates a hand-written KNN against
scikit-learn's implementation on a held-out test set. Saves a CV plot, a
confusion matrix, and a panel of misclassified digits to assets/.
"""

import os
from collections import Counter

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, accuracy_score

ASSETS = "assets"
os.makedirs(ASSETS, exist_ok=True)


class KNN:
    """K-Nearest Neighbors with Euclidean distance and majority vote."""

    def __init__(self, k=3):
        self.k = k

    def fit(self, X, y):
        self.X = X
        self.y = y

    def predict(self, X):
        predictions = []
        for x in X:
            distances = np.sqrt(((self.X - x) ** 2).sum(axis=1))   # distance to every training point
            nearest = np.argsort(distances)[:self.k]               # indices of the k closest
            vote = Counter(self.y[nearest]).most_common(1)[0][0]   # most common label among them
            predictions.append(vote)
        return np.array(predictions)


def main():
    digits = load_digits()
    X = digits.data / 16.0          # pixel values run 0..16; scale to 0..1
    y = digits.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    print(f"{len(X)} samples, {X.shape[1]} features, {len(np.unique(y))} classes")
    print(f"train={len(X_train)}  test={len(X_test)}\n")

    # Choose k by 5-fold cross-validation on the training set only.
    # Touching the test set here would leak information and inflate the score.
    ks = list(range(1, 16))
    cv_means = [
        cross_val_score(KNeighborsClassifier(n_neighbors=k), X_train, y_train, cv=5).mean()
        for k in ks
    ]
    best_k = ks[int(np.argmax(cv_means))]
    print(f"Cross-validation chose k = {best_k} (CV accuracy {max(cv_means):.4f})\n")

    # Evaluate the from-scratch model and scikit-learn on the held-out test set.
    mine = KNN(k=best_k)
    mine.fit(X_train, y_train)
    pred_mine = mine.predict(X_test)

    skl = KNeighborsClassifier(n_neighbors=best_k)
    skl.fit(X_train, y_train)
    pred_skl = skl.predict(X_test)

    print(f"From-scratch test accuracy : {accuracy_score(y_test, pred_mine):.4f}")
    print(f"scikit-learn test accuracy : {accuracy_score(y_test, pred_skl):.4f}")
    print(f"Agreement between the two  : {(pred_mine == pred_skl).mean():.4f}\n")

    # Figure 1: CV accuracy vs k
    plt.figure(figsize=(6.5, 4))
    plt.plot(ks, [m * 100 for m in cv_means], marker="o", color="#4e79a7")
    plt.axvline(best_k, ls="--", color="#e15759", label=f"best k = {best_k}")
    plt.xlabel("k (neighbors)")
    plt.ylabel("5-fold CV accuracy (%)")
    plt.title("Choosing k by cross-validation")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{ASSETS}/cv_k.png", dpi=110)
    plt.close()

    # Figure 2: confusion matrix
    cm = confusion_matrix(y_test, pred_mine)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.title(f"Confusion matrix (k={best_k})")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(f"{ASSETS}/confusion.png", dpi=110)
    plt.close()

    # Figure 3: misclassified digits
    wrong = np.where(pred_mine != y_test)[0]
    if len(wrong) > 0:
        n = min(8, len(wrong))
        plt.figure(figsize=(10, 2.6))
        for i in range(n):
            idx = wrong[i]
            plt.subplot(1, n, i + 1)
            plt.imshow(X_test[idx].reshape(8, 8), cmap="gray_r")
            plt.title(f"true {y_test[idx]}\npred {pred_mine[idx]}", fontsize=9)
            plt.axis("off")
        plt.suptitle("Misclassified digits", y=1.05)
        plt.tight_layout()
        plt.savefig(f"{ASSETS}/misclassified.png", dpi=110, bbox_inches="tight")
        plt.close()
    print(f"{len(wrong)} of {len(y_test)} test digits misclassified. Figures saved to {ASSETS}/.")


if __name__ == "__main__":
    main()
