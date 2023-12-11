import numpy as np
from sklearn.metrics import roc_curve
import matplotlib.pyplot as plt

class Evaluator:
    @staticmethod
    def calculate_eer(y_true, y_scores):
        """Calculates the Equal Error Rate (EER)."""
        fpr, tpr, thresholds = roc_curve(y_true, y_scores, pos_label=1)
        fnr = 1 - tpr
        
        # Find the point where FPR and FNR are equal
        idx = np.nanargmin(np.absolute((fpr - fnr)))
        eer = fpr[idx]
        return eer, thresholds[idx]

    @staticmethod
    def calculate_min_dcf(y_true, y_scores, c_miss=1, c_fa=1, p_target=0.01):
        """
        Calculates Minimum Detection Cost Function.
        Default params simulate a standard high-security requirement.
        """
        fpr, tpr, thresholds = roc_curve(y_true, y_scores, pos_label=1)
        fnr = 1 - tpr
        
        dcf = c_miss * fnr * p_target + c_fa * fpr * (1 - p_target)
        min_dcf = np.min(dcf)
        return min_dcf

    @staticmethod
    def plot_det_curve(y_true, y_scores, output_path):
        """Plots Detection Error Tradeoff (DET) curve."""
        fpr, tpr, _ = roc_curve(y_true, y_scores, pos_label=1)
        fnr = 1 - tpr
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, fnr, label='DET Curve')
        plt.yscale('log')
        plt.xscale('log')
        plt.xlabel('False Acceptance Rate (FAR)')
        plt.ylabel('False Rejection Rate (FRR)')
        plt.grid(True)
        plt.legend()
        plt.title('Speaker Verification DET Curve')
        plt.savefig(output_path)
        plt.close()

if __name__ == "__main__":
    print("Evaluator module loaded.")
