"""Model evaluation, false-positive analysis, confusion matrices, and reports."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.data_preprocessor import PreparedDataset


@dataclass(frozen=True)
class ModelEvaluationResult:
    """Comprehensive evaluation summary for one trained gesture model."""

    model_name: str
    model_type: str
    accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    f1_weighted: float
    false_positive_rate: float
    false_negative_rate: float
    no_strike_fpr: Optional[float]
    avg_inference_ms: float
    model_size_kb: float
    classes: List[str]
    confusion_matrix: List[List[int]]
    per_class: Dict[str, Dict[str, float]]
    num_test_samples: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ModelEvaluator:
    """Evaluates saved models on unseen test data and creates visual reports."""

    def __init__(self, reports_dir: Path) -> None:
        self.reports_dir = Path(reports_dir)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _dir_size_kb(directory: Path) -> float:
        total_bytes = sum(
            p.stat().st_size for p in directory.rglob("*") if p.is_file()
        )
        return round(total_bytes / 1024.0, 2)

    @staticmethod
    def _load_model_and_predict(
        model_dir: Path,
        model_type: str,
        X_test: np.ndarray,
    ):
        if model_type == "tabular":
            clf = joblib.load(model_dir / "model.joblib")
            if hasattr(clf, "n_jobs"):
                clf.n_jobs = 1

            def predict_fn(batch: np.ndarray) -> np.ndarray:
                return clf.predict(batch)

            return predict_fn

        import tensorflow as tf
        keras_model = tf.keras.models.load_model(model_dir / "model.keras")

        def predict_fn(batch: np.ndarray) -> np.ndarray:
            probs = keras_model.predict(batch, verbose=0)
            return np.argmax(probs, axis=1)

        return predict_fn

    @staticmethod
    def _compute_fpr_fnr(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        classes: Sequence[str],
    ):
        cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
        total = cm.sum()
        fprs: List[float] = []
        fnrs: List[float] = []

        for idx in range(len(classes)):
            tp = int(cm[idx, idx])
            fp = int(cm[:, idx].sum() - tp)
            fn = int(cm[idx, :].sum() - tp)
            tn = int(total - tp - fp - fn)
            fprs.append(fp / max(1, fp + tn))
            fnrs.append(fn / max(1, fn + tp))

        macro_fpr = float(np.mean(fprs)) if fprs else 0.0
        macro_fnr = float(np.mean(fnrs)) if fnrs else 0.0

        # False positive rate specifically for 'no_strike' predicted as a drum hit.
        no_strike_fpr: Optional[float] = None
        if "no_strike" in classes:
            ns_idx = list(classes).index("no_strike")
            ns_total = int(cm[ns_idx, :].sum())
            if ns_total > 0:
                ns_false_hits = int(ns_total - cm[ns_idx, ns_idx])
                no_strike_fpr = ns_false_hits / ns_total

        return cm, macro_fpr, macro_fnr, no_strike_fpr

    def evaluate_model(
        self,
        model_dir: Path,
        prepared: PreparedDataset,
        save_artifacts: bool = True,
    ) -> ModelEvaluationResult:
        """Evaluate a saved model directory on prepared.X_test_* / y_test."""
        model_path = Path(model_dir)
        metadata = json.loads((model_path / "metadata.json").read_text(encoding="utf-8"))
        model_name = str(metadata["model_name"])
        model_type = str(metadata["model_type"])
        classes = list(prepared.label_encoder.classes_)

        X_test = (
            prepared.X_test_tab
            if model_type == "tabular"
            else prepared.X_test_seq
        )
        y_test = prepared.y_test

        if len(y_test) == 0:
            raise ValueError("Test split has 0 samples; cannot evaluate model.")

        predict_fn = self._load_model_and_predict(model_path, model_type, X_test)

        # Warmup and measure per-sample inference latency.
        _ = predict_fn(X_test[:1])
        sample_count = min(len(X_test), 50)
        start = time.perf_counter()
        for i in range(sample_count):
            _ = predict_fn(X_test[i : i + 1])
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        avg_inference_ms = elapsed_ms / max(1, sample_count)

        y_pred = predict_fn(X_test)
        acc = float(accuracy_score(y_test, y_pred))
        prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(
            y_test, y_pred, average="macro", zero_division=0
        )
        _, _, f1_w, _ = precision_recall_fscore_support(
            y_test, y_pred, average="weighted", zero_division=0
        )

        p_cls, r_cls, f_cls, s_cls = precision_recall_fscore_support(
            y_test,
            y_pred,
            labels=list(range(len(classes))),
            zero_division=0,
        )
        per_class = {
            cls_name: {
                "precision": round(float(p_cls[i]), 4),
                "recall": round(float(r_cls[i]), 4),
                "f1": round(float(f_cls[i]), 4),
                "support": int(s_cls[i]),
            }
            for i, cls_name in enumerate(classes)
        }

        cm, macro_fpr, macro_fnr, no_strike_fpr = self._compute_fpr_fnr(
            y_test, y_pred, classes
        )

        result = ModelEvaluationResult(
            model_name=model_name,
            model_type=model_type,
            accuracy=round(acc, 4),
            precision_macro=round(float(prec_m), 4),
            recall_macro=round(float(rec_m), 4),
            f1_macro=round(float(f1_m), 4),
            f1_weighted=round(float(f1_w), 4),
            false_positive_rate=round(macro_fpr, 4),
            false_negative_rate=round(macro_fnr, 4),
            no_strike_fpr=round(no_strike_fpr, 4) if no_strike_fpr is not None else None,
            avg_inference_ms=round(avg_inference_ms, 4),
            model_size_kb=self._dir_size_kb(model_path),
            classes=classes,
            confusion_matrix=cm.tolist(),
            per_class=per_class,
            num_test_samples=int(len(y_test)),
        )

        if save_artifacts:
            self._save_model_artifacts(
                result=result,
                model_dir=model_path,
                y_test=y_test,
                y_pred=y_pred,
                classes=classes,
                cm=cm,
            )

        return result

    def _save_model_artifacts(
        self,
        result: ModelEvaluationResult,
        model_dir: Path,
        y_test: np.ndarray,
        y_pred: np.ndarray,
        classes: Sequence[str],
        cm: np.ndarray,
    ) -> None:
        name = result.model_name
        (self.reports_dir / f"{name}_metrics.json").write_text(
            json.dumps(result.to_dict(), indent=2),
            encoding="utf-8",
        )

        cls_report_txt = classification_report(
            y_test,
            y_pred,
            labels=list(range(len(classes))),
            target_names=list(classes),
            zero_division=0,
        )
        (self.reports_dir / f"{name}_classification_report.txt").write_text(
            cls_report_txt,
            encoding="utf-8",
        )

        # Confusion matrix heatmap (pure Matplotlib avoids seaborn/pandas DLL blocks)
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        fig.colorbar(im, ax=ax)
        tick_marks = np.arange(len(classes))
        ax.set_xticks(tick_marks)
        ax.set_xticklabels(list(classes), rotation=45, ha="right")
        ax.set_yticks(tick_marks)
        ax.set_yticklabels(list(classes))
        threshold = cm.max() / 2.0 if cm.size > 0 else 0.0
        for row in range(cm.shape[0]):
            for col in range(cm.shape[1]):
                val = int(cm[row, col])
                ax.text(
                    col,
                    row,
                    f"{val:d}",
                    ha="center",
                    va="center",
                    color="white" if val > threshold else "black",
                )
        ax.set_title(f"{name.upper()} Confusion Matrix (Acc: {result.accuracy:.2%})")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        plt.tight_layout()
        fig.savefig(self.reports_dir / f"{name}_confusion_matrix.png", dpi=140)
        plt.close(fig)

        # Training & validation curves for sequence models if history exists
        history_path = model_dir / "training_history.json"
        if history_path.exists():
            history = json.loads(history_path.read_text(encoding="utf-8"))
            self._plot_training_curves(name, history)

    def _plot_training_curves(
        self,
        model_name: str,
        history: Dict[str, List[float]],
    ) -> None:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))

        axes[0].plot(history.get("loss", []), label="Train Loss")
        if "val_loss" in history:
            axes[0].plot(history["val_loss"], label="Val Loss")
        axes[0].set_title(f"{model_name.upper()} Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].legend()

        axes[1].plot(history.get("accuracy", []), label="Train Acc")
        if "val_accuracy" in history:
            axes[1].plot(history["val_accuracy"], label="Val Acc")
        axes[1].set_title(f"{model_name.upper()} Accuracy")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy")
        axes[1].legend()

        plt.tight_layout()
        fig.savefig(self.reports_dir / f"{model_name}_training_curves.png", dpi=140)
        plt.close(fig)

    def generate_comparison_report(
        self,
        results: Sequence[ModelEvaluationResult],
        dataset_note: str = "",
    ) -> Path:
        """Create a Markdown, JSON, and chart comparison across evaluated models."""
        if not results:
            raise ValueError("Cannot generate comparison report with zero results.")

        json_path = self.reports_dir / "model_comparison.json"
        json_path.write_text(
            json.dumps([r.to_dict() for r in results], indent=2),
            encoding="utf-8",
        )

        # Bar chart comparison of Accuracy, Macro F1, and Inference Time
        names = [r.model_name for r in results]
        accs = [r.accuracy for r in results]
        f1s = [r.f1_macro for r in results]

        fig, ax = plt.subplots(figsize=(8, 4.5))
        x = np.arange(len(names))
        width = 0.35
        ax.bar(x - width / 2, accs, width, label="Accuracy")
        ax.bar(x + width / 2, f1s, width, label="Macro F1")
        ax.set_xticks(x)
        ax.set_xticklabels(names)
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel("Score")
        ax.set_title("Model Comparison (Unseen Test Split)")
        ax.legend()
        plt.tight_layout()
        fig.savefig(self.reports_dir / "model_comparison.png", dpi=140)
        plt.close(fig)

        lines = [
            "# GestureDrum Vision — Phase 3 Model Comparison Report",
            "",
        ]
        if dataset_note:
            lines.extend([f"> **Dataset Note:** {dataset_note}", ""])

        lines.extend(
            [
                "| Model | Type | Accuracy | Macro F1 | Macro FPR | No-Strike FPR | Macro FNR | Avg Inf (ms) | Size (KB) |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in results:
            ns_fpr = f"{r.no_strike_fpr:.4f}" if r.no_strike_fpr is not None else "N/A"
            lines.append(
                f"| `{r.model_name}` | {r.model_type} | {r.accuracy:.4f} | "
                f"{r.f1_macro:.4f} | {r.false_positive_rate:.4f} | {ns_fpr} | "
                f"{r.false_negative_rate:.4f} | {r.avg_inference_ms:.3f} | {r.model_size_kb:.1f} |"
            )

        best = max(
            results,
            key=lambda r: (
                r.f1_macro - 0.25 * (r.no_strike_fpr or r.false_positive_rate),
                -r.avg_inference_ms,
            ),
        )
        lines.extend(
            [
                "",
                "## Recommended Production Model",
                "",
                f"- **Selected:** `{best.model_name}` (Macro F1: `{best.f1_macro:.4f}`, "
                f"Avg Inference: `{best.avg_inference_ms:.3f} ms`, Size: `{best.model_size_kb:.1f} KB`).",
            ]
        )

        md_path = self.reports_dir / "model_comparison_report.md"
        md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return md_path
