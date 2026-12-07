"""CLI training script for GestureDrum Vision models (RF, SVM, LSTM, GRU)."""

import argparse
from pathlib import Path
import sys
from typing import List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import Settings
from src.data_preprocessor import DataPreprocessor
from src.dataset_manager import DatasetManager
from src.model_evaluator import ModelEvaluationResult, ModelEvaluator
from src.model_trainer import ModelTrainer, SUPPORTED_MODELS


def parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train GestureDrum Vision ML models on recorded gesture datasets."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="random_forest",
        choices=[*SUPPORTED_MODELS, "all"],
        help="Model architecture to train, or 'all' to train and compare all models.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Path to dataset file or directory (defaults to ml/datasets/).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=35,
        help="Max epochs for LSTM/GRU training.",
    )
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=80,
        help="Number of trees for Random Forest.",
    )
    parser.add_argument(
        "--select-best",
        action="store_true",
        help="Write production_model.json pointing to the best evaluated model.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list] = None) -> int:
    args = parse_args(argv)
    settings = Settings()

    dataset_path = args.dataset or settings.ml_datasets_dir
    manager = DatasetManager(
        min_sequences_per_class=settings.min_sequences_per_class_recommended
    )

    try:
        records, report = manager.load_records(dataset_path)
    except FileNotFoundError as exc:
        print(f"[Dataset Error] {exc}", file=sys.stderr)
        return 1

    manager.save_report(report, settings.ml_reports_dir)
    print(
        f"[Dataset] Loaded {report.valid_records} valid records "
        f"({report.num_sequences} sequences across {report.num_sessions} sessions)."
    )
    for warning in report.warnings:
        print(f"[Dataset Warning] {warning}")

    if report.valid_records == 0:
        print(
            "[Train] No dataset records found. Run `python tools/collect_data.py` first.",
            file=sys.stderr,
        )
        return 1

    sequences = manager.group_sequences(records)
    preprocessor = DataPreprocessor(
        sequence_window_size=settings.sequence_window_size,
        sequence_stride=settings.sequence_stride,
    )
    try:
        prepared = preprocessor.prepare(sequences)
    except ValueError as exc:
        print(f"[Preprocessing Error] {exc}", file=sys.stderr)
        return 1

    preprocessor.save_artifacts(prepared, settings.ml_processed_dir)

    trainer = ModelTrainer(settings.ml_models_dir)
    evaluator = ModelEvaluator(settings.ml_reports_dir)

    targets = list(SUPPORTED_MODELS) if args.model == "all" else [args.model]
    eval_results: List[ModelEvaluationResult] = []

    for model_name in targets:
        print(f"[Train] Training {model_name}...")
        kwargs = {}
        if model_name == "random_forest":
            kwargs["n_estimators"] = args.n_estimators
        elif model_name in ("lstm", "gru"):
            kwargs["epochs"] = args.epochs

        artifact = trainer.train(model_name, prepared, **kwargs)
        result = evaluator.evaluate_model(artifact.model_dir, prepared)
        eval_results.append(result)
        print(
            f"[Result] {model_name}: Acc={result.accuracy:.4f}, "
            f"MacroF1={result.f1_macro:.4f}, NoStrikeFPR={result.no_strike_fpr}, "
            f"Inf={result.avg_inference_ms:.3f}ms, Size={result.model_size_kb:.1f}KB"
        )

    if len(eval_results) > 1:
        note = (
            "Dataset meets recommended size."
            if report.is_sufficient_for_reliable_model
            else "Preliminary dataset (< recommended 100-200 sequences/class); expand before production."
        )
        comp_path = evaluator.generate_comparison_report(eval_results, dataset_note=note)
        print(f"[Report] Comparison report saved to: {comp_path}")

    if args.select_best or len(eval_results) == 1:
        best = max(
            eval_results,
            key=lambda r: (
                r.f1_macro - 0.25 * (r.no_strike_fpr or r.false_positive_rate),
                -r.avg_inference_ms,
            ),
        )
        manifest = trainer.write_production_manifest(
            model_name=best.model_name,
            selection_reason=(
                "Highest macro F1 penalized for false positive drum hits and latency."
            ),
            evaluation_metrics=best.to_dict(),
        )
        print(f"[Production] Selected '{best.model_name}' -> {manifest}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
