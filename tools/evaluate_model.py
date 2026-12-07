"""CLI evaluation script comparing trained models on unseen sessions."""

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
from src.model_trainer import SUPPORTED_MODELS


def parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate saved GestureDrum Vision models on unseen test sessions."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="all",
        choices=[*SUPPORTED_MODELS, "all"],
        help="Model name to evaluate, or 'all' for every trained model present.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Path to dataset file or directory (defaults to ml/datasets/).",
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

    if report.valid_records == 0:
        print("[Evaluate] No valid dataset records found.", file=sys.stderr)
        return 1

    sequences = manager.group_sequences(records)
    preprocessor = DataPreprocessor(
        sequence_window_size=settings.sequence_window_size,
        sequence_stride=settings.sequence_stride,
    )
    prepared = preprocessor.prepare(sequences)

    evaluator = ModelEvaluator(settings.ml_reports_dir)
    candidates = list(SUPPORTED_MODELS) if args.model == "all" else [args.model]
    results: List[ModelEvaluationResult] = []

    for name in candidates:
        model_dir = settings.ml_models_dir / name
        if not model_dir.exists():
            continue
        res = evaluator.evaluate_model(model_dir, prepared)
        results.append(res)
        print(
            f"[Evaluate] {name}: Acc={res.accuracy:.4f}, "
            f"MacroF1={res.f1_macro:.4f}, NoStrikeFPR={res.no_strike_fpr}, "
            f"Inf={res.avg_inference_ms:.3f}ms"
        )

    if not results:
        print(
            "[Evaluate] No trained models found in ml/models/. Run tools/train_model.py first.",
            file=sys.stderr,
        )
        return 1

    note = (
        "Dataset meets recommended size."
        if report.is_sufficient_for_reliable_model
        else "Evaluated on available dataset (< recommended 100-200 sequences/class)."
    )
    comp_path = evaluator.generate_comparison_report(results, dataset_note=note)
    print(f"[Report] Saved model comparison to: {comp_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
