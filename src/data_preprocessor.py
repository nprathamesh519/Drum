"""Leakage-free session-aware dataset preprocessing, scaling, and encoding."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler

from src.feature_extractor import (
    FEATURE_SCHEMA_VERSION,
    SEQUENCE_FEATURE_NAMES,
    TABULAR_FEATURE_NAMES,
    FeatureExtractor,
)


@dataclass
class PreparedDataset:
    """Split, scaled, and encoded tabular + sequence data ready for training."""

    X_train_tab: np.ndarray
    X_val_tab: np.ndarray
    X_test_tab: np.ndarray
    X_train_seq: np.ndarray
    X_val_seq: np.ndarray
    X_test_seq: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    label_encoder: LabelEncoder
    tabular_scaler: StandardScaler
    sequence_scaler: StandardScaler
    feature_names: Tuple[str, ...]
    sequence_feature_names: Tuple[str, ...]
    sequence_window_size: int
    split_sessions: Dict[str, List[str]]


class DataPreprocessor:
    """Prepares session-split, scaled, and label-encoded ML datasets."""

    def __init__(
        self,
        feature_extractor: Optional[FeatureExtractor] = None,
        sequence_window_size: int = 12,
        sequence_stride: int = 2,
    ) -> None:
        self.feature_extractor = feature_extractor or FeatureExtractor(
            sequence_window_size=sequence_window_size,
            sequence_stride=sequence_stride,
        )
        self.sequence_window_size = self.feature_extractor.sequence_window_size

    @staticmethod
    def split_sequences_by_session(
        sequences: Sequence[Dict[str, Any]],
        val_ratio: float = 0.2,
        test_ratio: float = 0.2,
        random_state: int = 42,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, List[str]]]:
        """Split sequences strictly by session_id/participant_id to prevent leakage."""
        if not sequences:
            raise ValueError("Cannot split an empty list of sequences.")
        if val_ratio < 0.0 or test_ratio < 0.0 or (val_ratio + test_ratio) >= 1.0:
            raise ValueError("val_ratio + test_ratio must be in [0.0, 1.0).")

        # Group by participant if multiple distinct participants exist, else session_id.
        participants = {str(seq.get("participant_id", "default")) for seq in sequences}
        group_key = "participant_id" if len(participants) >= 3 else "session_id"

        unique_groups = sorted({str(seq[group_key]) for seq in sequences})
        if len(unique_groups) < 3:
            raise ValueError(
                f"Session-based splitting requires at least 3 distinct '{group_key}' "
                f"groups for train/val/test without data leakage; found {len(unique_groups)}."
            )

        rng = np.random.default_rng(random_state)
        shuffled = list(unique_groups)
        rng.shuffle(shuffled)

        n_groups = len(shuffled)
        n_test = max(1, int(round(n_groups * test_ratio))) if test_ratio > 0 else 0
        n_val = max(1, int(round(n_groups * val_ratio))) if val_ratio > 0 else 0

        if (n_test + n_val) >= n_groups:
            n_test = 1 if test_ratio > 0 else 0
            n_val = 1 if (val_ratio > 0 and n_groups - n_test >= 2) else 0

        test_groups = set(shuffled[:n_test])
        val_groups = set(shuffled[n_test : n_test + n_val])
        train_groups = set(shuffled[n_test + n_val :])

        train_seqs = [s for s in sequences if str(s[group_key]) in train_groups]
        val_seqs = [s for s in sequences if str(s[group_key]) in val_groups]
        test_seqs = [s for s in sequences if str(s[group_key]) in test_groups]

        split_info = {
            "group_by": [group_key],
            "train": sorted(train_groups),
            "val": sorted(val_groups),
            "test": sorted(test_groups),
        }
        return train_seqs, val_seqs, test_seqs, split_info

    def _build_arrays_from_sequences(
        self,
        sequences: Sequence[Dict[str, Any]],
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        tab_list: List[np.ndarray] = []
        seq_list: List[np.ndarray] = []
        label_list: List[str] = []

        for seq in sequences:
            tab_w, seq_w, lbls = self.feature_extractor.extract_windows_from_sequence(seq)
            if len(lbls) == 0:
                continue
            tab_list.append(tab_w)
            seq_list.append(seq_w)
            label_list.extend(lbls)

        if not label_list:
            return (
                np.zeros((0, len(TABULAR_FEATURE_NAMES)), dtype=np.float32),
                np.zeros(
                    (0, self.sequence_window_size, len(SEQUENCE_FEATURE_NAMES)),
                    dtype=np.float32,
                ),
                [],
            )

        X_tab = np.vstack(tab_list).astype(np.float32)
        X_seq = np.vstack(seq_list).astype(np.float32)
        # Sanitize any unexpected NaN/Inf values safely.
        X_tab = np.nan_to_num(X_tab, nan=0.0, posinf=0.0, neginf=0.0)
        X_seq = np.nan_to_num(X_seq, nan=0.0, posinf=0.0, neginf=0.0)
        return X_tab, X_seq, label_list

    @staticmethod
    def _scale_sequences(
        scaler: StandardScaler,
        X_seq: np.ndarray,
        fit: bool = False,
    ) -> np.ndarray:
        if X_seq.shape[0] == 0:
            return X_seq
        n_samples, win_len, n_feat = X_seq.shape
        flat = X_seq.reshape(-1, n_feat)
        scaled = scaler.fit_transform(flat) if fit else scaler.transform(flat)
        return scaled.reshape(n_samples, win_len, n_feat).astype(np.float32)

    def prepare(
        self,
        sequences: Sequence[Dict[str, Any]],
        val_ratio: float = 0.2,
        test_ratio: float = 0.2,
        random_state: int = 42,
    ) -> PreparedDataset:
        """Split by session, extract features, encode labels, and fit scalers on train only."""
        train_seqs, val_seqs, test_seqs, split_info = self.split_sequences_by_session(
            sequences=sequences,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            random_state=random_state,
        )

        X_tr_tab, X_tr_seq, y_tr_raw = self._build_arrays_from_sequences(train_seqs)
        X_va_tab, X_va_seq, y_va_raw = self._build_arrays_from_sequences(val_seqs)
        X_te_tab, X_te_seq, y_te_raw = self._build_arrays_from_sequences(test_seqs)

        if len(y_tr_raw) == 0:
            raise ValueError("Training split yielded 0 valid feature windows.")

        label_encoder = LabelEncoder()
        label_encoder.fit(sorted(set(y_tr_raw) | set(y_va_raw) | set(y_te_raw)))

        y_train = label_encoder.transform(y_tr_raw)
        y_val = (
            label_encoder.transform(y_va_raw)
            if y_va_raw
            else np.zeros((0,), dtype=np.int64)
        )
        y_test = (
            label_encoder.transform(y_te_raw)
            if y_te_raw
            else np.zeros((0,), dtype=np.int64)
        )

        tab_scaler = StandardScaler()
        X_tr_tab_scaled = tab_scaler.fit_transform(X_tr_tab).astype(np.float32)
        X_va_tab_scaled = (
            tab_scaler.transform(X_va_tab).astype(np.float32)
            if X_va_tab.shape[0] > 0
            else X_va_tab
        )
        X_te_tab_scaled = (
            tab_scaler.transform(X_te_tab).astype(np.float32)
            if X_te_tab.shape[0] > 0
            else X_te_tab
        )

        seq_scaler = StandardScaler()
        X_tr_seq_scaled = self._scale_sequences(seq_scaler, X_tr_seq, fit=True)
        X_va_seq_scaled = self._scale_sequences(seq_scaler, X_va_seq, fit=False)
        X_te_seq_scaled = self._scale_sequences(seq_scaler, X_te_seq, fit=False)

        return PreparedDataset(
            X_train_tab=X_tr_tab_scaled,
            X_val_tab=X_va_tab_scaled,
            X_test_tab=X_te_tab_scaled,
            X_train_seq=X_tr_seq_scaled,
            X_val_seq=X_va_seq_scaled,
            X_test_seq=X_te_seq_scaled,
            y_train=y_train,
            y_val=y_val,
            y_test=y_test,
            label_encoder=label_encoder,
            tabular_scaler=tab_scaler,
            sequence_scaler=seq_scaler,
            feature_names=TABULAR_FEATURE_NAMES,
            sequence_feature_names=SEQUENCE_FEATURE_NAMES,
            sequence_window_size=self.sequence_window_size,
            split_sessions=split_info,
        )

    @staticmethod
    def save_artifacts(
        prepared: PreparedDataset,
        output_dir: Path,
    ) -> Path:
        """Persist preprocessing config, scalers, and label encoder."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        joblib.dump(prepared.tabular_scaler, out / "tabular_scaler.joblib")
        joblib.dump(prepared.sequence_scaler, out / "sequence_scaler.joblib")
        joblib.dump(prepared.label_encoder, out / "label_encoder.joblib")

        config_payload = {
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "feature_names": list(prepared.feature_names),
            "sequence_feature_names": list(prepared.sequence_feature_names),
            "sequence_window_size": prepared.sequence_window_size,
            "classes": list(prepared.label_encoder.classes_),
            "split_sessions": prepared.split_sessions,
        }
        config_path = out / "preprocessing_config.json"
        config_path.write_text(json.dumps(config_payload, indent=2), encoding="utf-8")
        return config_path
