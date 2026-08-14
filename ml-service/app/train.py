"""Train the cricket-shot classifier from local class folders and save artifacts.

Run from ml-service/:
    python -m app.train

Outputs to ml-service/artifacts/:
    model.joblib   — fitted sklearn pipeline (scaler + classifier)
    meta.json      — labels, feature names, CV accuracy, confusion matrix
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import os
from pathlib import Path

SERVICE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SERVICE_ROOT.parent
DEFAULT_DATASET_DIRS = (
    SERVICE_ROOT / "data",
    REPO_ROOT / "dataset" / "batting",
)
ARTIFACTS = SERVICE_ROOT / "artifacts"
CACHE = ARTIFACTS / "feature_cache.npz"
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}

# Permissive thresholds so every clip in the dataset is used. Broadcast wide
# shots detect at a low rate; we keep them as long as a handful of frames have
# a pose. Raise these if you later want to drop the noisiest clips.
MIN_FRAMES = 5           # need at least this many detected poses
MIN_DETECTION = 0.10     # and at least this detection rate


@dataclass(frozen=True)
class ClipRecord:
    path: Path
    label: str
    key: str


def label_from_folder(folder_name: str) -> str:
    """Convert folder names like pull_shot or Pull Shot into display labels."""
    cleaned = folder_name.replace("_", " ").replace("-", " ").strip()
    return " ".join(word.capitalize() for word in cleaned.split())


def dataset_dirs() -> list[Path]:
    """Return dataset roots. ML_DATASET_DIR may contain one or more paths."""
    override = os.environ.get("ML_DATASET_DIR")
    if override:
        return [Path(p).expanduser() for p in override.split(os.pathsep) if p.strip()]
    return list(DEFAULT_DATASET_DIRS)


def _display_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def discover_clips() -> tuple[list[ClipRecord], list[Path]]:
    roots = dataset_dirs()
    records: list[ClipRecord] = []
    for root in roots:
        if not root.exists():
            continue
        for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            label = label_from_folder(class_dir.name)
            clips = sorted(
                p for p in class_dir.iterdir()
                if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
            )
            for clip in clips:
                records.append(
                    ClipRecord(
                        path=clip,
                        label=label,
                        key=_display_path(clip),
                    )
                )
    records.sort(key=lambda r: (r.label, r.key))
    return records, roots


def existing_model_labels() -> list[str]:
    meta_path = ARTIFACTS / "meta.json"
    if not meta_path.exists():
        return []
    try:
        with open(meta_path) as f:
            labels = json.load(f).get("labels", [])
    except (OSError, json.JSONDecodeError):
        return []
    return sorted(str(label) for label in labels)


def build_dataset(records: list[ClipRecord], use_cache: bool = True):
    import numpy as np

    from .features import extract_features, features_to_vector
    from .pose import PoseExtractor

    expected_paths = [r.key for r in records]
    expected_labels = sorted({r.label for r in records})
    if use_cache and CACHE.exists():
        data = np.load(CACHE, allow_pickle=True)
        cached_paths = list(data["paths"].astype(str)) if "paths" in data else []
        cached_labels = sorted({str(label) for label in data["y"]}) if "y" in data else []
        if cached_paths == expected_paths and cached_labels == expected_labels:
            print(f"Loaded cached features for {len(data['y'])} clips.\n")
            return data["X"], data["y"], cached_paths
        print("Feature cache is stale for the current dataset; rebuilding.\n")

    extractor = PoseExtractor()
    X, y, paths = [], [], []
    skipped = []
    labels = sorted({r.label for r in records})
    try:
        for label in labels:
            clips = [r for r in records if r.label == label]
            print(f"[{label}] {len(clips)} clips")
            for record in clips:
                name = record.path.name
                try:
                    seq = extractor.extract(str(record.path))
                except Exception as e:  # noqa: BLE001
                    print(f"   [ERR]  {name[:40]:42} extract error: {e}")
                    skipped.append(record.key)
                    continue
                if seq.n_frames < MIN_FRAMES or seq.detection_rate < MIN_DETECTION:
                    print(
                        f"   [skip] {name[:40]:42} "
                        f"(frames={seq.n_frames}, det={seq.detection_rate:.2f})"
                    )
                    skipped.append(record.key)
                    continue
                feats, _ = extract_features(seq)
                X.append(features_to_vector(feats))
                y.append(label)
                paths.append(record.key)
                print(
                    f"   [ok]   {name[:40]:42} "
                    f"frames={seq.n_frames:3d} det={seq.detection_rate:.2f}"
                )
    finally:
        extractor.close()

    X = np.array(X, dtype=np.float32)
    y = np.array(y)
    print(f"\nUsable clips: {len(y)}  |  Skipped: {len(skipped)}")
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, X=X, y=y, paths=np.array(paths))
    return X, y, paths


def print_dataset_summary(records: list[ClipRecord], roots: list[Path]) -> None:
    print("Dataset roots:")
    for root in roots:
        state = "found" if root.exists() else "missing"
        print(f"  - {_display_path(root)} ({state})")

    counts = Counter(r.label for r in records)
    print("\nDiscovered classes:")
    for label, count in sorted(counts.items()):
        print(f"  - {label}: {count} clips")
    print()


def evaluate(name, pipe, X, y):
    """Leave-one-out CV — the honest metric for a small dataset."""
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
    from sklearn.model_selection import LeaveOneOut, cross_val_predict

    pred = cross_val_predict(pipe, X, y, cv=LeaveOneOut())
    acc = accuracy_score(y, pred)
    print(f"\n=== {name} — leave-one-out CV ===")
    print(f"Accuracy: {acc:.3f} ({int(acc*len(y))}/{len(y)})")
    labels_sorted = sorted(set(y))
    print("Confusion matrix (rows=true, cols=pred):")
    print("        " + "  ".join(f"{l[:8]:>8}" for l in labels_sorted))
    cm = confusion_matrix(y, pred, labels=labels_sorted)
    for i, l in enumerate(labels_sorted):
        print(f"{l[:8]:>8}  " + "  ".join(f"{v:>8d}" for v in cm[i]))
    print(classification_report(y, pred, zero_division=0))
    return acc, cm.tolist(), labels_sorted


def parse_args():
    parser = argparse.ArgumentParser(description="Train the cricket-shot classifier.")
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="re-extract pose features instead of using ml-service/artifacts/feature_cache.npz",
    )
    parser.add_argument(
        "--allow-label-drop",
        action="store_true",
        help="allow retraining even if current model labels are missing from the dataset",
    )
    parser.add_argument(
        "--expect-classes",
        type=int,
        default=None,
        help="abort unless exactly this many class folders are discovered",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    records, roots = discover_clips()
    if not records:
        roots_text = ", ".join(_display_path(root) for root in roots) or "<none>"
        raise SystemExit(
            "No training clips found. Put videos under "
            "ml-service/data/<Shot Name>/ or dataset/batting/<shot_slug>/.\n"
            f"Checked: {roots_text}"
        )

    print_dataset_summary(records, roots)

    discovered_labels = sorted({r.label for r in records})
    if args.expect_classes is not None and len(discovered_labels) != args.expect_classes:
        raise SystemExit(
            f"Expected {args.expect_classes} classes, found {len(discovered_labels)}. "
            "Add the missing class folders before retraining."
        )

    current_labels = existing_model_labels()
    dropped_labels = sorted(set(current_labels) - set(discovered_labels))
    if dropped_labels and not args.allow_label_drop:
        missing = ", ".join(dropped_labels)
        raise SystemExit(
            "Refusing to overwrite the current model because these existing labels "
            f"are missing from the dataset: {missing}.\n"
            "Add those class folders/clips, or pass --allow-label-drop if you "
            "intentionally want to remove them."
        )

    import joblib
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    from .features import FEATURE_NAMES

    X, y, paths = build_dataset(records, use_cache=not args.no_cache)
    labels_present = sorted(set(y.tolist()))
    if len(labels_present) < 2:
        print("Need at least two usable classes to train. Aborting.")
        raise SystemExit(1)
    if len(y) < 6:
        print("Not enough usable clips to train. Aborting.")
        raise SystemExit(1)

    class_counts = Counter(y.tolist())
    print("\nUsable clips by class:")
    for label, count in sorted(class_counts.items()):
        print(f"  - {label}: {count}")

    candidates = {
        "LogisticRegression": Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, C=0.5, class_weight="balanced")),
        ]),
        "RandomForest": Pipeline([
            ("scale", StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=300, max_depth=6, min_samples_leaf=2,
                class_weight="balanced", random_state=42,
            )),
        ]),
    }

    results = {}
    for name, pipe in candidates.items():
        acc, cm, labels_sorted = evaluate(name, pipe, X, y)
        results[name] = (acc, cm, labels_sorted, pipe)

    best_name = max(results, key=lambda k: results[k][0])
    best_acc, best_cm, labels_sorted, best_pipe = results[best_name]
    print(f"\n>> Best model: {best_name} (LOO accuracy {best_acc:.3f})")

    # Fit the best pipeline on ALL data for the shipped artifact.
    best_pipe.fit(X, y)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, ARTIFACTS / "model.joblib")

    meta = {
        "model": best_name,
        "labels": labels_present,
        "class_counts": {label: int(class_counts[label]) for label in labels_present},
        "feature_names": FEATURE_NAMES,
        "cv_accuracy": round(best_acc, 4),
        "confusion_matrix": best_cm,
        "confusion_labels": labels_sorted,
        "n_train": int(len(y)),
        "min_frames": MIN_FRAMES,
        "min_detection": MIN_DETECTION,
        "dataset_roots": [_display_path(root) for root in roots if root.exists()],
        "video_extensions": sorted(VIDEO_EXTENSIONS),
    }
    with open(ARTIFACTS / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\nSaved model.joblib + meta.json to {ARTIFACTS}")


if __name__ == "__main__":
    main()
