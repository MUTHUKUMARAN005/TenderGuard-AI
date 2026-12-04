"""Train the tender amendment classifier (Phase 5 CLI).

Run from the project root::

    python scripts/train_model.py

Trains 4 TF-IDF pipelines + keyword baseline on
``data/processed/tender_amendments.csv`` with a grouped tender split,
selects the best model on validation macro F1, evaluates it on the
untouched test set, and saves:

- ``models/best_model.joblib`` — trained pipeline
- ``models/metrics.json`` — actual evaluation results

⚠️ The bundled dataset is synthetic demonstration data; metrics
describe synthetic-data performance only.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.train_model import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
