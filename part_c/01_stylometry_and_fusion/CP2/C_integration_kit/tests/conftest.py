"""共用路徑與 fixture。需要競賽資料或 CP2 輸出的測試，在檔案不存在時自動 skip（例如 D 組的環境）。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

KIT = Path(__file__).resolve().parents[1]
FP = KIT.parent
sys.path.insert(0, str(KIT))
sys.dont_write_bytecode = True

TRAIN_CSV = FP.parent.parent / "name-that-llm" / "train.csv"
CP2_DIR = FP / "C_checkpoint2_feature_engineering"
CP2_FEATS = CP2_DIR / "results" / "document_features_cp2.csv"
CP2_FOLDS = CP2_DIR / "results" / "folds.csv"

needs_train = pytest.mark.skipif(not TRAIN_CSV.exists(), reason="沒有競賽 train.csv")
needs_cp2 = pytest.mark.skipif(not (CP2_FEATS.exists() and CP2_FOLDS.exists()), reason="沒有 CP2 結果檔")


@pytest.fixture(scope="session")
def train_df():
    return pd.read_csv(TRAIN_CSV, dtype=str, keep_default_na=False)


def synthetic_corpus(n_prompts=20, seed=0):
    """人工語料（不是競賽資料）：18 個「模型」各自有固定的標點習慣，每個 prompt 各寫一篇。"""
    from stylo_kit.metrics import MODEL_ORDER
    rng = np.random.default_rng(seed)
    topics = ["rivers", "markets", "proteins", "satellites", "glaciers", "voting", "bridges", "fungi", "tides",
              "algorithms", "museums", "vaccines", "deserts", "orbits", "languages", "forests", "batteries",
              "coral", "printing", "volcanoes", "lenses", "harvests", "migrations", "alloys"]
    rows = []
    for p in range(n_prompts):
        topic = topics[p % len(topics)]
        for m_i, m in enumerate(MODEL_ORDER):
            apos = "’" if m_i % 3 == 0 else "'"
            dash = " — " if m_i % 4 == 0 else ("—" if m_i % 4 == 1 else ", ")
            n_sent = 3 + (m_i % 4) + int(rng.integers(0, 2))
            sents = [f"The study of {topic} isn{apos}t simple{dash}it reveals {rng.integers(2, 9)} patterns"
                     + ("; however, experts disagree" if m_i % 2 else "") + "." for _ in range(n_sent)]
            rows.append({"id": f"s{p:03d}_{m_i:02d}", "prompt_id": f"p{p:03d}", "model": m, "text": " ".join(sents)})
    return pd.DataFrame(rows)
