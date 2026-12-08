"""讓範例在未安裝套件時也能 import stylo_kit（從 examples/ 直接執行）。"""
import sys
from pathlib import Path

KIT = Path(__file__).resolve().parents[1]
FP = KIT.parent
if str(KIT) not in sys.path:
    sys.path.insert(0, str(KIT))
