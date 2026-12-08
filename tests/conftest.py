"""Test-session setup: CPU only, import paths for src/ and v4/."""
import os
import sys
from pathlib import Path

# The tests train tiny CPU models. Hide CUDA devices so the optional torch MLP never
# lands on a GPU (and a stray CatBoost GPU request fails instead of using one).
# "-1" rather than "": an empty value is dropped from the environment on Windows.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "v4"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
