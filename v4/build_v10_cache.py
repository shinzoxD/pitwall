import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import v10  # noqa: E402
import v4lib as L  # noqa: E402

for path, name in [(L.ORIGINAL, 'original'), (L.EXTERNAL, 'external2026')]:
    f = v10.build_v10(path, name)
    print(name, {c: round(float(f[c].notna().mean()), 3) for c in v10.TEL10_FEATURES}, flush=True)
