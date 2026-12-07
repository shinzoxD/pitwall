"""SECONDARY late-2026 scoring with the VSC-wording shim (parser_shim.py). The official, registered scores
(late2026/, late2026_taskb/, V3 parser) are not touched; this writes to v4/vscfix_scores/<late2026|
late2026_taskb>/<recipe>/<race>.json with the same once-only rule.

Same frozen recipe, same code path (score_late2026.py or score_late2026_taskb.py); only the data differ:
training and test races normalised with the shim (2026 'VSC ENDING' ends the VSC) and race-control features
from shim-fixed messages. Reason: with the V3 parser a 2026 race is scored only up to its first VSC.

    python v4/score_late2026_vscfix.py v4/frozen_recipe_v9e3.json
    python v4/score_late2026_vscfix.py v4/frozen_recipe_v10c_b.json --taskb
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v4lib as L  # noqa: E402
import vscfix_data as F  # noqa: E402

taskb_mode = "--taskb" in sys.argv
F.patch_modules()
L.EXTERNAL = F.EXTERNAL_FIXED
if taskb_mode:
    import score_late2026_taskb as S
else:
    import score_late2026 as S
S.LATE = F.late_fixed()
S.HERE = HERE / "vscfix_scores"
S.main(sys.argv[1])
