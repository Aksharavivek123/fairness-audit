"""Usage: python scripts/run_stage.py --config configs/kaggle.yaml --stages data audit baselines ... [--force]"""
import argparse, sys, traceback, json
sys.path.insert(0, "src")
from fairaudit.pipeline.stages import STAGES, load_cfg
from fairaudit.pipeline.stages_v2 import STAGES_V2
STAGES.update(STAGES_V2)
from fairaudit.pipeline.stages_v3 import STAGES_V3
STAGES.update(STAGES_V3)
from fairaudit.pipeline.stages_v4 import STAGES_V4
STAGES.update(STAGES_V4)
from fairaudit.pipeline.stages_v5 import STAGES_V5
STAGES.update(STAGES_V5)
from fairaudit.pipeline.stages_v6 import STAGES_V6
STAGES.update(STAGES_V6)

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/kaggle.yaml")
ap.add_argument("--stages", nargs="+", default=list(STAGES))
ap.add_argument("--force", action="store_true")
ap.add_argument("--keep-going", action="store_true", help="continue after a failed stage (error saved to results/<stage>_error.txt)")
a = ap.parse_args()
cfg = load_cfg(a.config)
for s in a.stages:
    try:
        STAGES[s](cfg, force=a.force)
        from fairaudit.paths import RESULTS_DIR
        (RESULTS_DIR / f"{s}_error.txt").unlink(missing_ok=True)  # drop a stale error from an earlier/resumed run
    except Exception:
        tb = traceback.format_exc()
        print(tb)
        from fairaudit.paths import RESULTS_DIR, ensure
        ensure(RESULTS_DIR)
        (RESULTS_DIR / f"{s}_error.txt").write_text(tb)
        if not a.keep_going:
            raise
