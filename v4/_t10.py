import sys, time
sys.path.insert(0, "v4")
import pandas as pd, numpy as np
import v10, v4lib as L
raw = pd.read_parquet(L.ORIGINAL)
sk = sorted(raw.session_key.unique())[0]
r = raw.loc[raw.session_key.eq(sk)]
t = time.perf_counter(); st = v10.lap_stats(r); print("stats", st.shape, round(time.perf_counter()-t,1), "s")
print(st.describe().T[["count","mean","50%","min","max"]].round(3))
