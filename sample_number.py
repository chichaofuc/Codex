import numpy as np
import pandas as pd
npy_path='CALCE_Data_charge_start300.npy'
raw = np.load(npy_path, allow_pickle=True)

raw = np.load(npy_path, allow_pickle=True)

rows = []
for rec in raw:
    v = np.asarray(rec[4], dtype=np.float32).reshape(-1)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        continue
    n = int(np.sum((v >= 3.8) & (v <= 4.1)))
    rows.append((str(rec[0]), int(rec[1]), n, float(v[0])))

df = pd.DataFrame(rows, columns=['Battery', 'Cycle', 'n_points', 'start_V'])

# 全部資料
print(df['n_points'].agg(['count', 'mean', 'min', 'median', 'max']))

# 各電池分開
print(df.groupby('Battery')['n_points'].agg(['count', 'mean', 'min', 'median', 'max']))

# 點數最少與最多的幾個 cycle
print(df.nsmallest(10, 'n_points'))
print(df.nlargest(5, 'n_points'))
print(df.groupby('Battery')['n_points'].quantile(0.1))