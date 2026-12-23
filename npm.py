import numpy as np
npy_path='CALCE_Data_charge_start300.npy'
raw = np.load(npy_path, allow_pickle=True)

print('路徑:', npy_path)
print('型態:', type(raw), 'dtype:', raw.dtype, 'shape:', raw.shape)

if raw.ndim == 0:
    obj = raw.item()
    print('內容型態:', type(obj))
    if isinstance(obj, dict):
        print('keys:', list(obj.keys())[:10])
else:
    for i, rec in enumerate(raw[:3]):
        print(f'--- 第 {i} 筆，型態 {type(rec)}')
        if isinstance(rec, (str, bytes)):
            print(rec[:100])
            continue
        for j, item in enumerate(rec):
            print(j, type(item).__name__, np.shape(item), str(item)[:60])