"""Charge-curve preprocessing for the Oxford Battery Degradation Dataset 1.

Mirrors ``process.py`` (CALCE pipeline): extracts bands 3.8–3.9 V and
3.9–4.1 V, voltage and incremental-capacity statistics, and charge/time
health indicators from the 1-C characterisation cycles in
``Oxford_Battery_Degradation_Dataset_1.mat``. One row per cycle is saved
as a pickle, compatible with ``stat_feature_table`` and ``build_dataset``.
"""
import argparse
import os
import warnings

import numpy as np
import pandas as pd
import scipy.io as sio

VOLTAGE_BANDS = ((3.8, 3.9), (3.9, 4.1))
WINDOW_LEN = 64
STRIDE = 3

META_COLUMNS = ['BatteryName', 'Cycle', 'Capacity_Ah', 'SoH', 'target']
GLOBAL_FEATURES_TO_EXCLUDE = {'CCCT_s', 'CVCT_s', 'Resistance_Ohm'}
BOUNDARY_FLAGS = ['v38_39_starts_above_lower_bound', 'v39_41_starts_above_lower_bound']

TRAIN_BATTERIES = ('Cell1', 'Cell2', 'Cell3', 'Cell4', 'Cell5', 'Cell6')
VAL_BATTERY = 'Cell7'
TEST_BATTERY = 'Cell8'

RATED_CAPACITY = 0.74  # 740 mAh Kokam SLPB533459H4
SEQ_LEN = 32


def resample_segment(voltage, low=3.8, high=4.1, length=SEQ_LEN):
    seg = voltage[(voltage >= low) & (voltage <= high)]
    if len(seg) < 2:
        return None
    old_x = np.linspace(0, 1, len(seg))
    new_x = np.linspace(0, 1, length)
    return np.interp(new_x, old_x, seg).astype(np.float32)


def _first_crossing(x, y, level):
    """Interpolate the first upward crossing; use the first sample if already above."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if not len(x):
        return np.nan
    if x[0] >= level:
        return float(y[0])
    for j in range(1, len(x)):
        x0, x1 = x[j - 1], x[j]
        if x0 < level <= x1:
            if x1 <= x0:
                return float(y[j])
            ratio = (level - x0) / (x1 - x0)
            return float(y[j - 1] + ratio * (y[j] - y[j - 1]))
    return np.nan


def _stats(values, prefix):
    """Stable descriptive statistics for a 1-D signal."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    keys = ('mean', 'std', 'min', 'q25', 'median', 'q75', 'max',
            'range', 'rms', 'slope', 'skew', 'kurtosis', 'entropy')
    result = {f'{prefix}_{key}': np.nan for key in keys}
    if not len(x):
        return result
    mean = float(np.mean(x))
    std = float(np.std(x))
    centered = x - mean
    entropy = 0.0
    bins = 16
    if np.ptp(x) > 0:
        counts, _ = np.histogram(x, bins=bins)
        p = counts[counts > 0] / counts.sum()
        entropy = float(-np.sum(p * np.log(p)) / np.log(bins))
    result.update({
        f'{prefix}_mean': mean,
        f'{prefix}_std': std,
        f'{prefix}_min': float(np.min(x)),
        f'{prefix}_q25': float(np.quantile(x, .25)),
        f'{prefix}_median': float(np.median(x)),
        f'{prefix}_q75': float(np.quantile(x, .75)),
        f'{prefix}_max': float(np.max(x)),
        f'{prefix}_range': float(np.ptp(x)),
        f'{prefix}_rms': float(np.sqrt(np.mean(x * x))),
        f'{prefix}_slope': float(np.polyfit(np.arange(len(x)), x, 1)[0]) if len(x) > 1 else 0.0,
        f'{prefix}_skew': float(np.mean(centered ** 3) / (std ** 3 + 1e-12)),
        f'{prefix}_kurtosis': float(np.mean(centered ** 4) / (std ** 4 + 1e-12) - 3.0),
        f'{prefix}_entropy': entropy,
    })
    return result


def extract_cycle_features(voltage, charge_ah, time_s, rated_capacity=RATED_CAPACITY):
    """Build voltage/IC statistics and charge/time health indicators per cycle."""
    voltage = np.asarray(voltage, dtype=float)
    charge_ah = np.asarray(charge_ah, dtype=float)
    time_s = np.asarray(time_s, dtype=float)
    valid = np.isfinite(voltage) & np.isfinite(charge_ah) & np.isfinite(time_s)
    voltage, charge_ah, time_s = voltage[valid], charge_ah[valid], time_s[valid]
    order = np.argsort(time_s, kind='stable')
    voltage, charge_ah, time_s = voltage[order], charge_ah[order], time_s[order]
    if len(voltage) > 1:
        keep = np.r_[True, np.diff(time_s) > 0]
        voltage, charge_ah, time_s = voltage[keep], charge_ah[keep], time_s[keep]
    if len(voltage) < 2:
        return {}

    q_ah = charge_ah - charge_ah[0]
    dv = np.diff(voltage)
    dq = np.diff(q_ah)
    ic = np.full(len(dv), np.nan, dtype=float)
    usable = dv > 1e-5
    ic[usable] = dq[usable] / dv[usable]
    ic_aligned = np.r_[np.nan, ic]

    features = {}
    for low, high in VOLTAGE_BANDS:
        tag = f'v{str(low).replace(".", "")}_{str(high).replace(".", "")}'
        mask = (voltage >= low) & (voltage <= high)
        features.update(_stats(voltage[mask], f'{tag}_voltage'))
        features.update(_stats(ic_aligned[mask], f'{tag}_ic'))
        q_low = _first_crossing(voltage, q_ah, low)
        q_high = _first_crossing(voltage, q_ah, high)
        t_low = _first_crossing(voltage, time_s, low)
        t_high = _first_crossing(voltage, time_s, high)
        charge = q_high - q_low if np.isfinite(q_low + q_high) else np.nan
        duration = t_high - t_low if np.isfinite(t_low + t_high) else np.nan
        features[f'{tag}_charge_Ah'] = float(charge) if np.isfinite(charge) else np.nan
        features[f'{tag}_charge_fraction_rated'] = (
            float(charge / rated_capacity) if np.isfinite(charge) and rated_capacity else np.nan
        )
        features[f'{tag}_time_s'] = float(duration) if np.isfinite(duration) else np.nan
        features[f'{tag}_mean_current_A'] = (
            float(charge * 3600.0 / duration)
            if np.isfinite(charge) and np.isfinite(duration) and duration > 0
            else np.nan
        )
        features[f'{tag}_starts_above_lower_bound'] = float(voltage[0] >= low)
    features['CCCT_s'] = float(time_s[-1] - time_s[0])
    return features


def _matlab_datenum_to_seconds(t):
    """Convert MATLAB datenum (days) to elapsed seconds from the first sample."""
    t = np.asarray(t, dtype=float).reshape(-1)
    if not len(t):
        return t
    return (t - t[0]) * 86400.0


def read_oxford(
    batteries,
    mat_path,
    rated_capacity=RATED_CAPACITY,
    charge_key='C1ch',
    discharge_key='C1dc',
    start_cycle=0,
):
    """Read Oxford characterisation cycles. 1-C charge builds features; 1-C discharge capacity is the target."""
    if not os.path.exists(mat_path):
        raise FileNotFoundError(f'Oxford dataset file not found: {mat_path}')

    mat = sio.loadmat(mat_path, struct_as_record=False, squeeze_me=True)
    rows = []

    for battery in batteries:
        if battery not in mat:
            raise KeyError(f'Battery {battery} not found in {mat_path}')
        cell_struct = mat[battery]
        cycle_names = sorted(
            cell_struct._fieldnames,
            key=lambda name: int(name[3:]) if name.startswith('cyc') and name[3:].isdigit() else -1,
        )
        kept = 0
        for cyc_name in cycle_names:
            cycle_num = int(cyc_name[3:]) if cyc_name.startswith('cyc') and cyc_name[3:].isdigit() else -1
            if cycle_num < start_cycle:
                continue
            cyc_struct = getattr(cell_struct, cyc_name)
            if not hasattr(cyc_struct, charge_key) or not hasattr(cyc_struct, discharge_key):
                continue

            ch = getattr(cyc_struct, charge_key)
            dc = getattr(cyc_struct, discharge_key)

            v_ch = np.asarray(ch.v, dtype=float).reshape(-1)[::5]
            q_ch_ah = np.asarray(ch.q, dtype=float).reshape(-1)[::5] / 1000.0  # mAh -> Ah
            t_ch_s = _matlab_datenum_to_seconds(ch.t)[::5]

            q_dc_ah = np.asarray(dc.q, dtype=float).reshape(-1) / 1000.0  # mAh -> Ah
            if len(v_ch) < 3 or len(q_dc_ah) < 2:
                continue

            n_points = int(np.sum((v_ch >= 3.8) & (v_ch <= 4.1)))
            if n_points < 10:
                warnings.warn(
                    f'{battery} {cyc_name}: 3.8–4.1 V 只有 {n_points} 點',
                    UserWarning,
                )

            features = extract_cycle_features(v_ch, q_ch_ah, t_ch_s, rated_capacity)
            if not features:
                continue

            capacity_ah = float(np.nanmax(np.abs(q_dc_ah)))
            row = {
                'BatteryName': battery,
                'Cycle': cycle_num,
                'Capacity_Ah': capacity_ah,
                'SoH': capacity_ah / rated_capacity,
                'target': capacity_ah / rated_capacity,
                'CVCT_s': np.nan,
                'Resistance_Ohm': np.nan,
                'CC_Voltage': pd.Series(v_ch),
            }
            row.update(features)
            rows.append(row)
            kept += 1
        print(f'Processed {battery}: kept cycles={kept}', flush=True)

    result = pd.DataFrame(rows)
    if result.empty:
        raise RuntimeError('No usable cycles were extracted from Oxford data.')
    return result


def stat_feature_table(source):
    """Keep the 61 statistical columns used for feature selection.

    Whole-step duration and resistance are dropped. The two band-entry flags
    collapse into one indicator.
    """
    stat_columns = [
        c for c in source.columns
        if c not in META_COLUMNS and pd.api.types.is_numeric_dtype(source[c])
    ]
    if not set(BOUNDARY_FLAGS).issubset(stat_columns):
        raise ValueError('Expected two per-band starts_above_lower_bound indicators.')
    stat_columns = [
        c for c in stat_columns
        if c not in GLOBAL_FEATURES_TO_EXCLUDE and c not in BOUNDARY_FLAGS
    ]
    frame = source[META_COLUMNS + stat_columns].copy()
    frame['starts_above_any_band_lower_bound'] = (
        source[BOUNDARY_FLAGS].fillna(0).astype(float).max(axis=1).to_numpy()
    )
    stat_columns.append('starts_above_any_band_lower_bound')
    if len(stat_columns) != 61:
        raise ValueError(f'Expected 61 statistical features; found {len(stat_columns)}.')
    return frame, stat_columns


def extract_band_windows(segment, window_len=WINDOW_LEN, stride=STRIDE):
    """Cut one voltage band into fixed windows. Short bands are edge-padded."""
    seg = np.asarray(segment, dtype=np.float32).reshape(-1)
    seg = seg[np.isfinite(seg)]
    if len(seg) < 2:
        return []
    if len(seg) < window_len:
        return [np.pad(seg, (0, window_len - len(seg)), mode='edge').astype(np.float32)]
    windows = [
        seg[start:start + window_len].astype(np.float32)
        for start in range(0, len(seg) - window_len + 1, stride)
    ]
    last_start = len(seg) - window_len
    if (last_start % stride) != 0:
        windows.append(seg[last_start:].astype(np.float32))
    return windows


def build_dataset(feature_pkl, window_len=WINDOW_LEN, stride=STRIDE):
    """Align charge-curve windows with the per-cycle statistical features."""
    source = pd.read_pickle(feature_pkl)
    feat_frame, stat_cols = stat_feature_table(source)
    feat_lookup = feat_frame.set_index(['BatteryName', 'Cycle'])
    stat_values_map = {}
    for key, row in feat_lookup.iterrows():
        stat_values_map[(str(key[0]), int(key[1]))] = (
            row[stat_cols].replace([np.inf, -np.inf], np.nan).to_numpy(np.float32),
            float(row['SoH']),
            float(row['target']),
        )

    raw = [
        (battery, cycle, None, None, voltage, None)
        for battery, cycle, voltage in zip(
            source['BatteryName'], source['Cycle'], source['CC_Voltage']
        )
    ]
    meta_rows, windows, stats_rows = [], [], []
    cycle_rows = []
    seen_cycles = set()
    for rec in raw:
        battery, cycle = str(rec[0]), int(rec[1])
        key = (battery, cycle)
        if key not in stat_values_map:
            continue
        stat_vec, soh, target = stat_values_map[key]
        voltage = np.asarray(rec[4], dtype=np.float32).reshape(-1)
        voltage = voltage[np.isfinite(voltage)]

        seg = voltage[(voltage >= 3.8) & (voltage <= 4.1)]
        if len(seg) < 30 or key in seen_cycles:
            continue
        seen_cycles.add(key)

        for w_idx, window in enumerate(extract_band_windows(seg, window_len, stride)):
            windows.append(window)
            stats_rows.append(stat_vec)
            meta_rows.append((battery, cycle, 0, w_idx, soh, target))

        cycle_rows.append((battery, cycle, soh, target, stat_vec))

    meta = pd.DataFrame(
        meta_rows,
        columns=['BatteryName', 'Cycle', 'BandIdx', 'WindowIdx', 'SoH', 'target'],
    )
    voltage = np.asarray(windows, dtype=np.float32)
    band = np.zeros((len(windows), 0), dtype=np.float32)
    window_stats = np.asarray(stats_rows, dtype=np.float32)
    cycles = pd.DataFrame(
        [(r[0], r[1], r[2], r[3]) for r in cycle_rows],
        columns=['BatteryName', 'Cycle', 'SoH', 'target'],
    )
    cycle_stats = np.asarray([r[4] for r in cycle_rows], dtype=np.float32)
    return {
        'meta': meta,
        'voltage': voltage,
        'band': band,
        'window_stats': window_stats,
        'cycles': cycles,
        'cycle_stats': cycle_stats,
        'stat_columns': stat_cols,
    }


def battery_masks(names, train=TRAIN_BATTERIES, val=VAL_BATTERY, test=TEST_BATTERY):
    names = np.asarray(names).astype(str)
    return np.isin(names, list(train)), names == val, names == test


def _resolve(base, path):
    return path if os.path.isabs(path) else os.path.join(base, path)


def main():
    """Rebuild the cycle-level feature pickle from the Oxford .mat dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--mat_path',
        default=os.path.join('data', 'Oxford', 'Oxford_Battery_Degradation_Dataset_1.mat'),
    )
    parser.add_argument(
        '--batteries',
        nargs='+',
        default=['Cell1', 'Cell2', 'Cell3', 'Cell4', 'Cell5', 'Cell6', 'Cell7', 'Cell8'],
    )
    parser.add_argument('--rated_capacity', type=float, default=RATED_CAPACITY)
    parser.add_argument('--charge_key', default='C1ch')
    parser.add_argument('--discharge_key', default='C1dc')
    parser.add_argument('--start_cycle', type=int, default=0)
    parser.add_argument('--output', default='Oxford_voltage_band_wavelet_features.pkl')
    args = parser.parse_args()
    base = os.path.dirname(os.path.abspath(__file__))
    frame = read_oxford(
        args.batteries,
        _resolve(base, args.mat_path),
        args.rated_capacity,
        args.charge_key,
        args.discharge_key,
        args.start_cycle,
    )
    output = _resolve(base, args.output)
    frame.to_pickle(output)
    print(f'Saved {len(frame)} cycles and {frame.shape[1] - 5} input features to {output}')


if __name__ == '__main__':
    main()
