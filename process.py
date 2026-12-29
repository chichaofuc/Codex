"""Charge-curve preprocessing and the tensors used by the three comparisons.

Excel extraction follows the constant-current CALCE pipeline: bands 3.8–3.9 V
and 3.9–4.1 V, voltage and incremental-capacity statistics, db2 wavelet
summaries, and charge/time health indicators. One row per cycle is saved as a
pickle. The experiment itself loads that pickle together with the charge-curve
``.npy`` and cuts each band into length-32 windows with stride 3.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
import warnings

VOLTAGE_BANDS = ((3.8, 3.9), (3.9, 4.1))
WINDOW_LEN = 64
STRIDE = 3

META_COLUMNS = ['BatteryName', 'Cycle', 'Capacity_Ah', 'SoH', 'target']
GLOBAL_FEATURES_TO_EXCLUDE = {'CCCT_s', 'CVCT_s', 'Resistance_Ohm'}
BOUNDARY_FLAGS = ['v38_39_starts_above_lower_bound', 'v39_41_starts_above_lower_bound']

TRAIN_BATTERIES = ('CS2_35', 'CS2_36')
VAL_BATTERY = 'CS2_37'
TEST_BATTERY = 'CS2_38'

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


def _wavelet_stats(values, prefix, wavelet='db2', level=3):
    """Wavelet-transform a band-limited signal and summarize A3/D3/D2/D1."""
    import pywt

    signal = np.asarray(values, dtype=float)
    signal = signal[np.isfinite(signal)]
    coefficient_names = [f'A{level}'] + [f'D{i}' for i in range(level, 0, -1)]
    statistic_names = ('mean', 'std', 'rms', 'energy', 'entropy', 'absmax')
    result = {
        f'{prefix}_{coefficient}_{stat}': np.nan
        for coefficient in coefficient_names for stat in statistic_names
    }
    if not len(signal):
        return result

    wave = pywt.Wavelet(wavelet)
    min_length = 1
    while pywt.dwt_max_level(min_length, wave.dec_len) < level:
        min_length += 1
    if len(signal) < min_length:
        pad_width = min_length - len(signal)
        mode = 'edge' if len(signal) == 1 else 'reflect'
        signal = np.pad(signal, (0, pad_width), mode=mode)
    coeffs = pywt.wavedec(signal, wave, mode='symmetric', level=level)

    for coefficient_name, coefficient in zip(coefficient_names, coeffs):
        c = np.asarray(coefficient, dtype=float)
        energy = float(np.sum(c * c))
        if energy > 0:
            probability = (c * c) / energy
            entropy = float(-np.sum(probability * np.log(probability + 1e-12)))
        else:
            entropy = 0.0
        values_by_stat = {
            'mean': float(np.mean(c)),
            'std': float(np.std(c)),
            'rms': float(np.sqrt(np.mean(c * c))),
            'energy': energy,
            'entropy': entropy,
            'absmax': float(np.max(np.abs(c))),
        }
        result.update({f'{prefix}_{coefficient_name}_{key}': value
                       for key, value in values_by_stat.items()})
    return result


def extract_cycle_features(voltage, current, time_s, rated_capacity=1.1):
    """Build voltage/IC statistics and charge/time health indicators per cycle."""
    voltage = np.asarray(voltage, dtype=float)
    current = np.asarray(current, dtype=float)
    time_s = np.asarray(time_s, dtype=float)
    valid = np.isfinite(voltage) & np.isfinite(current) & np.isfinite(time_s)
    voltage, current, time_s = voltage[valid], current[valid], time_s[valid]
    order = np.argsort(time_s, kind='stable')
    voltage, current, time_s = voltage[order], current[order], time_s[order]
    if len(voltage) > 1:
        keep = np.r_[True, np.diff(time_s) > 0]
        voltage, current, time_s = voltage[keep], current[keep], time_s[keep]
    if len(voltage) < 2:
        return {}

    delta_t = np.diff(time_s)
    q_ah = np.r_[0.0, np.cumsum((current[1:] + current[:-1]) * 0.5 * delta_t / 3600.0)]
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
        features.update(_wavelet_stats(voltage[mask], f'{tag}_voltage_wt'))
        features.update(_wavelet_stats(ic_aligned[mask], f'{tag}_ic_wt'))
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


def read_calce(batteries, data_dir, rated_capacity=1.1, start_point=300):
    """Read CALCE cycles. CC charge builds features; discharge capacity is the target."""
    rows = []
    for battery in batteries:
        paths = [p for p in glob.glob(os.path.join(data_dir, battery, '*.xlsx'))
                 if not os.path.basename(p).startswith('~$')]
        if not paths:
            raise FileNotFoundError(f'No Excel files found for {battery} in {data_dir}')
        ordered = []
        for path in paths:
            date = pd.read_excel(path, sheet_name=1, usecols=['Date_Time']).iloc[0, 0]
            ordered.append((date, path))
        ordered.sort(key=lambda item: item[0])
        cycle_counter = 0
        for file_idx, (_, path) in enumerate(ordered):
            df = pd.read_excel(path, sheet_name=1)
            cycle_ids = sorted(df['Cycle_Index'].dropna().unique())
            # if file_idx > 0 and cycle_ids:
            #     skipped = cycle_ids[0]
            #     cycle_ids = cycle_ids[1:]
            #     print(
            #         f'Skipping first cycle after file switch: {battery} '
            #         f'{os.path.basename(path)} cycle_id={skipped}',
            #         flush=True,
            #     )
            for cycle_id in cycle_ids:
                cycle = df[df['Cycle_Index'] == cycle_id]
                cc = cycle[cycle['Step_Index'] == 2]
                cv = cycle[cycle['Step_Index'] == 4]
                n_points = cc['Voltage(V)'].between(3.8, 4.1).sum()  # 包含兩端
                if n_points < 10:
                    warnings.warn(
                        f'{os.path.basename(path)} cycle {cycle_id}: '
                        f'3.8–4.1 V 只有 {n_points} 點',
                        UserWarning,
                    )
                discharge = cycle[cycle['Step_Index'] == 7]
                if len(cc) < 3 or len(discharge) < 2:
                    continue
                cycle_counter += 1
                if cycle_counter < start_point:
                    continue
                features = extract_cycle_features(
                    cc['Voltage(V)'].to_numpy(float),
                    cc['Current(A)'].to_numpy(float),
                    cc['Test_Time(s)'].to_numpy(float),
                    rated_capacity,
                )
                if not features:
                    continue
                td = discharge['Test_Time(s)'].to_numpy(float)
                idis = discharge['Current(A)'].to_numpy(float)
                capacity_ah = float(-np.trapz(idis, td) / 3600.0)
                row = {
                    'BatteryName': battery,
                    'Cycle': cycle_counter,
                    'Capacity_Ah': capacity_ah,
                    'SoH': capacity_ah / rated_capacity,
                    'target': capacity_ah / rated_capacity,
                    'CVCT_s': float(cv['Test_Time(s)'].max() - cv['Test_Time(s)'].min()) if len(cv) else np.nan,
                    'Resistance_Ohm': float(cycle['Internal_Resistance(Ohm)'].mean()),
                    'CC_Voltage':cc['Voltage(V)']
                }
                row.update(features)
                rows.append(row)
            print(f'Processed {battery}: {os.path.basename(path)}; kept cycles={cycle_counter}', flush=True)
    result = pd.DataFrame(rows)
    if result.empty:
        raise RuntimeError('No usable cycles were extracted from CALCE data.')
    return result


def stat_feature_table(source):
    """Keep the 57 statistical columns used for feature selection.

    Whole-step duration and resistance are dropped. The two band-entry flags
    collapse into one indicator. Wavelet columns stay in the table but are not
    part of the 57-stat selector.
    """
    raw_features = [
        c for c in source.columns
        if c not in META_COLUMNS and pd.api.types.is_numeric_dtype(source[c])
    ]
    wavelet_columns = [c for c in raw_features if '_wt_' in c]
    stat_columns = [c for c in raw_features if '_wt_' not in c]
    if len(wavelet_columns) != 96:
        raise ValueError(f'Expected 96 DWT features; found {len(wavelet_columns)}.')
    if not set(BOUNDARY_FLAGS).issubset(stat_columns):
        raise ValueError('Expected two per-band starts_above_lower_bound indicators.')
    stat_columns = [
        c for c in stat_columns
        if c not in GLOBAL_FEATURES_TO_EXCLUDE and c not in BOUNDARY_FLAGS
    ]
    frame = source[META_COLUMNS + stat_columns + wavelet_columns].copy()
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
    """Align charge-curve windows with the 57 per-cycle statistical features.

    ``.npy`` rows are ``(battery, cycle, _, _, voltage, _)``. Windows are kept
    only for cycles that also exist in the feature pickle. Each window carries
    its band index and a copy of that cycle's 57-stat vector.
    """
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
    meta_rows, windows, band_ids, stats_rows = [], [], [], []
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

        # cycle_has_window = False
        # for band_idx, (low, high) in enumerate(VOLTAGE_BANDS):
        #     seg = voltage[(voltage >= low) & (voltage <= high)]
        #     for w_idx, window in enumerate(extract_band_windows(seg, window_len, stride)):
        #         windows.append(window)
        #         band_ids.append(band_idx)
        #         stats_rows.append(stat_vec)
        #         meta_rows.append((battery, cycle, band_idx, w_idx, soh, target))
        #         cycle_has_window = True
        # if cycle_has_window and key not in seen_cycles:
        #     seen_cycles.add(key)
        #     cycle_rows.append((battery, cycle, soh, target, stat_vec))
        seg = voltage[(voltage >= 3.8) & (voltage <= 4.1)]
        if len(seg) < 30 or key in seen_cycles:
            continue
        seen_cycles.add(key)

        for w_idx, window in enumerate(extract_band_windows(seg, window_len, stride)):
            windows.append(window)  # 一次放一個 32 點視窗
            stats_rows.append(stat_vec)
            meta_rows.append((battery, cycle, 0, w_idx, soh, target))

        cycle_rows.append((battery, cycle, soh, target, stat_vec))  # 每個 cycle 一次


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
    """Rebuild the cycle-level feature pickle from CALCE Excel workbooks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data_dir', default=os.path.join( 'data'))
    parser.add_argument('--batteries', nargs='+', default=['CS2_35', 'CS2_36', 'CS2_37', 'CS2_38'])
    parser.add_argument('--rated_capacity', type=float, default=1.1)
    parser.add_argument('--start_point', type=int, default=300)
    parser.add_argument('--output', default='CALCE_voltage_band_wavelet_features_start300.pkl')
    args = parser.parse_args()
    base = os.path.dirname(os.path.abspath(__file__))
    frame = read_calce(
        args.batteries,
        _resolve(base, args.data_dir),
        args.rated_capacity,
        args.start_point,
    )
    output = _resolve(base, args.output)
    frame.to_pickle(output)
    print(f'Saved {len(frame)} cycles and {frame.shape[1] - 5} input features to {output}')


if __name__ == '__main__':
    main()