"""Three SOH comparisons on the Oxford Battery Degradation Dataset 1 split.

Train Cell1–Cell6, validate on Cell7, test on Cell8.

1. Voltage windows from 3.8–4.1 V (length 64, stride 3).
2. The 61 statistical features, with and without optimizer selection, fed to a
   1D CNN.
3. Dual branch: the same voltage windows plus the statistical CNN.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch import nn

from algorithm import select_features
from model import DualCNNSoHNet
from process_oxford import (
    TEST_BATTERY,
    TRAIN_BATTERIES,
    VAL_BATTERY,
    WINDOW_LEN,
    STRIDE,
    battery_masks,
    build_dataset,
)
cat_bool=True

def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def regression_metrics(y_true, y_pred):
    return (
        float(np.sqrt(mean_squared_error(y_true, y_pred))),
        float(mean_absolute_error(y_true, y_pred)),
        float(r2_score(y_true, y_pred)),
    )


def cycle_aggregate(meta_subset, preds):
    frame = meta_subset[['BatteryName', 'Cycle', 'SoH', 'target']].copy()
    frame['Predicted_SoH'] = preds
    grouped = frame.groupby(['BatteryName', 'Cycle'], as_index=False).agg(
        SoH=('SoH', 'first'),
        target=('target', 'first'),
        Predicted_SoH=('Predicted_SoH', 'mean'),
        WindowCount=('Predicted_SoH', 'count'),
    )
    grouped['AbsoluteError'] = np.abs(grouped['target'] - grouped['Predicted_SoH'])
    return grouped


def make_val_aggregator(meta_va):
    keys = list(zip(meta_va['BatteryName'], meta_va['Cycle']))
    codes, uniques = pd.factorize(keys, sort=False)
    n_groups = len(uniques)
    counts = np.bincount(codes, minlength=n_groups).astype(np.float64)
    targets = np.bincount(
        codes, weights=meta_va['target'].to_numpy(np.float64), minlength=n_groups,
    ) / counts
    return codes, counts, targets, n_groups


def fast_cycle_rmse(preds, codes, counts, targets, n_groups):
    pred_mean = np.bincount(codes, weights=preds, minlength=n_groups) / counts
    return float(np.sqrt(np.mean((targets - pred_mean) ** 2)))


def _best_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def train_stats_cnn(s_tr, y_tr, s_va, y_va, s_te, seed, device,
                    epochs=60, patience=12, batch_size=256, lr=1e-3):
    set_seed(seed)
    model = DualCNNSoHNet('stats_only').to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    xs = torch.from_numpy(s_tr).to(device)
    yt = torch.from_numpy(y_tr[:, None]).to(device)
    xva = torch.from_numpy(s_va).to(device)
    xte = torch.from_numpy(s_te).to(device)
    dummy_v = torch.empty((1, 1, 1), device=device)
    dummy_b = torch.empty((1, 2), device=device)
    n = len(y_tr)
    best_val, best_ep, best_state, stale = float('inf'), 0, None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, device=device)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(dummy_v, dummy_b, xs[idx]), yt[idx])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_pred = model(dummy_v, dummy_b, xva).cpu().numpy().ravel()
        val_rmse = float(np.sqrt(mean_squared_error(y_va, val_pred)))
        if val_rmse < best_val:
            best_val, best_ep, stale = val_rmse, epoch, 0
            best_state = _best_state(model)
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_pred = model(dummy_v, dummy_b, xte).cpu().numpy().ravel()
    return model, test_pred, best_val, best_ep


def train_window_cnn(mode, v_tr, b_tr, s_tr, y_tr, v_va, b_va, s_va, val_agg,
                     v_te, b_te, s_te, seed, device,
                     epochs=40, patience=8, batch_size=512, lr=1e-3):
    set_seed(seed)
    model = DualCNNSoHNet(mode).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    tensors = [
        torch.from_numpy(array).to(device)
        for array in (v_tr, b_tr, s_tr, v_va, b_va, s_va, v_te, b_te, s_te)
    ]
    vt, bt, st, vva, bva, sva, vte, bte, ste = tensors
    yt = torch.from_numpy(y_tr[:, None]).to(device)
    codes, counts, targets, n_groups = val_agg
    n = len(y_tr)
    best_val, best_ep, best_state, stale = float('inf'), 0, None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, device=device)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(vt[idx], bt[idx], st[idx]), yt[idx])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_pred = model(vva, bva, sva).cpu().numpy().ravel()
        val_rmse = fast_cycle_rmse(val_pred, codes, counts, targets, n_groups)
        if val_rmse < best_val:
            best_val, best_ep, stale = val_rmse, epoch, 0
            best_state = _best_state(model)
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_pred = model(vte, bte, ste).cpu().numpy().ravel()
    return model, test_pred, best_val, best_ep


def extract_window_features(model, v, b, s, device, batch_size=1024):
    model.eval()
    feats = []
    n = len(v)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            vb = torch.from_numpy(v[start:end]).to(device)
            bb = torch.from_numpy(b[start:end]).to(device)
            sb = torch.from_numpy(s[start:end]).to(device)
            feats.append(model.extract_features(vb, bb, sb).cpu().numpy())
    return np.vstack(feats)


def train_catboost_head(f_tr, y_tr, f_va, y_va, f_te, seed, val_agg=None):
    cb = CatBoostRegressor(
        iterations=1000,
        learning_rate=0.05,
        depth=6,
        loss_function='RMSE',
        random_seed=seed,
        early_stopping_rounds=50,
        allow_writing_files=False,
        verbose=False,
    )
    cb.fit(f_tr, y_tr, eval_set=(f_va, y_va), use_best_model=True)
    val_pred = cb.predict(f_va).ravel()
    if val_agg is None:
        val_rmse = float(np.sqrt(mean_squared_error(y_va, val_pred)))
    else:
        codes, counts, targets, n_groups = val_agg
        val_rmse = fast_cycle_rmse(val_pred, codes, counts, targets, n_groups)
    test_pred = cb.predict(f_te).ravel()
    best_iter = cb.get_best_iteration()
    return test_pred, val_rmse, int(best_iter) if best_iter is not None else 0


def extract_stats_features(model, s, device, batch_size=1024):
    model.eval()
    feats = []
    n = len(s)
    dummy_v = torch.empty((1, 1, 1), device=device)
    dummy_b = torch.empty((1, 2), device=device)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            sb = torch.from_numpy(s[start:end]).to(device)
            feats.append(model.extract_features(dummy_v, dummy_b, sb).cpu().numpy())
    return np.vstack(feats)


def _record(method, mode, optimizer, run, seed, selected, names, val_rmse, y_true, y_pred,
            best_ep, optimizer_seconds, total_seconds):
    rmse, mae, r2 = regression_metrics(y_true, y_pred)
    return {
        'test_battery': TEST_BATTERY,
        'train_batteries': ','.join(TRAIN_BATTERIES),
        'val_battery': VAL_BATTERY,
        'method': method,
        'mode': mode,
        'optimizer': optimizer,
        'run': run,
        'seed': seed,
        'selected_features': int(len(selected)),
        'best_epoch': best_ep,
        'val_cycle_rmse_pct': round(val_rmse * 100, 3),
        'test_cycle_rmse_pct': round(rmse * 100, 3),
        'test_cycle_mae_pp': round(mae * 100, 3),
        'test_cycle_r2': round(r2, 4),
        'optimizer_seconds': round(optimizer_seconds, 2),
        'total_seconds': round(total_seconds, 2),
        'selected_feature_names': '|'.join(names),
    }


def _scale_train(train, *others):
    mean = train.mean(axis=0, keepdims=True)
    std = train.std(axis=0, keepdims=True)
    std[std < 1e-8] = 1.0
    scaled = [((array - mean) / std).astype(np.float32) for array in (train, *others)]
    return scaled


def _impute(train, *others):
    median = np.nanmedian(train, axis=0)
    median = np.where(np.isfinite(median), median, 0.0).astype(np.float32)

    def fill(array):
        return np.where(np.isfinite(array), array, median).astype(np.float32)

    return [fill(array) for array in (train, *others)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--feature-pkl', default='Oxford_voltage_band_wavelet_features.pkl')
    parser.add_argument('--window-len', type=int, default=WINDOW_LEN)
    parser.add_argument('--stride', type=int, default=STRIDE)
    parser.add_argument('--optimizer', default='SMA', help='Feature selector for comparisons 2 and 3.')
    parser.add_argument('--runs', type=int, default=5)
    parser.add_argument('--population', type=int, default=10)
    parser.add_argument('--iterations', type=int, default=30)
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--patience', type=int, default=8)
    parser.add_argument('--stats-epochs', type=int, default=60)
    parser.add_argument('--stats-patience', type=int, default=12)
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--output-dir', default='results_oxford')
    args = parser.parse_args()

    root = os.path.dirname(os.path.abspath(__file__))

    def resolve(path):
        return path if os.path.isabs(path) else os.path.join(root, path)

    out_dir = resolve(args.output_dir)
    os.makedirs(out_dir, exist_ok=True)
    data = build_dataset(
        resolve(args.feature_pkl),
        window_len=args.window_len,
        stride=args.stride,
    )
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    stat_cols = data['stat_columns']
    n_stats = len(stat_cols)
    print(
        f'Device: {device} | windows={len(data["meta"])} | cycles={len(data["cycles"])} | '
        f'stats={n_stats} | train={list(TRAIN_BATTERIES)} val={VAL_BATTERY} test={TEST_BATTERY}',
        flush=True,
    )

    meta = data['meta']
    win_tr, win_va, win_te = battery_masks(meta['BatteryName'])
    cyc_tr, cyc_va, cyc_te = battery_masks(data['cycles']['BatteryName'])
    for name, mask in (('train', win_tr), ('val', win_va), ('test', win_te)):
        if not mask.any():
            raise RuntimeError(f'No voltage windows for the {name} batteries.')

    v_tr, v_va, v_te = _scale_train(
        data['voltage'][win_tr], data['voltage'][win_va], data['voltage'][win_te],
    )
    v_tr = v_tr[:, None, :]
    v_va = v_va[:, None, :]
    v_te = v_te[:, None, :]
    b_tr, b_va, b_te = data['band'][win_tr], data['band'][win_va], data['band'][win_te]
    yw_tr = meta.loc[win_tr, 'target'].to_numpy(np.float32)
    yw_va = meta.loc[win_va, 'target'].to_numpy(np.float32)
    meta_va = meta.loc[win_va].reset_index(drop=True)
    meta_te = meta.loc[win_te].reset_index(drop=True)
    val_agg = make_val_aggregator(meta_va)

    raw_tr, raw_va, raw_te = _impute(
        data['cycle_stats'][cyc_tr], data['cycle_stats'][cyc_va], data['cycle_stats'][cyc_te],
    )
    ws_tr, ws_va, ws_te = _impute(
        data['window_stats'][win_tr], data['window_stats'][win_va], data['window_stats'][win_te],
    )
    cs_tr, cs_va, cs_te = _scale_train(raw_tr, raw_va, raw_te)
    s_mean = raw_tr.mean(axis=0, keepdims=True)
    s_std = raw_tr.std(axis=0, keepdims=True)
    s_std[s_std < 1e-8] = 1.0
    ws_tr = ((ws_tr - s_mean) / s_std).astype(np.float32)
    ws_va = ((ws_va - s_mean) / s_std).astype(np.float32)
    ws_te = ((ws_te - s_mean) / s_std).astype(np.float32)

    yc_tr = data['cycles'].loc[cyc_tr, 'target'].to_numpy(np.float32)
    yc_va = data['cycles'].loc[cyc_va, 'target'].to_numpy(np.float32)
    yc_te = data['cycles'].loc[cyc_te, 'target'].to_numpy(np.float32)

    dummy_s_tr = np.zeros((len(v_tr), 1, 1), dtype=np.float32)
    dummy_s_va = np.zeros((len(v_va), 1, 1), dtype=np.float32)
    dummy_s_te = np.zeros((len(v_te), 1, 1), dtype=np.float32)
    records = []
    partial_path = os.path.join(out_dir, 'comparison_runs_partial.csv')

    for run in range(1, args.runs + 1):
        seed = 41 + run
        print(f'\n=== run {run}/{args.runs} seed={seed} ===', flush=True)

        started = time.perf_counter()
        model_w, pred_w, val_rmse, best_ep = train_window_cnn(
            'voltage_only', v_tr, b_tr, dummy_s_tr, yw_tr,
            v_va, b_va, dummy_s_va, val_agg,
            v_te, b_te, dummy_s_te,
            seed, device, epochs=args.epochs, patience=args.patience, batch_size=args.batch_size,
        )
        ffn_seconds = time.perf_counter() - started
        agg = cycle_aggregate(meta_te, pred_w)
        rec = _record(
            'Voltage_CNN_FFN', 'voltage_only', 'None', run, seed,
            [], [], val_rmse, agg['target'].to_numpy(), agg['Predicted_SoH'].to_numpy(),
            best_ep, 0.0, ffn_seconds,
        )
        records.append(rec)
        print(
            f'  CNN + FFN:      RMSE={rec["test_cycle_rmse_pct"]:.2f}% '
            f'MAE={rec["test_cycle_mae_pp"]:.2f}pp R2={rec["test_cycle_r2"]:.4f}',
            flush=True,
        )
#---------------------------------------------------------------------
        if cat_bool:
            cb_started = time.perf_counter()
            f_tr = extract_window_features(model_w, v_tr, b_tr, dummy_s_tr, device)
            f_va = extract_window_features(model_w, v_va, b_va, dummy_s_va, device)
            f_te = extract_window_features(model_w, v_te, b_te, dummy_s_te, device)
            pred_cb, val_cb, best_cb = train_catboost_head(
                f_tr, yw_tr, f_va, yw_va, f_te, seed, val_agg,
            )
            agg_cb = cycle_aggregate(meta_te, pred_cb)
            rec_cb = _record(
                'Voltage_CNN_CatBoost', 'voltage_only', 'None', run, seed,
                [], [], val_cb, agg_cb['target'].to_numpy(), agg_cb['Predicted_SoH'].to_numpy(),
                best_cb, 0.0, ffn_seconds + (time.perf_counter() - cb_started),
            )
            records.append(rec_cb)
            print(
                f'  CNN + CatBoost: RMSE={rec_cb["test_cycle_rmse_pct"]:.2f}% '
                f'MAE={rec_cb["test_cycle_mae_pp"]:.2f}pp R2={rec_cb["test_cycle_r2"]:.4f}',
                flush=True,
            )

        pd.DataFrame(records).to_csv(partial_path, index=False)

        # ---------------------------------------------------------------------
        for opt_name in ( None,args.optimizer):
            opt_started = time.perf_counter()
            if opt_name is None:

                selected = np.arange(n_stats)
                opt_seconds = 0.0
                opt_label = 'None'
            else:
                selected = select_features(
                    opt_name, raw_tr, yc_tr, seed,
                    population=args.population, iterations=args.iterations,
                    validation_x=raw_va, validation_y=yc_va,
                )
                opt_seconds = time.perf_counter() - opt_started
                opt_label = opt_name
            names = [stat_cols[int(i)] for i in selected]

            stats_started = time.perf_counter()
            s_tr_sel = cs_tr[:, selected][:, None, :]
            s_va_sel = cs_va[:, selected][:, None, :]
            s_te_sel = cs_te[:, selected][:, None, :]
            model_s, pred_c, val_c, best_c = train_stats_cnn(
                s_tr_sel, yc_tr,
                s_va_sel, yc_va,
                s_te_sel,
                seed, device, epochs=args.stats_epochs, patience=args.stats_patience, batch_size=256,
            )
            stats_ffn_sec = time.perf_counter() - stats_started
            stats_base = f'Stats{n_stats}_CNN' if opt_name is None else f'{opt_name}+Stats{n_stats}_CNN'
            rec_s = _record(
                f'{stats_base}_FFN', 'stats_only', opt_label, run, seed, selected, names,
                val_c, yc_te, pred_c, best_c, opt_seconds,
                opt_seconds + stats_ffn_sec,
            )
            records.append(rec_s)
            if cat_bool:

                stats_cb_started = time.perf_counter()
                sf_tr = extract_stats_features(model_s, s_tr_sel, device)
                sf_va = extract_stats_features(model_s, s_va_sel, device)
                sf_te = extract_stats_features(model_s, s_te_sel, device)
                pred_scb, val_scb, best_scb = train_catboost_head(
                    sf_tr, yc_tr, sf_va, yc_va, sf_te, seed, val_agg=None,
                )
                rec_scb = _record(
                    f'{stats_base}_CatBoost', 'stats_only', opt_label, run, seed, selected, names,
                    val_scb, yc_te, pred_scb, best_scb, opt_seconds,
                    opt_seconds + stats_ffn_sec + (time.perf_counter() - stats_cb_started),
                )
                records.append(rec_scb)

            dual_started = time.perf_counter()
            ws_tr_sel = ws_tr[:, selected][:, None, :]
            ws_va_sel = ws_va[:, selected][:, None, :]
            ws_te_sel = ws_te[:, selected][:, None, :]
            model_d, pred_d, val_d, best_d = train_window_cnn(
                'combined', v_tr, b_tr, ws_tr_sel, yw_tr,
                v_va, b_va, ws_va_sel, val_agg,
                v_te, b_te, ws_te_sel,
                seed, device, epochs=args.epochs, patience=args.patience, batch_size=args.batch_size,
            )
            dual_ffn_sec = time.perf_counter() - dual_started
            agg_d = cycle_aggregate(meta_te, pred_d)
            dual_base = 'Combined_DualCNN' if opt_name is None else f'{opt_name}+Combined_DualCNN'
            rec_d = _record(
                f'{dual_base}_FFN', 'combined', opt_label, run, seed, selected, names,
                val_d, agg_d['target'].to_numpy(), agg_d['Predicted_SoH'].to_numpy(),
                best_d, opt_seconds, opt_seconds + dual_ffn_sec,
            )
            records.append(rec_d)
            if cat_bool:
                dual_cb_started = time.perf_counter()
                df_tr = extract_window_features(model_d, v_tr, b_tr, ws_tr_sel, device)
                df_va = extract_window_features(model_d, v_va, b_va, ws_va_sel, device)
                df_te = extract_window_features(model_d, v_te, b_te, ws_te_sel, device)
                pred_dcb, val_dcb, best_dcb = train_catboost_head(
                    df_tr, yw_tr, df_va, yw_va, df_te, seed, val_agg=val_agg,
                )
                agg_dcb = cycle_aggregate(meta_te, pred_dcb)
                rec_dcb = _record(
                    f'{dual_base}_CatBoost', 'combined', opt_label, run, seed, selected, names,
                    val_dcb, agg_dcb['target'].to_numpy(), agg_dcb['Predicted_SoH'].to_numpy(),
                    best_dcb, opt_seconds, opt_seconds + dual_ffn_sec + (time.perf_counter() - dual_cb_started),
                )
                records.append(rec_dcb)
                save_dir = os.path.join(out_dir, TEST_BATTERY, dual_base.replace('+', '_'), f'run{run}')
                os.makedirs(save_dir, exist_ok=True)
                agg_d.to_csv(os.path.join(save_dir, 'predictions_cycle_ffn.csv'), index=False)
                agg_dcb.to_csv(os.path.join(save_dir, 'predictions_cycle_catboost.csv'), index=False)
                print(
                    f'  opt={opt_label:4s} sel={len(selected):2d}/{n_stats} | '
                    f'StatsFFN={rec_s["test_cycle_rmse_pct"]:.2f}% StatsCB={rec_scb["test_cycle_rmse_pct"]:.2f}% | '
                    f'DualFFN={rec_d["test_cycle_rmse_pct"]:.2f}% DualCB={rec_dcb["test_cycle_rmse_pct"]:.2f}%',
                    flush=True,
                )
            if not cat_bool:
                print(
                    f'  opt={opt_label:4s} sel={len(selected):2d}/{n_stats} | '
                    f'StatsFFN={rec_s["test_cycle_rmse_pct"]:.2f}%  | '
                    f'DualFFN={rec_d["test_cycle_rmse_pct"]:.2f}% ',
                    flush=True,
                )

            pd.DataFrame(records).to_csv(partial_path, index=False)

    detail = pd.DataFrame(records)
    detail.to_csv(os.path.join(out_dir, 'comparison_runs.csv'), index=False)
    summary = (
        detail.groupby('method', sort=False)[
            ['val_cycle_rmse_pct', 'test_cycle_rmse_pct', 'test_cycle_mae_pp', 'test_cycle_r2',
             'selected_features', 'total_seconds']
        ]
        .agg(['mean', 'std'])
        .round(3)
    )
    summary.to_csv(os.path.join(out_dir, 'summary_by_method.csv'))
    print(f'\n=== {TEST_BATTERY} test summary ===')
    print(summary.to_string())
    print(f'\nSaved outputs under {out_dir}', flush=True)


if __name__ == '__main__':
    main()
