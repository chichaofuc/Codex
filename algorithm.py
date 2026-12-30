"""Binary feature selection over the statistical SOH features.

Each searcher keeps a continuous population in ``[0, 1]``. A coordinate at or
above 0.5 is included. Fitness is LightGBM validation RMSE plus
``0.00002`` times the number of selected features.
"""
import numpy as np
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler


OPTIMIZERS = ('HHO', 'SMA', 'MPA', 'ChOA', 'AO')


def select_features(name, x, y, seed, population=10, iterations=30,
                    validation_size=0.2, return_history=False,
                    validation_x=None, validation_y=None):
    """Return the selected column indices for one optimizer.

    When ``validation_x`` and ``validation_y`` are provided they are the
    held-out battery (CS2_37). Otherwise a random slice of ``x`` is used.
    """
    if name not in OPTIMIZERS:
        raise ValueError(f'Unknown optimizer {name}. Choose from {OPTIMIZERS}.')

    rng = np.random.default_rng(seed)
    ids = rng.choice(len(y), size=min(5000, len(y)), replace=False)
    x, y = np.asarray(x, dtype=np.float32)[ids], np.asarray(y, dtype=np.float32)[ids]
    if validation_x is None or validation_y is None:
        order = np.random.default_rng(seed).permutation(len(y))
        n_val = max(1, int(round(len(y) * validation_size)))
        val_ids, fit_ids = order[:n_val], order[n_val:]
        x_fit_raw, y_fit = x[fit_ids], y[fit_ids]
        x_val_raw, y_val = x[val_ids], y[val_ids]
    else:
        x_fit_raw, y_fit = x, y
        x_val_raw = np.asarray(validation_x, dtype=np.float32)
        y_val = np.asarray(validation_y, dtype=np.float32)

    scaler = StandardScaler().fit(x_fit_raw)
    x_fit, x_val = scaler.transform(x_fit_raw), scaler.transform(x_val_raw)
    dimensions = x.shape[1]
    position = rng.uniform(0, 1, size=(population, dimensions))

    fitness_cache = {}

    def evaluate(pos):
        mask = pos >= 0.5
        if not mask.any():
            mask = mask.copy()
            mask[np.argmax(pos)] = True
        key = np.packbits(mask).tobytes()
        if key in fitness_cache:
            return fitness_cache[key]
        estimator = LGBMRegressor(
            n_estimators=100,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=5,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed,
            n_jobs=-1,
            verbosity=-1,
        ).fit(x_fit[:, mask], y_fit)
        rmse = np.sqrt(mean_squared_error(y_val, estimator.predict(x_val[:, mask])))
        fitness = float(rmse + 0.00002 * int(mask.sum()))
        fitness_cache[key] = fitness
        return fitness

    best = position[0].copy()
    best_score = np.inf
    convergence = []
    for t in range(iterations):
        scores = np.array([evaluate(ind) for ind in position])
        order = np.argsort(scores)
        if scores[order[0]] < best_score:
            best_score = float(scores[order[0]])
            best = position[order[0]].copy()
        convergence.append(best_score)
        current_best = position[order[0]].copy()
        current_worst = position[order[-1]].copy()
        nxt = position.copy()
        progress = (t + 1) / iterations

        if name == 'HHO':
            for i in range(population):
                energy = 2 * (2 * rng.random() - 1) * (1 - progress)
                if abs(energy) >= 1:
                    peer = position[rng.integers(population)]
                    nxt[i] = peer - rng.random(dimensions) * np.abs(peer - 2 * rng.random(dimensions) * position[i])
                elif rng.random() < 0.5:
                    jump = 2 * (1 - rng.random())
                    nxt[i] = best - energy * np.abs(jump * best - position[i])
                else:
                    nxt[i] = best - energy * np.abs(best - position[i]) + rng.normal(size=dimensions) * 0.01
        elif name == 'SMA':
            span = np.ptp(scores) + 1e-12
            rank_weight = 1 + rng.random(population) * np.log1p((scores[order[-1]] - scores) / span)
            amplitude = np.arctanh(max(0.01, 1 - progress))
            for i in range(population):
                if rng.random() < 0.03:
                    nxt[i] = rng.random(dimensions)
                elif rng.random() < 0.5:
                    j, k = rng.choice(population, 2, replace=False)
                    nxt[i] = best + rng.uniform(-amplitude, amplitude, dimensions) * (
                        rank_weight[i] * position[j] - position[k]
                    )
                else:
                    nxt[i] = rng.uniform(-amplitude, amplitude, dimensions) * position[i]
        elif name == 'MPA':
            elite = np.tile(best, (population, 1))
            if progress < 1 / 3:
                step = rng.normal(size=position.shape) * (elite - rng.random(position.shape) * position)
                nxt = position + rng.random(position.shape) * step
            elif progress < 2 / 3:
                brownian = rng.normal(size=position.shape)
                levy = rng.standard_cauchy(size=position.shape)
                half = population // 2
                nxt[:half] = position[:half] + rng.random((half, dimensions)) * (
                    elite[:half] - brownian[:half] * position[:half]
                )
                nxt[half:] = elite[half:] + levy[half:] * (elite[half:] - position[half:])
            else:
                levy = rng.standard_cauchy(size=position.shape)
                nxt = elite + 0.5 * levy * (elite - position)
            if rng.random() < 0.2:
                edit = rng.random(position.shape) < 0.2
                nxt = np.where(edit, rng.random(position.shape), nxt)
        elif name == 'ChOA':
            leaders = position[order[:min(4, population)]]
            shrink = 2 * (1 - progress)
            for i in range(population):
                candidates = []
                for leader in leaders:
                    r1, r2 = rng.random(dimensions), rng.random(dimensions)
                    aa, cc = 2 * shrink * r1 - shrink, 2 * r2
                    candidates.append(leader - aa * np.abs(cc * leader - position[i]))
                nxt[i] = np.mean(candidates, axis=0)
        else:  # AO
            unit = 0.00565
            mean_position = position.mean(axis=0)
            for i in range(population):
                if progress < 0.5:
                    if rng.random() < 0.5:
                        nxt[i] = best * (1 - progress) + (mean_position - rng.random(dimensions) * best)
                    else:
                        nxt[i] = best * (1 - progress) + rng.random(dimensions) * (position[i] - best)
                else:
                    levy = np.tan(np.pi * (rng.random(dimensions) - 0.5))
                    if rng.random() < 0.5:
                        nxt[i] = best + unit * levy * (best - position[i])
                    else:
                        nxt[i] = (
                            best
                            + rng.random(dimensions) * (current_best - position[i])
                            - progress * (current_worst - position[i])
                        )

        position = np.clip(nxt, 0, 1)

    selected = best >= 0.5
    if not selected.any():
        selected = selected.copy()
        selected[int(np.argmax(best))] = True
    selected_indices = np.flatnonzero(selected)
    if return_history:
        return selected_indices, np.asarray(convergence, dtype=float)
    return selected_indices
