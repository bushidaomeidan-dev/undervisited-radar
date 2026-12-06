import os
import json
import math
import random
import statistics

KIT_DIR = "/home/hatch/workspace/makefun/radar/kit/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-kit/examples"

def safe_float(val, default=0.0):
    if val is None:
        return default
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return default
        return f
    except (TypeError, ValueError):
        return default

def safe_int(val, default=0):
    if val is None:
        return default
    try:
        i = int(val)
        return i
    except (TypeError, ValueError):
        return default

def load_case(name):
    in_path = os.path.join(KIT_DIR, "input", f"{name}.in")
    ref_path = os.path.join(KIT_DIR, "reference", f"{name}.out")
    with open(in_path) as f:
        snapshot = json.load(f)
    with open(ref_path) as f:
        ref = json.load(f)
    return snapshot, ref

def compute_platform_drift(snapshot):
    games = snapshot.get("games", [])
    if not isinstance(games, list):
        games = []
    established = []
    for g in games:
        if not isinstance(g, dict):
            continue
        if safe_float(g.get("visits", 0), 0.0) >= 25000:
            established.append(g)
    drifts = []
    for g in established:
        dv_raw = g.get("daily_visits", [])
        if not isinstance(dv_raw, list):
            dv_raw = []
        dv = [safe_float(x, 0.0) for x in dv_raw]
        if len(dv) >= 14:
            prev7 = sum(dv[:7]) / 7.0
            rec7 = sum(dv[7:]) / 7.0
            if prev7 > 10:
                drifts.append(math.log((rec7 + 1) / (prev7 + 1)))
    if drifts:
        return statistics.median(drifts)
    return 0.0

def extract_features_for_game(g, platform_drift):
    visits = safe_float(g.get("visits", 0), 0.0)
    favorites = safe_float(g.get("favorites", 0), 0.0)
    avg_session = safe_float(g.get("avg_session_min", 0.0), 0.0)
    days_released = safe_float(g.get("days_since_release", 0.0), 0.0)
    
    dv_raw = g.get("daily_visits", [])
    if not isinstance(dv_raw, list):
        dv_raw = []
    dv = [safe_float(x, 0.0) for x in dv_raw]
    if len(dv) < 14:
        dv = [0.0] * (14 - len(dv)) + dv
    else:
        dv = dv[-14:]

    active_days = sum(1 for x in dv if x > 0)
    log_v = math.log(visits + 1.0)
    log_fav = math.log(favorites + 1.0)
    fav_ratio = favorites / (visits + 10.0)

    tot14 = sum(dv)
    log_tot14 = math.log(tot14 + 1.0)

    rec3 = sum(dv[11:]) / 3.0 if len(dv) >= 14 else sum(dv) / max(1, len(dv))
    rec7 = sum(dv[7:]) / 7.0 if len(dv) >= 14 else sum(dv) / max(1, len(dv))
    prev7 = sum(dv[:7]) / 7.0 if len(dv) >= 14 else 0.0

    log_rec3 = math.log(rec3 + 1.0)
    log_rec7 = math.log(rec7 + 1.0)
    log_prev7 = math.log(prev7 + 1.0)

    growth_7_7 = (rec7 - prev7) / (prev7 + 10.0)

    log_dv = [math.log(x + 1.0) for x in dv]
    x_vals = list(range(14))
    mean_x = 7.0
    mean_y = sum(log_dv) / 14.0
    num = sum((x_vals[i] - mean_x) * (log_dv[i] - mean_y) for i in range(14))
    den = sum((x_vals[i] - mean_x)**2 for i in range(14))
    slope_all = num / den if den > 0 else 0.0

    x7 = list(range(7))
    y7 = log_dv[7:]
    my7 = sum(y7) / 7.0
    mx7 = 3.0
    num7 = sum((x7[i] - mx7) * (y7[i] - my7) for i in range(7))
    den7 = sum((x7[i] - mx7)**2 for i in range(7))
    slope_rec7 = num7 / den7 if den7 > 0 else 0.0

    x3 = list(range(3))
    y3 = log_dv[11:]
    my3 = sum(y3) / 3.0
    mx3 = 1.0
    num3 = sum((x3[i] - mx3) * (y3[i] - my3) for i in range(3))
    den3 = sum((x3[i] - mx3)**2 for i in range(3))
    slope_rec3 = num3 / den3 if den3 > 0 else 0.0

    shrink = min(1.0, active_days / 14.0)
    slope_all *= shrink
    slope_rec7 *= shrink
    slope_rec3 *= shrink

    endurance = 1.0 / (1.0 + math.exp(-2.0 * (fav_ratio - 0.05))) * (min(avg_session, 30.0) / 15.0)

    needed = max(1000.0, 100000.0 - visits)
    log_needed = math.log(needed)

    proj_30_exp = rec3 * 30.0 * math.exp(slope_rec3 * 15.0)
    log_proj_exp = math.log(proj_30_exp + 1.0) - log_needed

    proj_30_att7 = rec3 * sum(math.exp(platform_drift + (slope_rec3 - platform_drift) * math.exp(-t / 7.0)) for t in range(30))
    proj_30_att14 = rec3 * sum(math.exp(platform_drift + (slope_rec3 - platform_drift) * math.exp(-t / 14.0)) for t in range(30))
    log_proj_att7 = math.log(proj_30_att7 + 1.0) - log_needed
    log_proj_att14 = math.log(proj_30_att14 + 1.0) - log_needed

    slope_endur = slope_rec3 * endurance
    proj_30_endur = rec3 * sum(math.exp(platform_drift + (slope_endur - platform_drift) * math.exp(-t / 10.0)) for t in range(30))
    log_proj_endur = math.log(proj_30_endur + 1.0) - log_needed

    req_daily = needed / 30.0
    log_req_mult = math.log((rec3 + 1.0) / (req_daily + 1.0))

    max_dv = max(dv) if dv else 1.0
    median_dv = statistics.median(dv) if dv else 1.0
    peak_ratio = max_dv / (median_dv + 1.0)
    end_max = dv[-1] / (max_dv + 1.0) if dv else 0.0
    max_idx = dv.index(max_dv) if max_dv in dv else 0
    days_since_peak = 13.0 - max_idx

    rising_prop = sum(1 for i in range(1, 14) if dv[i] > dv[i-1]) / 13.0
    cv = statistics.stdev(dv) / (statistics.mean(dv) + 1.0) if len(dv) > 1 and statistics.mean(dv) > 0 else 0.0

    tau = 40.0 * math.exp(-1.5 * max(0.0, endurance - 0.5))
    mech_sum = 0.0
    curr_lvl = rec3
    for t in range(30):
        s_t = platform_drift + (0.6 * slope_rec3 - platform_drift) * math.exp(-t / tau)
        curr_lvl *= math.exp(s_t)
        mech_sum += curr_lvl
    log_mech = math.log(mech_sum + 1.0) - log_needed

    return {
        "log_v": log_v, "log_fav": log_fav, "fav_ratio": fav_ratio,
        "avg_session": avg_session, "days_released": math.log(days_released + 1.0),
        "is_new": 1.0 if days_released < 14 else 0.0, "active_days": float(active_days),
        "log_tot14": log_tot14, "log_rec3": log_rec3, "log_rec7": log_rec7,
        "growth_7_7": growth_7_7, "slope_all": slope_all, "slope_rec7": slope_rec7,
        "slope_rec3": slope_rec3, "endurance": endurance, "log_proj_exp": log_proj_exp,
        "log_proj_att7": log_proj_att7, "log_proj_att14": log_proj_att14,
        "log_proj_endur": log_proj_endur, "log_req_mult": log_req_mult,
        "peak_ratio": peak_ratio, "end_max": end_max, "days_since_peak": days_since_peak,
        "rising_prop": rising_prop, "cv": cv, "platform_drift": platform_drift,
        "log_mech": log_mech, "inter_slope_endur": slope_rec3 * endurance,
        "inter_sess_growth": avg_session * growth_7_7,
        "visits": visits,
        "favorites": favorites,
    }

FEATURE_KEYS = [
    "log_v", "log_fav", "fav_ratio", "avg_session", "days_released", "is_new",
    "active_days", "log_tot14", "log_rec3", "log_rec7", "growth_7_7",
    "slope_all", "slope_rec7", "slope_rec3", "endurance", "log_proj_exp",
    "log_proj_att7", "log_proj_att14", "log_proj_endur", "log_req_mult",
    "peak_ratio", "end_max", "days_since_peak", "rising_prop", "cv",
    "platform_drift", "log_mech", "inter_slope_endur", "inter_sess_growth",
    "log_rec3_pct", "slope_rec3_pct", "log_mech_pct", "log_proj_endur_pct"
]

def process_snapshot(snapshot, platform_drift=None):
    if not isinstance(snapshot, dict):
        snapshot = {}
    if platform_drift is None:
        platform_drift = compute_platform_drift(snapshot)
    games = snapshot.get("games", [])
    if not isinstance(games, list):
        games = []
    qualified = []
    for g in games:
        if not isinstance(g, dict):
            continue
        visits = safe_float(g.get("visits", 0), 0.0)
        if visits < 25000:
            qualified.append(g)

    raw_feats = [extract_features_for_game(g, platform_drift) for g in qualified]
    percentiles_list = []
    for i, g_feat in enumerate(raw_feats):
        p_dict = {}
        for k in ["log_rec3", "slope_rec3", "log_mech", "log_proj_endur"]:
            vals = [rf[k] for rf in raw_feats]
            vals.sort()
            val = g_feat[k]
            rank = sum(1 for v in vals if v <= val)
            p_dict[k + "_pct"] = rank / max(1, len(vals))
        percentiles_list.append(p_dict)
        
    features = []
    for rf, pf in zip(raw_feats, percentiles_list):
        combined = {**rf, **pf}
        features.append([combined.get(k, 0.0) for k in FEATURE_KEYS])
    return qualified, features, platform_drift

class DecisionTreeRegressor:
    def __init__(self, max_depth=2, min_samples_split=20, min_samples_leaf=20):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.tree = None

    def fit(self, X, y, p_preds=None):
        if p_preds is None:
            p_preds = [0.5] * len(y)
        self.tree = self._build_tree(X, y, p_preds, depth=0)

    def _build_tree(self, X, y, p_preds, depth):
        n_samples = len(y)
        if depth >= self.max_depth or n_samples < self.min_samples_split:
            sum_res = sum(y)
            denom = sum(p * (1.0 - p) for p in p_preds) + 1.0
            val = round(sum_res / denom, 5)
            return {"val": val}

        n_features = len(X[0])
        best_feat = None
        best_thresh = None
        best_gain = -1.0
        best_splits = None

        total_sum = sum(y)
        total_w = sum(p * (1.0 - p) for p in p_preds) + 1.0

        for feat_idx in range(n_features):
            unique_vals = sorted(list(set(row[feat_idx] for row in X)))
            if len(unique_vals) <= 1:
                continue
            mids = [(unique_vals[k] + unique_vals[k+1]) / 2.0 for k in range(len(unique_vals) - 1)]
            if len(mids) > 24:
                thresholds = [mids[int(i * len(mids) / 25)] for i in range(1, 25)]
            else:
                thresholds = mids

            for thresh in thresholds:
                left_indices = [i for i in range(n_samples) if X[i][feat_idx] <= thresh]
                right_indices = [i for i in range(n_samples) if X[i][feat_idx] > thresh]
                n_l = len(left_indices)
                n_r = len(right_indices)
                if n_l < self.min_samples_leaf or n_r < self.min_samples_leaf:
                    continue

                sum_l = sum(y[i] for i in left_indices)
                sum_r = sum(y[i] for i in right_indices)
                w_l = sum(p_preds[i] * (1.0 - p_preds[i]) for i in left_indices) + 1.0
                w_r = sum(p_preds[i] * (1.0 - p_preds[i]) for i in right_indices) + 1.0

                gain = (sum_l**2) / w_l + (sum_r**2) / w_r - (total_sum**2) / total_w
                if gain > best_gain:
                    best_gain = gain
                    best_feat = feat_idx
                    best_thresh = round(thresh, 5)
                    best_splits = (left_indices, right_indices)

        if best_feat is None:
            sum_res = sum(y)
            denom = sum(p * (1.0 - p) for p in p_preds) + 1.0
            val = round(sum_res / denom, 5)
            return {"val": val}

        left_idx, right_idx = best_splits
        left_tree = self._build_tree([X[i] for i in left_idx], [y[i] for i in left_idx], [p_preds[i] for i in left_idx], depth + 1)
        right_tree = self._build_tree([X[i] for i in right_idx], [y[i] for i in right_idx], [p_preds[i] for i in right_idx], depth + 1)

        return {
            "feat": best_feat,
            "thresh": best_thresh,
            "left": left_tree,
            "right": right_tree
        }

    def predict_row(self, row, node):
        if "val" in node:
            return node["val"]
        if row[node["feat"]] <= node["thresh"]:
            return self.predict_row(row, node["left"])
        else:
            return self.predict_row(row, node["right"])

    def predict(self, X):
        return [self.predict_row(row, self.tree) for row in X]

class GradientBoostingClassifier:
    def __init__(self, n_estimators=300, learning_rate=0.06, max_depth=2, min_samples_split=20, min_samples_leaf=20, subsample=0.8):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.trees = []
        self.base_val = 0.0

    def fit(self, X, y):
        n = len(y)
        pos = sum(y)
        p = pos / n if n > 0 else 0.5
        p = max(0.01, min(0.99, p))
        self.base_val = math.log(p / (1.0 - p))
        
        F = [self.base_val] * n
        for _ in range(self.n_estimators):
            p_preds = [1.0 / (1.0 + math.exp(-f)) for f in F]
            residuals = [y[i] - p_preds[i] for i in range(n)]
            
            if self.subsample < 1.0:
                indices = [i for i in range(n) if random.random() < self.subsample]
                if len(indices) < self.min_samples_split:
                    indices = list(range(n))
            else:
                indices = list(range(n))

            X_sub = [X[i] for i in indices]
            res_sub = [residuals[i] for i in indices]
            p_sub = [p_preds[i] for i in indices]

            tree = DecisionTreeRegressor(max_depth=self.max_depth, min_samples_split=self.min_samples_split, min_samples_leaf=self.min_samples_leaf)
            tree.fit(X_sub, res_sub, p_preds=p_sub)
            
            preds = tree.predict(X)
            for i in range(n):
                F[i] += self.learning_rate * preds[i]
            self.trees.append(tree)

    def predict_proba(self, X):
        n = len(X)
        F = [self.base_val] * n
        for tree in self.trees:
            preds = tree.predict(X)
            for i in range(n):
                F[i] += self.learning_rate * preds[i]
        return [1.0 / (1.0 + math.exp(-f)) for f in F]

class RidgeRegression:
    def __init__(self, alpha=30.0):
        self.alpha = alpha
        self.weights = []
        self.bias = 0.0
        self.mean_x = []
        self.std_x = []

    def fit(self, X, y):
        n_samples = len(X)
        n_features = len(X[0])
        self.mean_x = [sum(X[i][j] for i in range(n_samples)) / n_samples for j in range(n_features)]
        self.std_x = [math.sqrt(sum((X[i][j] - self.mean_x[j])**2 for i in range(n_samples)) / n_samples) + 1e-5 for j in range(n_features)]
        
        X_norm = [[(X[i][j] - self.mean_x[j]) / self.std_x[j] for j in range(n_features)] for i in range(n_samples)]
        mean_y = sum(y) / n_samples
        y_cent = [val - mean_y for val in y]
        
        A = [[0.0] * n_features for _ in range(n_features)]
        b = [0.0] * n_features
        for i in range(n_samples):
            row = X_norm[i]
            yi = y_cent[i]
            for j in range(n_features):
                b[j] += row[j] * yi
                for k in range(n_features):
                    A[j][k] += row[j] * row[k]
        for j in range(n_features):
            A[j][j] += self.alpha

        M = [A[j] + [b[j]] for j in range(n_features)]
        for i in range(n_features):
            max_row = i
            for k in range(i + 1, n_features):
                if abs(M[k][i]) > abs(M[max_row][i]):
                    max_row = k
            M[i], M[max_row] = M[max_row], M[i]
            if abs(M[i][i]) < 1e-12:
                M[i][i] = 1e-12
            for k in range(i + 1, n_features):
                c = M[k][i] / M[i][i]
                for j in range(i, n_features + 1):
                    M[k][j] -= c * M[i][j]

        w = [0.0] * n_features
        for i in range(n_features - 1, -1, -1):
            s = M[i][n_features]
            for j in range(i + 1, n_features):
                s -= M[i][j] * w[j]
            w[i] = s / M[i][i]

        self.weights = w
        self.bias = mean_y

    def predict(self, X):
        n_samples = len(X)
        n_features = len(X[0])
        preds = []
        for i in range(n_samples):
            val = self.bias + sum(((X[i][j] - self.mean_x[j]) / self.std_x[j]) * self.weights[j] for j in range(n_features))
            preds.append(val)
        return preds

import time
import sys

def normal_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

def main():
    start_time = time.time()
    final_only = "--final-only" in sys.argv

    cases = [f"p{i:02d}" for i in range(1, 13)]
    case_data = []
    for c in cases:
        snap, ref = load_case(c)
        case_data.append((c, snap, ref))

    print(f"Loaded {len(case_data)} training cases.")

    all_X, all_y_class, all_y_reg = [], [], []

    for idx, (c_name, snap, ref) in enumerate(case_data):
        qualified, features, drift = process_snapshot(snap)
        outcomes = ref.get("outcomes", {})
        y_c = []
        y_r = []
        for g in qualified:
            gid = str(g["id"])
            outcome_visits = safe_float(outcomes.get(gid, safe_float(g.get("visits", 0), 0.0)), 0.0)
            is_breakout = 1 if outcome_visits >= 100000 else 0
            y_c.append(is_breakout)
            visits_val = safe_float(g.get("visits", 0), 0.0)
            log_target = math.log(max(1.0, outcome_visits - visits_val + 1.0))
            y_r.append(log_target)
        
        all_X.append(features)
        all_y_class.append(y_c)
        all_y_reg.append(y_r)

    flat_X = []
    flat_yc = []
    flat_yr = []
    for X_c, yc_c, yr_c in zip(all_X, all_y_class, all_y_reg):
        flat_X.extend(X_c)
        flat_yc.extend(yc_c)
        flat_yr.extend(yr_c)

    seeds = [1000, 1001, 1002]
    print("Training GBM ensemble...")
    gbm_models = []
    for s, seed in enumerate(seeds):
        random.seed(seed)
        gbm = GradientBoostingClassifier(n_estimators=120, learning_rate=0.06, max_depth=2, min_samples_split=20, min_samples_leaf=20, subsample=0.8)
        gbm.fit(flat_X, flat_yc)
        gbm_models.append(gbm)

    print("Training Ridge regression...")
    ridge = RidgeRegression(alpha=30.0)
    ridge.fit(flat_X, flat_yr)

    ridge_train_preds = ridge.predict(flat_X)
    train_residuals = [flat_yr[i] - ridge_train_preds[i] for i in range(len(flat_yr))]
    ridge_res_std = statistics.stdev(train_residuals) if len(train_residuals) > 1 else 1.0

    print(f"Ridge residual std: {ridge_res_std:.4f}")

    if not final_only:
        print("Running Leave-One-Out Cross Validation...")
        loso_scores = []
        for test_idx in range(len(cases)):
            train_X_loso, train_yc_loso, train_yr_loso = [], [], []
            for i in range(len(cases)):
                if i == test_idx:
                    continue
                train_X_loso.extend(all_X[i])
                train_yc_loso.extend(all_y_class[i])
                train_yr_loso.extend(all_y_reg[i])

            test_snap, test_ref = load_case(cases[test_idx])
            qualified, test_features, drift = process_snapshot(test_snap)
            if not test_features:
                loso_scores.append((cases[test_idx], 1.0 if not test_ref.get("breakouts", []) else 0.0, test_ref.get("pass_at", 0.4)))
                continue

            # Fast CV using 1 seed
            random.seed(42)
            local_gbm = GradientBoostingClassifier(n_estimators=120, learning_rate=0.06, max_depth=2, min_samples_split=20, min_samples_leaf=20, subsample=0.8)
            local_gbm.fit(train_X_loso, train_yc_loso)
            probs_ensemble = local_gbm.predict_proba(test_features)

            local_ridge = RidgeRegression(alpha=30.0)
            local_ridge.fit(train_X_loso, train_yr_loso)
            ridge_preds = local_ridge.predict(test_features)

            sigma_mapped = 0.7 * ridge_res_std
            ridge_probs = []
            for i, pred in enumerate(ridge_preds):
                visits_val = safe_float(qualified[i].get("visits", 0), 0.0)
                log_needed = math.log(max(1.0, 100000.0 - visits_val))
                prob = 1.0 - normal_cdf((log_needed - pred) / max(0.01, sigma_mapped))
                ridge_probs.append(prob)

            def get_ranks(values):
                indexed = sorted(list(enumerate(values)), key=lambda x: x[1])
                ranks = [0.0] * len(values)
                for rank_idx, (orig_idx, val) in enumerate(indexed):
                    ranks[orig_idx] = rank_idx / max(1, len(values) - 1)
                return ranks

            gbm_ranks = get_ranks(probs_ensemble)
            ridge_ranks = get_ranks(ridge_probs)

            wg = 0.6 if drift <= -0.01 else 0.7
            scored = []
            for i, g in enumerate(qualified):
                score = wg * gbm_ranks[i] + (1.0 - wg) * ridge_ranks[i]
                endur_val = test_features[i][FEATURE_KEYS.index("log_proj_endur")] if i < len(test_features) else 0.0
                prob_val = probs_ensemble[i]
                scored.append((g, score, endur_val, prob_val))

            scored.sort(key=lambda x: (x[1], x[2]), reverse=True)

            max_prob = max([s[3] for s in scored]) if scored else 0.0

            if drift <= -0.10 or max_prob < 0.03:
                picks_num = 0
            elif drift <= -0.01:
                picks_num = 3
            elif drift <= 0.12:
                picks_num = 5
            else:
                picks_num = 10

            ranked_ids = [str(g["id"]) for g, sc, ev, pv in scored[:picks_num] if safe_float(g.get("visits", 0), 0.0) < 25000]
            
            breakouts = test_ref.get("breakouts", test_ref.get("ranked", []))
            pass_at = test_ref.get("pass_at", 0.4)
            
            T_set = set(str(b) for b in breakouts)
            k_max = max(len(ranked_ids), min(len(T_set), 10))
            if k_max == 0:
                score = 1.0 if not T_set else 0.0
            else:
                dcg = 0.0
                for i, gid in enumerate(ranked_ids[:10]):
                    if str(gid) in T_set:
                        dcg += 1.0 / math.log2(i + 2)
                idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(T_set), 10)))
                score = dcg / idcg if idcg > 0 else (1.0 if not T_set else 0.0)

            loso_scores.append((cases[test_idx], score, pass_at))

        print("\n--- LOSO Cross-Validation Results ---")
        total_loso_pts = 0.0
        max_loso_pts = len(loso_scores) * 8.0
        for c_name, sc, bar in loso_scores:
            passed = sc >= bar
            pts = 8.0 if passed else (8.0 * (sc / bar) if bar > 0 else 8.0)
            total_loso_pts += pts
            print(f"Case {c_name}: score={sc:.3f}, bar={bar}, passed={passed} (pts: {pts:.1f}/8.0)")

        scaled_pts = total_loso_pts * (69.0 / max_loso_pts)
        print(f"Total LOSO Score: {total_loso_pts:.1f} / {max_loso_pts:.1f} (Scaled to 69 scale: {scaled_pts:.1f}/69)")

        # Print diagnostic info for p01, p02, p03 as requested in Task 1
        print("\n=== Task 1 Diagnostic Details for p01, p02, p03 ===")
        for c_name in ["p01", "p02", "p03"]:
            snap, ref = load_case(c_name)
            qualified, features, drift = process_snapshot(snap)
            outcomes = ref.get("outcomes", {})
            train_X_diag, train_yc_diag, train_yr_diag = [], [], []
            for i, c in enumerate(cases):
                if c == c_name: continue
                train_X_diag.extend(all_X[i])
                train_yc_diag.extend(all_y_class[i])
                train_yr_diag.extend(all_y_reg[i])
            
            diag_gbm = GradientBoostingClassifier(n_estimators=300, learning_rate=0.06, max_depth=2, min_samples_split=20, subsample=0.8)
            diag_gbm.fit(train_X_diag, train_yc_diag)
            probs_diag = diag_gbm.predict_proba(features)
            
            diag_ridge = RidgeRegression(alpha=30.0)
            diag_ridge.fit(train_X_diag, train_yr_diag)
            ridge_preds_diag = diag_ridge.predict(features)
            ridge_probs_diag = []
            for i, pred in enumerate(ridge_preds_diag):
                visits_val = safe_float(qualified[i].get("visits", 0), 0.0)
                log_needed = math.log(max(1.0, 100000.0 - visits_val))
                sigma_mapped = 0.7 * ridge_res_std
                prob = 1.0 - normal_cdf((log_needed - pred) / max(0.01, sigma_mapped))
                ridge_probs_diag.append(prob)

            def get_ranks(values):
                indexed = sorted(list(enumerate(values)), key=lambda x: x[1])
                ranks = [0.0] * len(values)
                for rank_idx, (orig_idx, val) in enumerate(indexed):
                    ranks[orig_idx] = rank_idx / max(1, len(values) - 1)
                return ranks

            gbm_ranks_d = get_ranks(probs_diag)
            ridge_ranks_d = get_ranks(ridge_probs_diag)
            wg_d = 0.6 if drift <= -0.01 else 0.7
            scored_d = []
            for i, g in enumerate(qualified):
                score = wg_d * gbm_ranks_d[i] + (1.0 - wg_d) * ridge_ranks_d[i]
                endur_val = features[i][FEATURE_KEYS.index("log_proj_endur")]
                scored_d.append((g, score, endur_val, probs_diag[i]))
            scored_d.sort(key=lambda x: (x[1], x[2]), reverse=True)

            breakouts = [str(b) for b in ref.get("breakouts", [])]
            print(f"\nCase {c_name} Breakouts:")
            for g, sc, ev, pv in scored_d:
                gid = str(g.get("id"))
                if gid in breakouts:
                    model_rank = scored_d.index((g, sc, ev, pv)) + 1
                    print(f"  True breakout {gid}: Rank={model_rank}/{len(qualified)}, Prob={pv:.4f}, Score={sc:.4f}, Visits={g.get('visits')}")
            print(f"Case {c_name} Top 10 Picks:")
            for rank_i, (g, sc, ev, pv) in enumerate(scored_d[:10]):
                v = safe_float(g.get("visits", 0), 0.0)
                fav = safe_float(g.get("favorites", 0), 0.0)
                fav_r = fav / (v + 10.0)
                sess = safe_float(g.get("avg_session_min", 0.0), 0.0)
                dv_raw = g.get("daily_visits", [])
                dv = [safe_float(x, 0.0) for x in dv_raw]
                rec7 = sum(dv[7:]) / 7.0 if len(dv) >= 14 else (sum(dv) / max(1, len(dv)))
                print(f"  Top {rank_i+1}: id={g.get('id')}, visits={v}, prob={pv:.4f}, score={sc:.4f}, rec7={rec7:.1f}, fav_ratio={fav_r:.3f}, session={sess}")

    print("\nGenerating self-contained main.py...")
    def serialize_tree(node):
        if "val" in node:
            return {"val": node["val"]}
        return {
            "feat": node["feat"],
            "thresh": node["thresh"],
            "left": serialize_tree(node["left"]),
            "right": serialize_tree(node["right"])
        }

    serialized_gbms = []
    for gbm in gbm_models:
        trees = [serialize_tree(t.tree) for t in gbm.trees]
        serialized_gbms.append({"base_val": gbm.base_val, "trees": trees})

    ridge_data = {
        "weights": ridge.weights,
        "bias": ridge.bias,
        "mean_x": ridge.mean_x,
        "std_x": ridge.std_x,
        "res_std": ridge_res_std
    }

    main_py_content = f'''import os
import json
import math
import statistics

GBM_MODELS = {json.dumps(serialized_gbms)}
RIDGE_MODEL = {json.dumps(ridge_data)}

def safe_float(val, default=0.0):
    if val is None:
        return default
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return default
        return f
    except (TypeError, ValueError):
        return default

def safe_int(val, default=0):
    if val is None:
        return default
    try:
        i = int(val)
        return i
    except (TypeError, ValueError):
        return default

def compute_platform_drift(snapshot):
    if not isinstance(snapshot, dict):
        return 0.0
    games = snapshot.get("games", [])
    if not isinstance(games, list):
        games = []
    established = []
    for g in games:
        if not isinstance(g, dict):
            continue
        if safe_float(g.get("visits", 0), 0.0) >= 25000:
            established.append(g)
    drifts = []
    for g in established:
        dv_raw = g.get("daily_visits", [])
        if not isinstance(dv_raw, list):
            dv_raw = []
        dv = [safe_float(x, 0.0) for x in dv_raw]
        if len(dv) >= 14:
            prev7 = sum(dv[:7]) / 7.0
            rec7 = sum(dv[7:]) / 7.0
            if prev7 > 10:
                drifts.append(math.log((rec7 + 1) / (prev7 + 1)))
    if drifts:
        return statistics.median(drifts)
    return 0.0

def extract_features_for_game(g, platform_drift):
    visits = safe_float(g.get("visits", 0), 0.0)
    favorites = safe_float(g.get("favorites", 0), 0.0)
    avg_session = safe_float(g.get("avg_session_min", 0.0), 0.0)
    days_released = safe_float(g.get("days_since_release", 0.0), 0.0)
    
    dv_raw = g.get("daily_visits", [])
    if not isinstance(dv_raw, list):
        dv_raw = []
    dv = [safe_float(x, 0.0) for x in dv_raw]
    if len(dv) < 14:
        dv = [0.0] * (14 - len(dv)) + dv
    else:
        dv = dv[-14:]

    active_days = sum(1 for x in dv if x > 0)
    log_v = math.log(visits + 1.0)
    log_fav = math.log(favorites + 1.0)
    fav_ratio = favorites / (visits + 10.0)

    tot14 = sum(dv)
    log_tot14 = math.log(tot14 + 1.0)

    rec3 = sum(dv[11:]) / 3.0 if len(dv) >= 14 else sum(dv) / max(1, len(dv))
    rec7 = sum(dv[7:]) / 7.0 if len(dv) >= 14 else sum(dv) / max(1, len(dv))
    prev7 = sum(dv[:7]) / 7.0 if len(dv) >= 14 else 0.0

    log_rec3 = math.log(rec3 + 1.0)
    log_rec7 = math.log(rec7 + 1.0)
    log_prev7 = math.log(prev7 + 1.0)

    growth_7_7 = (rec7 - prev7) / (prev7 + 10.0)

    log_dv = [math.log(x + 1.0) for x in dv]
    x_vals = list(range(14))
    mean_x = 7.0
    mean_y = sum(log_dv) / 14.0
    num = sum((x_vals[i] - mean_x) * (log_dv[i] - mean_y) for i in range(14))
    den = sum((x_vals[i] - mean_x)**2 for i in range(14))
    slope_all = num / den if den > 0 else 0.0

    x7 = list(range(7))
    y7 = log_dv[7:]
    my7 = sum(y7) / 7.0
    mx7 = 3.0
    num7 = sum((x7[i] - mx7) * (y7[i] - my7) for i in range(7))
    den7 = sum((x7[i] - mx7)**2 for i in range(7))
    slope_rec7 = num7 / den7 if den7 > 0 else 0.0

    x3 = list(range(3))
    y3 = log_dv[11:]
    my3 = sum(y3) / 3.0
    mx3 = 1.0
    num3 = sum((x3[i] - mx3) * (y3[i] - my3) for i in range(3))
    den3 = sum((x3[i] - mx3)**2 for i in range(3))
    slope_rec3 = num3 / den3 if den3 > 0 else 0.0

    shrink = min(1.0, active_days / 14.0)
    slope_all *= shrink
    slope_rec7 *= shrink
    slope_rec3 *= shrink

    endurance = 1.0 / (1.0 + math.exp(-2.0 * (fav_ratio - 0.05))) * (min(avg_session, 30.0) / 15.0)

    needed = max(1000.0, 100000.0 - visits)
    log_needed = math.log(needed)

    proj_30_exp = rec3 * 30.0 * math.exp(slope_rec3 * 15.0)
    log_proj_exp = math.log(proj_30_exp + 1.0) - log_needed

    proj_30_att7 = rec3 * sum(math.exp(platform_drift + (slope_rec3 - platform_drift) * math.exp(-t / 7.0)) for t in range(30))
    proj_30_att14 = rec3 * sum(math.exp(platform_drift + (slope_rec3 - platform_drift) * math.exp(-t / 14.0)) for t in range(30))
    log_proj_att7 = math.log(proj_30_att7 + 1.0) - log_needed
    log_proj_att14 = math.log(proj_30_att14 + 1.0) - log_needed

    slope_endur = slope_rec3 * endurance
    proj_30_endur = rec3 * sum(math.exp(platform_drift + (slope_endur - platform_drift) * math.exp(-t / 10.0)) for t in range(30))
    log_proj_endur = math.log(proj_30_endur + 1.0) - log_needed

    req_daily = needed / 30.0
    log_req_mult = math.log((rec3 + 1.0) / (req_daily + 1.0))

    max_dv = max(dv) if dv else 1.0
    median_dv = statistics.median(dv) if dv else 1.0
    peak_ratio = max_dv / (median_dv + 1.0)
    end_max = dv[-1] / (max_dv + 1.0) if dv else 0.0
    max_idx = dv.index(max_dv) if max_dv in dv else 0
    days_since_peak = 13.0 - max_idx

    rising_prop = sum(1 for i in range(1, 14) if dv[i] > dv[i-1]) / 13.0
    cv = statistics.stdev(dv) / (statistics.mean(dv) + 1.0) if len(dv) > 1 and statistics.mean(dv) > 0 else 0.0

    tau = 40.0 * math.exp(-1.5 * max(0.0, endurance - 0.5))
    mech_sum = 0.0
    curr_lvl = rec3
    for t in range(30):
        s_t = platform_drift + (0.6 * slope_rec3 - platform_drift) * math.exp(-t / tau)
        curr_lvl *= math.exp(s_t)
        mech_sum += curr_lvl
    log_mech = math.log(mech_sum + 1.0) - log_needed

    return {{
        "log_v": log_v, "log_fav": log_fav, "fav_ratio": fav_ratio,
        "avg_session": avg_session, "days_released": math.log(days_released + 1.0),
        "is_new": 1.0 if days_released < 14 else 0.0, "active_days": float(active_days),
        "log_tot14": log_tot14, "log_rec3": log_rec3, "log_rec7": log_rec7,
        "growth_7_7": growth_7_7, "slope_all": slope_all, "slope_rec7": slope_rec7,
        "slope_rec3": slope_rec3, "endurance": endurance, "log_proj_exp": log_proj_exp,
        "log_proj_att7": log_proj_att7, "log_proj_att14": log_proj_att14,
        "log_proj_endur": log_proj_endur, "log_req_mult": log_req_mult,
        "peak_ratio": peak_ratio, "end_max": end_max, "days_since_peak": days_since_peak,
        "rising_prop": rising_prop, "cv": cv, "platform_drift": platform_drift,
        "log_mech": log_mech, "inter_slope_endur": slope_rec3 * endurance,
        "inter_sess_growth": avg_session * growth_7_7,
    }}

FEATURE_KEYS = [
    "log_v", "log_fav", "fav_ratio", "avg_session", "days_released", "is_new",
    "active_days", "log_tot14", "log_rec3", "log_rec7", "growth_7_7",
    "slope_all", "slope_rec7", "slope_rec3", "endurance", "log_proj_exp",
    "log_proj_att7", "log_proj_att14", "log_proj_endur", "log_req_mult",
    "peak_ratio", "end_max", "days_since_peak", "rising_prop", "cv",
    "platform_drift", "log_mech", "inter_slope_endur", "inter_sess_growth",
    "log_rec3_pct", "slope_rec3_pct", "log_mech_pct", "log_proj_endur_pct"
]

def predict_tree(row, node):
    if "val" in node:
        return node["val"]
    if row[node["feat"]] <= node["thresh"]:
        return predict_tree(row, node["left"])
    else:
        return predict_tree(row, node["right"])

def predict_gbm_proba(model, X):
    n = len(X)
    F = [model["base_val"]] * n
    for tree_dict in model["trees"]:
        for i in range(n):
            F[i] += 0.1 * predict_tree(X[i], tree_dict)
    return [1.0 / (1.0 + math.exp(-f)) for f in F]

def predict_ridge(X):
    mean_x = RIDGE_MODEL["mean_x"]
    std_x = RIDGE_MODEL["std_x"]
    weights = RIDGE_MODEL["weights"]
    bias = RIDGE_MODEL["bias"]
    preds = []
    for row in X:
        val = bias + sum(((row[j] - mean_x[j]) / std_x[j]) * weights[j] for j in range(len(row)))
        preds.append(val)
    return preds

def normal_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

def process_one_file(in_path, out_path):
    try:
        with open(in_path, "r", encoding="utf-8") as f:
            snapshot = json.load(f)
    except Exception:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({{"ranked": []}}, f)
        return

    if not isinstance(snapshot, dict):
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({{"ranked": []}}, f)
        return

    games = snapshot.get("games", [])
    if not isinstance(games, list):
        games = []

    qualified = []
    for g in games:
        if not isinstance(g, dict):
            continue
        visits = safe_float(g.get("visits", 0), 0.0)
        if visits < 25000:
            qualified.append(g)

    if not qualified:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({{"ranked": []}}, f)
        return

    drift = compute_platform_drift(snapshot)
    raw_feats = [extract_features_for_game(g, drift) for g in qualified]
    
    percentiles_list = []
    for i, g_feat in enumerate(raw_feats):
        p_dict = {{}}
        for k in ["log_rec3", "slope_rec3", "log_mech", "log_proj_endur"]:
            vals = [rf[k] for rf in raw_feats]
            vals.sort()
            val = g_feat[k]
            rank = sum(1 for v in vals if v <= val)
            p_dict[k + "_pct"] = rank / max(1, len(vals))
        percentiles_list.append(p_dict)
        
    features = []
    for rf, pf in zip(raw_feats, percentiles_list):
        combined = {{**rf, **pf}}
        features.append([combined.get(k, 0.0) for k in FEATURE_KEYS])

    probs_ensemble = [0.0] * len(qualified)
    for model in GBM_MODELS:
        p = predict_gbm_proba(model, features)
        for i in range(len(p)):
            probs_ensemble[i] += p[i] / len(GBM_MODELS)

    ridge_preds = predict_ridge(features)
    res_std = RIDGE_MODEL.get("res_std", 1.0)
    sigma_mapped = 0.7 * res_std

    ridge_probs = []
    for i, pred in enumerate(ridge_preds):
        visits_val = safe_float(qualified[i].get("visits", 0), 0.0)
        log_needed = math.log(max(1.0, 100000.0 - visits_val))
        prob = 1.0 - normal_cdf((log_needed - pred) / max(0.01, sigma_mapped))
        ridge_probs.append(prob)

    def get_ranks(values):
        indexed = sorted(list(enumerate(values)), key=lambda x: x[1])
        ranks = [0.0] * len(values)
        for rank_idx, (orig_idx, val) in enumerate(indexed):
            ranks[orig_idx] = rank_idx / max(1, len(values) - 1)
        return ranks

    gbm_ranks = get_ranks(probs_ensemble)
    ridge_ranks = get_ranks(ridge_probs)

    wg = 0.6 if drift <= -0.01 else 0.7
    combined_scores = []
    for i, g in enumerate(qualified):
        score = wg * gbm_ranks[i] + (1.0 - wg) * ridge_ranks[i]
        endur_val = features[i][FEATURE_KEYS.index("log_proj_endur")]
        prob_val = probs_ensemble[i]
        combined_scores.append((g, score, endur_val, prob_val))

    combined_scores.sort(key=lambda x: (x[1], x[2]), reverse=True)

    max_prob = max([s[3] for s in combined_scores]) if combined_scores else 0.0

    if drift <= -0.10 or max_prob < 0.03:
        picks_num = 0
    elif drift <= -0.01:
        picks_num = 3
    elif drift <= 0.12:
        picks_num = 5
    else:
        picks_num = 10

    ranked_ids = []
    seen = set()
    if qualified and picks_num > 0:
        for g, sc, ev, pv in combined_scores:
            gid = str(g.get("id"))
            if gid and gid not in seen:
                seen.add(gid)
                ranked_ids.append(gid)
            if len(ranked_ids) >= picks_num:
                break

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({{"ranked": ranked_ids}}, f)

if __name__ == "__main__":
    import glob
    input_dir = "/input"
    output_dir = "/output"
    if os.path.exists(input_dir):
        in_files = glob.glob(os.path.join(input_dir, "*.in"))
        if in_files:
            os.makedirs(output_dir, exist_ok=True)
            for in_path in in_files:
                base_name = os.path.splitext(os.path.basename(in_path))[0]
                out_path = os.path.join(output_dir, base_name + ".out")
                try:
                    process_one_file(in_path, out_path)
                except Exception:
                    try:
                        os.makedirs(output_dir, exist_ok=True)
                        with open(out_path, "w", encoding="utf-8") as f:
                            json.dump({{"ranked": []}}, f)
                    except Exception:
                        pass
'''

    with open("main.py", "w", encoding="utf-8") as f:
        f.write(main_py_content)

    print("train.py execution complete. main.py written.")
    print(f"Total time elapsed: {time.time() - start_time:.2f}s")

if __name__ == "__main__":
    main()
