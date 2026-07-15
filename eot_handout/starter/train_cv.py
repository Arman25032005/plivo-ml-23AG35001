import os
import csv
import argparse
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    ExtraTreesClassifier,
    VotingClassifier,
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold

from features import load_wav, speech_before, frame_energy_db, frames


# autocorrelation-based pitch + voicing strength
def get_pitch_strength(frame, sr, fmin=60.0, fmax=400.0):
    frame = frame - np.mean(frame)
    if np.max(np.abs(frame)) < 1e-4:
        return 0.0, 0.0
    ac = np.correlate(frame, frame, mode="full")[len(frame) - 1:]
    if ac[0] <= 0:
        return 0.0, 0.0
    ac = ac / ac[0]
    lo = int(sr / fmax)
    hi = min(int(sr / fmin), len(ac) - 1)
    if hi <= lo:
        return 0.0, 0.0
    lag = lo + int(np.argmax(ac[lo:hi]))
    return float(sr / lag), float(ac[lag])


def spectral_centroid(frame, sr):
    n = len(frame)
    if n == 0:
        return 0.0
    w = frame * np.hanning(n)
    fft_val = np.abs(np.fft.rfft(w))
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    total = np.sum(fft_val)
    if total < 1e-6:
        return 0.0
    return float(np.sum(freqs * fft_val) / total)


def zcr_contour(x, sr, frame_ms=25, hop_ms=10):
    fr = frames(x, sr, frame_ms=frame_ms, hop_ms=hop_ms)
    if len(fr) == 0:
        return np.array([], dtype=np.float32)
    sc = np.sum(np.abs(np.diff(np.sign(fr), axis=1)) > 0, axis=1)
    return sc.astype(np.float32) / fr.shape[1]


def extract_features(x, sr, pause_start, pause_index):
    seg = speech_before(x, sr, pause_start, window_s=1.5)

    if len(seg) < sr // 10:
        return np.zeros(48, dtype=np.float32)

    fr    = frames(seg, sr, frame_ms=40, hop_ms=10)
    fr_25 = frames(seg, sr, frame_ms=25, hop_ms=10)

    # energy
    e = frame_energy_db(seg, sr)
    if len(e) == 0:
        e = np.array([-120.0], dtype=np.float32)

    e_min, e_max = e.min(), e.max()
    e_mean, e_std = e.mean(), e.std()

    e_last5  = e[-5:].mean()  if len(e) >= 5  else e_mean
    e_last15 = e[-15:].mean() if len(e) >= 15 else e_mean
    e_last30 = e[-30:].mean() if len(e) >= 30 else e_mean
    e_last50 = e[-50:].mean() if len(e) >= 50 else e_mean

    slope_10 = np.polyfit(np.arange(len(e[-10:])), e[-10:], 1)[0] if len(e) >= 10 else 0.0
    slope_30 = np.polyfit(np.arange(len(e[-30:])), e[-30:], 1)[0] if len(e) >= 30 else 0.0

    e_ratio_5      = e_last5 - e_mean
    e_ratio_15     = e_last15 - e_mean
    e_max_diff     = e_max - e_last5
    e_last5_relmin = e_last5 - e_min

    # pitch and voicing strength per frame
    pitch_vals, str_vals = [], []
    for f in fr:
        p, s = get_pitch_strength(f, sr)
        pitch_vals.append(p)
        str_vals.append(s)

    f0       = np.array(pitch_vals, dtype=np.float32)
    strength = np.array(str_vals,   dtype=np.float32)

    voiced_idx = np.where(f0 > 0)[0]
    voiced_f0  = f0[voiced_idx]

    vuv_ratio    = len(voiced_f0) / len(f0)       if len(f0) > 0 else 0.0
    vuv_ratio_50 = np.sum(f0[-50:] > 0) / min(50, len(f0)) if len(f0) > 0 else 0.0
    vuv_ratio_20 = np.sum(f0[-20:] > 0) / min(20, len(f0)) if len(f0) > 0 else 0.0

    str_mean     = strength.mean()                      if len(strength) > 0  else 0.0
    str_std      = strength.std()                       if len(strength) > 0  else 0.0
    str_last5    = strength[-5:].mean()                 if len(strength) >= 5  else str_mean
    str_last15   = strength[-15:].mean()                if len(strength) >= 15 else str_mean
    str_slope_10 = np.polyfit(np.arange(len(strength[-10:])), strength[-10:], 1)[0] if len(strength) >= 10 else 0.0
    str_slope_30 = np.polyfit(np.arange(len(strength[-30:])), strength[-30:], 1)[0] if len(strength) >= 30 else 0.0

    if len(voiced_f0) > 0:
        f0_mean  = voiced_f0.mean()
        f0_std   = voiced_f0.std()
        f0_last  = voiced_f0[-1]
        f0_last3 = voiced_f0[-3:].mean() if len(voiced_f0) >= 3 else f0_last
        f0_rel   = f0_last3 / f0_mean    if f0_mean > 0           else 1.0

        if len(voiced_f0) >= 5:
            f0_slope = np.polyfit(np.arange(5), voiced_f0[-5:], 1)[0]
        elif len(voiced_f0) >= 3:
            f0_slope = np.polyfit(np.arange(3), voiced_f0[-3:], 1)[0]
        else:
            f0_slope = 0.0

        f0_diff = np.mean(np.abs(np.diff(voiced_f0))) if len(voiced_f0) >= 2 else 0.0
    else:
        f0_mean = f0_std = f0_last = f0_last3 = f0_slope = f0_diff = 0.0
        f0_rel  = 1.0

    voicing_gap     = len(f0) - 1 - voiced_idx[-1] if len(voiced_idx) > 0 else len(f0)
    voicing_gap_sec = voicing_gap * 0.01

    # ZCR
    zcr = zcr_contour(seg, sr)
    if len(zcr) > 0:
        zcr_last10   = zcr[-10:].mean() if len(zcr) >= 10 else zcr.mean()
        zcr_last30   = zcr[-30:].mean() if len(zcr) >= 30 else zcr.mean()
        zcr_mean     = zcr.mean()
        zcr_std      = zcr.std()
        zcr_ratio_10 = zcr_last10 / (zcr_mean + 1e-6)
    else:
        zcr_last10 = zcr_last30 = zcr_mean = zcr_std = 0.0
        zcr_ratio_10 = 1.0

    gap_zcr = zcr[voiced_idx[-1] + 1:].mean() if (len(voiced_idx) > 0 and voiced_idx[-1] < len(zcr) - 1) else 0.0

    # voiced stretch lengths
    is_voiced = (f0 > 0).astype(int)
    diff      = np.diff(np.concatenate(([0], is_voiced, [0])))
    starts    = np.where(diff ==  1)[0]
    ends      = np.where(diff == -1)[0]
    stretches = ends - starts

    pitch_diff = 0.0
    e_slope    = 0.0
    if len(stretches) > 0:
        last_stretch  = stretches[-1]
        stretch_mean  = stretches.mean()
        stretch_ratio = last_stretch / stretch_mean if stretch_mean > 0 else 1.0
        stretch_max   = stretches.max()

        ls_f0 = f0[starts[-1]:ends[-1]]
        if len(ls_f0) >= 4:
            half       = len(ls_f0) // 2
            pitch_diff = ls_f0[-half:].mean() - ls_f0[:half].mean()

        ls_e = e[starts[-1]:ends[-1]]
        if len(ls_e) >= 3:
            e_slope = np.polyfit(np.arange(len(ls_e)), ls_e, 1)[0]
    else:
        last_stretch = stretch_ratio = stretch_max = 0.0

    # spectral centroid
    sc      = np.array([spectral_centroid(f, sr) for f in fr_25], dtype=np.float32)
    sc_mean = sc.mean()                if len(sc) > 0  else 0.0
    sc_std  = sc.std()                 if len(sc) > 0  else 0.0
    sc_l5   = sc[-5:].mean()           if len(sc) >= 5  else sc_mean
    sc_l15  = sc[-15:].mean()          if len(sc) >= 15 else sc_mean
    sc_sl10 = np.polyfit(np.arange(len(sc[-10:])), sc[-10:], 1)[0] if len(sc) >= 10 else 0.0
    sc_rat5 = sc_l5 / (sc_mean + 1e-6)

    return np.array([
        e_last5, e_last15, e_last30, e_last50, slope_10, slope_30,
        e_ratio_5, e_ratio_15, e_max_diff, e_std, e_last5_relmin,
        vuv_ratio, vuv_ratio_50, vuv_ratio_20, f0_mean, f0_std, f0_last,
        f0_last3, f0_rel, f0_slope, voicing_gap_sec, pitch_diff, f0_diff,
        str_mean, str_std, str_last5, str_last15, str_slope_10, str_slope_30,
        last_stretch * 0.01, stretch_ratio, stretch_max * 0.01, e_slope,
        zcr_last10, zcr_last30, zcr_mean, zcr_ratio_10, zcr_std, gap_zcr,
        sc_mean, sc_std, sc_l5, sc_l15, sc_sl10, sc_rat5,
        pause_start, float(pause_index), float(pause_index) / (pause_start + 1e-3),
    ], dtype=np.float32)


# replicates score.py logic on out-of-fold predictions
def evaluate(pauses, preds, budget=0.05):
    TIMEOUT = 1.6
    thresholds = np.round(np.arange(0.05, 1.0,  0.05), 3)
    delays     = np.round(np.arange(0.10, 1.65, 0.05), 3)

    for pz, p in zip(pauses, preds):
        pz["p"] = p

    best = None
    for t in thresholds:
        for d in delays:
            cut_set  = set()
            turn_set = set()
            lats     = []
            for pz in pauses:
                turn_set.add(pz["turn_id"])
                fires = pz["p"] >= t
                if pz["label"] == "hold":
                    if fires and d < pz["dur"]:
                        cut_set.add(pz["turn_id"])
                else:
                    lats.append(d if fires else TIMEOUT)
            cr  = len(cut_set) / max(1, len(turn_set))
            lat = float(np.mean(lats)) if lats else TIMEOUT
            if cr <= budget and (best is None or lat < best["latency"]):
                best = {"latency": lat, "cutoff": cr, "threshold": t, "delay": d}

    if best is None:
        best = {"latency": TIMEOUT, "cutoff": 0.0, "threshold": 1.0, "delay": TIMEOUT}

    y  = np.array([1 if p["label"] == "eot" else 0 for p in pauses])
    s  = np.array(preds)
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(s) + 1)
    n1, n0 = y.sum(), len(y) - y.sum()
    auc = ((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")
    best["auc"] = float(auc)
    return best


def run_cv(data_dir):
    rows = list(csv.DictReader(open(os.path.join(data_dir, "labels.csv"))))
    print(f"Loading {data_dir}...")

    cache = {}
    X, y, groups, pauses = [], [], [], []

    for r in rows:
        path = os.path.join(data_dir, r["audio_file"])
        if path not in cache:
            cache[path] = load_wav(path)
        x, sr = cache[path]
        X.append(extract_features(x, sr, float(r["pause_start"]), int(r["pause_index"])))
        y.append(1 if r["label"] == "eot" else 0)
        groups.append(r["turn_id"])
        pauses.append({
            "turn_id": r["turn_id"],
            "dur":     float(r["pause_end"]) - float(r["pause_start"]),
            "label":   r["label"],
        })

    X      = np.array(X)
    y      = np.array(y)
    groups = np.array(groups)

    gkf = GroupKFold(n_splits=5)

    lr  = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42))
    rf  = RandomForestClassifier(n_estimators=150, max_depth=8, class_weight="balanced", random_state=42)
    et  = ExtraTreesClassifier(n_estimators=150,   max_depth=8, class_weight="balanced", random_state=42)
    gb  = GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, random_state=42)

    ensemble = VotingClassifier(
        estimators=[("lr", lr), ("rf", rf), ("et", et), ("gb", gb)],
        voting="soft"
    )

    models = {
        "LogisticRegression": lr,
        "RandomForest_d8":    rf,
        "ExtraTrees_d8":      et,
        "GradientBoosting_d3": gb,
        "VotingEnsemble":     ensemble,
    }

    for name, model in models.items():
        oof = np.zeros(len(y))
        for train_idx, test_idx in gkf.split(X, y, groups):
            model.fit(X[train_idx], y[train_idx])
            oof[test_idx] = model.predict_proba(X[test_idx])[:, 1]
        res = evaluate(pauses, oof)
        print(f"[{name}] AUC={res['auc']:.3f}  lat={res['latency']*1000:.0f}ms  cut={res['cutoff']*100:.1f}%  thr={res['threshold']}  delay={res['delay']*1000:.0f}ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    args = parser.parse_args()
    run_cv(args.data_dir)
