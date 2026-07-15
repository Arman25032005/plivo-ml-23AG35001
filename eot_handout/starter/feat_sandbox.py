import os
import csv
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import GroupShuffleSplit

from features import load_wav, speech_before, frame_energy_db, frames, calc_pitch_voicing


# quick ZCR helper - didn't put this in features.py yet
def zcr_contour(x, sr, frame_ms=25, hop_ms=10):
    fr = frames(x, sr, frame_ms=frame_ms, hop_ms=hop_ms)
    if len(fr) == 0:
        return np.array([], dtype=np.float32)
    sign_changes = np.sum(np.abs(np.diff(np.sign(fr), axis=1)) > 0, axis=1)
    return sign_changes.astype(np.float32) / fr.shape[1]


def get_f0(seg, sr):
    # compute F0 per frame using 40ms frames (longer = more reliable pitch)
    fr = frames(seg, sr, frame_ms=40, hop_ms=10)
    pitch_vals = []
    for f in fr:
        p, _ = calc_pitch_voicing(f, sr)
        pitch_vals.append(p)
    return np.array(pitch_vals, dtype=np.float32)


def extract_features(x, sr, pause_start):
    seg = speech_before(x, sr, pause_start, window_s=1.5)

    if len(seg) < sr // 10:
        return np.zeros(27, dtype=np.float32)

    # energy
    e = frame_energy_db(seg, sr)
    if len(e) == 0:
        e = np.array([-120.0], dtype=np.float32)

    e_last5  = e[-5:].mean()  if len(e) >= 5  else e.mean()
    e_last15 = e[-15:].mean() if len(e) >= 15 else e.mean()
    e_last30 = e[-30:].mean() if len(e) >= 30 else e.mean()
    e_last50 = e[-50:].mean() if len(e) >= 50 else e.mean()

    slope_10 = np.polyfit(np.arange(len(e[-10:])), e[-10:], 1)[0] if len(e) >= 10 else 0.0
    slope_30 = np.polyfit(np.arange(len(e[-30:])), e[-30:], 1)[0] if len(e) >= 30 else 0.0

    e_ratio_5  = e_last5  - e.mean()
    e_ratio_15 = e_last15 - e.mean()
    e_max_diff = e.max() - e_last5
    e_std = e.std()

    # pitch
    f0 = get_f0(seg, sr)
    voiced_idx = np.where(f0 > 0)[0]
    voiced_f0  = f0[voiced_idx]

    voiced_ratio_all    = len(voiced_f0) / len(f0) if len(f0) > 0 else 0.0
    voiced_ratio_last50 = np.sum(f0[-50:] > 0) / min(50, len(f0)) if len(f0) > 0 else 0.0
    voiced_ratio_last20 = np.sum(f0[-20:] > 0) / min(20, len(f0)) if len(f0) > 0 else 0.0

    if len(voiced_f0) > 0:
        f0_mean      = voiced_f0.mean()
        f0_std       = voiced_f0.std()
        f0_last      = voiced_f0[-1]
        f0_last3     = voiced_f0[-3:].mean() if len(voiced_f0) >= 3 else f0_last
        f0_rel_last3 = f0_last3 / f0_mean if f0_mean > 0 else 1.0

        if len(voiced_f0) >= 5:
            f0_slope = np.polyfit(np.arange(5), voiced_f0[-5:], 1)[0]
        elif len(voiced_f0) >= 3:
            f0_slope = np.polyfit(np.arange(3), voiced_f0[-3:], 1)[0]
        else:
            f0_slope = 0.0
    else:
        f0_mean = f0_std = f0_last = f0_last3 = f0_slope = 0.0
        f0_rel_last3 = 1.0

    voicing_gap     = len(f0) - 1 - voiced_idx[-1] if len(voiced_idx) > 0 else len(f0)
    voicing_gap_sec = voicing_gap * 0.01

    # voiced stretch durations
    is_voiced = (f0 > 0).astype(int)
    diff      = np.diff(np.concatenate(([0], is_voiced, [0])))
    starts    = np.where(diff ==  1)[0]
    ends      = np.where(diff == -1)[0]
    stretches = ends - starts

    if len(stretches) > 0:
        last_stretch  = stretches[-1]
        stretch_mean  = stretches.mean()
        stretch_ratio = last_stretch / stretch_mean if stretch_mean > 0 else 1.0
        stretch_max   = stretches.max()
    else:
        last_stretch = stretch_ratio = stretch_max = 0.0

    # ZCR
    zcr = zcr_contour(seg, sr)
    if len(zcr) > 0:
        zcr_last10   = zcr[-10:].mean() if len(zcr) >= 10 else zcr.mean()
        zcr_last30   = zcr[-30:].mean() if len(zcr) >= 30 else zcr.mean()
        zcr_mean     = zcr.mean()
        zcr_ratio_10 = zcr_last10 / (zcr_mean + 1e-6)
    else:
        zcr_last10 = zcr_last30 = zcr_mean = 0.0
        zcr_ratio_10 = 1.0

    return np.array([
        e_last5, e_last15, e_last30, e_last50,
        slope_10, slope_30,
        e_ratio_5, e_ratio_15, e_max_diff, e_std,
        voiced_ratio_all, voiced_ratio_last50, voiced_ratio_last20,
        f0_mean, f0_std, f0_last, f0_last3, f0_rel_last3, f0_slope,
        voicing_gap_sec,
        last_stretch * 0.01, stretch_ratio, stretch_max * 0.01,
        zcr_last10, zcr_last30, zcr_mean, zcr_ratio_10,
    ], dtype=np.float32)


def main():
    data_dir = "../eot_data/english"
    rows = list(csv.DictReader(open(os.path.join(data_dir, "labels.csv"))))

    print(f"Extracting features from {len(rows)} rows...")
    cache = {}
    X, y, groups = [], [], []

    for i, r in enumerate(rows):
        path = os.path.join(data_dir, r["audio_file"])
        if path not in cache:
            cache[path] = load_wav(path)
        x, sr = cache[path]
        X.append(extract_features(x, sr, float(r["pause_start"])))
        y.append(1 if r["label"] == "eot" else 0)
        groups.append(r["turn_id"])
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(rows)} done")

    X = np.array(X)
    y = np.array(y)
    groups = np.array(groups)

    print("Feature matrix:", X.shape)
    print("NaNs:", np.isnan(X).sum(), " Infs:", np.isinf(X).sum())

    gss = GroupShuffleSplit(n_splits=5, test_size=0.25, random_state=42)

    models = {
        "LogisticRegression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "RandomForest":       RandomForestClassifier(n_estimators=100, max_depth=6, class_weight="balanced", random_state=42),
        "GradientBoosting":   GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=42),
    }

    for name, clf in models.items():
        accs = []
        for train_idx, test_idx in gss.split(X, y, groups):
            clf.fit(X[train_idx], y[train_idx])
            accs.append(clf.score(X[test_idx], y[test_idx]))
        print(f"{name}: {np.mean(accs):.3f} +/- {np.std(accs):.3f}")


if __name__ == "__main__":
    main()
