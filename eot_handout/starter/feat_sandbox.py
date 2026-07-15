import os
import csv
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import GroupShuffleSplit
from features import load_wav, speech_before, frame_energy_db, f0_contour, frames

def zcr_contour(x, sr, frame_ms=25, hop_ms=10):
    fr = frames(x, sr, frame_ms=frame_ms, hop_ms=hop_ms)
    if len(fr) == 0:
        return np.array([], dtype=np.float32)
    # count sign changes
    sign_changes = np.sum(np.abs(np.diff(np.sign(fr), axis=1)) > 0, axis=1)
    return sign_changes.astype(np.float32) / fr.shape[1]

def extract_advanced_features(x, sr, pause_start):
    # Causal window of 1.5 seconds strictly before pause_start
    seg = speech_before(x, sr, pause_start, window_s=1.5)
    
    # Defaults in case segment is too short or empty
    features = []
    
    # If segment is too short, return zero array
    # Frame length is 25ms, hop is 10ms. At least 100ms (10 frames) is good.
    if len(seg) < sr // 10:
        # We need to output the exact same number of features. Let's design the feature vector length first.
        # Let's see how many features we extract in total.
        num_features = 27
        return np.zeros(num_features, dtype=np.float32)
    
    # 1. Energy Features
    e = frame_energy_db(seg, sr)
    if len(e) == 0:
        e = np.array([-120.0], dtype=np.float32)
    
    # Recent energy stats
    e_last5 = e[-5:].mean() if len(e) >= 5 else e.mean()
    e_last15 = e[-15:].mean() if len(e) >= 15 else e.mean()
    e_last30 = e[-30:].mean() if len(e) >= 30 else e.mean()
    e_last50 = e[-50:].mean() if len(e) >= 50 else e.mean()
    
    # Energy decay / slopes
    slope_10 = np.polyfit(np.arange(len(e[-10:])), e[-10:], 1)[0] if len(e) >= 10 else 0.0
    slope_30 = np.polyfit(np.arange(len(e[-30:])), e[-30:], 1)[0] if len(e) >= 30 else 0.0
    
    # Energy ratios
    e_ratio_5 = e_last5 - e.mean()
    e_ratio_15 = e_last15 - e.mean()
    e_max_diff = e.max() - e_last5
    e_std = e.std()
    
    # 2. Pitch / F0 Features
    f0 = f0_contour(seg, sr)
    voiced_idx = np.where(f0 > 0)[0]
    voiced_f0 = f0[voiced_idx]
    
    voiced_ratio_all = len(voiced_f0) / len(f0) if len(f0) > 0 else 0.0
    voiced_ratio_last50 = np.sum(f0[-50:] > 0) / min(50, len(f0)) if len(f0) > 0 else 0.0
    voiced_ratio_last20 = np.sum(f0[-20:] > 0) / min(20, len(f0)) if len(f0) > 0 else 0.0
    
    if len(voiced_f0) > 0:
        f0_mean = voiced_f0.mean()
        f0_std = voiced_f0.std()
        f0_last = voiced_f0[-1]
        f0_last3_mean = voiced_f0[-3:].mean() if len(voiced_f0) >= 3 else f0_last
        f0_rel_last3 = f0_last3_mean / f0_mean if f0_mean > 0 else 1.0
        
        # pitch slope on last 5 voiced frames
        if len(voiced_f0) >= 5:
            f0_slope_last5 = np.polyfit(np.arange(5), voiced_f0[-5:], 1)[0]
        elif len(voiced_f0) >= 3:
            f0_slope_last5 = np.polyfit(np.arange(3), voiced_f0[-3:], 1)[0]
        else:
            f0_slope_last5 = 0.0
    else:
        f0_mean = 0.0
        f0_std = 0.0
        f0_last = 0.0
        f0_last3_mean = 0.0
        f0_rel_last3 = 1.0
        f0_slope_last5 = 0.0
        
    # Voicing gap (how long ago voicing ended relative to pause start)
    voicing_gap = len(f0) - 1 - voiced_idx[-1] if len(voiced_idx) > 0 else len(f0)
    voicing_gap_sec = voicing_gap * 0.01 # HOP_MS = 10
    
    # 3. Temporal (voiced stretch duration)
    # A voiced stretch is a sequence of consecutive frames where F0 > 0
    is_voiced = (f0 > 0).astype(int)
    diff = np.diff(np.concatenate(([0], is_voiced, [0])))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    stretches = ends - starts
    
    if len(stretches) > 0:
        last_stretch = stretches[-1]
        stretch_mean = stretches.mean()
        stretch_ratio = last_stretch / stretch_mean if stretch_mean > 0 else 1.0
        stretch_max = stretches.max()
    else:
        last_stretch = 0.0
        stretch_ratio = 1.0
        stretch_max = 0.0
        
    # 4. Zero Crossing Rate (ZCR) Features
    zcr = zcr_contour(seg, sr)
    if len(zcr) > 0:
        zcr_last10 = zcr[-10:].mean() if len(zcr) >= 10 else zcr.mean()
        zcr_last30 = zcr[-30:].mean() if len(zcr) >= 30 else zcr.mean()
        zcr_mean = zcr.mean()
        zcr_ratio_10 = zcr_last10 / (zcr_mean + 1e-6)
    else:
        zcr_last10 = 0.0
        zcr_last30 = 0.0
        zcr_mean = 0.0
        zcr_ratio_10 = 1.0
        
    features = [
        # Energy features (10)
        e_last5, e_last15, e_last30, e_last50,
        slope_10, slope_30,
        e_ratio_5, e_ratio_15, e_max_diff, e_std,
        # Pitch features (10)
        voiced_ratio_all, voiced_ratio_last50, voiced_ratio_last20,
        f0_mean, f0_std, f0_last, f0_last3_mean, f0_rel_last3, f0_slope_last5,
        voicing_gap_sec,
        # Temporal features (3)
        last_stretch * 0.01, stretch_ratio, stretch_max * 0.01,
        # ZCR features (4)
        zcr_last10, zcr_last30, zcr_mean, zcr_ratio_10
    ]
    
    return np.array(features, dtype=np.float32)

def main():
    data_dir = "../eot_data/english"
    rows = list(csv.DictReader(open(os.path.join(data_dir, "labels.csv"))))
    
    print("Extracting features from", len(rows), "rows...")
    cache = {}
    X, y, groups, keys = [], [], [], []
    for i, r in enumerate(rows):
        path = os.path.join(data_dir, r["audio_file"])
        if path not in cache:
            cache[path] = load_wav(path)
        x, sr = cache[path]
        feat = extract_advanced_features(x, sr, float(r["pause_start"]))
        X.append(feat)
        y.append(1 if r["label"] == "eot" else 0)
        groups.append(r["turn_id"])
        keys.append((r["turn_id"], r["pause_index"]))
        if (i+1) % 50 == 0:
            print(f"Processed {i+1}/{len(rows)}")
            
    X = np.array(X)
    y = np.array(y)
    groups = np.array(groups)
    
    print("Features shape:", X.shape)
    print("Check for NaNs:", np.isnan(X).sum())
    print("Check for Infs:", np.isinf(X).sum())
    
    # Let's perform cross-validation (Group K-Fold or Group Shuffle Split)
    # We will try a few classifiers
    gss = GroupShuffleSplit(n_splits=5, test_size=0.25, random_state=42)
    
    models = {
        "LogisticRegression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(n_estimators=100, max_depth=6, class_weight="balanced", random_state=42),
        "GradientBoosting": GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=42)
    }
    
    for name, clf in models.items():
        accs = []
        for train_idx, test_idx in gss.split(X, y, groups):
            clf.fit(X[train_idx], y[train_idx])
            accs.append(clf.score(X[test_idx], y[test_idx]))
        print(f"{name} Held-out Turn Accuracy: {np.mean(accs):.3f} +/- {np.std(accs):.3f}")

if __name__ == "__main__":
    main()
