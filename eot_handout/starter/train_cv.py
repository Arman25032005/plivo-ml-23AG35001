import os
import csv
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from features import load_wav, speech_before, frame_energy_db, frames

def get_pitch_and_strength(frame, sr, fmin=60.0, fmax=400.0):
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
    windowed = frame * np.hanning(n)
    fft_val = np.abs(np.fft.rfft(windowed))
    freqs = np.fft.rfftfreq(n, 1.0/sr)
    sum_fft = np.sum(fft_val)
    if sum_fft < 1e-6:
        return 0.0
    return float(np.sum(freqs * fft_val) / sum_fft)

def zcr_contour(x, sr, frame_ms=25, hop_ms=10):
    fr = frames(x, sr, frame_ms=frame_ms, hop_ms=hop_ms)
    if len(fr) == 0:
        return np.array([], dtype=np.float32)
    sign_changes = np.sum(np.abs(np.diff(np.sign(fr), axis=1)) > 0, axis=1)
    return sign_changes.astype(np.float32) / fr.shape[1]

def extract_advanced_features(x, sr, pause_start, pause_index):
    seg = speech_before(x, sr, pause_start, window_s=1.5)
    num_features = 48  # expanded feature vector
    
    if len(seg) < sr // 10:
        return np.zeros(num_features, dtype=np.float32)
    
    # Get framed segments
    fr = frames(seg, sr, frame_ms=40, hop_ms=10) # 40ms frames for pitch
    fr_25 = frames(seg, sr, frame_ms=25, hop_ms=10) # 25ms frames for energy & ZCR
    
    # 1. Energy Features
    e = frame_energy_db(seg, sr)
    if len(e) == 0:
        e = np.array([-120.0], dtype=np.float32)
    
    e_min = e.min()
    e_max = e.max()
    e_mean = e.mean()
    e_std = e.std()
    
    e_last5 = e[-5:].mean() if len(e) >= 5 else e_mean
    e_last15 = e[-15:].mean() if len(e) >= 15 else e_mean
    e_last30 = e[-30:].mean() if len(e) >= 30 else e_mean
    e_last50 = e[-50:].mean() if len(e) >= 50 else e_mean
    
    slope_10 = np.polyfit(np.arange(len(e[-10:])), e[-10:], 1)[0] if len(e) >= 10 else 0.0
    slope_30 = np.polyfit(np.arange(len(e[-30:])), e[-30:], 1)[0] if len(e) >= 30 else 0.0
    
    e_ratio_5 = e_last5 - e_mean
    e_ratio_15 = e_last15 - e_mean
    e_max_diff = e_max - e_last5
    e_last5_rel_min = e_last5 - e_min
    
    # 2. Pitch / F0 and Voicing Strength Features
    pitch_vals = []
    strength_vals = []
    for f in fr:
        p, s = get_pitch_and_strength(f, sr)
        pitch_vals.append(p)
        strength_vals.append(s)
        
    f0 = np.array(pitch_vals, dtype=np.float32)
    strength = np.array(strength_vals, dtype=np.float32)
    
    voiced_idx = np.where(f0 > 0)[0]
    voiced_f0 = f0[voiced_idx]
    
    voiced_ratio_all = len(voiced_f0) / len(f0) if len(f0) > 0 else 0.0
    voiced_ratio_last50 = np.sum(f0[-50:] > 0) / min(50, len(f0)) if len(f0) > 0 else 0.0
    voiced_ratio_last20 = np.sum(f0[-20:] > 0) / min(20, len(f0)) if len(f0) > 0 else 0.0
    
    # Voicing strength statistics
    str_mean = strength.mean() if len(strength) > 0 else 0.0
    str_std = strength.std() if len(strength) > 0 else 0.0
    str_last5 = strength[-5:].mean() if len(strength) >= 5 else str_mean
    str_last15 = strength[-15:].mean() if len(strength) >= 15 else str_mean
    str_slope_10 = np.polyfit(np.arange(len(strength[-10:])), strength[-10:], 1)[0] if len(strength) >= 10 else 0.0
    str_slope_30 = np.polyfit(np.arange(len(strength[-30:])), strength[-30:], 1)[0] if len(strength) >= 30 else 0.0
    
    if len(voiced_f0) > 0:
        f0_mean = voiced_f0.mean()
        f0_std = voiced_f0.std()
        f0_last = voiced_f0[-1]
        f0_last3_mean = voiced_f0[-3:].mean() if len(voiced_f0) >= 3 else f0_last
        f0_rel_last3 = f0_last3_mean / f0_mean if f0_mean > 0 else 1.0
        
        if len(voiced_f0) >= 5:
            f0_slope_last5 = np.polyfit(np.arange(5), voiced_f0[-5:], 1)[0]
        elif len(voiced_f0) >= 3:
            f0_slope_last5 = np.polyfit(np.arange(3), voiced_f0[-3:], 1)[0]
        else:
            f0_slope_last5 = 0.0
            
        f0_diff_mean = np.mean(np.abs(np.diff(voiced_f0))) if len(voiced_f0) >= 2 else 0.0
    else:
        f0_mean = 0.0
        f0_std = 0.0
        f0_last = 0.0
        f0_last3_mean = 0.0
        f0_rel_last3 = 1.0
        f0_slope_last5 = 0.0
        f0_diff_mean = 0.0
        
    voicing_gap = len(f0) - 1 - voiced_idx[-1] if len(voiced_idx) > 0 else len(f0)
    voicing_gap_sec = voicing_gap * 0.01
    
    # 3. Zero Crossing Rate (ZCR) Features
    zcr = zcr_contour(seg, sr)
    if len(zcr) > 0:
        zcr_last10 = zcr[-10:].mean() if len(zcr) >= 10 else zcr.mean()
        zcr_last30 = zcr[-30:].mean() if len(zcr) >= 30 else zcr.mean()
        zcr_mean = zcr.mean()
        zcr_ratio_10 = zcr_last10 / (zcr_mean + 1e-6)
        zcr_std = zcr.std()
    else:
        zcr_last10 = 0.0
        zcr_last30 = 0.0
        zcr_mean = 0.0
        zcr_ratio_10 = 1.0
        zcr_std = 0.0
        
    gap_zcr = 0.0
    if len(voiced_idx) > 0 and voiced_idx[-1] < len(zcr) - 1:
        gap_zcr = zcr[voiced_idx[-1] + 1:].mean()
        
    # 4. Temporal Features
    is_voiced = (f0 > 0).astype(int)
    diff = np.diff(np.concatenate(([0], is_voiced, [0])))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    stretches = ends - starts
    
    pitch_diff_last_stretch = 0.0
    energy_slope_last_stretch = 0.0
    if len(stretches) > 0:
        last_stretch = stretches[-1]
        stretch_mean = stretches.mean()
        stretch_ratio = last_stretch / stretch_mean if stretch_mean > 0 else 1.0
        stretch_max = stretches.max()
        
        last_stretch_f0 = f0[starts[-1]:ends[-1]]
        if len(last_stretch_f0) >= 4:
            half = len(last_stretch_f0) // 2
            pitch_diff_last_stretch = last_stretch_f0[-half:].mean() - last_stretch_f0[:half].mean()
            
        last_stretch_energy = e[starts[-1]:ends[-1]]
        if len(last_stretch_energy) >= 3:
            energy_slope_last_stretch = np.polyfit(np.arange(len(last_stretch_energy)), last_stretch_energy, 1)[0]
    else:
        last_stretch = 0.0
        stretch_ratio = 1.0
        stretch_max = 0.0
        
    # 5. Spectral Centroid Features
    sc_vals = [spectral_centroid(frame, sr) for frame in fr_25]
    sc = np.array(sc_vals, dtype=np.float32)
    sc_mean = sc.mean() if len(sc) > 0 else 0.0
    sc_std = sc.std() if len(sc) > 0 else 0.0
    sc_last5 = sc[-5:].mean() if len(sc) >= 5 else sc_mean
    sc_last15 = sc[-15:].mean() if len(sc) >= 15 else sc_mean
    sc_slope_10 = np.polyfit(np.arange(len(sc[-10:])), sc[-10:], 1)[0] if len(sc) >= 10 else 0.0
    sc_ratio_5 = sc_last5 / (sc_mean + 1e-6)
    
    features = [
        # Energy features (11)
        e_last5, e_last15, e_last30, e_last50,
        slope_10, slope_30,
        e_ratio_5, e_ratio_15, e_max_diff, e_std, e_last5_rel_min,
        # Pitch features (12)
        voiced_ratio_all, voiced_ratio_last50, voiced_ratio_last20,
        f0_mean, f0_std, f0_last, f0_last3_mean, f0_rel_last3, f0_slope_last5,
        voicing_gap_sec, pitch_diff_last_stretch, f0_diff_mean,
        # Voicing strength features (6)
        str_mean, str_std, str_last5, str_last15, str_slope_10, str_slope_30,
        # Temporal features (4)
        last_stretch * 0.01, stretch_ratio, stretch_max * 0.01, energy_slope_last_stretch,
        # ZCR features (6)
        zcr_last10, zcr_last30, zcr_mean, zcr_ratio_10, zcr_std, gap_zcr,
        # Spectral Centroid features (6)
        sc_mean, sc_std, sc_last5, sc_last15, sc_slope_10, sc_ratio_5,
        # Metadata context features (3)
        pause_start, float(pause_index), float(pause_index) / (pause_start + 1e-3)
    ]
    
    return np.array(features, dtype=np.float32)

def evaluate_predictions(pauses, p_preds, budget=0.05):
    TIMEOUT_S = 1.6
    THRESHOLDS = np.round(np.arange(0.05, 1.0, 0.05), 3)
    DELAYS = np.round(np.arange(0.10, 1.65, 0.05), 3)
    
    for pz, p in zip(pauses, p_preds):
        pz["p"] = p
        
    best = None
    for t in THRESHOLDS:
        for d in DELAYS:
            turns_cut = set()
            turn_ids = set()
            latencies = []
            for pz in pauses:
                turn_ids.add(pz["turn_id"])
                fires = pz["p"] >= t
                if pz["label"] == "hold":
                    if fires and d < pz["dur"]:
                        turns_cut.add(pz["turn_id"])
                else:
                    latencies.append(d if fires else TIMEOUT_S)
            
            cutoff_rate = len(turns_cut) / max(1, len(turn_ids))
            lat = float(np.mean(latencies)) if latencies else TIMEOUT_S
            
            if cutoff_rate <= budget and (best is None or lat < best["latency"]):
                best = {"latency": lat, "cutoff": cutoff_rate, "threshold": t, "delay": d}
                
    if best is None:
        best = {"latency": TIMEOUT_S, "cutoff": 0.0, "threshold": 1.0, "delay": TIMEOUT_S}
        
    y = np.array([1 if p["label"] == "eot" else 0 for p in pauses])
    s = np.array(p_preds)
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(s) + 1)
    n1, n0 = y.sum(), len(y) - y.sum()
    auc = ((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")
    best["auc"] = float(auc)
    
    return best

def run_cv(data_dir):
    rows = list(csv.DictReader(open(os.path.join(data_dir, "labels.csv"))))
    
    print(f"Loading data from {data_dir}...")
    cache = {}
    X, y, groups = [], [], []
    pauses = []
    
    for r in rows:
        path = os.path.join(data_dir, r["audio_file"])
        if path not in cache:
            cache[path] = load_wav(path)
        x, sr = cache[path]
        feat = extract_advanced_features(x, sr, float(r["pause_start"]), int(r["pause_index"]))
        X.append(feat)
        y.append(1 if r["label"] == "eot" else 0)
        groups.append(r["turn_id"])
        pauses.append({
            "turn_id": r["turn_id"],
            "dur": float(r["pause_end"]) - float(r["pause_start"]),
            "label": r["label"],
        })
        
    X = np.array(X)
    y = np.array(y)
    groups = np.array(groups)
    
    # 5-Fold GroupKFold
    gkf = GroupKFold(n_splits=5)
    
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42))
    rf_d8 = RandomForestClassifier(n_estimators=150, max_depth=8, class_weight="balanced", random_state=42)
    et_d8 = ExtraTreesClassifier(n_estimators=150, max_depth=8, class_weight="balanced", random_state=42)
    gb_d3 = GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, random_state=42)
    
    ensemble = VotingClassifier(
        estimators=[
            ('lr', lr),
            ('rf', rf_d8),
            ('et', et_d8),
            ('gb', gb_d3)
        ],
        voting='soft'
    )
    
    models = {
        "LogisticRegression": lr,
        "RandomForest_d8": rf_d8,
        "ExtraTrees_d8": et_d8,
        "GradientBoosting_d3": gb_d3,
        "VotingEnsemble": ensemble
    }
    
    for name, model in models.items():
        oof_preds = np.zeros(len(y))
        for train_idx, test_idx in gkf.split(X, y, groups):
            model.fit(X[train_idx], y[train_idx])
            oof_preds[test_idx] = model.predict_proba(X[test_idx])[:, 1]
            
        res = evaluate_predictions(pauses, oof_preds)
        print(f"[{name}] AUC: {res['auc']:.3f} | Latency: {res['latency']*1000:.0f} ms | Cutoff: {res['cutoff']*100:.1f}% | OpPoint: threshold={res['threshold']}, delay={res['delay']*1000:.0f} ms")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    args = parser.parse_args()
    run_cv(args.data_dir)
