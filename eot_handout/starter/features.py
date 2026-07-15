import numpy as np
import soundfile as sf

FRAME_MS = 25
HOP_MS = 10

def load_wav(path):
    x, sr = sf.read(path, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x, sr

def speech_before(x, sr, pause_start, window_s=1.5):
    """The last `window_s` seconds of audio strictly before the pause."""
    end = int(pause_start * sr)
    start = max(0, end - int(window_s * sr))
    return x[start:end]

def frames(x, sr, frame_ms=FRAME_MS, hop_ms=HOP_MS):
    fl = int(sr * frame_ms / 1000)
    hp = int(sr * hop_ms / 1000)
    if len(x) < fl:
        return np.empty((0, fl), dtype=np.float32)
    n = 1 + (len(x) - fl) // hp
    idx = np.arange(fl)[None, :] + hp * np.arange(n)[:, None]
    return x[idx]

def frame_energy_db(x, sr):
    fr = frames(x, sr)
    rms = np.sqrt(np.mean(fr ** 2, axis=1) + 1e-12)
    return 20 * np.log10(rms + 1e-12)

def calc_pitch_voicing(frame, sr, fmin=60.0, fmax=400.0):
    """Computes pitch (F0) and voicing strength using autocorrelation."""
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

def calc_spectral_centroid(frame, sr):
    """Estimates the spectral centroid of a windowed frame."""
    n = len(frame)
    if n == 0:
        return 0.0
    w = frame * np.hanning(n)
    fft_val = np.abs(np.fft.rfft(w))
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

def extract_features(x, sr, pause_start, pause_index):
    """Extracts a 48-dimensional causal feature vector strictly prior to pause_start."""
    seg = speech_before(x, sr, pause_start, window_s=1.5)
    num_feats = 48
    
    # Fallback for short segments
    if len(seg) < sr // 10:
        return np.zeros(num_feats, dtype=np.float32)
    
    # Framing
    fr = frames(seg, sr, frame_ms=40, hop_ms=10) # 40ms for pitch
    fr_25 = frames(seg, sr, frame_ms=25, hop_ms=10) # 25ms for spectral centroid
    
    # 1. Loudness/Energy
    e = frame_energy_db(seg, sr)
    if len(e) == 0:
        e = np.array([-120.0], dtype=np.float32)
    
    e_min, e_max = e.min(), e.max()
    e_mean, e_std = e.mean(), e.std()
    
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
    
    # 2. Pitch & Periodicity/Voicing Strength
    pitch_vals, str_vals = [], []
    for f in fr:
        p, s = calc_pitch_voicing(f, sr)
        pitch_vals.append(p)
        str_vals.append(s)
        
    f0 = np.array(pitch_vals, dtype=np.float32)
    strength = np.array(str_vals, dtype=np.float32)
    voiced_idx = np.where(f0 > 0)[0]
    voiced_f0 = f0[voiced_idx]
    
    vuv_ratio = len(voiced_f0) / len(f0) if len(f0) > 0 else 0.0
    vuv_ratio_50 = np.sum(f0[-50:] > 0) / min(50, len(f0)) if len(f0) > 0 else 0.0
    vuv_ratio_20 = np.sum(f0[-20:] > 0) / min(20, len(f0)) if len(f0) > 0 else 0.0
    
    str_mean = strength.mean() if len(strength) > 0 else 0.0
    str_std = strength.std() if len(strength) > 0 else 0.0
    str_last5 = strength[-5:].mean() if len(strength) >= 5 else str_mean
    str_last15 = strength[-15:].mean() if len(strength) >= 15 else str_mean
    str_slope_10 = np.polyfit(np.arange(len(strength[-10:])), strength[-10:], 1)[0] if len(strength) >= 10 else 0.0
    str_slope_30 = np.polyfit(np.arange(len(strength[-30:])), strength[-30:], 1)[0] if len(strength) >= 30 else 0.0
    
    if len(voiced_f0) > 0:
        f0_mean, f0_std = voiced_f0.mean(), voiced_f0.std()
        f0_last = voiced_f0[-1]
        f0_last3 = voiced_f0[-3:].mean() if len(voiced_f0) >= 3 else f0_last
        f0_rel_last3 = f0_last3 / f0_mean if f0_mean > 0 else 1.0
        
        if len(voiced_f0) >= 5:
            f0_slope_last5 = np.polyfit(np.arange(5), voiced_f0[-5:], 1)[0]
        elif len(voiced_f0) >= 3:
            f0_slope_last5 = np.polyfit(np.arange(3), voiced_f0[-3:], 1)[0]
        else:
            f0_slope_last5 = 0.0
        f0_diff_mean = np.mean(np.abs(np.diff(voiced_f0))) if len(voiced_f0) >= 2 else 0.0
    else:
        f0_mean = f0_std = f0_last = f0_last3 = f0_diff_mean = 0.0
        f0_rel_last3 = 1.0
        f0_slope_last5 = 0.0
        
    voicing_gap = len(f0) - 1 - voiced_idx[-1] if len(voiced_idx) > 0 else len(f0)
    voicing_gap_sec = voicing_gap * 0.01
    
    # 3. ZCR
    zcr = zcr_contour(seg, sr)
    if len(zcr) > 0:
        zcr_last10 = zcr[-10:].mean() if len(zcr) >= 10 else zcr.mean()
        zcr_last30 = zcr[-30:].mean() if len(zcr) >= 30 else zcr.mean()
        zcr_mean, zcr_std = zcr.mean(), zcr.std()
        zcr_ratio_10 = zcr_last10 / (zcr_mean + 1e-6)
    else:
        zcr_last10 = zcr_last30 = zcr_mean = zcr_std = 0.0
        zcr_ratio_10 = 1.0
        
    gap_zcr = zcr[voiced_idx[-1] + 1:].mean() if (len(voiced_idx) > 0 and voiced_idx[-1] < len(zcr) - 1) else 0.0
    
    # 4. Temporal/Voiced Stretches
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
        last_stretch = stretch_max = 0.0
        stretch_ratio = 1.0
        
    # 5. Spectral Centroid
    sc_vals = [calc_spectral_centroid(frame, sr) for frame in fr_25]
    sc = np.array(sc_vals, dtype=np.float32)
    sc_mean = sc.mean() if len(sc) > 0 else 0.0
    sc_std = sc.std() if len(sc) > 0 else 0.0
    sc_last5 = sc[-5:].mean() if len(sc) >= 5 else sc_mean
    sc_last15 = sc[-15:].mean() if len(sc) >= 15 else sc_mean
    sc_slope_10 = np.polyfit(np.arange(len(sc[-10:])), sc[-10:], 1)[0] if len(sc) >= 10 else 0.0
    sc_ratio_5 = sc_last5 / (sc_mean + 1e-6)
    
    return np.array([
        # Loudness
        e_last5, e_last15, e_last30, e_last50, slope_10, slope_30,
        e_ratio_5, e_ratio_15, e_max_diff, e_std, e_last5_rel_min,
        # Pitch
        vuv_ratio, vuv_ratio_50, vuv_ratio_20, f0_mean, f0_std, f0_last,
        f0_last3, f0_rel_last3, f0_slope_last5, voicing_gap_sec,
        pitch_diff_last_stretch, f0_diff_mean,
        # Periodicity strength
        str_mean, str_std, str_last5, str_last15, str_slope_10, str_slope_30,
        # Stretches
        last_stretch * 0.01, stretch_ratio, stretch_max * 0.01, energy_slope_last_stretch,
        # ZCR
        zcr_last10, zcr_last30, zcr_mean, zcr_ratio_10, zcr_std, gap_zcr,
        # Spectral Centroid
        sc_mean, sc_std, sc_last5, sc_last15, sc_slope_10, sc_ratio_5,
        # Context
        pause_start, float(pause_index), float(pause_index) / (pause_start + 1e-3)
    ], dtype=np.float32)
