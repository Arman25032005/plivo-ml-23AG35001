import os
import csv
import pickle
import argparse
import numpy as np

from features import load_wav, extract_features

def run_predictions(data_dir, output_csv):
    # Detect language and set checkpoint path
    lang = "hindi" if "hindi" in data_dir.lower() else "english"
    checkpoint_path = os.path.join(os.path.dirname(__file__), f"model_{lang}.pkl")
    
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Model file {checkpoint_path} not found. Train it first by running train.py.")
        
    print(f"Loading EOT classifier for {lang} from {checkpoint_path}...")
    with open(checkpoint_path, "rb") as f:
        model = pickle.load(f)
        
    csv_path = os.path.join(data_dir, "labels.csv")
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
        
    wav_cache = {}
    X, keys = [], []
    
    for r in rows:
        audio_path = os.path.join(data_dir, r["audio_file"])
        if audio_path not in wav_cache:
            wav_cache[audio_path] = load_wav(audio_path)
            
        x, sr = wav_cache[audio_path]
        feat = extract_features(x, sr, float(r["pause_start"]), int(r["pause_index"]))
        X.append(feat)
        keys.append((r["turn_id"], r["pause_index"]))
        
    X = np.array(X)
    probs = model.predict_proba(X)[:, 1]
    
    # Save predictions
    with open(output_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["turn_id", "pause_index", "p_eot"])
        for (tid, p_idx), p_val in zip(keys, probs):
            w.writerow([tid, p_idx, f"{p_val:.4f}"])
            
    print(f"Predictions saved to {output_csv}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True, help="Path to the dataset directory")
    parser.add_argument("--out", default="predictions.csv", help="Path to save output predictions CSV")
    args = parser.parse_args()
    
    run_predictions(args.data_dir, args.out)
