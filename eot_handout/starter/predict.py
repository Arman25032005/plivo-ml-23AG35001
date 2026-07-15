import os
import csv
import pickle
import argparse
import numpy as np

from features import load_wav, extract_features

def run_predictions(data_dir, output_csv):
    lang = "hindi" if "hindi" in data_dir.lower() else "english"
    checkpoint_path = os.path.join(os.path.dirname(__file__), f"model_{lang}.pkl")

    print(f"Loading {lang} model...")
    with open(checkpoint_path, "rb") as f:
        model = pickle.load(f)

    csv_path = os.path.join(data_dir, "labels.csv")
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))

    cache = {}
    X, keys = [], []

    for r in rows:
        audio_path = os.path.join(data_dir, r["audio_file"])
        if audio_path not in cache:
            cache[audio_path] = load_wav(audio_path)

        x, sr = cache[audio_path]
        feat = extract_features(x, sr, float(r["pause_start"]), int(r["pause_index"]))
        X.append(feat)
        keys.append((r["turn_id"], r["pause_index"]))

    X = np.array(X)
    probs = model.predict_proba(X)[:, 1]

    with open(output_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["turn_id", "pause_index", "p_eot"])
        for (tid, p_idx), p_val in zip(keys, probs):
            w.writerow([tid, p_idx, f"{p_val:.4f}"])

    print(f"Predictions saved to {output_csv}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--out", default="predictions.csv")
    args = parser.parse_args()

    run_predictions(args.data_dir, args.out)
