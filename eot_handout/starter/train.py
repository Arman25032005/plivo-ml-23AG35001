import os
import csv
import pickle
import argparse
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier, VotingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from features import load_wav, extract_features

def train_model(data_dir, output_csv):
    # Load labels
    csv_path = os.path.join(data_dir, "labels.csv")
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
        
    lang = "hindi" if "hindi" in data_dir.lower() else "english"
    print(f"Loading files and extracting features for {lang}...")
    
    # Simple cache to avoid reloading the same wav file multiple times
    wav_cache = {}
    X, y, keys = [], [], []
    
    for r in rows:
        audio_path = os.path.join(data_dir, r["audio_file"])
        if audio_path not in wav_cache:
            wav_cache[audio_path] = load_wav(audio_path)
            
        x, sr = wav_cache[audio_path]
        
        # Call the feature extractor from features.py
        feat = extract_features(x, sr, float(r["pause_start"]), int(r["pause_index"]))
        X.append(feat)
        y.append(1 if r["label"] == "eot" else 0)
        keys.append((r["turn_id"], r["pause_index"]))
        
    X = np.array(X)
    y = np.array(y)
    
    # Initialize our estimators
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42))
    rf = RandomForestClassifier(n_estimators=150, max_depth=8, class_weight="balanced", random_state=42)
    et = ExtraTreesClassifier(n_estimators=150, max_depth=8, class_weight="balanced", random_state=42)
    gb = GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, random_state=42)
    
    # Define soft voting classifier
    model = VotingClassifier(
        estimators=[
            ('lr', lr),
            ('rf', rf),
            ('et', et),
            ('gb', gb)
        ],
        voting='soft'
    )
    
    print(f"Training ensemble model on {len(X)} samples...")
    model.fit(X, y)
    
    # Save the trained model checkpoint
    checkpoint_name = f"model_{lang}.pkl"
    with open(checkpoint_name, "wb") as f:
        pickle.dump(model, f)
    print(f"Saved checkpoint to {checkpoint_name}")
    
    # Generate predictions on the training set
    probs = model.predict_proba(X)[:, 1]
    
    # Write predictions out
    with open(output_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["turn_id", "pause_index", "p_eot"])
        for (tid, p_idx), p_val in zip(keys, probs):
            w.writerow([tid, p_idx, f"{p_val:.4f}"])
            
    print(f"Saved {len(probs)} predictions -> {output_csv}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True, help="Path to the dataset directory")
    parser.add_argument("--out", default="predictions.csv", help="Path to save the output predictions CSV")
    args = parser.parse_args()
    
    train_model(args.data_dir, args.out)
