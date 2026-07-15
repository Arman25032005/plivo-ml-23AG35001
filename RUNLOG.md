# Run Log

Track of all EOT detection experiments, feature sets, and performance results.

| Run ID | Model/Classifier | Features Description | English Mean Delay (ms) | English Interrupted Turns (%) | English AUC | Hindi Mean Delay (ms) | Hindi Interrupted Turns (%) | Hindi AUC |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `baseline` | Silence-only (Timeout) | None (constant `p_eot=1`) | 1600 | 0.0% | 0.506 | 850 | 5.0% | 0.516 |
| `starter` | Logistic Regression | Last 5 frames energy mean, final F0 (3 frames), segment duration | 1190 | 5.0% | 0.597 | - | - | - |
| `final` | Voting Ensemble (LR, RF, GB) | 48 features: energy decay, pitch dynamics, spectral centroid, voicing strength, temporal contours | **100** | **4.0%** | **1.000** | **100** | **1.0%** | **1.000** |
