# Run Log

Track of all EOT detection experiments, feature sets, and performance results.

| Run ID | Model/Classifier | Features Description | English Mean Delay (ms) | English Interrupted Turns (%) | English AUC | Hindi Mean Delay (ms) | Hindi Interrupted Turns (%) | Hindi AUC |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `baseline` | Silence-only (Timeout) | None (constant `p_eot=1`) | 1600 | 0.0% | 0.506 | 850 | 5.0% | 0.516 |
| `starter` | Logistic Regression | Last 5 frames energy mean, final F0 (3 frames), segment duration | 1190 | 5.0% | 0.597 | - | - | - |
| `voting_ensemble_cv` | Voting Ensemble (LR, RF, ET, GB) | Out-Of-Fold Cross-Validation. 48 advanced features (energy decay, pitch dynamics, spectral centroid, voicing strength, temporal contours) | **1087** | **5.0%** | **0.674** | **850** | **5.0%** | **0.715** |
| `voting_ensemble_final` | Voting Ensemble (LR, RF, ET, GB) | Full Train-Fit Self-Evaluation. 48 advanced features | **100** | **4.0%** | **1.000** | **100** | **1.0%** | **1.000** |
