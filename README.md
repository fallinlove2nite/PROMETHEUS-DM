### What’s Included
The release contains a single model bundle:

- kaggle_baseline.pkl.gz — a gzip-compressed pickle bundle that includes:
  - the trained RandomForestClassifier
  - the one-hot encoded feature column list used during training/inference
  - the detected target column name ( diagnosed_diabetes )
### How It Was Trained
The model was trained using the project’s official Kaggle baseline pipeline:

- Data inputs: train.csv , test.csv , sample_submission.csv
- Preprocessing:
  - automatic target-column detection (train-only column)
  - optional removal of id column
  - joint one-hot encoding over train + test for consistent feature alignment
- Model:
  - RandomForestClassifier
  - n_estimators = 120
  - random_state = 42
  - n_jobs = -1
- Holdout evaluation (before final fit):
  - val_size = 0.2 , stratified split
  - Reported metrics in this run: AUC ≈ 0.6948, Accuracy ≈ 0.6655 (threshold = 0.5)
