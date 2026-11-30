# Tree/GRU Kaggle weight experiment

Tree group is an equal-weight mean of the five saved log1p predictions: baseline LightGBM, CatBoost, XGBoost, LightGBM direct, and LightGBM f38. The midpoint candidate averages that tree group and the saved GRU 50/50 in log1p space. All CSVs use the same all-zero and zero-tail postprocessing as the existing GRU submission.

Local validation diagnostics (not used to choose the final tree/GRU weight): tree group **0.387481**, GRU **0.436380**, 50/50 **0.398495**.

The resulting submission `submission_tree5_gru_optimal.csv` was confirmed at Kaggle RMSLE **0.39345**.
