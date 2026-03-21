import os
import numpy as np
import pandas as pd
from src.feature_extraction import extract_features

def process_bearing_folder(folder_path):
    files = sorted([f for f in os.listdir(folder_path) if f.endswith(".csv")])
    total_files = len(files)
    X = []
    y = []
    bearing_max_rul = total_files - 1

    for i, file in enumerate(files):
        file_path = os.path.join(folder_path, file)
        data = pd.read_csv(file_path, header=None)

        if data.shape[1] < 2:
            continue

        horizontal = data.iloc[:, -2].values
        vertical = data.iloc[:, -1].values

        h_features = extract_features(horizontal)
        v_features = extract_features(vertical)

        raw_rul = total_files - i - 1
        normalized_rul = raw_rul / bearing_max_rul if bearing_max_rul > 0 else 0

        features = np.concatenate([h_features, v_features, [normalized_rul]])

        X.append(features)
        y.append(normalized_rul)

    return np.array(X), np.array(y)


def load_dataset(base_path):
    all_X = []
    all_y = []
    
    for bearing in os.listdir(base_path):
        bearing_path = os.path.join(base_path, bearing)

        if os.path.isdir(bearing_path):
            X, y = process_bearing_folder(bearing_path)
            if len(X) == 0:
                continue
            all_X.append(X)
            all_y.append(y)
    if len(all_X) == 0:
        return np.array([]), np.array([])

    return np.vstack(all_X), np.concatenate(all_y)