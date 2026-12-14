import glob
from multiprocessing import Pool

import numpy as np
import pandas as pd

DATASET = "output/dataset_episodes_1000_200steps"
N = 200


def crop(csv_path):
    df = pd.read_csv(csv_path)
    if len(df) <= N:
        return
    npz_path = csv_path.replace("_data.csv", "_visuals.npz")
    visuals = np.load(npz_path)["visuals"][:N]
    np.savez_compressed(npz_path, visuals=visuals)
    df.iloc[:N].to_csv(csv_path, index=False)  # csv last: marks the pair as done


if __name__ == "__main__":
    with Pool() as p:
        p.map(crop, sorted(glob.glob(f"{DATASET}/*/episode_*_data.csv")), chunksize=20)
