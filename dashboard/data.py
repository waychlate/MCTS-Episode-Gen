"""Read-only episode indexing and validation, independent of the UI."""

from pathlib import Path
import zipfile

import numpy as np
import pandas as pd


ACTION_NAMES = {0: "Lane left", 1: "Idle", 2: "Lane right", 3: "Faster", 4: "Slower"}
REQUIRED = {"seed", "episode", "step", "lane_id", "action", "target_speed",
            "obs_ttc", "vx", "vy", "reward", "crashed"}


SPLIT_NAMES = {"train", "training", "val", "valid", "validation", "test", "testing", "eval"}


def _is_dataset(path):
    """Episodes directly inside (flat dataset or a split), or inside split-named subfolders.
    A flat dataset folder looks like a split, so only split names count as splits."""
    return any(path.glob("episode_*_data.csv")) or any(
        p.is_dir() and p.name.lower() in SPLIT_NAMES and any(p.glob("episode_*_data.csv"))
        for p in path.iterdir())


def discover_datasets(root):
    """Support a dataset root, a split directory, or a parent of flat or split datasets."""
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        return []
    if _is_dataset(root):
        return [root]
    return sorted(p for p in root.iterdir() if p.is_dir() and _is_dataset(p))


def manifest(dataset):
    """File stats invalidate caches when either member of a pair changes."""
    root = Path(dataset)
    files = sorted(set(root.glob("episode_*_data.csv")) |
                   set(root.glob("*/episode_*_data.csv")) |
                   set(root.glob("episode_*_visuals.npz")) |
                   set(root.glob("*/episode_*_visuals.npz")))
    return tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in files)


def visual_metadata(path):
    """Read just the NPY header inside an archive, without decoding the frames."""
    with zipfile.ZipFile(path) as archive, archive.open("visuals.npy") as stream:
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
        elif version == (2, 0):
            shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
        else:
            raise ValueError(f"Unsupported NPY header: {version}")
    if len(shape) != 4 or shape[-1] != 3 or dtype != np.dtype("uint8"):
        raise ValueError(f"Expected uint8 RGB frames (T, H, W, 3); got {shape}, {dtype}")
    return shape


def read_episode(path):
    frame = pd.read_csv(path)
    missing = REQUIRED - set(frame.columns)
    if missing:
        raise ValueError("Missing columns: " + ", ".join(sorted(missing)))
    if frame.empty:
        raise ValueError("Episode contains no rows")
    for column in REQUIRED:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    frame["speed"] = np.hypot(frame.vx, frame.vy)
    return frame


def summarize(files, dataset):
    """One record per CSV, including broken episodes; never modify source data."""
    rows = []
    root = Path(dataset)
    paths = {Path(entry[0]) for entry in files}
    for path in sorted(p for p in paths if p.name.endswith("_data.csv")):
        visual = path.with_name(path.name.replace("_data.csv", "_visuals.npz"))
        row = {"episode_id": path.name.removesuffix("_data.csv"),
               "split": path.parent.name if path.parent != root else "unsplit",
               "csv_path": str(path), "visual_path": str(visual), "steps": 0,
               "frames": None, "seed": None, "mean_speed": np.nan,
               "min_ttc": np.nan, "mean_ttc": np.nan, "total_reward": np.nan,
               "lane_changes": 0, "crashed": False, "valid_csv": False,
               "missing_values": 0, "issues": ""}
        issues = []
        try:
            df = read_episode(path)
            row.update(steps=len(df), seed=df.seed.iloc[0], mean_speed=df.speed.mean(),
                       min_ttc=df.obs_ttc.min(), mean_ttc=df.obs_ttc.mean(),
                       total_reward=df.reward.sum(),
                       lane_changes=int(df.lane_id.diff().fillna(0).ne(0).sum()),
                       crashed=bool(df.crashed.fillna(0).ne(0).any()), valid_csv=True,
                       missing_values=int(df.isna().sum().sum()))
            for action in ACTION_NAMES:
                row[f"action_{action}"] = int(df.action.eq(action).sum())
            if row["missing_values"]:
                issues.append("Missing values")
            if not np.isfinite(df[list(REQUIRED)].to_numpy(dtype=float)).all():
                issues.append("Non-finite values")
            if not df.step.eq(np.arange(len(df))).all():
                issues.append("Steps must be consecutive from zero")
            if df.seed.nunique(dropna=False) != 1 or df.episode.nunique(dropna=False) != 1:
                issues.append("Inconsistent episode or seed")
            if not df.action.isin(ACTION_NAMES).all():
                issues.append("Unknown action IDs")
        except Exception as exc:
            issues.append(f"CSV: {exc}")
        if visual not in paths:
            issues.append("Missing visuals")
        else:
            try:
                shape = visual_metadata(visual)
                row["frames"] = shape[0]
                if row["valid_csv"] and shape[0] != row["steps"]:
                    issues.append("Frame/row count mismatch")
            except Exception as exc:
                issues.append(f"Visuals: {exc}")
        row["issues"] = "; ".join(issues)
        rows.append(row)
    return pd.DataFrame(rows)


JUMP_COLUMNS = ["csv_path", "row", "step", "before", "after", "jump", "lane_change", "speed_change"]


def ttc_jumps(paths, min_jump):
    """One record per step whose obs_ttc differs from the previous step by at least min_jump."""
    rows = []
    for path in paths:
        df = pd.read_csv(path, usecols=["step", "lane_id", "target_speed", "obs_ttc"])
        ttc, lane, target = df.obs_ttc.to_numpy(), df.lane_id.to_numpy(), df.target_speed.to_numpy()
        for i in np.flatnonzero(np.abs(np.diff(ttc)) >= min_jump - 1e-9) + 1:
            rows.append(dict(csv_path=path, row=int(i), step=int(df.step.iloc[i]), before=ttc[i - 1],
                             after=ttc[i], jump=abs(ttc[i] - ttc[i - 1]), lane_change=bool(lane[i] != lane[i - 1]),
                             speed_change=bool(target[i] != target[i - 1])))
    return pd.DataFrame(rows, columns=JUMP_COLUMNS)


def orphan_visuals(files):
    paths = {Path(entry[0]) for entry in files}
    return [str(p) for p in sorted(paths) if p.name.endswith("_visuals.npz") and
            p.with_name(p.name.replace("_visuals.npz", "_data.csv")) not in paths]


def overlapping_seeds(summary):
    valid = summary.loc[summary.valid_csv & summary.seed.notna()]
    counts = valid.groupby("seed").split.nunique()
    return counts[counts > 1].index.tolist()
