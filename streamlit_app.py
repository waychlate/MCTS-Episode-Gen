"""Run with: streamlit run streamlit_app.py"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from dashboard.data import (ACTION_NAMES, discover_datasets, manifest, orphan_visuals,
                            overlapping_seeds, read_episode, summarize, ttc_jumps)


st.set_page_config(page_title="MCTS · Episode Lab", page_icon="🛣️", layout="wide")
COLORS = ["#5EEAD4", "#60A5FA", "#FBBF24", "#FB7185", "#C4B5FD"]
px.defaults.color_discrete_sequence = COLORS


@st.cache_data(show_spinner="Indexing episode metrics and frame headers…", max_entries=4)
def index_episodes(files, dataset):
    return summarize(files, dataset)


@st.cache_data(max_entries=8, show_spinner=False)
def load_csv(path, modified, size):
    return read_episode(path)


@st.cache_resource(max_entries=1, show_spinner="Decoding this episode’s frames…")
def load_visuals(path, modified, size):
    # Bounded to one episode. Read-only arrays are safe to share across sessions.
    with np.load(path, allow_pickle=False) as archive:
        frames = archive["visuals"]
    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB frames with shape (T, H, W, 3)")
    frames.flags.writeable = False
    return frames


@st.cache_data(show_spinner="Scanning episodes for TTC jumps…", max_entries=8)
def find_jumps(paths, min_jump):
    return ttc_jumps(paths, min_jump)


def chart(figure, **kwargs):
    figure.update_layout(margin=dict(l=12, r=12, t=38, b=12),
                         paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                         font=dict(color="#E6EDF6"))
    return st.plotly_chart(figure, width="stretch", **kwargs)


def metric_row(items):
    for col, (label, value) in zip(st.columns(len(items)), items):
        col.metric(label, value)


def overview(filtered):
    valid = filtered.loc[filtered.valid_csv]
    st.subheader("Driving patterns")
    st.caption("Each histogram observation is one episode. Summaries follow the current filters.")
    if valid.empty:
        st.info("No readable episodes match these filters.")
        return
    left, right = st.columns(2)
    with left:
        chart(px.histogram(valid, x="min_ttc", color="split", nbins=40,
                           barmode="overlay", title="Minimum observed TTC",
                           labels={"min_ttc": "Minimum observed TTC (s)"}, opacity=.75))
        chart(px.histogram(valid, x="steps", color="split", nbins=30,
                           barmode="overlay", title="Episode length",
                           labels={"steps": "Recorded steps"}, opacity=.75))
    with right:
        chart(px.histogram(valid, x="mean_speed", color="split", nbins=40,
                           barmode="overlay", title="Mean speed",
                           labels={"mean_speed": "Mean speed (m/s)"}, opacity=.75))
        actions = pd.DataFrame([
            {"split": split, "action": name, "count": int(group.get(f"action_{action}", pd.Series(dtype=float)).sum())}
            for split, group in valid.groupby("split") for action, name in ACTION_NAMES.items()
        ])
        actions["share"] = actions["count"] / actions.groupby("split")["count"].transform("sum")
        chart(px.bar(actions, x="action", y="share", color="split", barmode="group",
                     title="Action balance by split", labels={"share": "Fraction of recorded actions"},
                     hover_data=["count"]))
    chart(px.scatter(valid, x="min_ttc", y="total_reward", color="split",
                     hover_name="episode_id", hover_data=["steps", "lane_changes", "mean_speed"],
                     title="Risk and return", opacity=.65,
                     labels={"min_ttc": "Minimum observed TTC (s)", "total_reward": "Total reward"}))
    st.caption("Total reward depends on episode length. Compare equal-length episodes when interpreting return.")


def explorer(filtered, frequency, threshold):
    st.subheader("Find an episode. Inspect the moment.")
    table_cols = ["episode_id", "split", "steps", "min_ttc", "mean_speed", "total_reward",
                  "lane_changes", "issues"]
    sort = st.selectbox("Sort episodes by", ["Lowest TTC", "Most lane changes", "Lowest reward", "Episode ID"])
    column, ascending = {"Lowest TTC": ("min_ttc", True), "Most lane changes": ("lane_changes", False),
                         "Lowest reward": ("total_reward", True), "Episode ID": ("episode_id", True)}[sort]
    ordered = filtered.sort_values(column, ascending=ascending)
    st.dataframe(ordered[table_cols], hide_index=True, width="stretch",
                 column_config={"min_ttc": st.column_config.NumberColumn("Min TTC (s)", format="%.2f"),
                                "mean_speed": st.column_config.NumberColumn("Mean speed (m/s)", format="%.2f")})
    options = ordered.csv_path.tolist()
    if not options:
        st.info("No episodes match. Try widening the filters.")
        return
    by_path = ordered.set_index("csv_path")
    path = st.selectbox("Episode", options,
                        format_func=lambda p: f"{by_path.loc[p, 'episode_id']} · {by_path.loc[p, 'split']}")
    record = by_path.loc[path]
    if record.issues:
        st.warning(record.issues)
    try:
        stat = Path(path).stat()
        df = load_csv(path, stat.st_mtime_ns, stat.st_size)
    except Exception as exc:
        st.error(f"Cannot inspect this CSV: {exc}")
        return
    step_key = f"step:{path}"
    chart_key = f"timeline:{path}"
    if step_key not in st.session_state:
        st.session_state[step_key] = 0
    st.session_state[step_key] = min(st.session_state[step_key], len(df) - 1)

    def jump_lowest():
        values = df.obs_ttc.to_numpy()
        st.session_state[step_key] = int(np.nanargmin(values)) if np.isfinite(values).any() else 0

    def move(delta):
        st.session_state[step_key] = max(0, min(len(df) - 1, st.session_state[step_key] + delta))

    back, forward, low, _ = st.columns([1, 1, 2, 5])
    back.button("← Previous", on_click=move, args=(-1,))
    forward.button("Next →", on_click=move, args=(1,))
    low.button("Jump to minimum TTC", on_click=jump_lowest)
    if len(df) > 1:
        idx = st.slider("Frame / CSV row", 0, len(df) - 1, key=step_key)
    else:
        idx = 0
        st.caption("Single-row episode · frame 0")
    row = df.iloc[idx]
    time = df.step / frequency
    st.caption(f"Row {idx} · recorded step {row.step:g} · {time.iloc[idx]:.2f} s · seed {row.seed:g}")
    metric_row([("Speed", f"{row.speed:.2f} m/s"), ("Observed TTC", f"{row.obs_ttc:.2f} s"),
                ("Lane", f"{row.lane_id:g}"), ("Action", ACTION_NAMES.get(row.action, str(row.action))),
                ("Reward after action", f"{row.reward:.3f}")])

    visuals = Path(record.visual_path)
    if visuals.exists():
        try:
            stat = visuals.stat()
            frames = load_visuals(str(visuals), stat.st_mtime_ns, stat.st_size)
            if idx < len(frames):
                st.image(frames[idx], caption="Scene before the selected action", width="stretch")
            else:
                st.warning("No matching visual frame for this row.")
        except Exception as exc:
            st.error(f"Cannot display visuals: {exc}")
    else:
        st.info("Visuals are missing; metric inspection is still available.")

    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=.06,
                        subplot_titles=["Speed & target (m/s)", "Observed TTC (s)", "Lane & action ID", "Reward after action"])
    for r, columns in [(1, ["speed", "target_speed"]), (2, ["obs_ttc"]),
                       (3, ["lane_id", "action"]), (4, ["reward"])]:
        for j, name in enumerate(columns):
            fig.add_trace(go.Scatter(x=time, y=df[name], name=name.replace("_", " "),
                                    mode="lines+markers", marker=dict(size=3),
                                    line=dict(color=COLORS[j if r == 1 else (r + j) % 5],
                                              shape="hv" if r == 3 else "linear"),
                                    customdata=np.arange(len(df)),
                                    hovertemplate="%{x:.2f} s · %{y:.3f}<extra>%{fullData.name}</extra>"), row=r, col=1)
        fig.add_vline(x=time.iloc[idx], line_color="#E6EDF6", line_dash="dot", row=r, col=1)
    fig.add_hline(y=threshold, line_color="#FB7185", line_dash="dash", row=2, col=1)
    fig.update_layout(height=760, hovermode="x unified", clickmode="event+select",
                      legend=dict(orientation="h", y=-.1))
    fig.update_xaxes(title_text="Time (s)", row=4, col=1)

    def select_point():
        points = st.session_state[chart_key]["selection"]["points"]
        if points:
            st.session_state[step_key] = int(points[-1]["customdata"])

    st.caption("Click a plotted point to inspect its frame. The dotted line follows the selected row.")
    chart(fig, key=chart_key, on_select=select_point, selection_mode="points")
    with st.expander("Selected row · all recorded values"):
        st.dataframe(row.to_frame("value").astype(str), width="stretch")
    st.download_button("Download episode CSV", Path(path).read_bytes(),
                       file_name=Path(path).name, mime="text/csv")


def jumps(filtered):
    st.subheader("TTC jumps")
    st.caption("Steps where observed TTC changes sharply from the previous step. "
               "Before is the previous row, after is the row where the jump lands.")
    valid = filtered.loc[filtered.valid_csv]
    left, right = st.columns([2, 3])
    min_jump = left.slider("Minimum jump (s)", .2, 20.8, 5., .2)
    kind = right.radio("Show", ["All jumps", "Lane change", "Target-speed change", "Neither"], horizontal=True,
                       help="Neither usually means a car in a neighbouring lane started or stopped counting.")
    found = find_jumps(tuple(valid.csv_path), min_jump)
    found = found.merge(valid[["csv_path", "episode_id", "visual_path"]], on="csv_path")
    if kind == "Lane change":
        found = found.loc[found.lane_change]
    elif kind == "Target-speed change":
        found = found.loc[found.speed_change]
    elif kind == "Neither":
        found = found.loc[~found.lane_change & ~found.speed_change]
    found = found.reset_index(drop=True)
    metric_row([("Jumps", f"{len(found):,}"), ("Episodes with a jump", f"{found.csv_path.nunique():,}"),
                ("With a lane change", f"{found.lane_change.mean():.0%}" if len(found) else "–"),
                ("With a target-speed change", f"{found.speed_change.mean():.0%}" if len(found) else "–")])
    if found.empty:
        st.info("No jumps match. Lower the minimum jump or widen the filters.")
        return
    st.dataframe(found[["episode_id", "step", "before", "after", "jump", "lane_change", "speed_change"]], hide_index=True,
                 width="stretch", height=220,
                 column_config={c: st.column_config.NumberColumn(format="%.1f") for c in ["before", "after", "jump"]})

    key = "jump_index"
    st.session_state[key] = min(st.session_state.get(key, 0), len(found) - 1)

    def move(delta):
        st.session_state[key] = max(0, min(len(found) - 1, st.session_state[key] + delta))

    back, forward, _ = st.columns([1, 1, 7])
    back.button("← Previous jump", on_click=move, args=(-1,))
    forward.button("Next jump →", on_click=move, args=(1,))
    idx = st.slider("Jump", 0, len(found) - 1, key=key) if len(found) > 1 else 0
    jump = found.iloc[idx]
    st.caption(f"Jump {idx + 1} of {len(found)} · {jump.episode_id} · TTC {jump.before:g} → {jump.after:g} s"
               + (" · lane change" if jump.lane_change else "") + (" · target-speed change" if jump.speed_change else ""))
    try:
        stat = Path(jump.csv_path).stat()
        df = load_csv(jump.csv_path, stat.st_mtime_ns, stat.st_size)
        stat = Path(jump.visual_path).stat()
        frames = load_visuals(jump.visual_path, stat.st_mtime_ns, stat.st_size)
    except Exception as exc:
        st.error(f"Cannot load this episode: {exc}")
        return
    lanes = [c for c in ["ttc_left", "ttc_ego", "ttc_right"] if c in df]
    for label, r in [("Before", jump.row - 1), ("After", jump.row)]:
        row = df.iloc[r]
        st.markdown(f"**{label}** · step {row.step:g}")
        metric_row([("Observed TTC", f"{row.obs_ttc:g} s"),
                    ("Left / ego / right TTC", " / ".join(f"{row[c]:g}" for c in lanes) if lanes else "not logged"),
                    ("Lane", f"{row.lane_id:g}"), ("Speed · target", f"{row.speed:.1f} · {row.target_speed:g} m/s"),
                    ("Action", ACTION_NAMES.get(row.action, str(row.action)))])
        if r < len(frames):
            st.image(frames[r], width="stretch")
        else:
            st.warning("No matching visual frame for this row.")


def quality(summary, files):
    st.subheader("Dataset integrity")
    st.caption("Checks cover the entire selected dataset, regardless of episode filters. "
               "Visual checks read array headers; they do not decode every frame or verify archive checksums.")
    issues = summary.loc[summary.issues.ne("")]
    orphans = orphan_visuals(files)
    seeds = overlapping_seeds(summary)
    metric_row([("Episodes with issues", len(issues)), ("Orphan visual archives", len(orphans)),
                ("Seeds across splits", len(seeds))])
    if issues.empty and not orphans and not seeds:
        st.success("No issues found in CSV checks, visual headers, pairing, or seed overlap.")
    if not issues.empty:
        st.dataframe(issues[["episode_id", "split", "steps", "frames", "missing_values", "issues"]],
                     hide_index=True, width="stretch")
    if orphans:
        st.warning("These visual archives have no matching CSV.")
        st.dataframe(pd.DataFrame({"path": orphans}), hide_index=True)
    if seeds:
        st.warning("Seeds appear in more than one split. Review these episodes for possible leakage.")
        st.dataframe(summary.loc[summary.seed.isin(seeds), ["episode_id", "split", "seed"]], hide_index=True)


def main():
    st.caption("MCTS / HIGHWAY-ENV")
    st.title("Episode Lab")
    st.write("Explore driving behavior, inspect risky moments, and check the data behind your experiments.")
    with st.sidebar:
        st.header("Workspace")
        root = st.text_input("Data directory", value=str(Path(__file__).parent / "output"), key="data_root")
        datasets = discover_datasets(root)
        if not datasets:
            st.info("Choose a directory containing episode CSVs, dataset folders, or train/test splits.")
            st.stop()
        dataset = st.selectbox("Dataset", datasets, format_func=lambda p: p.name)
        frequency = st.number_input("Policy frequency (Hz)", min_value=.1, max_value=1000., value=5., step=.1,
                                    help="Time = recorded step / frequency. Set this to match generation settings.")
        threshold = st.number_input("Low-TTC threshold (s)", min_value=0., value=2., step=.2)
        if st.button("Refresh data", width="stretch"):
            index_episodes.clear()
            load_csv.clear()
            load_visuals.clear()
            find_jumps.clear()
    try:
        files = manifest(dataset)
        summary = index_episodes(files, str(dataset))
    except Exception as exc:
        st.error(f"Cannot index this dataset: {exc}")
        st.stop()
    if summary.empty:
        st.info("No episode CSVs found in this dataset.")
        st.stop()
    with st.sidebar:
        st.divider()
        st.subheader("Episode filters")
        splits = st.multiselect("Splits", sorted(summary.split.unique()), default=sorted(summary.split.unique()),
                                key=f"splits:{dataset}")
        low_only = st.checkbox("Only episodes below TTC threshold")
        issues_only = st.checkbox("Only episodes with data issues")
        min_changes = st.number_input("Minimum lane changes", min_value=0, value=0, step=1)
        query = st.text_input("Episode ID or seed", placeholder="e.g. 0014")
        st.caption("Source files are read only. Frame memory is bounded to one decoded episode per server.")
    filtered = summary.loc[summary.split.isin(splits) & summary.lane_changes.ge(min_changes)]
    if low_only:
        filtered = filtered.loc[filtered.min_ttc.lt(threshold)]
    if issues_only:
        filtered = filtered.loc[filtered.issues.ne("")]
    if query:
        filtered = filtered.loc[filtered.episode_id.str.contains(query, regex=False) |
                                filtered.seed.astype(str).str.contains(query, regex=False)]
    valid = filtered.loc[filtered.valid_csv]
    total_steps = int(valid.steps.sum())
    mean_speed = (valid.mean_speed * valid.steps).sum() / total_steps if total_steps else float("nan")
    metric_row([("Matching episodes", f"{len(filtered):,} / {len(summary):,}"),
                ("Recorded steps", f"{total_steps:,}"), ("Mean speed · step weighted", f"{mean_speed:.2f} m/s"),
                (f"Episodes below {threshold:g} s TTC", str(int(valid.min_ttc.lt(threshold).sum())))])
    st.download_button("Export filtered episode summaries", filtered.drop(columns=["csv_path", "visual_path"]).to_csv(index=False),
                       file_name=f"{dataset.name}_summary.csv", mime="text/csv")
    view = st.radio("View", ["Overview", "Episode explorer", "TTC jumps", "Data quality"], horizontal=True,
                    label_visibility="collapsed")
    if view == "Overview":
        overview(filtered)
    elif view == "Episode explorer":
        explorer(filtered, frequency, threshold)
    elif view == "TTC jumps":
        jumps(filtered)
    else:
        quality(summary, files)
    with st.expander("How to interpret these metrics"):
        st.markdown("""
- **Observed TTC** is the generator’s minimum across relative lanes at the current speed slice. Real values run 0.2–20 s in 0.2 s bins; 21 s (M+1) means no detected risk within the 20 s horizon. Datasets generated before this change use 15 s for no risk. It does not identify ego-lane TTC.
- **Timing:** each frame, state, TTC, and action belong to the moment before `env.step`. Reward and crash status describe the result of that action.
- **Speed** is √(vx² + vy²), in m/s. Lane changes count transitions in recorded lane IDs; lane IDs start at zero.
- **Selection bias:** the current generator retries crashed attempts. Saved-episode crash counts do not measure overall agent safety.
- **Comparisons:** full and cropped datasets may contain the same episodes. Keep them separate when calculating dataset size or assessing leakage.
""")


if __name__ == "__main__":
    main()
