# MCTS-Episode-Gen

A tool to generate highway-env driving episodes using the MCTS algorithim.

## Episode dashboard

From the repository root:

```bash
.venv/bin/python -m pip install -r requirements-dashboard.txt
.venv/bin/python -m streamlit run streamlit_app.py
```

Open http://localhost:8501. The dashboard discovers datasets in `output/`;
you can also enter another local data directory, dataset root, or split directory.
Source data is read only.

- **Overview:** episode length, speed, minimum TTC, action balance by split, and reward comparisons.
- **Episode explorer:** filter and sort episodes, scrub frames, click timeline points,
  jump to minimum TTC, and download the episode CSV or filtered summary table.
- **Data quality:** CSV schema, missing/non-finite values, step continuity, frame counts,
  missing pairs, orphan visuals, and seeds shared across splits. Visual checks inspect
  headers; the selected episode's frames are decoded when opened.

The initial scan reads CSVs and visual headers once per dataset version. One decoded
episode is cached in server memory (about 258 MiB for 1,001 frames at 600×150 RGB).
Use **Refresh data** after modifying source files if a manual rescan is needed.
Set policy frequency to match the generator (default 5 Hz); time is derived from
recorded steps. Frames/state precede each action, and reward/crash values follow it.
Observed TTC is capped at 15 seconds and takes the minimum across relative lanes.
Saved episodes exclude crashed attempts in the current generator, so their crash
rate is not an estimate of overall policy safety.

Run dashboard checks with:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

## What do the scripts in tools do?
- image_preview.py: preview one of the training episodes using Pillow to ensure they look correct
- image_processing.py: downscale and crop the images
- sort_dataset.py: split the original pool of data into two, train and test
