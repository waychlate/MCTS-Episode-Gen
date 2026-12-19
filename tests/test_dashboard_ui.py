"""Exercise real Streamlit widgets against a small on-disk dataset."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest


class DashboardUITests(unittest.TestCase):
    def test_exploration_filters_and_dataset_switch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for dataset in ["full", "cropped"]:
                split = root / dataset / "train"
                split.mkdir(parents=True)
                df = pd.DataFrame(dict(seed=[1000]*3, episode=[1]*3, step=[0, 1, 2],
                                       lane_id=[0, 0, 1], action=[1, 2, 3], target_speed=[30]*3,
                                       obs_ttc=[15., 1., 3.], vx=[25.]*3, vy=[0.]*3,
                                       reward=[.1, .2, .3], crashed=[0]*3))
                df.to_csv(split / "episode_0001_data.csv", index=False)
                np.savez_compressed(split / "episode_0001_visuals.npz",
                                    visuals=np.zeros((3, 4, 8, 3), dtype=np.uint8))
            app = AppTest.from_file(str(Path(__file__).parents[1] / "streamlit_app.py"), default_timeout=30)
            app.session_state["data_root"] = str(root)
            app.run()
            self.assertFalse(app.exception)
            self.assertEqual(app.metric[0].value, "1 / 1")
            app.radio[0].set_value("Episode explorer").run()
            self.assertFalse(app.exception)
            next(b for b in app.button if b.label == "Jump to minimum TTC").click().run()
            self.assertEqual(app.slider[0].value, 1)
            app.slider[0].set_value(2).run()
            self.assertEqual(app.slider[0].value, 2)
            app.radio[0].set_value("TTC jumps").run()
            self.assertFalse(app.exception)
            self.assertEqual([app.metric[-10].value, app.metric[-5].value], ["15 s", "1 s"])  # before, after
            self.assertEqual(len(app.image), 2)
            app.radio[0].set_value("Data quality").run()
            self.assertFalse(app.exception)
            self.assertTrue(app.success)
            app.selectbox[0].select_index(1).run()
            self.assertFalse(app.exception)
            app.multiselect[0].set_value([]).run()
            app.radio[0].set_value("Episode explorer").run()
            self.assertFalse(app.exception)
            self.assertTrue(any("No episodes match" in item.value for item in app.info))
            app.text_input(key="data_root").set_value(str(root / "missing")).run()
            self.assertFalse(app.exception)
            self.assertTrue(any("Choose a directory" in item.value for item in app.info))


if __name__ == "__main__":
    unittest.main()
