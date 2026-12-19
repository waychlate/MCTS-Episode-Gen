"""Exact time-to-collision under frozen motion.

Definition: freeze every car's acceleration and direction, so each keeps a fixed velocity vector.
TTC is the time until the ego's rectangle first touches another car's (separating-axis test on the
5 x 2 m boxes). Continuous seconds in [0, HORIZON]; 0 means already overlapping (a crash);
NO_COLLISION (M + 1) when nothing is touched within HORIZON.

slip=True (default, the label episode_gen.py logs) freezes each car along its actual direction of
motion, heading + beta, where beta = arctan(tan(steering) / 2) is the bicycle-model slip angle
highway-env integrates with (up to ~2.6 deg during a lane change, 0 when driving straight).
slip=False freezes it along its heading; kept for comparison in the testbench.

Known behaviours that follow from the definition (not bugs; see tools/ttc_testbench.py):
- Steep headings during lane changes: the frozen path runs diagonally across lanes, so it can alarm
  on a car two lanes over and skip the car directly ahead, which ego slides over before its bumper
  arrives. Seen in overlay_06_replay: 3.92 s on a car two lanes up, then 21 one step (1 s) before
  the real crash into the car ahead.
- Cut-ins: a car angled into ego's lane is extrapolated straight through and out the other side,
  so the risk only shows once its heading flattens (cut_in).
- Residual heading: a ~0.3 deg leftover angle beside an equal-speed car becomes a contact ~14 s
  out (lane_change_car_two_over). A ~1 deg deadband would remove these; not applied.
- Frozen paths ignore the road edges, so contacts can happen off the road. With no deadband
  every heading eventually leaves the 16 m road (e.g. 4.7 m/s sideways crosses it in ~3.4 s).
"""
import numpy as np

HORIZON, NO_COLLISION = 20.0, 21.0      # M and M + 1


def contact_time(a, b, rel_velocity):
    """First t >= 0 at which polygon a, moving at rel_velocity relative to polygon b, touches b (inf if never)."""
    t_enter, t_exit = 0.0, np.inf
    for poly in (a, b):
        for edge in np.diff(poly[:3], axis=0):
            n = np.array([-edge[1], edge[0]])
            pa, pb, vn = a @ n, b @ n, rel_velocity @ n
            lo, hi = pb.min() - pa.max(), pb.max() - pa.min()     # overlap while lo <= t * vn <= hi
            if abs(vn) < 1e-9:
                if lo > 0 or hi < 0:
                    return np.inf
                continue
            t0, t1 = sorted((lo / vn, hi / vn))
            t_enter, t_exit = max(t_enter, t0), min(t_exit, t1)
            if t_enter > t_exit:
                return np.inf
    return t_enter


def frozen_velocity(v, slip=True):
    if not slip:
        return v.velocity
    direction = v.heading + np.arctan(0.5 * np.tan(v.action.get("steering", 0)))
    return v.speed * np.array([np.cos(direction), np.sin(direction)])


def contacts(env, slip=True):
    """(time, vehicle) for every other car."""
    ego = env.unwrapped.vehicle
    a, va = ego.polygon()[:4], frozen_velocity(ego, slip)
    return [(contact_time(a, o.polygon()[:4], va - frozen_velocity(o, slip)), o)
            for o in env.unwrapped.road.vehicles if o is not ego]


def exact_ttc(env, slip=True):
    t = min((t for t, _ in contacts(env, slip)), default=np.inf)
    return float(t) if t <= HORIZON + 1e-6 else NO_COLLISION     # tolerance: float error at exactly t == HORIZON


if __name__ == "__main__":
    box = lambda x, y: np.array([[x - 2.5, y - 1], [x - 2.5, y + 1], [x + 2.5, y + 1], [x + 2.5, y - 1]])
    assert np.isclose(contact_time(box(0, 0), box(20, 0), np.array([10., 0])), 1.5)   # 15 m gap at 10 m/s
    assert contact_time(box(0, 0), box(0, 4), np.array([10., 0])) == np.inf          # parallel neighbours
    assert np.isclose(contact_time(box(0, 0), box(0, 4), np.array([0., 4])), 0.5)     # 2 m sideways at 4 m/s
    assert contact_time(box(0, 0), box(1, 0), np.zeros(2)) == 0.0                     # already overlapping
    assert contact_time(box(0, 0), box(20, 0), np.array([-10., 0])) == np.inf         # moving apart
    print("ok")
