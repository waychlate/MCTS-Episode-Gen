"""Reproducible edge-case scenarios for comparing TTC definitions.

TTC definition: freeze every car's acceleration and direction (each keeps a fixed velocity vector);
TTC is the time until the ego's rectangle first touches another car's. ttc.exact_ttc implements it
(exact_frozen_heading: along heading; exact_slip: along heading + slip angle).

Each scenario places cars by hand (constant-speed cars, so straight-line cases have an exact known TTC) and
replays a fixed action list. A final "random_traffic" scenario adds a realistic mix. Add a TTC variant by
writing f(env, obs) -> seconds and registering it in METHODS.

Run from the repo root:  .venv/bin/python tools/ttc_testbench.py
Output (output/ttc_testbench/): ttc_methods.csv (every step, expected + every method), summary tables,
annotated frames NNN_<scenario>_SS.png + episode.gif, states.json.
"""
import json
import os
import sys

import gymnasium as gym
import highway_env  # noqa: F401
import numpy as np
import pandas as pd
from highway_env.vehicle.controller import ControlledVehicle
from highway_env.vehicle.kinematics import Vehicle
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ttc import HORIZON, NO_COLLISION, contact_time, contacts, exact_ttc  # noqa: E402

DT = 0.2                                    # 1 / policy_frequency
OUT = "output/ttc_testbench"
SCALE = 2
STRAIGHT_DEG = 0.5                          # |heading| below this counts as driving straight
L, IDLE, R, FASTER, SLOWER = 0, 1, 2, 3, 4
X0 = 200.0                                  # ego start, metres along the road

CONFIG = {  # episode_gen.py's env config
    "collision_reward": -1.0, "high_speed_reward": 0.4, "right_lane_reward": 0.1, "lane_change_reward": -0.1,
    "vehicles_count": 30, "lanes_count": 4, "duration": 40, "simulation_frequency": 15, "policy_frequency": 5,
    "normalize_reward": False, "observation": {"type": "TimeToCollision", "horizon": int(HORIZON)},
}


# ---------------------------------------------------------------- grid TTC (what the datasets use today)
def grid_lane_ttcs(obs, lane_id, num_lanes=4):
    """Same as episode_gen.get_lane_ttcs: [left, ego, right] from the observation's current-speed slice."""
    grid = obs[1].copy()
    if lane_id == 0:
        grid[0] = 0
    elif lane_id == num_lanes - 1:
        grid[2] = 0
    return [(np.flatnonzero(row > 0)[0] + 1) * 0.2 if (row > 0).any() else NO_COLLISION for row in grid]


# ---------------------------------------------------------------- exact TTC from simulator state
def exact_contacts(env):
    return contacts(env, slip=False)


METHODS = {  # name -> f(env, obs) -> seconds (NO_COLLISION when nothing within HORIZON)
    "grid_min_lanes": lambda env, obs: min(grid_lane_ttcs(obs, env.unwrapped.vehicle.lane_index[2])),
    "grid_ego_lane": lambda env, obs: grid_lane_ttcs(obs, env.unwrapped.vehicle.lane_index[2])[1],
    "exact_frozen_heading": lambda env, obs: exact_ttc(env, slip=False),
    "exact_slip": lambda env, obs: exact_ttc(env, slip=True),
}


# ---------------------------------------------------------------- scenarios
def closing(dx, v_ego, v_other):
    """Exact TTC(t) for a constant-speed car dx metres ahead (+) or behind (-) in the ego's lane."""
    gap = abs(dx) - Vehicle.LENGTH
    rate = (v_ego - v_other) if dx > 0 else (v_other - v_ego)
    return lambda t: (gap / rate - t) if rate > 0 and gap / rate - t <= HORIZON else NO_COLLISION


def worst(*fs):
    return lambda t: min(f(t) for f in fs)


# ego: (lane, speed[, dy, heading_deg, target_lane]); others: ("const", lane, dx, speed[, dy, heading_deg])
# or ("change", lane, dx, speed, target_lane[, dy, heading_deg]); dy is metres off the lane centre
SCENARIOS = [
    dict(name="slower_lead", ego=(1, 30), others=[("const", 1, 45, 20)], actions=[IDLE] * 12,
         expected=closing(45, 30, 20), note="40 m gap closing at 10 m/s: 4.0 s and counting down"),
    dict(name="tight_gap_same_speed", ego=(1, 25), others=[("const", 1, 6, 25)], actions=[IDLE] * 8,
         expected=closing(6, 25, 25), note="1 m bumper gap at equal speed: never touches (21)"),
    dict(name="tight_gap_faster_lead", ego=(1, 25), others=[("const", 1, 6, 28)], actions=[IDLE] * 8,
         expected=closing(6, 25, 28), note="1 m gap, lead pulling away: 21"),
    dict(name="beside_parallel", ego=(1, 25), others=[("const", 2, 0, 25), ("const", 0, 2, 24)], actions=[IDLE] * 8,
         expected=lambda t: NO_COLLISION, note="cars alongside in both neighbour lanes, parallel: 21"),
    dict(name="faster_from_behind", ego=(1, 25), others=[("const", 1, -30, 30)], actions=[IDLE] * 12,
         expected=closing(-30, 25, 30), note="25 m gap behind, closing at 5 m/s: 5.0 s"),
    dict(name="two_threats", ego=(1, 25), others=[("const", 1, 45, 20), ("const", 1, -30, 30)], actions=[IDLE] * 12,
         expected=worst(closing(45, 25, 20), closing(-30, 25, 30)), note="ahead 8 s, behind 5 s: min is 5 s"),
    dict(name="stopped_car", ego=(1, 30), others=[("const", 1, 155, 0)], actions=[IDLE] * 12,
         expected=closing(155, 30, 0), note="stopped car 150 m ahead at 30 m/s: 5.0 s"),
    dict(name="left_edge_lane", ego=(0, 30), others=[("const", 0, 45, 20)], actions=[IDLE] * 10,
         expected=closing(45, 30, 20), note="top lane; off-road neighbour must not count: 4.0 s"),
    dict(name="right_edge_lane", ego=(3, 30), others=[("const", 3, 45, 20)], actions=[IDLE] * 10,
         expected=closing(45, 30, 20), note="bottom lane; off-road neighbour must not count: 4.0 s"),
    dict(name="horizon_boundary", ego=(1, 25), others=[("const", 1, 49, 23)], actions=[IDLE] * 16,
         expected=closing(49, 25, 23), note="22 s at start: 21 until it crosses the 20 s horizon at step 10"),
    dict(name="empty_road", ego=(1, 30), others=[], actions=[IDLE] * 6,
         expected=lambda t: NO_COLLISION, note="nothing anywhere: 21"),
    dict(name="speed_change", ego=(1, 25), others=[("const", 1, 50, 22)], actions=[IDLE] * 2 + [FASTER] + [IDLE] * 12,
         expected=None, note="FASTER at step 2: true TTC should fall smoothly as actual speed rises"),
    dict(name="merge_behind_slower", ego=(1, 30), others=[("const", 0, 40, 18)], actions=[IDLE, L] + [IDLE] * 13,
         expected=None, note="merging behind a 12 m/s-slower car: frozen heading carries ego past it until the heading flattens"),
    dict(name="lane_change_car_two_over", ego=(1, 25), others=[("const", 3, 4, 25)], actions=[IDLE, R] + [IDLE] * 12,
         expected=None, note="right lane change: frozen heading points into the lane-3 car while ego is angled"),
    dict(name="cut_in", ego=(1, 30), others=[("change", 0, 20, 22, 1)], actions=[IDLE] * 15,
         expected=None, note="slower car cuts in 15 m ahead: risk (~2 s) should appear as it enters"),
    dict(name="cut_out", ego=(1, 25), others=[("change", 1, 20, 25, 2), ("const", 1, 70, 18)], actions=[IDLE] * 15,
         expected=None, note="equal-speed lead leaves, revealing a car 65 m ahead closing at 7 m/s (~9 s)"),
    dict(name="overlay_06_replay", ego=(3, 29.1, -1.8, -9.2, 2),
         others=[("change", 1, 33.7, 20, 0, -3.0, -8), ("const", 2, 15.2, 22), ("const", 3, 55.5, 21), ("const", 2, 77, 22)],
         actions=[IDLE] * 25, expected=None,
         note="true_ttc_overlay/06.png rebuilt from pixels (red car speed/heading fitted to 3.97 s); does the red contact happen?"),
    dict(name="random_traffic", seed=1, actions=[IDLE] * 5 + [FASTER] + [IDLE] * 4 + [L] + [IDLE] * 5 + [L]
         + [IDLE] * 3 + [SLOWER] + [IDLE] * 4 + [R] + [IDLE] * 2 + [R] + [IDLE] * 5 + [FASTER] + [IDLE] * 4 + [L]
         + [IDLE] * 4 + [SLOWER] + [IDLE] * 5, expected=None, note="30 IDM cars, seed 1, scripted actions"),
]


def build(env, sc):
    """Reset, then replace the traffic with the scenario's hand-placed cars (random_traffic keeps the env's own)."""
    env.reset(seed=sc.get("seed", 0))
    if "ego" not in sc:
        return
    u = env.unwrapped
    road = u.road
    lane = lambda i: road.network.get_lane(("0", "1", i))
    ego_lane, ego_speed, dy, hd, tl = (*sc["ego"], 0, 0, sc["ego"][0])[:5]
    ego = u.action_type.vehicle_class(road, lane(ego_lane).position(X0, dy), np.radians(hd), ego_speed,
                                      target_lane_index=("0", "1", tl))
    others = []
    for kind, ln, dx, v, *rest in sc["others"]:
        if kind == "const":
            dy, hd = (*rest, 0, 0)[:2]
            others.append(Vehicle(road, lane(ln).position(X0 + dx, dy), np.radians(hd), v))
        else:
            tl, dy, hd = (*rest, 0, 0)[:3]
            others.append(ControlledVehicle(road, lane(ln).position(X0 + dx, dy), np.radians(hd), v,
                                            target_lane_index=("0", "1", tl), target_speed=v))
    road.vehicles = [ego] + others
    u.vehicle = ego


def self_check():
    box = lambda x, y: np.array([[x - 2.5, y - 1], [x - 2.5, y + 1], [x + 2.5, y + 1], [x + 2.5, y - 1]])
    assert np.isclose(contact_time(box(0, 0), box(20, 0), np.array([10., 0])), 1.5)   # 15 m gap at 10 m/s
    assert contact_time(box(0, 0), box(0, 4), np.array([10., 0])) == np.inf          # parallel neighbours
    assert np.isclose(contact_time(box(0, 0), box(0, 4), np.array([0., 4])), 0.5)     # 2 m sideways at 4 m/s
    assert contact_time(box(0, 0), box(1, 0), np.zeros(2)) == 0.0                     # already overlapping
    assert contact_time(box(0, 0), box(20, 0), np.array([-10., 0])) == np.inf         # moving apart
    assert closing(45, 30, 20)(0) == 4.0 and closing(49, 25, 23)(0) == NO_COLLISION and closing(-30, 25, 30)(1) == 4.0


def arrow(d, px, vehicle, colour, width):
    """Arrow covering 1.5 s along the vehicle's frozen heading; returns the tip in pixels."""
    tip = vehicle.position + vehicle.direction * max(vehicle.speed, 5) * 1.5
    d.line([px(vehicle.position), px(tip)], fill=colour, width=width)
    back = -vehicle.direction * 3
    for ang in (0.45, -0.45):
        c, s = np.cos(ang), np.sin(ang)
        d.line([px(tip), px(tip + [c * back[0] - s * back[1], s * back[0] + c * back[1]])], fill=colour, width=width)
    return px(tip)


def draw(env, frame):
    u = env.unwrapped
    ego, surf = u.vehicle, u.viewer.sim_surface
    img = Image.fromarray(frame).resize((frame.shape[1] * SCALE, frame.shape[0] * SCALE), Image.NEAREST)
    px = lambda p: tuple(SCALE * np.array(surf.pos2pix(*p)))
    contacts = exact_contacts(env)

    # faint layer: every other car's heading arrow + velocity
    faint = Image.new("RGBA", img.size)
    fd = ImageDraw.Draw(faint)
    for _, other in contacts:
        arrow(fd, px, other, (230, 240, 255, 120), 2)
        ovy = other.velocity[1]
        sx, sy = px(other.position)                                          # label at the arrow's start
        text = f"{other.speed:.1f} m/s" + (f" (lateral {ovy:+.1f})" if abs(ovy) >= 0.05 else "")
        lx, ly = max(sx - 27, 2), sy - 26
        fd.rectangle([lx - 2, ly - 1, lx + 6 * len(text) + 2, ly + 12], fill=(20, 20, 20, 140))
        fd.text((lx, ly), text, fill=(230, 240, 255, 230))
    img = Image.alpha_composite(img.convert("RGBA"), faint).convert("RGB")
    d = ImageDraw.Draw(img)

    arrow(d, px, ego, (255, 230, 0), 4)
    vx, vy = ego.velocity
    label = f"{ego.speed:.1f} m/s" + (f"  (along {vx:.1f}, lateral {vy:+.1f})" if abs(vy) >= 0.05 else "")
    tx, ty = px(ego.position)                                               # label at the arrow's start
    tx, ty = min(max(tx - 27, 2), img.width - 6 * len(label) - 6), ty - 32  # keep the label inside the frame
    d.rectangle([tx - 3, ty - 2, tx + 6 * len(label) + 3, ty + 13], fill=(20, 20, 20))
    d.text((tx, ty), label, fill=(255, 230, 0))
    if contacts:                                                             # earliest contact: bold outline
        t, partner = min(contacts, key=lambda c: c[0])
        if t <= HORIZON:
            d.line([px(p) for p in partner.polygon()], fill=(255, 40, 40), width=3)
            cx, cy = px(partner.position)
            if not (0 <= cx < img.width):                                    # off-screen: marker at the edge
                ahead = cx >= img.width
                ex, ey = (img.width - 14 if ahead else 14), min(max(cy, 20), img.height - 20)
                tip = 10 if ahead else -10
                d.polygon([(ex + tip, ey), (ex - tip, ey - 9), (ex - tip, ey + 9)], fill=(255, 40, 40))
                gap = abs(partner.position[0] - ego.position[0]) - Vehicle.LENGTH
                text = f"{gap:.0f} m {'ahead' if ahead else 'behind'}"
                lx = ex - 6 * len(text) - 16 if ahead else ex + 16
                d.rectangle([lx - 3, ey - 8, lx + 6 * len(text) + 3, ey + 7], fill=(20, 20, 20))
                d.text((lx, ey - 6), text, fill=(255, 90, 90))
    return img


def summarize(df):
    methods = list(METHODS)
    scored = df.dropna(subset=["expected"])
    err = scored[methods].sub(scored.expected, axis=0).abs()
    by_scenario = err.groupby(scored.scenario, sort=False).agg(["mean", "max"]).round(2)
    by_scenario.columns = [f"{m} {s}_err" for m, s in by_scenario.columns]

    straight = df[(df.heading_deg.abs() < STRAIGHT_DEG) & (df.exact_frozen_heading < NO_COLLISION)
                  & (df.grid_ego_lane < NO_COLLISION)]
    diff = straight.exact_frozen_heading - straight.grid_ego_lane
    vs_grid = pd.DataFrame({"steps": diff.groupby(straight.scenario, sort=False).size(),
                            "mean_exact_minus_grid": diff.groupby(straight.scenario, sort=False).mean(),
                            "max_abs_diff": diff.abs().groupby(straight.scenario, sort=False).max()}).round(2)
    # straight-line rows where exactly one of the two sees a collision
    st = df[df.heading_deg.abs() < STRAIGHT_DEG]
    disagree = st[(st.exact_frozen_heading < NO_COLLISION) != (st.grid_ego_lane < NO_COLLISION)]
    return by_scenario, vs_grid, diff, disagree


def main():
    self_check()
    os.makedirs(OUT, exist_ok=True)
    for f in os.listdir(OUT):
        os.remove(os.path.join(OUT, f))
    env = gym.make("highway-fast-v0", render_mode="rgb_array", config=CONFIG)
    rows, states, pages, k = [], {}, [], 0
    for sc in SCENARIOS:
        build(env, sc)
        u = env.unwrapped
        states[sc["name"]] = []
        for step, action in enumerate(sc["actions"]):
            ego = u.vehicle
            obs = u.observation_type.observe()
            values = {name: f(env, obs) for name, f in METHODS.items()}
            expected = sc["expected"](step * DT) if sc["expected"] else np.nan
            rows.append(dict(scenario=sc["name"], step=step, action=action, lane_id=ego.lane_index[2],
                             heading_deg=np.degrees(ego.heading), speed=ego.speed, target_speed=ego.target_speed,
                             expected=expected, **values))
            states[sc["name"]].append([dict(ego=o is ego, lane=int(o.lane_index[2]), x=float(o.position[0]),
                                            y=float(o.position[1]), heading=float(o.heading), speed=float(o.speed))
                                       for o in u.road.vehicles])
            img = draw(env, env.render())
            bar = Image.new("RGB", (img.width, 44), "white")
            bd = ImageDraw.Draw(bar)
            bd.text((8, 5), f"{sc['name']}  step {step:02d}  action {action}  lane {ego.lane_index[2]}  "
                    f"heading {np.degrees(ego.heading):+.1f} deg  speed {ego.speed:.1f}  |  note: {sc['note']}", fill="black")
            bd.text((8, 24), f"expected {expected:.2f}   " if np.isfinite(expected) else "expected: n/a (see note)",
                    fill=(170, 0, 0))
            bd.text((150, 24), "   ".join(f"{m} {v:.2f}" for m, v in values.items()), fill="black")
            page = Image.new("RGB", (img.width, img.height + 44))
            page.paste(bar, (0, 0)); page.paste(img, (0, 44))
            page.save(f"{OUT}/{k:03d}_{sc['name']}_{step:02d}.png"); pages.append(page); k += 1
            _, _, term, trunc, _ = env.step(action)
            if term or trunc:
                print(f"  {sc['name']}: ended at step {step} (crashed={u.vehicle.crashed})")
                break

    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/ttc_methods.csv", index=False)
    json.dump(states, open(f"{OUT}/states.json", "w"))
    pages[0].save(f"{OUT}/episode.gif", save_all=True, append_images=pages[1:], duration=200, loop=0)

    by_scenario, vs_grid, diff, disagree = summarize(df)
    by_scenario.to_csv(f"{OUT}/error_vs_expected.csv")
    vs_grid.to_csv(f"{OUT}/straight_exact_vs_grid_ego.csv")
    pd.set_option("display.width", 250)
    print(f"\n{len(df)} steps, {len(SCENARIOS)} scenarios -> {OUT}/\n")
    print("Absolute error vs expected (scenarios with a known answer), seconds:")
    print(by_scenario.to_string())
    print(f"\nDriving straight (|heading| < {STRAIGHT_DEG} deg), both see a collision: exact - grid_ego_lane, seconds")
    print(vs_grid.to_string())
    print(f"  overall: {len(diff)} steps, mean {diff.mean():+.3f}, max |diff| {diff.abs().max():.3f}")
    print(f"\nDriving straight, only one of the two sees a collision: {len(disagree)} steps")
    if len(disagree):
        print(disagree[["scenario", "step", "speed", "target_speed", "grid_ego_lane", "exact_frozen_heading"]]
              .round(2).to_string(index=False))


if __name__ == "__main__":
    main()
