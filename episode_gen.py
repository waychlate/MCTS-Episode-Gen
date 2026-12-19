import os
import re
import time
import gc
import gymnasium as gym
import highway_env
import numpy as np
import pandas as pd
from rl_agents.agents.tree_search.mcts import MCTSAgent
from ttc import exact_ttc


OUTPUT_DIRECTORY = "/blue/iruchkin/khek.do/dataset_eps_2000_200steps_ttc_exact"
MAX_EPISODES_TO_GENERATE = 2000 # Total episodes in output/
EPISODES_TO_GENERATE = 100 # Num of episodes for the script to generate
ENV_DURATION = 40 # seconds; x policy_frequency 5 = 200 steps
AGENT_BUDGET = 150 # Training: 150

def get_next_episode_index(directory="output/"):
    os.makedirs(directory, exist_ok=True)   # 80 array tasks start at once

    pattern = re.compile(r"^episode_(\d+)_(data\.csv|placeholder)$")

    taken_indexes = set()
    for filename in os.listdir(directory):
        match = pattern.match(filename)
        if match:
            taken_indexes.add(int(match.group(1)))

    candidate = 1
    while candidate in taken_indexes:
        candidate += 1

    placeholder_path = os.path.join(directory, f"episode_{candidate:04d}_placeholder") 
    try:
        with open(placeholder_path, "x") as f:
            f.write("claimed")
        return candidate
    except FileExistsError:
        time.sleep(0.1) 
        return get_next_episode_index(directory)

def get_lane_ttcs(obs, lane_id, num_lanes=4):
    # Copy the observation to avoid modifying the original state
    obs_clean = obs.copy()

    # Zero out the out-of-bounds lanes if the vehicle is on the road boundary
    if lane_id == 0:
        obs_clean[:, 0, :] = 0  # Zero out left relative lane (out of bounds)
    elif lane_id == num_lanes - 1:
        obs_clean[:, 2, :] = 0  # Zero out right relative lane (out of bounds)

    # Select ONLY index 1 instead of worst-case max across all speeds
    lane_timelines = obs_clean[1, :, :] 

    lane_ttcs = []

    # Find the first min (earliest time step with risk) for each lane
    for lane_idx in range(lane_timelines.shape[0]):
        timeline = lane_timelines[lane_idx]
        
        # Find indices where risk is detected
        risky_steps = np.where(timeline > 0)[0]
        
        if len(risky_steps) > 0:
            # The time dimension has size 100 (horizon 20 * policy_frequency 5)
            # Convert 0-indexed step to seconds by multiplying by 0.2s per step
            earliest_crash_time = (risky_steps[0] + 1) * 0.2
            lane_ttcs.append(earliest_crash_time)
        else:
            # No risk detected in this lane over the entire horizon
            lane_ttcs.append(21.0)  # M+1: past the 20s horizon, distinct from the last bin (20.0)

    # Take the min across all lanes
    return lane_ttcs  # [left, ego, right]; off-road lanes are 21.0




env = gym.make(
    "highway-fast-v0",
    config={
        # Reward weights
        "collision_reward": -1.0,     # default: -1.0
        "high_speed_reward": 0.4,      # default: 0.4
        "right_lane_reward": 0.1,     # default: 0.1
        "lane_change_reward": -0.1,

        "vehicles_count": 30,          # increased density from 20 to 30
        "lanes_count": 4,

        "duration": ENV_DURATION,
        "simulation_frequency": 15,
        "policy_frequency": 5,

        "normalize_reward": False,

        "observation": {
            "type": "TimeToCollision",
            "horizon": 20,             # increased horizon from 15 to 20
        },

    },
    render_mode="rgb_array"
)

agent_config = {
    "budget": AGENT_BUDGET, # How many simulations per step
    "gamma": 0.90,
    "env_preprocessors": [],
}


# print(env.unwrapped.config)  # Confirm config is set

episodes_saved = 0
attempt_counter = 0

while (episodes_saved < EPISODES_TO_GENERATE):
    current_ep = get_next_episode_index(OUTPUT_DIRECTORY)

    placeholder_file = os.path.join(OUTPUT_DIRECTORY, f"episode_{current_ep:04d}_placeholder")
    if (current_ep > MAX_EPISODES_TO_GENERATE):
        print("Max episodes has been met, unable to generate any more.")

        if os.path.exists(placeholder_file):
            os.remove(placeholder_file)
                
        break

    success = False
    try:
        agent = MCTSAgent(env, agent_config)
        seed = (current_ep * 1000) + attempt_counter
        obs, info = env.reset(seed=seed)


        start_time = time.perf_counter()
        print(f"Generating Episode {current_ep:04d} with Seed: {seed} | Attempt: {attempt_counter}")

        episode_data = []
        video_tensor = None
        done = truncated = False
        was_corrupted = False # Track if attempt failed (ex. car crashed)

        episode = current_ep
        step = 0

        while not (done or truncated):
            # Agent planning
            action = agent.act(obs)

            ego = env.unwrapped.vehicle
            lane_ttcs = get_lane_ttcs(obs, ego.lane_index[2])

            step_entry = {
                "seed": seed,
                "episode": episode,
                "step": step,
                "lane_id": ego.lane_index[2],
                "action": action,
                "target_speed": ego.target_speed,
                "obs_ttc": min(lane_ttcs), "ttc_left": lane_ttcs[0], "ttc_ego": lane_ttcs[1], "ttc_right": lane_ttcs[2],
                # continuous frozen-motion TTC along each car's direction of motion (ttc.py)
                "ttc_exact": exact_ttc(env),
            }

            step_entry.update(ego.to_dict())

            # Render frame into pre-allocated video array
            frame = env.render()
            if video_tensor is None:
                max_steps = (ENV_DURATION * 5) + 20
                video_tensor = np.zeros((max_steps, frame.shape[0], frame.shape[1], frame.shape[2]), dtype=np.uint8)
            video_tensor[step] = frame

            obs, reward, done, truncated, info = env.step(action)
            step += 1

            step_entry["reward"] = reward
            step_entry["done"] = done
            step_entry["crashed"] = int(ego.crashed)

            episode_data.append(step_entry)

            if ego.crashed:
                was_corrupted = True
                break

        if was_corrupted:
            print(f"There was a crash on episode {current_ep:04d}, redoing the episode with a different seed...")
            attempt_counter += 1
            continue
        
        output_data_file = os.path.join(OUTPUT_DIRECTORY, f"episode_{current_ep:04d}_data.csv") 
        df = pd.DataFrame(episode_data)
        df.to_csv(output_data_file, index=False)

        output_visuals_file = os.path.join(OUTPUT_DIRECTORY, f"episode_{current_ep:04d}_visuals.npz")  
        np.savez_compressed(output_visuals_file, visuals=video_tensor[:step])

        success = True
        attempt_counter = 0
        episodes_saved += 1
    finally:
        if os.path.exists(placeholder_file):
            os.remove(placeholder_file)
        if 'agent' in locals():
            del agent
        if 'video_tensor' in locals():
            del video_tensor
        if 'episode_data' in locals():
            del episode_data
        gc.collect()




    end_time = time.perf_counter()

    duration_seconds = end_time - start_time 
    minutes = int(duration_seconds // 60)
    seconds = duration_seconds % 60
 
    print(f"Successfully saved episode_{current_ep:04d} in {minutes:01d}m {seconds:.2f}s | {EPISODES_TO_GENERATE - episodes_saved} left to go.")

env.close()
print("Quota has been completed.")
