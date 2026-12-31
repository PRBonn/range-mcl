#!/usr/bin/env python3
"""Independent check of a range-mcl result file (no code shared with src/evaluate.py).

Location RMSE [m] and yaw RMSE [deg] against the ground truth, from 100 frames after the start, as in the paper:
a run is successful when the location error is below 5 m at every 100th frame.
"""
import argparse
import json
import os

import numpy as np

INTERVAL = 100
LIMIT = 5.0


def ground_truth(folder):
    """x, y, yaw of the LiDAR in the frame of its first pose (KITTI poses are those of camera 0)."""
    poses = np.loadtxt(os.path.join(folder, "poses.txt")).reshape(-1, 3, 4)
    with open(os.path.join(folder, "calib.txt")) as stream:
        row = [line for line in stream if line.startswith("Tr")][0]
    bottom = np.array([[0.0, 0.0, 0.0, 1.0]])
    lidar_to_cam = np.vstack([np.array(row.split(":")[1].split(), float).reshape(3, 4), bottom])
    poses = np.concatenate([poses, np.repeat(bottom[None], len(poses), 0)], axis=1)
    world = poses @ lidar_to_cam
    lidar = np.linalg.inv(world[0]) @ world
    return np.stack([lidar[:, 0, 3], lidar[:, 1, 3], np.arctan2(lidar[:, 1, 0], lidar[:, 0, 0])], axis=1)


def estimate(particles, ratio=0.8):
    """Weighted mean of the best 80 % of the particle slots (as the authors), with a circular mean for the yaw."""
    best = particles[np.argsort(-particles[:, 3], kind="stable")[:int(ratio * len(particles))]].astype(float)
    weight = best[:, 3] / best[:, 3].sum()
    return np.array([weight @ best[:, 0], weight @ best[:, 1],
                     np.arctan2(weight @ np.sin(best[:, 2]), weight @ np.cos(best[:, 2]))])


def errors(track, truth):
    distance = np.hypot(track[:, 0] - truth[:, 0], track[:, 1] - truth[:, 1])
    yaw = np.degrees(np.abs((track[:, 2] - truth[:, 2] + np.pi) % (2 * np.pi) - np.pi))
    return distance, yaw


def rmse(values):
    return float(np.sqrt(np.mean(np.square(values))))


def dead_reckoning(commands, truth, start):
    """Integrate the noisy odometry alone, from the true start pose."""
    track = [truth[start]]
    for turn, step, turn2 in commands[start + 1:]:
        x, y, yaw = track[-1]
        track.append(np.array([x + step * np.cos(yaw + turn), y + step * np.sin(yaw + turn), yaw + turn + turn2]))
    return np.array(track)


def evaluate(result_file, folder):
    truth = ground_truth(folder)
    with np.load(result_file) as result:
        start, particles = int(result["start_idx"]), result["particles"]
    track = np.array([estimate(frame) for frame in particles[start:]])
    distance, yaw = errors(track, truth[start:])
    used = distance[INTERVAL:]
    report = {"start": start, "frames": len(track), "success": bool(np.all(distance[INTERVAL::INTERVAL] < LIMIT)),
              "location_rmse_m": rmse(used), "location_max_m": float(used.max()),
              "location_median_m": float(np.median(used)), "yaw_rmse_deg": rmse(yaw[INTERVAL:]),
              "yaw_max_deg": float(yaw[INTERVAL:].max())}
    command_file = result_file.replace(".npz", "_commands.npy")
    if os.path.exists(command_file):
        reckoned = dead_reckoning(np.load(command_file), truth, start)
        far, turned = errors(reckoned, truth[start:])
        report["dead_reckoning_rmse_m"] = rmse(far[INTERVAL:])
        report["dead_reckoning_yaw_rmse_deg"] = rmse(turned[INTERVAL:])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result")
    parser.add_argument("data", help="sequence folder with poses.txt and calib.txt")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.result, args.data)))


if __name__ == "__main__":
    main()
