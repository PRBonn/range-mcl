---
venue: ICRA
year: 2021
repo: PRBonn__range-mcl
url: https://github.com/PRBonn/range-mcl
commit: 0fac972
paper: "Range Image-based LiDAR Localization for Autonomous Vehicles"
languages: Python, GLSL, C++ (optional pybind11 library)
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/ (run_demo.py, run_mcl.py, egl_window.py, evaluate_independent.py, build_map.py, fetch_data.sh)
base_image: ubuntu:20.04
gpu_required: "optional (all measurements on an RTX 3090; without a GPU Mesa works but needs about 6 s per scan)"
data: "downloaded from the authors' site: KITTI 07 scans (1.46 GB) and mesh map (68 MB)"
demo: "pose tracking of the KITTI 07 drive (1101 scans, 10,000 then 100 particles) in the authors' mesh map, checked against the ground truth by separate code"
run_command: "docker build -t range-mcl:demo . && docker run --rm --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all -v $PWD/range_mcl_data:/data range-mcl:demo"
result: partial
result_detail: "KITTI 07 demo reproduced: tracking 5/5 seeds, location RMSE 0.184 +/- 0.024 m and yaw 2.23 +/- 0.42 deg (authors' bundled run 0.156 m, 2.16 deg; odometry alone 64 m); global localisation 9/10; map rebuilt from the scans gives 0.191 m; 7.6 Hz after convergence against 21.8 Hz in the paper (own limit of 10 Hz missed). No table of the paper can be compared: its datasets are private, unreleased or behind registration, and the demo maps and localises with the same scans"
fixes: "EGL context instead of a hidden GLFW window (no display); Matplotlib Agg; seed, start frame and paths as arguments; the picture of every frame left out; OMP_NUM_THREADS set for the Poisson solver under a CPU limit; MESA_GL_VERSION_OVERRIDE for rendering without a GPU"
image_size: 1.8 GB
build_minutes: 3
license: "MIT, as the repository"
work_minutes: 170
date: "2026-12-31"
---

## Summary

The method localises a car in a triangular mesh map with a particle filter: for each particle, OpenGL renders the range
image that the LiDAR would see, and its mean absolute difference to the real one gives the weight. The README demo
(KITTI sequence 07) runs headless in Docker with the upstream files unchanged and gives the accuracy of the result file
that the authors ship. Global localisation and the map building script work too.

The result is **partial** because none of the paper's numbers can be compared. Tables II and III and Fig. 6 use IPB-Car
(private), CARLA (the authors do not plan to release it, issue #7), MulRan and Apollo (scans behind registration). The
README itself says that the demo uses the same scans for mapping and localisation, while the paper uses recordings from
different seasons. The demo errors are therefore expected to be smaller than the paper's, and are not evidence for them.

## Repository

- `src/main_range_mcl.py`: filter loop; `map_module.py`: mesh cut into 100 m tiles; `map_renderer/`: OpenGL shaders,
  50 particles per draw call; `sensor_model.py`: weights; `build_mesh_map.py`: Poisson reconstruction with Open3D.
- `results/demo_loc_results.npz`: the authors' own run of the demo, used here as the reference.
- Odometry is the ground-truth motion plus noise (stated in the README).

## Steps

1. Read the paper (text and page images of Tables I to III), the code and the 8 upstream issues. Wrote the limits
   (C1 to C6 below) before the first run; they were not changed.
2. Fetched mesh and scans from the authors' server (robots.txt allows it). `kitti-07.zip` holds 1101 scans, poses and
   calibration.
3. Built the image with the versions of `requirements.txt` (Python 3.8, Open3D 0.12.0, NumPy 1.19.5). No change needed.
4. The authors' window class needs an X display (upstream issue #5). All rendering goes to framebuffer objects, so
   `docker/egl_window.py` creates an EGL context instead. The mesh loads with 4,282,269 triangles in 8 tiles, the same
   numbers as in the logs of upstream issues #2 and #4.
5. C1: `evaluate.py` and a separately written evaluator agree on the authors' bundled result.
6. C2, C4, C5: tracking with seeds 0 to 4. C3: 10 global runs, one from each start frame 0, 100, ..., 900.
7. C6: map rebuilt from the scans with `build_mesh_map.py`. The first attempt was stopped: with 3 CPUs on a 16-thread
   host the Poisson solver needed 90 to 122 s per local mesh. With `OMP_NUM_THREADS=3` it needed 2 to 19 s for the first three.
8. Extra test nearer to the paper's setting: KITTI 05, map from scans 0 to 899, localisation on scans 1303 to 1559, when
   the car drives the same streets again (same day, not another season). Tracking failed with the unchanged code; the
   cause and the test of it are below.
9. Two variants on KITTI 07, to see whether differences between paper and code matter.

## Result

Metric as in `evaluate.py`: RMSE from 100 frames after the start; success = error below 5 m at every 100th frame.
Standard deviations are over runs.

| Criterion (written before the first run) | Limit | Measured | |
| --- | --- | --- | --- |
| C1 two evaluators on the bundled result | 0.01 m, 0.05 deg | 0.15588 / 0.15588 m, 2.1610 / 2.1611 deg | PASS |
| C2 tracking, 5 seeds, against the bundled run | all succeed, means within 25 % | 5/5; 0.184 m (+18 %), 2.23 deg (+3 %) | PASS |
| C3 global localisation, 10 runs | success >= 0.5, <= 0.83 m, <= 3.87 deg | 9/10; 0.169 +/- 0.044 m, 2.21 +/- 1.04 deg | PASS |
| C4 tracking against odometry alone | less than half | 0.184 m against 64.3 m | PASS |
| C5 time per frame after convergence | <= 0.1 s | 0.131 s (7.6 Hz); paper 21.8 Hz | **FAIL** |
| C6 rebuilt map, 3 seeds | all succeed, <= 1.5 x authors' map | 3/3; 0.191 m | PASS |

Tracking on KITTI 07:

| Run | Location RMSE [m] | max [m] | Yaw RMSE [deg] | Odometry alone [m] |
| --- | --- | --- | --- | --- |
| Authors' bundled result | 0.156 | 0.407 | 2.16 | - |
| seed 0 (upstream default) | 0.143 | 0.317 | 2.22 | 60.9 |
| seed 1 | 0.198 | 0.406 | 1.58 | 64.4 |
| seed 2 | 0.212 | 0.768 | 2.03 | 111.7 |
| seed 3 | 0.193 | 0.416 | 2.80 | 38.4 |
| seed 4 | 0.173 | 0.586 | 2.55 | 46.3 |
| rebuilt map, seeds 0, 1, 2 | 0.191, 0.200, 0.181 | 0.581 | 2.24, 1.57, 1.94 | as above |

Global localisation on KITTI 07 (10,000 particles, no prior): location RMSE of the successful runs 0.126 to 0.269 m, yaw
1.24 to 4.84 deg, converged after 13 to 81 frames. The run from frame 600 converged after 141 frames to a wrong place
(95 m RMSE). The paper's Fig. 6 shows about 0.5 and 0.6 at 10,000 particles, on longer drives with maps from another season.

For context only, the paper's numbers on other data: IPB-Car 0.66 +/- 0.12 m and 1.69 deg, 0.44 +/- 0.03 m and 2.53 deg
(Table II); MulRan 0.83 m, Apollo 0.57 m, CARLA 0.33 to 0.48 m (Table III).

Time: the frame time includes frames where the car stands still and nothing is computed, as in the authors' own average.
The first frame with 10,000 particles takes 10 to 14 s (paper: at most 56.7 s). Host load 1 to 10 on 16 threads, container
limited to 3 CPUs. Rendering and downloading one batch of 50 images takes 0.041 s, comparing them 0.005 s. A user in
upstream issue #1 reports 0.168 s per frame on a GTX 1060. Maximum GPU power 116 W, 47 C.

Extra test, KITTI 05 second pass (257 scans), own map from the first pass:

| Variant | Success | Location RMSE [m] | Yaw RMSE [deg] |
| --- | --- | --- | --- |
| Tracking, unchanged code, seed 0 (then stopped, 10 min per run) | 0/1 | 162 | 61.5 |
| Tracking, height window removed, seeds 0 to 2 | 3/3 | 0.248, 0.224, 0.247 | 1.45, 1.25, 1.67 |
| Global, height window removed, seeds 0 to 2 | 0/3 | 63.0, 62.9, 62.9 | 3.28, 2.59, 3.35 |

The cause of the tracking failure is a fixed height window. `crop_mesh_with_bbox` in `map_module.py` keeps only the part
of the map within 5 m above or below the first pose (`z_level=5`). KITTI 07 stays within -1.8 to 1.4 m, but the mapped
part of KITTI 05 climbs to 8.1 m, so the street around the car is missing: at the true pose of map scan 500 the mean
range difference is 11.2 m, and 4.9 m with the window removed. With it removed, 4.03 instead of 1.91 million triangles
are loaded and the same seed 0 tracks with 0.25 m. The global runs then all end about 63 m away with nearly the right
heading, which looks like a similar stretch of street; this was not examined further.

Variants on KITTI 07 (seeds 0 to 2, unchanged code: 0.143, 0.198, 0.212 m):

| Variant | Location RMSE [m] | Yaw RMSE [deg] |
| --- | --- | --- |
| Weights set back to 1 after resampling (textbook) | 0.178, 0.279, 0.225 | 2.49, 2.08, 2.39 |
| sigma_d = 5 as in the paper (the code uses 2) | 0.567, 0.528, 0.513 | 3.45, 3.32, 2.95 |

Default command, final image:

```
[demo] seed 0: location RMSE 0.143 m, yaw RMSE 2.22 deg (odometry alone: 60.9 m), 9.4 Hz
[demo] RESULT: PASS
```

Three runs with seed 0 gave identical errors; their frame time after convergence was 0.132, 0.139 and 0.107 s.

Without a GPU the same image renders with Mesa (llvmpipe). With 100 particles from the start it needed 5.7 to 6.7 s per scan on
3 CPUs; that run was stopped after 41 scans, so its accuracy was not checked.

The sigma_d of the paper gives errors about three times larger here than the value in the code. The weights that are
kept after resampling make no clear difference.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/PRBonn__range-mcl.git
cd PRBonn__range-mcl
docker build -t range-mcl:demo .
mkdir -p range_mcl_data && chmod 777 range_mcl_data
# demo (fetches 1.5 GB the first time)
docker run --rm --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all -v "$PWD/range_mcl_data:/data" range-mcl:demo
# five seeds
docker run --rm --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all -e SEEDS="0 1 2 3 4" -v "$PWD/range_mcl_data:/data" range-mcl:demo
# global localisation from frame 300, then the check
docker run --rm --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all -v "$PWD/range_mcl_data:/data" range-mcl:demo bash -c \
  "python3 docker/run_mcl.py --data /data/07 --mesh /data/mesh_kitti_07.ply --out /data/out/g.npz --global-localization --start 300 --seed 3 && python3 docker/evaluate_independent.py /data/out/g.npz /data/07"
# rebuild the map
docker run --rm --cpus=3 -e OMP_NUM_THREADS=3 -v "$PWD/range_mcl_data:/data" range-mcl:demo \
  python3 docker/build_map.py --data /data/07 --mesh /data/own_07.ply
```

Runs here used `--cpus=3 --memory=24g` and at most 3 build jobs.

## Limitations / notes

- Same scans for map and localisation on KITTI 07, and odometry made from the ground truth: both are the authors' demo.
  Its accuracy says little about a map from another season.
- The KITTI 05 test needs the KITTI odometry scans (registration at the dataset's site), so it is not in the demo. Its height
  window change and the two variants were applied from test scripts, not to any file in the repository.
- The picture that upstream saves for every frame is left out (`--plots` keeps it). It does not touch the filter.
- Differences between paper and code: sigma_d is 5 in the paper, 2 in `sensor_model.py`; ground is segmented by PCA and
  normals in the paper, by RANSAC in the script; the paper runs Poisson once on the whole cloud, the script every 100 moving scans.
- Table I gives Ouster for MulRan and Velodyne for Apollo, Table III the opposite. For MulRan, Table III gives a yaw RMSE of
  3.14 deg and Fig. 7 gives 2.14 deg.
- `evaluate.py` (the README calls it `evaluation.py`) stops with a shape error when `start_idx` is not 0: the ground-truth yaw
  is cut twice (`could not be broadcast together with shapes (1001,) (901,)`). With the default start frame it is right.
- `mesh_simplify` gives a boolean mask to `remove_triangles_by_index`, which takes it as the indices 0 and 1. In a test with
  768 triangles, 766 stayed instead of 384. So the "ground" part that is coarsened to 1 m is nearly the whole mesh, laid
  over the fine non-ground part. The rebuilt map has 1,300,544 triangles and the authors' map 1,298,969, so their map was
  probably made the same way. The effect on accuracy was not measured.
- `num_reduced`, `converge_thres` and `move_thres` in `localization.yml` are not read; the values are constants in the code.
- After saving the result Python prints ignored `glDelete...` exceptions (upstream issue #1). They are harmless.

## Reviewer note (2026-12-31)

Errors computed again from the raw particles with separate code (own reading of poses and calibration): all 5 tracking runs, 10 global
runs, 3 runs on the rebuilt map, 6 variant runs and the authors' bundled file agree with the tables above to the last printed digit.
Mean time after convergence in the five logs: 0.129 to 0.134 s. `z_level=5` in `crop_mesh_with_bbox` (absolute, around the first pose) and
the value 2.0 in `sensor_model.py` were confirmed in the source. The KITTI 05 runs were not computed again. `partial` is right: the
demo is complete, but no number of the paper can be compared.

## Test of this branch

Same computer (RTX 3090, i7-11700KF, 3 cores and 24 GB for the container), image built from this branch.
All numbers of the tables above were computed again from the raw particle files, including the KITTI 05 runs, and agree.

Differences from the tested replication files: `.dockerignore` is new (the downloaded data cannot get into the image if it is built
again), the demo prints each criterion with the same limits, and the container can run with `--user`. The filter is the same: the
demo with seed 0 gives exactly the same particles as the first run (0.143 m, 2.22 deg, `RESULT: PASS`).

**Standard deviations**: the values after "+/-" above are population values (n). With n-1: tracking 0.027 m and 0.47 deg, global
0.047 m and 1.11 deg.

**Speed.** The 7.6 Hz above are the authors' own average, which includes the frame of convergence with 10,000 particles (about 10 s).
Without this frame the five tracking runs have 8.2 Hz; counting only the frames where the filter is updated, 7.2 Hz. On the nearly idle
computer three more runs had 7.1, 7.2 and 7.3 Hz (authors' average). The limit of 10 Hz is missed in all these cases.
For 100 particles `update_weights_instanced` makes three draw calls, the last one with no particle, because the loop runs
`int(n / max_instance) + 1` times. An empty call takes 0.013 s, a full one 0.033 s (median). Without the empty call the particles are
identical and the average goes from 0.139 to 0.127 s, so this is not the main reason for the difference from the paper.

**`evaluate.py` with a start frame.** It stops with the shape error for the nine global runs that do not start at frame 0. With
`gt_yaw` instead of `gt_yaw[start_idx:]` and `diffs_dist[interval...]` instead of `diffs_dist[start_idx+interval...]`, a copy of it runs
for all ten and agrees with our evaluator (within 0.0001 m and 0.002 deg; the run from frame 600 is a failure in both).

**Height window (`z_level=5`).** The published maps fit in it: KITTI 07 reaches from -5.6 to 4.9 m and MulRan KAIST from
-3.1 to 5.0 m. The Apollo map (5.4 GB) was not downloaded. So the window is right for these maps, and it is a limit only for
hilly places. With the window centred on the mean height of each tile (`tiles[idx].z`, which the code already computes),
KITTI 05 has the same errors as with the window removed: 0.248, 0.224, 0.247 m (3/3). With the unchanged code, seeds 1 and
2 now fail like seed 0 (153 and 131 m; 0/3). On KITTI 07 (seed 0) the centred window gives 0.142 m instead of 0.143 m. These changes were
made from test scripts, not in a file of the repository.

**`mesh_simplify`.** On a flat test mesh, half ground (6400 triangles) and half not (6400), the result has 400 coarse triangles for the
ground, as intended, and 6800 for the other half: the 6400 fine ones and 400 coarse ones on top. With `remove_triangles_by_mask` for
the boolean mask it has 400 and 6400. The effect on the accuracy was not measured.

**Final test**: fresh clone of this branch, image built, empty data folder, the command of the Dockerfile header. The demo downloaded the
data (1.5 GB) and ended with `RESULT: PASS` (0.143 m, 2.22 deg, 7.3 Hz; 331 s with the download; at most 42 C and 105 W). An image
built again with the data folder in place contains no KITTI scans, poses or map.
