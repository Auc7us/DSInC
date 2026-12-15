# DSInC

Code to reproduce the experiments in the paper: multi-robot object search with descriptor-only communication on HM3D, MP3D and HM3D-M3.

## Requirements

- Linux with an NVIDIA GPU and EGL (headless rendering)
- conda

## Setup

```bash
./setup_env.sh                # conda env "hb": habitat-sim/lab, evaluation code, PointNav weights
./setup_vlfm_server_env.sh    # conda env "cr_vlfm": BLIP-2, GroundingDINO, MobileSAM, YOLOv7 + weights
```

The MM-Grounding-DINO detector (real-detector HM3D-M3 runs only) needs a separate environment with PyTorch 2.8 and `transformers` 5.24:

```bash
conda create -n mmgdino python=3.10 -y && conda activate mmgdino
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install transformers==5.24.0 flask requests opencv-python-headless pillow numpy
pip install -e third_party/vlfm --no-deps
```

## Data

```
data/
  scene_datasets/hm3d_v0.2/val/         HM3D v0.2 val scenes (with semantic annotations)
  scene_datasets/mp3d/                  MP3D scenes
  objectnav_hm3d_v2/val/                HM3D ObjectNav v2 val episodes
  datasets/objectnav/mp3d/v1/val/       MP3D ObjectNav v1 val episodes
  hm3d_m3/                              HM3D-M3 episode files:
    ma_official_mini_100_samefloor_mixed3_kmquota_seed1123.json.gz
    ma_official_val_1000_samefloor_mixed3_seed1123.json.gz
```

Convert HM3D-M3 into the evaluation format, per team size K, for Mini-100 (`mini`) and the remaining 900 Val-1000 episodes (`rest`):

```bash
M3=data/hm3d_m3; MINI=$M3/ma_official_mini_100_samefloor_mixed3_kmquota_seed1123.json.gz
for k in 2 3 4; do
  python -m utils.m3 $MINI data/objectnav_hm3d_v2/val/content data/objectnav_hm3d_m3mini_k$k/val $k
  python -m utils.m3 $M3/ma_official_val_1000_samefloor_mixed3_seed1123.json.gz \
      data/objectnav_hm3d_v2/val/content data/objectnav_hm3d_m3rest_k$k/val $k $MINI
done
```

## Model servers

Start before running any experiment and keep running:

```bash
cd third_party/vlfm
conda activate cr_vlfm
./scripts/launch_vlm_servers.sh          # ports 12181-12184
```

For the `*_mmgdino` experiments, also start:

```bash
cd third_party/vlfm
conda activate mmgdino
python -m vlfm.vlm.hf_detector_server --model openmmlab-community/mm_grounding_dino_large_all \
    --port 12186 --box_threshold 0.25 --text_threshold 0.25 --shortest_edge 480 --longest_edge 640
```

## Running experiments

```bash
scripts/run_experiment.sh <experiment> [seed]      # seed defaults to 1
```

Every experiment is one row of [scripts/experiments.tsv](scripts/experiments.tsv), which lists its exact flags. Results go to `runs/<experiment>/seed<seed>/`. Shards run in parallel (`MAX_PARALLEL`, default 6), and re-running the same command resumes unfinished shards.

| Experiment | Setting |
|---|---|
| `objnav_nc`, `objnav_dsinc`, `objnav_oracle` | HM3D ObjectNav, 2 robots, 1000 episodes: no communication, DSInC, position-sharing oracle (privileged) |
| `objnav_nc_gt`, `objnav_dsinc_gt`, `objnav_oracle_gt` | Same, with ground-truth perception |
| `objnav_sep1_nc`, `objnav_sep1_dsinc` | Robots start ≤1 m apart, 102 episodes |
| `mp3d_nc`, `mp3d_dsinc`, `mp3d_oracle` | MP3D ObjectNav, 2 robots, 198 episodes |
| `m3_nc_gt`, `m3_dsinc_drop_gt`, `m3_dsinc_defer_gt`, `m3_found_only_gt` | HM3D-M3 Val-1000 (K = 2, 3, 4), ground-truth perception: no communication, DSInC with drop or defer, found-messages only |
| `m3_map_stitch_gt`, `m3_shared_explored_gt` | HM3D-M3 privileged baselines: map stitching with ground-truth poses, shared explored area |
| `m3_nc_mmgdino`, `m3_dsinc_drop_mmgdino` | HM3D-M3 with the MM-Grounding-DINO detector |

The paper uses seed 1, and seeds 1–5 for `m3_nc_gt` and `m3_dsinc_drop_gt`.

## Analysis

Pass a seed directory (`runs/<experiment>/seed1`), or the experiment directory to pool all seeds.

```bash
# ObjectNav: SR within 1 m, Habitat SR and SPL, with paired 95% bootstrap CIs
python analysis/objectnav.py compare runs/objnav_nc/seed1 runs/objnav_dsinc/seed1 runs/objnav_oracle/seed1

# Failure classes (perception vs coverage)
python analysis/objectnav.py failures runs/objnav_nc/seed1 runs/objnav_nc_gt/seed1 runs/objnav_dsinc_gt/seed1

# Overlap of the robots' explored areas and team explored area
python analysis/objectnav.py overlap runs/objnav_nc/seed1 runs/objnav_dsinc/seed1

# HM3D-M3: goal-level SR and makespan SPL, overall and per K (--split rest for the 900 held-out episodes)
python analysis/m3.py runs/m3_nc_gt runs/m3_dsinc_drop_gt runs/m3_found_only_gt runs/m3_map_stitch_gt

# Trajectory figure for one HM3D-M3 episode (hb environment)
python analysis/plot_m3_trajectory.py <m3_id> runs/m3_nc_gt/seed1 runs/m3_dsinc_drop_gt/seed1 out.png
```

## Tests

```bash
PYTHONPATH=multi-robot-setting:third_party/vlfm python -m unittest discover -s tests
```

## Acknowledgements

Built on [VLFM](https://github.com/bdaiinstitute/vlfm) (`third_party/vlfm`, see its LICENSE) and [Habitat-Lab](https://github.com/facebookresearch/habitat-lab) (`multi-robot-setting/habitat`, MIT).
