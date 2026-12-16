# Traffic forecasting for link sleeping in ISP networks

This repository contains the code for our EPFL CS-433 project. The report has three parts, and so does the code:

1. **Forecasting study.**  We compare eight forecasters on the SWITCH and SURF backbones at 5, 10, and 60 minute granularities. We consider both link-load and OD matrix representations. Models:
    - Persistence
    - Seasonal Naive
    - Chronos-2 (pretrained)
    - TTM-R2 (pretrained)
    - GRU
    - MPGCN
    - GLSTaGAT
    - ODformer

    We also check four of the models against their paper's scores on Abilene as a baseline.

2. **Forecasts drive Hypnos.** We investigate the impact of delay on Hypnos (Röllin et al., HotCarbon '24) and show that forecasting mitigates the adverse effects of adding a delay to the models actions.
3. **Learned control.** We train a PPO link-sleep controller on the SWITCH dataset that is first cloned from Hypnos. We train multiple models on varying demand scales and sleep/wake delays.

## Layout

```
main.py                    main entry point that processes data, queues jobs, and generates results
src/ntf/
  jobs.py                  every job behind the results, with its id and exact arguments
  results.py               every table stored in RESULTS.md and figure, from saved results
  data/                    SWITCH / SURF (isp.py) and Abilene (abilene.py) as NetworkData. Also includes gap filling (loader.py),
                           tomogravity traffic matrices (traffic_matrix.py), coarser steps (granularity.py)
  model/                   contains all the forecasters and sleep controllers
  evaluation/              forecasting.py (one run of the study), literature.py (Abilene check), hypnos.py (Hypnos
                           with forecasts), rollout.py (scores a controller), metrics.py, replay.py (for the map)
  rl/                      environment.py (Defines the Gymnasium env), train.py (Behavior Cloning + PPO), imitation.py, gnn.py (GATv2 policy),
                           forecasts.py (the forecasts the controllers observe)
  simulator/               the network simulator  and an interactive map
scripts/
  setup.sh                 Set up Python environments using uv
  prepare_data.sh          downloads and builds the data, including our trained models and data
  slurm/cpu.sbatch         runs a part's jobs as a Slurm array on CPUs (RL sweep, Hypnos)
  slurm/gpu.sbatch         the same on GPUs (forecasting study)
requirements/              pinned package versions of each environment
third_party/hypnos/        the original Hypnos code (reference for model/hypnos.py, see its NOTICE)
```

It should be noted that every module also runs on its own. For example: `python -m ntf.rl.train -h`. Outputs go to `experiments/` and data to `data/`, both untracked.

## Setup

We support setting up only specific parts of our pipeline. 

```bash
bash scripts/setup.sh rl            # CPU: RL sweep, Hypnos, results, map -> venv/rl
bash scripts/setup.sh forecasting   # GPU: forecasting study, RL forecast inputs -> venv/forecasting
source venv/rl/bin/activate
```

## Data

We supply a script that automatically downloads, extracts, and processes the data.

```bash
bash scripts/prepare_data.sh               # SWITCH, SURF, Abilene, and Abilene's map files
```

- **SWITCH and SURF**: the Hypnos dataset ([Zenodo 12580396](https://doi.org/10.5281/zenodo.12580396), CC-BY-4.0), which we then process and build into `data/isp/` using `python main.py data`.
- **Abilene**: from CESNET's time-series zoo with its package `cesnet-tszoo` (for the comparison with the papers), and Yin Zhang's traffic matrices for the map.

For forecasting, we split SWITCH into training, validation, and test sets. From start to 29 Jan 2024, 29 Jan to 4 Feb, and 4 Mar and onward respectively. For SURF we train up
to 8 Apr, validate on 8 Apr, test from 9 Apr.

For the RL controllers, we train on data between 5 and 25 Feb, validate on 26 Feb to 3 Mar and test on 4 to 13 Mar. 

## Reproducing the results

All our results are reproducible using specific scripts that we have provide below.


### 1. Tables and figures from our saved results

We supply scripts to regenerate our figures and tables from the raw data that can be downloaded.

```bash
bash scripts/prepare_data.sh results   # every run's scores from our Zenodo record (~130 MB) -> experiments/
python main.py results
```

Running the commands above produces `experiments/results/RESULTS.md`, which is a markdown file containing tables of our raw data, as well as all our report's figures. The `results` archive also holds the RL forecast inputs (`experiments/rl_runs/forecasts`), which the report compares with the actual loads.

### 2. Scores from our trained models

We supply the trained model weights as well, so the test scores can be validated with the following commands:

```bash
bash scripts/prepare_data.sh switch surf results forecast-models rl-models   # data, scores, models (~19 GB)
python main.py forecast list             # the study's jobs: id, name, command
python main.py forecast score 68         # e.g. GRU, SWITCH, 60 min, link: test scores again -> score.json
python main.py rl score 304              # e.g. the main method at ×2, delays 10 / 15 min, all forecasts, seed 0
```

`score` loads a finished run's saved model(s), scores them on the test split again and writes `score.json` next to the run's `test.json`, printing how far the two lie apart. 

### 3. Everything from scratch

Should you for some reason need to re-train everything from scratch, we also supply sbatch scripts that schedule all our Slurm jobs.

The jobs of each part are listed with their exact arguments by `python main.py <part> list`. To run one job at a time use `python main.py <part> train ID`. To run them all at once on Slurm, from the root of the repo folder, run:

```bash
sbatch --array=0-90 scripts/slurm/gpu.sbatch                                         # forecasting, ~40 GPU-hours
sbatch --array=0-944 scripts/slurm/cpu.sbatch rl                                     # RL sweep, MLP policies
sbatch --array=945-956 --cpus-per-task=2 --time=22:00:00 scripts/slurm/cpu.sbatch rl # RL sweep, GATv2 policies
sbatch --array=0-39 --time=04:00:00 scripts/slurm/cpu.sbatch hypnos                  # Hypnos with forecasts
python main.py results
```

To quickly test that training works, you can run a short RL training job with only around 8k PPO steps using:

```bash
F=experiments/rl_runs/forecasts
python -m ntf.rl.train --network switch --dates 2024-02-05 2024-02-26 2024-03-04 --extra-loss --flap 12 --lam 1000 \
    --route-cache-mb 256 --scale 2 --sleep-minutes 10 --wake-minutes 15 --imitate hypnos --seed 0 \
    --forecasts $F/switch-5min-link-chronos-k3-from2024-02-05-q90.npy $F/switch-1h-link-chronos-k1-from2024-02-05-q90.npy \
    $F/switch-1d-link-chronos-k1-from2024-02-05-q90.npy --timesteps 8192 --eval-every 4096 --out experiments/check
```

## Job ids

We use bits to represent different parameter combinations for our jobs. This means that the parameter configuration can be read directly from the job id using bit shifts. Below we describe how to encode/decode it.

- **forecast**: `id = model << 4 | network << 3 | minutes << 1 | form`, indices into
  - persistence, seasonal naive, Chronos-2, TTM, GRU, MPGCN, GLSTaGAT, ODformer
  
  - SWITCH, SURF
  - 5, 10, 60
  - link, OD
- **rl**: `id = delays_high << 15 | size << 13 | variant << 10 | scale << 7 | delays << 5 | forecasts << 2 | seed`,
  indices into the lists of `src/ntf/jobs.py` (delays index = `delays + 4 × delays_high`). Run directories are named
  `<id>-<variant>[-h<MLP size>]-x<scale>-d<sleep>-<wake>-<forecasts>-s<seed>`.
- **hypnos**: `id = scale << 3 | delays`.

## The map

We also provide a webview of our simulator that allows the user to better visualise how the traffic is flowing through the network and how the sleep models are actually performing. The following command loads both Hypnos and one of the RL trained models for comparison:

```bash
python -m ntf.simulator.view switch --agent hypnos --agent experiments/rl_runs/switch-sweep/0304-main-x2-d10-15-all-s0
```

## Third-party code

- Hypnos: `src/ntf/model/hypnos.py` ports the per-step loop of [nsg-ethz/hypnos](https://github.com/nsg-ethz/hypnos) commit 087acb3, kept in `third_party/hypnos/`); deviations are marked in its docstring.
- MPGCN: copied from the PyTorch replication [underdoc-wang/MPGCN](https://github.com/underdoc-wang/MPGCN) (MIT).
- Chronos-2 and TTM-R2 run through their official packages ([chronos-forecasting](https://github.com/amazon-science/chronos-forecasting), [granite-tsfm](https://github.com/ibm-granite/granite-tsfm)).
- GRU, GLSTaGAT and ODformer have no published code. They are implemented from their papers (sources and deviations in each module's docstring).
