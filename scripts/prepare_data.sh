#!/usr/bin/env bash
# Downloads and prepares the data (into data/, gitignored). Each step is skipped when its output exists; rerun to finish
# an interrupted one. Run it in the project's environment (scripts/setup.sh), from anywhere:
#
#   bash scripts/prepare_data.sh switch surf abilene     # what the experiments need (default: all of it)
#   bash scripts/prepare_data.sh map                     # Abilene's files for the map only (ntf.simulator.view)
#   bash scripts/prepare_data.sh results                 # our scores and RL forecast inputs, for the tables (~130 MB)
#   bash scripts/prepare_data.sh forecast-models         # our trained forecasters, to score them again (~9 GB)
#   bash scripts/prepare_data.sh rl-models               # our trained RL policies, likewise (~10 GB)
#
# switch, surf  The Hypnos dataset, checked against Zenodo's MD5, unpacked into data/isp/SWITCH and data/isp/SURF, 
#               then built into data/isp/<network>_* by `python main.py data` (link loads, gaps filled, calendar,
#               tomogravity traffic matrix; a GPU speeds the last one up) and the traffic matrix written as a memory
#               map (ntf.rl.environment.isp_data).
# abilene       Abilene from CESNET's time-series zoo with its own package, cesnet-tszoo 2.3.0 (checks the file's
#               SHA-256), into data/tszoo/databases/Abilene/.
# map           Yin Zhang's Abilene traffic matrices and topology into data/abilene/.
# results       Every run's scores (forecasting study, Abilene check, RL sweep, Hypnos) and the RL forecast inputs
#               (experiments/rl_runs/forecasts) from our Zenodo record, unpacked into experiments/ where the code
#               writes them: what `python main.py results` reads.
# forecast-models
#               The trained forecasters (model.pt), likewise: with results, what `python main.py forecast score ID`
#               loads.
# rl-models     The RL runs' policies (bc_model.zip, best_model.zip without its optimizer state, which only resuming
#               training needs) and settings (config.json, names.json, observation.json), likewise: with results,
#               what `python main.py rl score ID` loads.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
RECORD=${RECORD:-25304959}  # our Zenodo record, doi:10.5281/zenodo.25304959
mkdir -p data/isp

md5() { if command -v md5sum >/dev/null; then md5sum "$1" | cut -d' ' -f1; else md5 -q "$1"; fi; }

isp() {  # isp <network> <archive> <folder> <md5>
  local net=$1 archive=$2 folder=$3 md5=$4
  if [ ! -d "data/isp/$folder" ]; then
    if [ ! -f "data/isp/$archive" ] || [ "$(md5 "data/isp/$archive")" != "$md5" ]; then
      echo "$net: downloading $archive (several GB; Zenodo can be slow)"
      curl -fL -A prepare_data.sh --retry 5 --retry-delay 10 -o "data/isp/$archive" \
        "https://zenodo.org/records/12580396/files/$archive?download=1"
      actual=$(md5 "data/isp/$archive")
      [ "$actual" = "$md5" ] || { echo "$archive: MD5 $actual, Zenodo lists $md5" >&2; exit 1; }
    fi
    tar xzf "data/isp/$archive" -C data/isp
  fi
  [ -f "data/isp/${net}_od.parquet" ] || "$PYTHON" main.py data "$net"
  "$PYTHON" -c "import sys; sys.path.insert(0, 'src'); from ntf.rl.environment import isp_data; isp_data('data/isp/$net')"
  echo "$net: ready"
}

for what in "${@:-switch surf abilene map}"; do
  for item in $what; do
    case "$item" in
      switch) isp switch SwitchLAN.tar.gz SWITCH 5059bf1adfb7ca2bef31a4dbd42cc3b3 ;;
      surf) isp surf SURF.tar.gz SURF a0e27ef2f9a173f6f6e6d92ab7a8f396 ;;
      abilene)
        uv run --no-project --with cesnet-tszoo==2.3.0 python -c "
from cesnet_tszoo.datasets import Abilene
Abilene.get_dataset(data_root='data', subset='node2node', aggregation='5_minutes', dataset_type='time_based')"
        echo "abilene: ready" ;;
      map)
        mkdir -p data/abilene
        z=https://www.cs.utexas.edu/~yzhang/research/AbileneTM
        for f in readme.txt A links demands topo-2003-04-10.txt $(seq -f "X%02g.gz" 1 24); do
          [ -f "data/abilene/$f" ] || curl -fL --retry 5 -o "data/abilene/$f" "$z/$f"
        done
        echo "map: ready" ;;
      results|forecast-models|rl-models)
        [ -n "$RECORD" ] || { echo "set RECORD to our Zenodo record's id" >&2; exit 2; }
        file=$item.tar; [ "$item" = results ] && file=results.tar.gz
        [ -f "data/$file" ] || curl -fL -A prepare_data.sh --retry 5 --retry-delay 10 -o "data/$file" \
          "https://zenodo.org/records/$RECORD/files/$file?download=1"
        tar xf "data/$file" -C .
        echo "$item: unpacked into experiments/" ;;
      *) echo "unknown item '$item' (switch, surf, abilene, map, results, forecast-models, rl-models)" >&2; exit 2 ;;
    esac
  done
done
