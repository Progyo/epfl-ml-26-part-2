#!/usr/bin/env bash
# Downloads raw data into data/


set -e
mkdir -p data/isp data/abilene data/geant

# SWITCH + SURF real link loads and topologies (Hypnos paper, Röllin et al. 2024)
I=https://zenodo.org/records/12580396/files
for f in README.md SURF.tar.gz SwitchLAN.tar.gz; do curl -fL -o data/isp/$f "$I/$f?download=1"; done
tar xzf data/isp/SURF.tar.gz -C data/isp
tar xzf data/isp/SwitchLAN.tar.gz -C data/isp

# Abilene as the simulator reads it (Yin Zhang's TMs: 24 weeks of 5-min OD matrices, routing, topology)
Z=https://www.cs.utexas.edu/~yzhang/research/AbileneTM
for f in readme.txt A links demands topo-2003-04-10.txt $(seq -f "X%02g.gz" 1 24); do curl -fL -o data/abilene/$f $Z/$f; done

# Abilene + GEANT real traffic matrices and topologies (SNDlib)
S=https://sndlib.put.poznan.pl/download
curl -fL -o data/abilene/tm.tgz $S/directed-abilene-zhang-5min-over-6months-ALL.tgz
curl -fL -o data/geant/tm.tgz $S/directed-geant-uhlig-15min-over-4months-ALL.tgz
for n in abilene geant; do
  curl -fL -o data/$n/network.txt $S/sndlib-networks-native/$n.txt
  tar xzf data/$n/tm.tgz -C data/$n
done
