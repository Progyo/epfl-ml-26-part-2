#!/usr/bin/env bash
# Downloads raw data into data/


set -e
mkdir -p data/ts26 data/zoo data/abilene data/geant

Z=https://zenodo.org/records/21945629/files
for f in institutions.tar.gz outages.csv weekends_and_holidays.csv school_terms_and_exams_periods.csv europe_time_changes.csv; do
  curl -fL -o data/ts26/$f "$Z/$f?download=1"
done
tar xzf data/ts26/institutions.tar.gz -C data/ts26

curl -fL -o data/zoo/Cesnet201006.gml https://raw.githubusercontent.com/mroughan/InternetTopologyZoo/master/gml/Cesnet201006.gml

S=https://sndlib.put.poznan.pl/download
curl -fL -o data/abilene/tm.tgz $S/directed-abilene-zhang-5min-over-6months-ALL.tgz
curl -fL -o data/geant/tm.tgz $S/directed-geant-uhlig-15min-over-4months-ALL.tgz
for n in abilene geant; do
  curl -fL -o data/$n/network.txt $S/sndlib-networks-native/$n.txt
  tar xzf data/$n/tm.tgz -C data/$n
done
