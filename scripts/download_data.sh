#!/usr/bin/env bash
# Download datasets into data/ (not tracked by git). Links are also listed in datalink.txt.
#   bash scripts/download_data.sh                      # all four datasets (about 3.5 GB)
#   bash scripts/download_data.sh nslkdd unswnb15      # only some of them
set -e
cd "$(dirname "$0")/.." && mkdir -p data && cd data
HF=https://huggingface.co/datasets

fetch() {                                              # fetch <url> <file> [sha256 prefix]
  [ -f "$2" ] && { echo "$2: already there"; return; }
  mkdir -p "$(dirname "$2")"
  curl -fL --retry 5 -C - -o "$2.part" "$1"
  if [ -n "$3" ]; then
    case "$(sha256sum "$2.part")" in "$3"*) ;; *) echo "$2: checksum mismatch" >&2; exit 1 ;; esac
  fi
  mv "$2.part" "$2"
}

[ $# -eq 0 ] && set -- nslkdd cicids2017 unswnb15 cicddos2019
for D in "$@"; do
  case "$D" in
    nslkdd)
      for F in KDDTrain+.txt KDDTest+.txt; do
        fetch "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/$F" "nsl-kdd/$F"
      done ;;
    cicids2017)
      fetch "$HF/bencorn/CICIDS2017/resolve/main/csvs/GeneratedLabelledFlows.zip" cic-ids2017.zip 7bdbef286f88 ;;
    unswnb15)
      fetch "$HF/Mireu-Lab/UNSW-NB15/resolve/main/Archives/UNSW-NB15.zip" unsw-nb15.zip 830a2db1d409 ;;
    cicddos2019)
      fetch "$HF/bencorn/CICDDoS2019/resolve/main/csvs/CSV-01-12.zip" cic-ddos2019/CSV-01-12.zip d5224f73b59f
      fetch "$HF/bencorn/CICDDoS2019/resolve/main/csvs/CSV-03-11.zip" cic-ddos2019/CSV-03-11.zip a81d8ce59a81 ;;
    *) echo "unknown dataset $D" >&2; exit 1 ;;
  esac
done
