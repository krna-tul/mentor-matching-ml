#!/bin/zsh
# Runs the three BERT experiments. Finished seeds are skipped. Use another Python with: PYTHON=/path/to/python ./run_bert_all.sh
cd "${0:A:h}"
PY="${PYTHON:-python3}"
[[ -z "$PYTHON" && -x ../.venv/bin/python ]] && PY=../.venv/bin/python
if [[ -d ../.hf_cache ]]; then export HF_HOME="${0:A:h}/../.hf_cache" HF_HUB_OFFLINE=1; fi
export HF_HUB_DISABLE_TELEMETRY=1
for cfg in "grouped manual" "grouped synthetic" "random manual"; do
  "$PY" -W ignore step4_bert.py ${=cfg} 1000 1010 2>&1 | grep --line-buffered -E "F1|Error|error|Traceback" | tee -a results/bert_runs.log
done
