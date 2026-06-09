#!/bin/bash
# pip install numpy scipy ray

# # Create log directory
# mkdir -p logs


# # Run all experiments sequentially and redirect logs
# python case_homo.py > logs/case_homo.log 2>&1
# python case_hete.py > logs/case_hete.log 2>&1
# python case_hete_d.py > logs/case_hete_d.log 2>&1

# python case_global_homo.py > logs/case_global_homo.log 2>&1
# python case_global_hete.py > logs/case_global_hete.log 2>&1
# python case_global_hete_d.py > logs/case_global_hete_d.log 2>&1

# # Wait for all background processes to finish
# wait

# echo "All experiments have completed."


#!/usr/bin/env bash
set -euo pipefail

# Create log directory
mkdir -p logs

start_ts=$(date +%s)
echo "All experiments started at: $(date '+%F %T')"

run_exp () {
  name="$1"
  script="$2"

  t0=$(date +%s)
  echo "[$name] START: $(date '+%F %T')"
  python "$script" > "logs/${name}.log" 2>&1
  t1=$(date +%s)
  echo "[$name] END:   $(date '+%F %T')  (elapsed: $((t1 - t0))s)"
}

run_exp "case_homo"   "case_homo.py"
run_exp "case_hete"   "case_hete.py"
run_exp "case_hete_d" "case_hete_d.py"

# run_exp "case_global_homo"   "case_global_homo.py"
# run_exp "case_global_hete"   "case_global_hete.py"
# run_exp "case_global_hete_d" "case_global_hete_d.py"

end_ts=$(date +%s)
echo "All experiments completed at: $(date '+%F %T')"
echo "Total elapsed: $((end_ts - start_ts))s"
