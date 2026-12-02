#!/bin/bash
# Starts rl_dr_chain.sh on GPU0 (seed 1) once the attribution control on GPU0 (rlft_noppo_t0) has finished, including its evals.
cd "$(dirname "${BASH_SOURCE[0]}")"
until grep -q "CHAIN_DONE gpu0 rlft_noppo_t0" chain_noppo_gpu0.log 2>/dev/null; do
  if grep -q -E 'exit=[1-9]' chain_noppo_gpu0.log 2>/dev/null; then echo "$(date '+%F %T') noppo gpu0 failed; DR t1 not started"; exit 1; fi
  sleep 60
done
echo "$(date '+%F %T') noppo gpu0 done; starting rl_dr_chain.sh 0 1"
setsid nohup bash rl_dr_chain.sh 0 1 > chain_dr_gpu0.log 2>&1 < /dev/null &
