#!/bin/bash
# Waits until rl2_chain.sh on GPU $1 has finished (CHAIN_DONE, after its IG evals), then starts rl3_chain.sh on the same GPU (seed $1).
cd "$(dirname "${BASH_SOURCE[0]}")"
G=$1
until grep -q "CHAIN_DONE gpu$G rlft2_t$G" chain2_gpu$G.log 2>/dev/null; do
  if grep -q -E 'exit=[1-9]' chain2_gpu$G.log 2>/dev/null; then echo "$(date '+%F %T') rl2 gpu$G failed; rl3 not started"; exit 1; fi
  sleep 60
done
echo "$(date '+%F %T') rl2 gpu$G done; starting rl3_chain.sh $G $G"
setsid nohup bash rl3_chain.sh $G $G > chain3_gpu$G.log 2>&1 < /dev/null &
