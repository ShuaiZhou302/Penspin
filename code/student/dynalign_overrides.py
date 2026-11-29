"""Hydra overrides for the dynalign-A training/eval env: DR ranges re-centred on the fitted parameters.

Default ranges (configs/task/AllegroHandHora.yaml): friction 0.3-3.0, P gain 2.5-3.5, D gain 0.09-0.11. Variant A keeps the
P/D relative widths and multiplies them by the fitted multipliers, and narrows friction to +-20 % around the fitted value
(the default 0.3-3.0 range would make a fitted friction meaningless). Restitution, rest offset, joint friction and armature
are fixed to the fitted values inside allegro_hand_hora.py (PENSPIN_DYNALIGN_PARAMS).
usage: python dynalign_overrides.py <A_cem.json>   -> prints the override string
"""
import json
import sys

f = json.load(open(sys.argv[1]))['fitted']
r = 'task.env.randomization.'
print(' '.join([f"{r}randomizeFrictionLower={0.8 * f['friction']:.4f}", f"{r}randomizeFrictionUpper={1.2 * f['friction']:.4f}",
                f"{r}randomizePGainLower={2.5 * f['p_mult']:.4f}", f"{r}randomizePGainUpper={3.5 * f['p_mult']:.4f}",
                f"{r}randomizeDGainLower={0.09 * f['d_mult']:.4f}", f"{r}randomizeDGainUpper={0.11 * f['d_mult']:.4f}"]))
