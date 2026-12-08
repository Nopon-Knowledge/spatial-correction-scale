"""Read the rounded E0–E10 appendix and recompute endpoint checks used in the paper."""
from collections import Counter
from decimal import Decimal
from pathlib import Path
import re
import numpy as np

report = (Path(__file__).resolve().parent/'e0_e10.md').read_text(encoding='utf-8')
rows = [[col.strip() for col in s.strip('|').split('|')] for s in report.split('## Appendix.',1)[1].splitlines()
        if re.match(r'^\| T[RHS]-\d{3}-[AB] \|',s)]
expected = [f'T{w}-{i:03}-{v}' for w in 'RHS' for i in range(1,97) for v in 'AB']
assert [r[0] for r in rows] == expected
for name, group in [('Rain',rows[:192]),('Haze',rows[192:384]),('Snow',rows[384:]),('Pooled',rows)]:
    values=np.array([[float(r[j]) for j in [1,2,3,4,5,7,8,10]] for r in group])
    skip, shared, full, full_gain, fixed, routed, route_gain, regret = values.T
    harmed = full_gain < -.005
    routed_harm = (routed-shared) < -.005
    print(name, 'distinct complete score/action tuples:',len(set(tuple(r[1:]) for r in group)))
    print('C-F, router-D16:', full_gain.mean(), route_gain.mean())
    print('router actions:',dict(Counter(r[6] for r in group)))
    print('losses relative to F, recovered, new, ending:',harmed.sum(),(harmed & ~routed_harm).sum(),
          (~harmed & routed_harm).sum(),routed_harm.sum())
    print('recorded best-action matches; recorded shortfall within .02 dB:',sum(r[6]==r[9] for r in group), (regret<=.02).sum())
    if len(group)==192:
        # Sample scenes with replacement and keep both views in each draw.
        indices=np.random.default_rng(17011).integers(96,size=(10_000,96))
        draws=route_gain.reshape(96,2).mean(axis=1)[indices].mean(axis=1)
        print('router-D16 scene interval:',np.quantile(draws,[.025,.975]))
        full_draws = full_gain.reshape(96, 2).mean(axis=1)[indices].mean(axis=1)
        print('C-F scene interval:', np.quantile(full_draws, [.025, .975]))

# Each bootstrap replicate samples scenes separately within weather.
scene_gains = np.array([float(r[8]) for r in rows]).reshape(3, 96, 2).mean(axis=2)
generator = np.random.default_rng(17011)
stratified_means = []
for group in scene_gains:
    indices = generator.integers(96, size=(10_000, 96))
    stratified_means.append(group[indices].mean(axis=1))
pooled = np.mean(stratified_means, axis=0)
print("Pooled selector minus D16, scene-stratified 95% interval:", np.quantile(pooled, [.025, .975]))
for group in (rows[:192], rows[192:384], rows[384:], rows):
    means = [np.mean([float(r[col]) for r in group]) for col in (1, 2, 3, 5, 7)]
    oracle = np.mean([float(r[7]) + float(r[10]) for r in group])
    print("Absolute mean PSNR (skip, F, C, D16, selected, recorded oracle):", *means, oracle)

# The export contains scores for skip, D16 and the selected action on every view.
# Compare these observable scores with the best-action label wherever possible.
# Each printed PSNR has four decimal places.
print("Views where an observed candidate outscores the recorded best action:")
for row in rows:
    selected_action = row[6]
    recorded_best = row[9]
    observed = {"skip": Decimal(row[1]), "D16": Decimal(row[5]),
                selected_action: Decimal(row[7])}
    if recorded_best in observed:
        best_observed = max(observed, key=observed.get)
        difference = observed[best_observed] - observed[recorded_best]
        if difference > Decimal("0.0001"):
            print(row[0], "recorded:", recorded_best, "higher:", best_observed,
                  "difference (dB):", difference)
