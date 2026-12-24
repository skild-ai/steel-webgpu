---
"@skild-ai/steel-webgpu": minor
---

Wire GPU-resident pinch block APG solve in-sweep inside `solve` (after gravity and PGS position sweeps, skipping `S_PINCH_OWNED` rows in regular PGS sweeps) and enable `solver.pinch_blocks` on GPU with full `steel-metal` Colored solver parity.
