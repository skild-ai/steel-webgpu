---
'@skild-ai/steel-webgpu': minor
---

Differentiate articulated rollouts on the GPU under gravity, including contact coupling, orientation integration and per-substep control gradients. `Sim.backward()` now rejects contact patch friction instead of returning wrong gradients; set the solver's `friction_anchor_beta` to 0 for per-contact friction. It also rejects cables, restitution, contact compliance, velocity iterations, sleeping, other friction modes, torsion patches and contact within one articulation, whose gradients were silently wrong.
