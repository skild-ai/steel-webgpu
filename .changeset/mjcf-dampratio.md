---
'@skild-ai/steel-webgpu': patch
---

`loadMJCF` resolves a position actuator's `dampratio` to drive damping as MuJoCo's compiler does: `finalize()` sets `kd = dampratio * 2 * sqrt(kp / w)`, with `w` the dof's inverse weight at the initial pose, armature included. Servos specified this way, such as SO-ARM100's and G1's, no longer load undamped.
