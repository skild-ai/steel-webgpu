---
'@skild-ai/steel-webgpu': patch
---

`loadMJCF` reads a positive `biasprm[2]` on a PD `general` actuator as a damping ratio, as MuJoCo's compiler does, and resolves it like a position actuator's `dampratio`. Such servos, like Sharpa Wave's right hand, used to load with negative drive damping.
