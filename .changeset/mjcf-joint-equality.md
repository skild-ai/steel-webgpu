---
'@skild-ai/steel-webgpu': patch
---

`loadMJCF` turns `<equality><joint>` into mimic joints, as Newton's importer does, so the two fingers of a gripper such as the Panda's or Aloha's move together. `joint1` follows `c0 + c1 * joint2` from `polycoef`; equalities between multi-dof joints, without `joint2` or inactive are skipped, and higher-order terms are dropped, each with a warning.
