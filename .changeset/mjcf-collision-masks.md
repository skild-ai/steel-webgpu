---
'@skild-ai/steel-webgpu': patch
---

`loadMJCF` follows `contype` and `conaffinity`: two geoms of a model collide only when the contype of one shares a bit with the conaffinity of the other, as in MuJoCo and Newton's importer. Before, only geoms with both set to 0 were left out.
