---
'@skild-ai/steel-webgpu': patch
---

`loadMJCF` reads an actuator's `gear`, `ctrlrange` and `ctrllimited` through its default class, as it already does for `forcerange`. Hello Robot Stretch 3's wheels, whose class sets `gear="3"` and `ctrlrange="-6 6"`, now load with both instead of gear 1 and no control range.
