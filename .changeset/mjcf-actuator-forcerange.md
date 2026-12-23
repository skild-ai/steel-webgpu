---
'@skild-ai/steel-webgpu': patch
---

`loadMJCF` reads an actuator's `forcerange` and `forcelimited` through its default class, so a servo whose range is set in a `<default>` no longer drives with an unlimited `effortLimit`. When the joint also has an `actuatorfrcrange`, the tighter limit wins.
