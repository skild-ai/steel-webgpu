---
'@skild-ai/steel-webgpu': patch
---

`loadMJCF` no longer rejects a joint equality between two joints of one body, which the loader merges into one D6 joint, as a joint coupled to itself. The equality is skipped with a warning, like other couplings a mimic can't express, so models such as IIT SoftFoot load.
