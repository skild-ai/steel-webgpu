---
'@skild-ai/steel-webgpu': patch
---

`setBodyWrench()`, `setJointForce()` and `setBodyTwist()` now wake a sleeping body or articulation, and sleeping articulations no longer race with the contact solve. The opt-in `sleep_stationary_drives` solver setting lets supported islands with constant position targets rest until an input or contact changes.
