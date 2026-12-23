---
'@skild-ai/steel-webgpu': patch
---

Applied forces and torques on a loose body or articulated link now wake its contact island, and sleeping articulations no longer race with the contact solve. The opt-in `sleep_stationary_drives` solver setting lets supported islands with constant position targets rest until an input or contact changes.
