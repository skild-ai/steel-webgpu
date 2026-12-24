---
'@skild-ai/steel-webgpu': patch
---

Remove the last traces of `contact_regularization` and `SimOptions.regularization`. Contact softness is set by `contact_hertz` and `contact_damping_ratio`.
