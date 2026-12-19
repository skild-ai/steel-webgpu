---
'@skild-ai/steel-webgpu': patch
---

`loadMJCF` keeps the geoms inside a `<frame>`, posed by the frame and using its `childclass`, for colliders, visual meshes and body mass. They were skipped, so i2rt YAM's fingers had no colliders and Apptronik Apollo's fingers were missing meshes.
