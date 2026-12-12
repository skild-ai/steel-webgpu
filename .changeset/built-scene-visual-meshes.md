---
'@skild-ai/steel-webgpu': patch
---

`SceneBuilder.finalize()` returns `mesh()` like `loadScene`, so `SteelWorld` and `<Scene>` can draw built scenes with visual meshes, such as URDF and MJCF robots.
