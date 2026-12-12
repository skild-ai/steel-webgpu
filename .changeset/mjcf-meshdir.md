---
'@skild-ai/steel-webgpu': patch
---

`loadMJCF` resolves meshes next to the model file when `<compiler>` sets no `meshdir`, instead of at the site root, and falls back to `assetdir` as MuJoCo does. Trossen WXAI, Hello Robot Stretch, Google Robot and Barkour vB now load.
