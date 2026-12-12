---
'@skild-ai/steel-webgpu': patch
---

`loadMJCF` expands `<include>` files as MuJoCo does, so a MuJoCo Menagerie `scene.xml` loads its robot instead of an empty world. Repeated `<compiler>`, top-level `<default>` and `<worldbody>` sections from included files add up, and a `loadText` option reads the included files (default `fetch`).
