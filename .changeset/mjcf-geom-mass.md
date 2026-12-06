---
'@skild-ai/steel-webgpu': patch
---

`loadMJCF` gives a body without `<inertial>` the mass, center of mass and inertia MuJoCo and Newton's importer compute from its geoms. Non-colliding geoms and ellipsoids count, geoms outside `compiler inertiagrouprange` do not, and meshes follow `<mesh inertia>` (`legacy` by default, `exact`, `shell`) instead of their collision hull.
