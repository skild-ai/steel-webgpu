---
'@skild-ai/steel-webgpu': patch
---

`Sim.create` takes `collisionInterval`, `prepareInterval` and `massMatrixInterval` (scene keys `collision_interval`, `prepare_interval` and `update_mass_matrix_interval`) to detect contacts, rebuild constraint rows and factor mass matrices less often than every substep. All default to 1, and an interval the scene can't run throws.
