---
'@skild-ai/steel-webgpu': minor
---

Remove old setting names. Use `contact_hertz` and `contact_damping_ratio` for `contact_regularization` and `SimOptions.regularization`, `direct_loop_closure` for `closure_direct_solve`, and `closure_direct_pivot_floor` for `closure_rank_floor`. The old names are ignored like any other unknown solver key.
