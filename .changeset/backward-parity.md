---
'@skild-ai/steel-webgpu': minor
---

Expand `Sim.backward()` GPU differentiability parity with `steel-metal`:

- Support `contact_hertz` (`HERTZ = 1`) and `contact_compliance` (`COMPL = 1`) in GPU tape capture and implicit KKT adjoint solves (per-contact regularization diagonal + gap-bias slope differentiation).
- Support `drive_mode = "scaled"` (`DRIVE_SCALED = 1`) with exact effort-scaled implicit stiffness differentiation in both GPU (`backward_pullback_dofs`) and CPU (`backwardStepCPU`) backward passes.
- Support same-articulation self-contact (`artA == artB`), dense loop closures (`NLOOP > 0`), and mimic joints (`NMIMIC > 0`) via `tape_capture_extra` and articulated tree adjoint pullbacks.
- Support active/locked joint limits, active velocity limits (articulated and free-body), the pre-step rescaling of over-speed joints, and joint friction (sticking bilateral rows + constant-bound slipping) in GPU backward, keeping guards only for genuinely unsupported paths (`DIRECT_CLOSURE` / `NCLOS`, slipping load-dependent joint friction, restitution, cables, sleeping, patch friction, velocity iterations, torsion radius, non-fixed-normal friction modes, pyramidal angular friction).
