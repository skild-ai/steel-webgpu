---
'@skild-ai/steel-webgpu': patch
---

The `<MJCF>` handle drives named joints: `setJointTarget` and `setJointForce` take the joint's Newton dof, also for each hinge and slide of a body with several, and `LoadedRobot.dofs` is typed as the joint and axis pairs `loadMJCF` returns.
