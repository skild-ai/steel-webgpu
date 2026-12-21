---
'@skild-ai/steel-webgpu': patch
---

`loadMJCF` keeps one actuator default per class, as MuJoCo does, so a `position`, `velocity` or `general` actuator reads defaults written by the other elements. A shortcut starts from the nearest class written with the same shortcut or a fixed-gain `general`. Hello Robot Stretch 3's lift servo, written as `<position class="lift"/>` over a `general` default, now loads with kp 400 and kv 100 instead of kp 1.
