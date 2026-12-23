---
'@skild-ai/steel-webgpu': patch
---

Stop using `atomicCompareExchangeWeak`, which some iOS versions fail to compile (WebKit bug 323873): the contact group, warm-start and friction-anchor tables now fill with `atomicMax`.
