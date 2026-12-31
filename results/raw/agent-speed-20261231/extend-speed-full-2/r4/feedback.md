对错没过。90 个用例查了 4 个，错了 4 个：
- 32x8x128-新1-前缀4095-平：跑不了，RuntimeError: PassManager::run failed
- 32x8x128-新1-前缀4095-尖：跑不了，RuntimeError: PassManager::run failed
- 32x8x128-新1-前缀4097-平：跑不了，RuntimeError: PassManager::run failed
- 32x8x128-新1-前缀4097-尖：跑不了，RuntimeError: PassManager::run failed