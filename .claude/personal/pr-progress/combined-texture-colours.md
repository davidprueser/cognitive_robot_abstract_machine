## Plan
- Combining shapes keeps texture colours under any base colour factor: the texture carries the tint (glTF linear-light rule), the factor is dropped
- Upstream cram2#1149 against main, built on cram2#1146 (fork PR #52, shared-texture-images); fork PR #53 stays draft

## Done
- aadf571d1d tint fix + failing-first test; 3effc64338 parameter docs; 77be104f69 merges shared-texture-images ec528217b5
- test_geometry 410 passed, combining-mesh suites 438 passed (errors only missing ROS assets iai_objects, iai_kitchen); krrood check clean
- PR #53 description rewritten; cram2#1149 opened 2026-12-04 ready for review, label bug-fix, merges cleanly into cram2/main 3cb68b75d4

## Next
- Once cram2#1146 merges: merge cram2/main into combined-texture-colours so #1149 shows only its own diff
- Watch #1149 CI
- File the trimesh issue (pack.multiply_factor multiplies by the factor in 0-255)
