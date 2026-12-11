## Plan
- Fork PR #57 / upstream cram2#1190 (rerun-catalog-extra): rerun-sdk[datafusion] -> rerun-sdk[catalog]>=0.35, fixing the semantic_digital_twin CI job on main and every PR

## Done
- 2026-12-11: cbe2c80505 pushed; fork PR #57 and upstream cram2#1190 (label maintenance) opened; rerun 0.46 catalog client verified with and without datafusion 54; test_rerun.py not runnable locally (needs ROS package iai_objects)

## Next
- Watch cram2#1190's semantic_digital_twin job; once merged, re-run cram2#1186's semantic_digital_twin job
