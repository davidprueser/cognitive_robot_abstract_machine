## Plan
- rk-perception-executor = cram2#1211 + cram2 main, with #1211's runner (compile_perception_engine, PipelineRestartExtension, StopRequestMonitor) replaced by PerceptionExecutor (fork draft PR #60, base sanic-rk-cramph-visualizer = 04f0caf7e1)
- Keep #1211's StatechartRoboKudo, startup rollback, camera teardown and viewers; the pipeline restarts through its reset condition; manual mode stays dropped (user's earlier choice)

## Done
- 2026-12-15 rebuild: base fast-forwarded to 04f0caf7e1 (1211 at 8775498340 merged with cram2 main 1534a2baf3, no conflicts); 0c83fe01b1 force-pushed; old state kept locally as rk-perception-executor-before-1211-rebuild (7d9843e619)
- test_statechart: 75 passed at 0c83fe01b1; krrood format/check clean; headless smoke run exits 0 on SIGINT
- PR #60 title/description rewritten against #1211

## Next
- Validate against the rosbag (fork PR #45 baseline)
- Discuss with Sanic: stop no longer interrupts the pipeline (stays RUNNING); manual mode dropped
