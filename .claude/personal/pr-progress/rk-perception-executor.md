## Plan
- PerceptionExecutor(StatechartExecutor) replaces Sanic's StatechartRunner and statechart_main's tick loop (fork draft PR #60, base sanic-rk-cramph-visualizer, sibling of #59)
- The chart repeats itself: pipeline.reset_condition = pipeline.is_terminated; _once adds an EndStatechart
- User's choices: drop manual-trigger mode for now; keep shared-world joining in the script

## Done
- 7d9843e619 on rk-perception-executor (worktree ~/repos/cram-worktrees/rk-perception-executor): executor.py, executor_extensions.py (VisualizationExecutorExtension, GrowingWorldRvizVisualization), runner.py -> analysis_engine.py, StatechartViewers as a TickingExecutorExtension
- test_statechart: 61 pass, 1 fails (#58's superseded-annotation test, fails identically on the base; #59 fixes it); krrood format/check clean; headless smoke run exits 0 on SIGINT
- Fork draft PR #60 opened with label api-break (fork has no new-feature label)

## Next
- Validate against the rosbag (fork PR #45 baseline)
- Resolve the test_visualization.py conflict with #59 when the second of the two merges
- Discuss with Sanic: manual-trigger mode as a trigger monitor node gating the reset condition
