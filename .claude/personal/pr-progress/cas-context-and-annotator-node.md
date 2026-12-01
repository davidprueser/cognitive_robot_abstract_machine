## Plan
- robokudo.statechart: PerceptionStatechartNode, PerceptionFrameContext, AnnotatorNode, ThreadedAnnotatorNode
- No pipeline node (decided 2026-11-30); the node capturing a frame calls replace_perception_frame
- Builds on robokudo.cas; the CAS rename is parked as fork draft PR #49 (moved off cram2#1099)
- robokudo depends on cramph (user approved)

## Done
- Reworked in 08b85f03 on top of main (merged e0dbbd71): 17 tests in test/robokudo_test/test_statechart pass, stable over 5 runs, with --confcutdir=test/robokudo_test/test_statechart (test/robokudo_test/conftest.py needs ROS); pre-commit hooks clean
- PR #47 title and description updated to the new design; its example uses demo.py's annotators
- 58d0c219 renames start_new_perception_frame to replace_perception_frame (user's choice: the method neither starts nor captures a frame)
- 89c788b3 removes PerceptionControl (user's choice: it only did what Executor.default_context_extensions does); the test fixture adds PerceptionFrameContext to its context; 16 tests pass, stable over 5 runs; PR description updated
- 1d48eaa7 answers review questions: AnnotatorNode states its contract (reads and writes nothing but the CAS) instead of PerceptionStatechartNode setting readers and world writers apart; annotate returns whether the annotation succeeded, nothing to annotate being a success (could_annotate renamed to succeeded / annotation_succeeds); 16 tests pass, stable over 5 runs

## Next
- Upstream review of cram2#1106 (opened 2026-12-01 from 1d48eaa7, label new-feature, merges cleanly into cram2/main 1536cc2d); fork PR #47 marked ready
- read-frame-node calls PerceptionFrameContext.replace_perception_frame
- robokudo-perception-executor returns PerceptionFrameContext from default_context_extensions
