## Plan
- robokudo.statechart: PerceptionStatechartNode, PerceptionFrameContext, PerceptionControl, AnnotatorNode, ThreadedAnnotatorNode
- No pipeline node (decided 2026-11-30); the node capturing a frame calls start_new_perception_frame
- Builds on robokudo.cas; the CAS rename is parked as fork draft PR #49 (moved off cram2#1099)
- robokudo depends on cramph (user approved)

## Done
- Reworked in 08b85f03 on top of main (merged e0dbbd71): 17 tests in test/robokudo_test/test_statechart pass, stable over 5 runs, with --confcutdir=test/robokudo_test/test_statechart (test/robokudo_test/conftest.py needs ROS); pre-commit hooks clean
- PR #47 title and description updated to the new design

## Next
- User review of PR #47; suggested label: new-feature
- read-frame-node calls PerceptionFrameContext.start_new_perception_frame
- robokudo-perception-executor lists PerceptionControl among its default executor extensions
