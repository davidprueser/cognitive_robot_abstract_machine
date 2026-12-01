## Plan
- CameraFrameReader (robokudo/io) is the shared reading core; CollectionReaderAnnotator and CameraReaderNode both read through it
- CameraContext holds camera interfaces by name; CameraReaderNode observes UNKNOWN until an unread frame, then replace_perception_frame and succeeds
- Only the py_trees shell carries the query (an acquired query still wins)

## Done
- 500a66a4 on read-frame-node (draft fork PR #50, stacked on #47): core, shell, CameraContext, UnknownCamera, CameraReaderNode, 10 node tests + 2 shell tests
- test_statechart 26 passed, stable over 5 runs; test_collection_reader + test_pipeline 23 passed; krrood format/check clean
- Worktree ~/repos/cognitive_robot_abstract_machine_read_frame_node; random_events_lib built in place there for tests
- Decisions recorded in PR #50: "newer than its start" read as "unread frame"; core is a reader class, not a CameraInterface method (py_trees tests mock CameraInterface by spec)

## Next
- User review of PR #50; label new-feature (fork lacks the label)
- robokudo-perception-executor returns CameraContext from default_context_extensions
