## Plan
- CameraInterface.read_new_frame: the shared reading core (fresh CAS or None)
- CollectionReaderAnnotator reads through it, keeps copying the query
- CameraContext extension holds camera interfaces by name; CameraReaderNode names its camera, observes UNKNOWN until an unread frame, then replace_perception_frame and succeeds
- Tests with a mimic camera interface in test/robokudo_test/test_statechart; existing test_collection_reader.py stays green

## Done
- Branch read-frame-node on cas-context-and-annotator-node, draft fork PR #50, worktree ~/repos/cognitive_robot_abstract_machine_read_frame_node
- Item notes shortened to the save limit; "newer than its start" read as "unread frame" (flagged in PR #50)

## Next
- Write failing tests, then core, shell, extension, node
