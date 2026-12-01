## Plan
- CameraFrameReader (robokudo/io) is the shared reading core; CollectionReaderAnnotator and CameraReaderNode both read through it
- PerceptionFrameContext holds the cameras by name (required) and no frame until the first capture (NoPerceptionFrameCaptured); CameraContext removed
- #50 carries that change to #47's PerceptionFrameContext so cram2#1106 stays unchanged

## Done
- 500a66a4: core, shell, reader node, tests
- 55ea3f97: cameras merged into PerceptionFrameContext, no initial frame; test_statechart 27 passed (5 runs), test_collection_reader + test_pipeline 23 passed, krrood format/check clean
- Review decisions (2026-12-01): new CAS per frame stays; cameras stay named (HSR head then hand); parallel engines on one current frame recorded as future work

## Next
- Replies to the user's pending review on #50 (5 comments)
- Open: name cameras by config registry_name (docstring only) or keep free names
- Label new-feature (fork lacks it)
