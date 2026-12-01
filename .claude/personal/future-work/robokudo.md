# RoboKudo: future work outside the cramph port

Conceptual reworks discussed on 2026-11-30 (while reviewing fork PR #47) that the cramph port
(plan `robokudo-cramph-port`) does not need. They can be done with the port's structure in place,
in a plan of their own.

## The CAS becomes a typed perception frame

- Rename `CAS` to `PerceptionFrame`. It stays a separate object from `PerceptionFrameContext`:
  a frame lives from one capture to the next, the extension as long as the statechart.
  - A rename already exists as fork draft PR #49 (branch `rename-cas-to-common-analysis-structure`,
    moved off cram2#1099). It uses the placeholder `CommonAnalysisStructure`; update that branch to
    `PerceptionFrame` (`robokudo.perception_frame`, `PerceptionFrameViews`, `get_perception_frame()`,
    `perception_frame`) instead of renaming twice, and merge `main` into it first.
  - Spell identifiers `perception_frame`, never a bare `frame`, which reads as a coordinate frame.
  - The cramph port does not need the rename: its classes hold and pass on `CAS`, and the rename
    updates them mechanically with everything else.
- Replace the `views` dictionary with typed fields:
  - **Sensor data** as a dataclass that a camera interface fills, building on
    `robokudo.types.camera.CameraObservation`: color image, depth image, color-to-depth ratio.
  - **Pure derivations** of the sensor data, such as the raw point cloud from depth and
    intrinsics, become cached properties instead of annotator outputs.
  - **Filtered data**, such as the cloud `pointcloud_crop` and `region_filter` narrow down, is
    an analysis result, not a derivation.
- Adapt the storage codecs (`robokudo.io.storage`, `robokudo.io.cas_view_codecs`): a stored frame
  is exactly what can be recorded and played back.
- Remove `GROUND_TRUTH_WORLD_REFERENCE`: only `ray_tracing_camera_interface` writes it and
  nothing reads it; the world is `context.world`.

## Everything an annotator states hangs on a hypothesis

- A frame holds only sensor data and hypotheses; there is no free list of annotations on the
  frame any more.
- A whole-image statement (zero-shot classification in scene mode) becomes an annotation on a
  `SceneHypothesis` whose region is the whole image.
- The supporting plane (`PlaneAnnotator`) becomes a hypothesis, since it is an entity of the
  scene with points and a pose that the cluster extractor searches on.
- Hypotheses get typed accessors in the style of `ObjectHypothesis.class_label` (pose, shape,
  ...), and the loose type hints of `AnalyzableAnnotation` (`annotations: list`,
  `points: PointCloud = None`) become accurate.
- Open: whether competing annotations of one aspect stay (today `cluster_pose_pca`,
  `cluster_pose_bb` and `icp_pose_refinement` each append a pose and the latest wins), or each
  aspect has exactly one value.

## Building blocks

- A `CaptureFrame` composite node bundling the reader with the preprocessing a frame needs, so
  a statechart places one node wherever it captures a frame.
- Open: whether a statechart ever needs several frames at once (before/after comparison);
  until then a new frame replaces the current one.

## Parallel perception: a current frame per analysis engine

Raised on 2026-12-01 in the review of fork PR #50 (`read-frame-node`); deferred by the user.

- Case: an HSR statechart runs a RoboKudo engine on the head camera (`hsr_ros2`) and one on the
  hand camera (`hsr_handcam`) in parallel. Since #47 a statechart has one current frame, so the
  hand reader replaces it under the head engine's tick-thread annotators, which then annotate the
  hand frame. Threaded annotators are safe (they keep the CAS of their start); run one after the
  other, the engines work.
- Option A, a current frame per camera: every annotator needs a camera name from its engine's
  `expand`, and two parallel engines on the *same* camera still collide.
- Option B (recommended in the review), a current frame per analysis-engine composite: a reader or
  annotator uses the frame of its enclosing engine, whatever camera it reads; annotators stay
  unchanged, as with today's py_trees `Pipeline` owning its CAS. Changes `PerceptionFrameContext`
  and `PerceptionStatechartNode.cas` from #47 (cram2#1106) and partly reverses "no pipeline node".
- Several cameras in one statechart, one after the other, need no change: `PerceptionFrameContext`
  holds the cameras by name (#50).
