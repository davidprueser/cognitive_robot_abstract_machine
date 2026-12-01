# RoboKudo on cramph: standing rules

- Port incrementally as a stack of pull requests; every PR leaves today's py_trees engines working
  until the migration wave removes them.
- A ported annotator keeps one computational core, used by its cramph node and by a thin py_trees
  shell until the shell is deleted; never copy annotator logic.
- Annotator nodes are dataclasses configured by their own fields, built on main, independent of
  fork PR #18 and cram2#933.
- The CAS never leaves RoboKudo's process: it lives in PerceptionFrameContext, which RoboKudo's
  executor returns from default_context_extensions, and the node that captures a frame makes a fresh CAS
  current. There is no pipeline node; frames may be captured anywhere in a statechart.
- Every RoboKudo node subclasses PerceptionStatechartNode. An annotator writes only the CAS of its
  start and may read context extensions it never changes. An analysis engine or subtree is a
  composite node that builds its nodes in expand.
- World writes happen on the tick thread, never in a node's worker thread (CasADi is not
  thread-safe).
- A ticking process never waits inside its tick for a thread or another process; remote and
  threaded outcomes are latched values it reads.
- Generic statechart behaviour (threaded nodes, ownership, proxies, transport) goes into cramph,
  with ROS only as a soft dependency; perception goes into robokudo.
- Rosbag tests run locally only, are skipped when the bag is absent, and stay on fork-only draft
  branches that are never promoted or stacked on; upstream tests use the stored CAS frames in
  robokudo_test_data.
- No cross-framework communication before the shared-statechart wave; the proof of concept is
  standalone RoboKudo.
- The cramph authors' design (RoboKudo on cramph doc, 2026-11-25) and the original proposal
  artifact are orientation, not decisions; a decision lands in an item's notes.
- Reworks of RoboKudo's concepts that the port does not need go to
  `.claude/personal/future-work/robokudo.md`, not into this plan.
