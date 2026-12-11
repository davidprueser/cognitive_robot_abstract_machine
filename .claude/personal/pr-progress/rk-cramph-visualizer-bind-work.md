## Plan
- Show Sanic's rk-cramph-visualizer on cramph bind_work (#58): annotate receives its visualization buffer, ThreadedAnnotatorNode is a ThreadedNode again
- Base sanic-rk-cramph-visualizer = Sanic's 2932c093e2 + #58 merged, Sanic's nodes.py kept
- Fork draft PR #59 (label api-break)

## Done
- 9d61284c33 removes ThreadedAnnotatorInvocation, ContextVar, ExitStack capture, node-level buffer; Sanic's delayed-worker test uses ThreadsHeldByTheTest
- test/robokudo_test/test_statechart 57 passed (stable 5/5); krrood format/check clean

## Next
- User reviews #59 and shares it with Sanic; the rest of the earlier review (visualization in the core nodes, no RoboKudo executor, engine interface, duplicated viewer code) is untouched
