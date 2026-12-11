## Plan
- cramph ThreadedNode: run() replaced by bind_work(), called on the tick thread at each start; its thread does exactly that work
- FunctionCall binds its function; RoboKudo ThreadedAnnotatorNode binds the CAS of its start
- Fork draft PR #58 (labels api-break, bug-fix); promotion to cram2 is the user's call

## Done
- f454f72847 fix + tests (ThreadsHeldByTheTest in test/cramph_test/dataset/thread_mimics.py); the RoboKudo superseded-annotation test failed on main and passes now
- a81db19321 merged cram2/main 77fe6fbe94; test/cramph_test 1040 passed, test/robokudo_test/test_statechart 40 passed; krrood format/check clean

## Next
- User reviews #58; for api-break: discuss with the cramph code owners, migration is in the PR description
- Sanic's branch adopts it, see fork PR #59
