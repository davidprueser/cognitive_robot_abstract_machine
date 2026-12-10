## Plan
- Fork PR #56 (color-linear-encoding): sRGB encoding in krrood_image.Color, USD parser reads Color directly
- Held back from upstream until agreed with a colleague

## Done
- 2026-12-10: fork main = cram2/main 1474fe53d0; #56 rebased onto it and retargeted to main
- Fork PRs #51-#54 closed (merged upstream as cram2#1142/1146/1149/1167); their branches and worktrees deleted
- Review answered at 7afa027ee0: sRGB constants name IEC 61966-2-1 (d740e8ccbe), read returns the shared default (f1810de094), USD value type bound as a generic parameter (7afa027ee0); replies in all 7 threads, description updated
- krrood_image 363 passed; test_usd + test_usd_without_pxr + test_artvip/test_build_world 86 passed; krrood check clean

## Next
- Agree the change with the colleague, then open #56 upstream (labels new-feature, api-break: LinearColor removed, glass opacity changed)
