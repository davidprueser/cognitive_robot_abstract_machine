## Plan
- Fork PR #56 (color-linear-encoding): sRGB encoding in krrood_image.Color, USD parser reads Color directly
- Answer the review threads on #56: sRGB constants named after IEC 61966-2-1, trimesh question answered in thread, drop the copy in ShaderInputWithDefault.read, type usd_value through a bound generic parameter
- Held back from upstream until agreed with a colleague

## Done
- 2026-12-10: fork main fast-forwarded to cram2/main 1474fe53d0; #56 rebased onto it (57f52e6d61) and retargeted to main
- Fork PRs #51-#54 closed (merged upstream as cram2#1142/1146/1149/1167), their branches and worktrees deleted

## Next
- Review feedback commits, tests (krrood_image, test_usd, test_usd_without_pxr, test_artvip), pre-commit, push, reply in threads
