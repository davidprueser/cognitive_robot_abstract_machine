## Plan
- Fork PR #56 (color-linear-encoding): sRGB encoding in krrood_image.Color, USD parser reads Color directly
- Held back from upstream until agreed with a colleague

## Done
- 2026-12-10: on main 1474fe53d0; fork PRs #51-#54 retired; review threads answered (7afa027ee0)
- 2026-12-11 local review fixed at 52cb069b20: dark-channel round trip tested, test docstrings, srgb_straight_segment_* rename, encoding test reads the constants from Color, migration note in the description; 450 passed, krrood check clean

## Next
- Agree the change with the colleague, then open #56 upstream (labels new-feature, api-break: LinearColor removed, glass opacity changed)
