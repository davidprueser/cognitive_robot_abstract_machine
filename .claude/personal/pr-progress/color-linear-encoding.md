## Plan
- Fork PR #56 / upstream cram2#1186 (color-linear-encoding): Color converts from and to linear light; the USD parser uses it instead of LinearColor

## Done
- 2026-12-11: opened upstream as cram2#1186 (new-feature, api-break); LucaKro approved
- tomsch420's review (enum instead of classproperties, no sRGB abbreviation) addressed in 6449bcc9bb: StandardRedGreenBlueTransferFunction(float, Enum) holds the four constants plus encode/decode; 450 passed, krrood check clean; no replies upstream (user's rule)
- CI: hypothesis wheel race re-run; semDT job's rerun datafusion failure is on main too, fixed separately in cram2#1190

## Next
- tomsch420 re-review of cram2#1186
- Re-run #1186's semantic_digital_twin job after cram2#1190 merges
