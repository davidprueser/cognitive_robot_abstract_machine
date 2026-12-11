## Plan
- Fork PR #56 / upstream cram2#1186 (color-linear-encoding): Color converts from and to linear light; the USD parser uses it instead of LinearColor

## Done
- 2026-12-11: opened upstream as cram2#1186 (new-feature, api-break); LucaKro approved
- tomsch420's review (enum instead of classproperties, no sRGB abbreviation) addressed in 6449bcc9bb: StandardRedGreenBlueTransferFunction(float, Enum) holds the four constants plus encode/decode; 450 passed, krrood check clean; no replies upstream (user's rule)
- CI: hypothesis wheel race re-run; semDT job's rerun datafusion failure is on main too, fixed separately in cram2#1190; merged cram2/main 8746f330dc in aa58f0957f (clean, 450 passed)

## Next
- tomsch420 re-review of cram2#1186
- CI of cram2#1186 at aa58f0957f (merged cram2/main 8746f330dc, which includes the rerun fix cram2#1190)
