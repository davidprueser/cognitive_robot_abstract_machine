## Plan
- semDT USD parser reads OmniPBR/OmniGlass MDL and flat UsdPreviewSurface colours (fork draft PR #54, stacked on #53)
- Goal: the updated CICICA export (~/Downloads/Costa_Rica-UCR-CICICA-F_Siles) parses coloured without the converting layer in ~/cicica_demo/exported_materials

## Done
- 9248a5be9c: DiffuseColor family (textured/flat/unstated), one SurfaceShaderReader per shader kind, OmniPBR UV map st * texture_scale + texture_translate; test_usd.py 67 passed; krrood check clean
- Real export: 4263 flat, 435 textured (112 scaled), 8 unstated (missing MI_PureolorMaterial file)

## Next
- Labels: fork has no new-feature label; user to add on promotion
- Not yet shown in cramera with the parser change: needs #54 merged into cicica-two-storey-elevator (user's call), then re-record without CICICA_SCENE layer
- Elevator ride teleports (ElevatorOperator sets the cabin joint in one callback); smooth-ride fix awaiting the user's go
