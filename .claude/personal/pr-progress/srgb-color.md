## Plan
- krrood_image Color docstring states its channels are sRGB (docstring only; user chose this over a Color constructor on 2026-12-08)
- Linear colours are encoded where they are read, with trimesh's linear_to_srgb (PR #54 does so for USD)
- Fork PR #55 against davidprueser main (synced to cram2/main f62ede6f4e on 2026-12-08), label maintenance

## Done
- f7e39ea478 on srgb-color drops the from_linear_red_green_blue constructor of bad2622583 (it duplicated trimesh's linear_to_srgb); test/krrood_image_test 356 passed; krrood format/check clean
- PR #55 title, description and label updated

## Next
- Review on the fork, then promote upstream
