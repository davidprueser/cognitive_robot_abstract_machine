## Plan
- krrood_image Color: docstring states channels are sRGB; Color.from_linear_red_green_blue encodes linear colours (IEC 61966-2-1, constants in SRGBTransferFunction)
- First user: PR #54 (usd-omniverse-materials) builds its flat USD colours with it after this merges
- Fork PR #55 against davidprueser main (synced to cram2/main f62ede6f4e on 2026-12-08)

## Done
- bad2622583 on srgb-color: 3 new tests in test/krrood_image_test/test_color_construction.py; test/krrood_image_test 359 passed; krrood format/check clean
- Draft fork PR #55 opened; fork lacks the new-feature label, named to the user

## Next
- Review on the fork, then promote upstream
- After merge: PR #54 merges main (adopts krrood_image Color renames) and its SurfaceShaderReader._read_color uses from_linear_red_green_blue; glass opacity keeps the linear glass_color
