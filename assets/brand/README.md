# NeXDE artwork

The Triangle Mesh logo uses mint for the outer triangle and lavender for its interior cells. The two accent colors come from NextGenAI School’s dark theme. [NextGenAI School](https://www.nextgenaischool.in/explorer)

| Color | Hex |
|---|---|
| Dark background | `#050711` |
| Secondary background | `#0a1020` |
| Mint | `#77e9df` |
| Lavender | `#c7adff` |
| Light text | `#f5f7ff` |

- [Logo](logo.svg) is a standalone vector mark with a transparent margin.
- [Banner](banner.png) is a 1584 × 396 social header. The wireframes show the two analytic solution fields from the [coupled heat example](../../examples/coupled_heat.py).
- [Banner SVG](banner.svg) is the vector source. The Inter glyphs are outlined so the SVG and PNG match across machines.

To export the banner PNG, run `rsvg-convert --format png -o banner.png banner.svg` from this directory.
