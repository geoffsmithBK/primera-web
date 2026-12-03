# Primera Web

Primera Web is a scene-referred, node-based color correction application for desktop web browsers.
The application runs natively on WebGPU with 32-bit float (`rgba32float`) internal precision.
You can open the live web application at [primera-web-lilac.vercel.app](https://primera-web-lilac.vercel.app).
You can get the standalone Primera DCTLs for DaVinci Resolve at [primera.geoff-smith.net](https://primera.geoff-smith.net).
The standalone Primera DCTLs use the `MIT` license.
You can find more projects from the author at [github.com/geoffsmithBK](https://github.com/geoffsmithBK).

## Overview

Primera Web keeps all image data in 32-bit float GPU textures from file input to final output.
The WebGPU engine downcasts pixels to display precision only at the viewport surface.
Every image operation runs as a WGSL compute shader with dirty-subtree cache logic and a reference-counted texture pool.

## Primary Features

### DCTL-to-WGSL Compiler (`@primera/dctl-wgsl`)

Primera Web includes a standalone browser compiler that translates DaVinci Resolve `.dctl` files into WGSL compute shaders.
The compiler parses C99 syntax with `web-tree-sitter` and `tree-sitter-c`.
It extracts `DEFINE_UI_PARAMS` and `DEFINE_UI_TOOLTIP` macros to generate Inspector controls and aligned uniform buffers automatically.
The compiler compiles `Primera.dctl`, `PrimeraHue.dctl`, `PrimeraSplit.dctl`, `PrimeraSkin.dctl`, and `OpenDRT.dctl` with zero source modifications.

### DCTL Developer Workbench

Primera Web includes a developer workbench for DCTL authors.
Click `DCTL Dev` on the top bar to open the workbench beside the viewport.

- **Live Source Editor:** Edit `.dctl` code directly in the browser. Press `Cmd/Ctrl+Enter` to compile and run on WebGPU immediately.
- **Stage Diagnostics:** View line-numbered messages tagged by compiler stage (`PREPROCESS`, `PARSE`, `CODEGEN`, `WGSL`, `LINT`). Click a diagnostic to jump to that line.
- **GPU Pixel Health:** Count `NaN`, `±Inf`, negative (`< 0.0`), and `> 1.0` pixels directly on the GPU. Examine exact frame minimum and maximum RGB values.
- **Viewport Debug Overlays:** Switch between `Normal`, `NaN / Inf` (magenta and cyan), `Negative`, and `False Color` (exposure stops around 0.18 mid-grey).
- **Pixel Pipeline Trace:** Move the cursor on the viewport to read DCTL output, scene-linear EV, and 10-bit display values.
- **Shader and ABI Views:** Examine preprocessed C code, generated WGSL, and packed uniform buffer offsets with hex values.

### Scene-Referred Color Management (`@primera/color`)

Primera Web enforces a scene-referred pipeline from input to display output.

- **Input Device Transforms (IDTs):** 14 built-in IDTs cover Display/Stills (`sRGB`, `Display P3`, `Rec.709`, `Linear sRGB`), ACES/DI (`ACES2065-1`, `ACEScg`, `ACEScct`, `DaVinci Wide Gamut`), and Camera Log (`ARRI LogC3`, `ARRI LogC4`, `RED Log3G10`, `Sony S-Log3`, `Panasonic V-Log`, `Apple Log`).
- **Color Space Conversion:** The engine inserts exact analytical transforms between `ACES2065-1`, `ACEScg`, `ACEScct`, `DWG Linear`, and `DaVinci Intermediate` at node boundaries.
- **OpenDRT Picture Formation:** The output node wraps Jed Smith's outstanding OpenDRT DCTL (https://github.com/jedypod/open-display-transform) for picture formulation. This DCTL is licensed under GPLv3 and therefore Primera Web is also GPLv3. It locks input gamut and OETF settings to the active color space.
- **macOS ColorSync TRC Option:** An optional compute pass converts pure power output to the IEC piece-wise sRGB curve. This pass gives consistent browser and Preview output.

### 3D LUT Node and GPU `.cube` Export

Primera Web includes a `.cube` LUT node and a GPU LUT export tool.

- **1D and 3D `.cube` Input:** The parser reads Adobe and DaVinci Resolve `.cube` files. It reads `LUT_3D_SIZE`, `LUT_1D_SIZE`, `DOMAIN_MIN`, `DOMAIN_MAX`, and `LUT_3D_INPUT_RANGE` headers.
- **Tetrahedral Interpolation:** The WGSL compute shader implements exact 6-tetrahedra interpolation (with a trilinear option) and a blend slider from `0.00` to `1.00`.
- **Starter LUT Presets:** Built-in log LUT presets (`2383`, `Bleach`, `Golden`) and custom `.cube` file drop-in work directly in the node graph.
- **GPU `.cube` Export:** The Export dialog evaluates an identity lattice (`17³`, `33³`, or `65³`) on the GPU. It writes a Creative Look LUT or a Display Show LUT.

### High-Bit-Depth Still File Input and Output

Primera Web decodes and encodes high-bit-depth still files directly in TypeScript to prevent 8-bit browser canvas truncation.

| Format | Input Support | Output Support | Color Metadata |
| :--- | :--- | :--- | :--- |
| **PNG** | 8-bit and 16-bit integer | 16-bit integer | `sRGB` and `cICP` (sRGB, Display P3) |
| **TIFF** | 8-bit/16-bit integer, 32-bit float (`NONE`, `Deflate`) | 16-bit integer, 32-bit float (`NONE`, `Deflate`) | ICC profile hint on input |
| **OpenEXR** | 16-bit half-float, 32-bit float (`NONE`, `RLE`, `ZIPS`, `ZIP`, scanline and tiled) | 16-bit half-float, 32-bit float (`NONE`, `ZIPS`, `ZIP`, scanline) | `chromaticities` and `acesImageContainerFlag` (`SMPTE ST 2065-4`) |

### GPU-Native Scopes

All scopes run in WebGPU compute shaders with atomic accumulation buffers and zero CPU pixel readback.

- **Luma Waveform:** This scope shows horizontal luminance with 0/25/50/75/100 IRE graticule lines.
- **RGB Parade:** This scope shows separate Red, Green, and Blue channel waveforms.
- **Vectorscope:** This scope shows Rec.709 Cb/Cr chroma with 75% target boxes and a skin-tone I-line.
- **CIE 1931 xy Chromaticity Diagram:** This scope plots the image gamut on the CIE 1931 spectral locus. You can switch between Viewer mode and Scene mode. Checkboxes toggle comparison triangles for `Rec.709`, `P3`, `Rec.2020`, `DWG`, `ACES AP1`, and `ACES AP0`.

## Repository Structure

| Path | Package | Description |
| :--- | :--- | :--- |
| `apps/studio` | `@primera/studio` | Vite, React, TypeScript, and Zustand web interface (Viewport, Node Graph, Inspector, Scopes, Export) |
| `packages/dctl-wgsl` | `@primera/dctl-wgsl` | Standalone DCTL preprocessor, UI schema extractor, C-to-WGSL compiler, and test fixtures |
| `packages/color` | `@primera/color` | Color matrices, 14 IDTs, transfer functions, WGSL color shaders, and OpenDRT sync helpers |
| `packages/engine` | `@primera/engine` | WebGPU DAG executor, texture pool, viewport presenter, GPU scopes, and PNG/TIFF/EXR/CUBE codecs |
| `tests/e2e` | — | Playwright end-to-end tests on real WebGPU |

## System Requirements

To run Primera Web in a browser, you must use a desktop browser with WebGPU support (Chrome, Edge, Safari, or Firefox Nightly).
To build Primera Web locally, you must install Node.js 22 or newer and npm.

## Install and Run Locally

1. Clone the repository.
2. Open the repository directory in a terminal.
3. Install all workspace packages.
4. Start the local development server.

```bash
git clone https://github.com/geoffsmithBK/primera-web.git
cd primera-web
npm install
npm run dev
```

5. Open the local URL from the terminal output in a WebGPU browser.

## Run Tests and Build

1. Run the TypeScript type check.
2. Run the Vitest unit tests.
3. Run the Playwright WebGPU end-to-end tests.
4. Build the production bundle.

```bash
npm run typecheck
npm test
npm run test:e2e
npm run build
```

## Basic Operation

1. Drag and drop a `.png`, `.tif`, `.tiff`, `.exr`, `.dctl`, or `.cube` file onto the viewport.
2. Select the input color space in the `IDT` menu on the top bar.
3. Select `ACEScg/cct` or `DWG/DI` in the `Space` menu.
4. Click a node in the Node Graph or click an Inspector tab (`Grading DCTL`, `3D LUT`, or `OpenDRT`).
5. Adjust parameter sliders in the Inspector.
6. Double-click any parameter label or slider to reset that value to its default.
7. Click `Export…` to save a 16-bit PNG, 16-bit/32-bit TIFF, 16-bit/32-bit OpenEXR, or 3D `.cube` LUT.

## Keyboard Shortcuts

| Shortcut | Action |
| :--- | :--- |
| `Shift+D` or `Cmd/Ctrl+D` | Toggle bypass on the selected node |
| `S` | Toggle A/B split wipe comparison |
| `0` | Fit image to viewport |
| `1` | Set zoom to 100% |
| Scroll wheel | Zoom viewport |
| Left-drag | Pan viewport (or drag the A/B split line) |

## License

Primera Web is licensed under `GPL-3.0-only`. Refer to [LICENSE](LICENSE) for full terms.
The standalone Primera DCTLs at [primera.geoff-smith.net](https://primera.geoff-smith.net) use the `MIT` license (refer to `packages/dctl-wgsl/fixtures/primera/LICENSE`).
The bundled OpenDRT DCTL keeps its `GPL-3.0` license in `packages/dctl-wgsl/fixtures/opendrt/LICENSE`.
