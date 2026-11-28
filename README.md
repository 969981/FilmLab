# FilmLab — physical analog film simulation

Turns digital photos (RAF and other RAW formats, JPG, PNG, TIFF) into images that look shot on film. It doesn't apply a "look" filter: it simulates the physical and chemical processes a real film goes through, from exposure to printing on paper.

## Installing (no Python needed)

Download the installers from the [Releases](../../releases) page (Windows 10/11, 64-bit):

| File | Contents | Size |
|---|---|---|
| `FilmLab-Setup-1.1.5-light.exe` | Film simulation, editing, carousel workflow, Gemini AI | 66 MB (240 MB installed) |
| `FilmLab-Setup-1.1.5-full.exe` + `-full-1.bin` + `-full-2.bin` | Everything above + offline AI editor (FLUX.2 [klein] 4B, PyTorch/CUDA, NVIDIA GPU with 8 GB+ recommended) | 2.8 GB (4.6 GB installed) |

- For the full version, download the `.exe` and both `.bin` files into the same folder, then run the `.exe`.
- FilmLab checks GitHub for a newer release a few seconds after it starts and offers to download and install it (or use **⟳ Check for updates** in the toolbar). "Skip this version" silences that release.
- The installer offers a desktop shortcut and an "Edit with FilmLab" right-click entry for RAF, DNG, JPG, PNG and TIFF files.
- Presets, settings, the AI-edit cache and the AI model live in `%LOCALAPPDATA%\FilmLab`, so they survive updates and uninstalling.
- The full version downloads the ~16 GB AI model on first use, unless it's already on the computer.

Rebuilding the installers:

```
set FILMLAB_FLAVOR=light   (or full)
.venv\Scripts\python -m PyInstaller --noconfirm --distpath dist\%FILMLAB_FLAVOR% --workpath build\%FILMLAB_FLAVOR% packaging\filmlab.spec
"%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe" /DFlavor=%FILMLAB_FLAVOR% packaging\filmlab.iss
```

## Getting started

- **FilmLab.bat** starts the app. You can drop a photo straight onto the window.
- **install.bat** recreates the Python environment if you move the folder to another computer.
- **filmlab_cli.py** runs batch processing from the command line (`.venv\Scripts\python filmlab_cli.py --list`).

Full-resolution export is deliberately slow: about 1 minute for 13 MP and about 2 minutes for 26 MP. A preview takes 1–4 s. Press **Z** (100% view) to see the real grain; click the image to choose the area.

## Working with several photos

- **Add photos** (or drop files or folders onto the window) to load them into the filmstrip at the bottom. ←/→ steps through them.
- Every photo keeps its own film settings, edits and AI history.
- **Copy settings** → select photos → **Paste to selected**, or **Apply to all**, to share a look.
- **Export selected / all** exports every selected photo (or all of them), each with its own settings.

## Editing tab (manual editing)

- **Crop & geometry:**
  - rotate 90°, mirror, straighten ±15° (with automatic zoom so no empty corners appear);
  - crop with fixed ratios (1:1, 3:2, 4:5, 16:9, 6×7, XPan…). Press **C**, drag a rectangle, press **C** again.
- **Light & colour:**
  - exposure, contrast, saturation;
  - local **Highlights** and **Shadows**;
  - white balance (temperature, tint);
  - lens vignetting.
- **Dodge & burn:** a darkroom brush you paint on the photo (**B** toggles it, Ctrl+Z undoes a stroke). Strokes accumulate like holding back or adding light under an enlarger.

- **Vintage lens & Lens profile:** barrel distortion, chromatic aberration, soft corners, Helios/Petzval swirl, glow (spherical aberration), veiling glare, flare & ghost reflections and purple fringing, plus one-click lens characters (Helios 44-2, Petzval, uncoated 1950s, toy camera, cheap kit zoom).

All manual edits act on the scene light *before* the film simulation, so grain, halation and colour response stay physically consistent.

## AI tab

You describe the edit in words, or use a quick prompt: remove people or distractions, clean dust, golden-hour light, overcast → sunny, and so on. The AI changes the digital photo, then the film simulation is applied on top. **Undo AI edit** steps back through versions, which are stored in `cache\`.

AI models work at about 1–4 MP. With **Preserve original detail**, FilmLab transfers the full-resolution detail of your file onto the AI result wherever the AI didn't change the content. A global light or colour change stays perfectly sharp, while removed objects come from the AI.

| Engine | Quality | Cost | Privacy |
|---|---|---|---|
| **Local — FLUX.2 [klein] 4B** (Black Forest Labs, Apache 2.0) | Good at removals, light and style changes; weaker on complex multi-step instructions | Free; ~16 GB download in `models\`; uses the GPU (8 GB mode with offloading) | Photo never leaves the computer |
| **Gemini — Nano Banana 2 / Pro / 2 Lite** | Best instruction following and realism | ~$0.03–0.14 per edit, billed to a Gemini API key with billing enabled in Google AI Studio | Photo is uploaded to Google |

A Gemini app subscription (Google AI Pro) does **not** include API calls: the API key and its billing are separate.

## Basic controls

| Control | What it does |
|---|---|
| Exposure | Over- or under-exposes the film relative to the meter. |
| Contrast, Saturation | Act on the scene light *before* the film, so the film's own toe, shoulder and colour response stay intact. |
| Temperature, Tint | The camera white balance. Use them to remove a blue or orange cast. |

RAW files contain the pure linear scene, without the tone curve a camera bakes into its JPEGs. FilmLab adds the equivalent of that base rendering (+22% contrast, +15% saturation) automatically for RAW files only, so RAF and JPG start from a comparable point.

## What is simulated (in order)

| Stage | Model | Reference |
|---|---|---|
| Spectral exposure | RGB → smooth spectrum (non-negative basis, Mallett–Yuksel style) × illuminant × spectral sensitivity of each layer (+ lens filter for B&W) | spectral models such as agx-emulsion / Spektrafilm |
| Clipped highlights | Saturated highlights in the file are re-expanded; on film they sit 8–12 stops above grey | |
| Halation & scattering | Light reflected by the film base returns into the red layer (red-orange halo); emulsion turbidity differs per layer | |
| Latent image | Each layer is a population of 8 silver-halide grain classes. A grain becomes developable once it absorbs ≥ r photons: P = P(Poisson(E·s) ≥ r). Big grains are more sensitive, and the characteristic curve (toe, straight line, shoulder) **emerges** from their distribution | Cao et al. 2012: big grains catch low exposures, so shadows are grainier |
| DIR couplers | Inhibitor released in proportion to the density formed, diffusing laterally (~18 µm) and between layers → saturation (inter-image effect relative to grey) and acutance | Kodak patents (10–25% inter-image), T.H. James method |
| Development chemistry | Reaction–diffusion: developer is used up where density forms and replenished by agitation → adjacency effects, Mackie lines, highlight compensation, push/pull | |
| Grain | Developed grains are Poisson-sampled per class (thinned Boolean model) and spread into dye clouds. The noise is calibrated to datasheet RMS granularity (48 µm aperture, Selwyn's law), so it scales correctly with format and resolution | Newson et al. 2017; Cao et al. 2012 |
| Dyes & mask | Each layer's density → spectral transmittance, with unwanted absorptions and the orange mask | |
| Printing | The negative is projected with a halogen lamp onto RA-4 paper (its own spectral sensitivities, H&D curve, neutral filtration on 18% grey, lab calibration for neutral black and grey). Slides are viewed on a light box with scanner-style levels; B&W is printed on silver paper | |

The attached studies set the calibration references:

- **Perko et al.**: below ~15–20 µm/pixel, the information on film is dominated by grain. That's why grain is defined physically, in µm, not in pixels.
- **Cao et al. (2012)**: granularity is measured as RMS at 48 µm. Latitude is 9–12 stops for colour negative and up to 14 for B&W.
- **Leubner**: films have several stacked layers with fast and slow sub-layers. That's where the grain-class model comes from.

## Included films

Portrait 400 · Portrait 160 · Vivid 100 · Consumer 200 · Cine 500T (no remjet) · Vivid Slide 50 · Natural Slide 100 · Classic B&W 400 · Fine B&W 100 · B&W 3200

There are also 18 ready-made presets, plus **None — no film simulation**, which shows and exports the photo with only your edits and AI edits applied (no grain, no film colour, no print). Your own presets are saved in `user_presets.json`.

## Tips

- **RAF/RAW** gives the best results, because it has real highlights and a linear dynamic range.
- On a flat, overcast scene, raise **Contrast** or try the "rich & punchy" / "overcast day boost" presets.
- For night scenes or portraits on dark backgrounds, choose **Metering → Centre spot** or **As shot**.
- Negative film handles overexposure well (+1 EV gives pastel tones). Slides want exact or slight underexposure.
- For strong halos, raise Halation and Clipped highlight recovery.

## License

MIT — see [LICENSE](LICENSE). The optional AI model (FLUX.2 [klein] 4B, Apache 2.0) and the depth model (Depth Anything V2 Small, Apache 2.0) are downloaded from Hugging Face on first use and are not part of this repository.
