# PlasticGen Brain Creator (Private)

> **License:** Proprietary — Non-Commercial, No Replication. See [LICENSE](LICENSE).
> **Status:** Companion tool for **PlasticGen** (experimental) in FKSstudio.

Standalone desktop app (and headless CLI) that builds **`.pgbrain` v1** genre models for **PlasticGen** from MIDI stems and audio stems/mixes exported from any DAW.

## Features
- **Universal WAV Reader**: Reads **16-bit**, **24-bit**, **32-bit integer PCM**, and **32-bit IEEE float** `.wav` files (mono or stereo), extracting 4-band spectral balance (`<100 Hz`, `100–400 Hz`, `400 Hz–3 kHz`, `>3 kHz`), crest factor, low-mid mud level, and stereo mono-sub check.
- **Per-Stem Audio Role & Section Activity**: Automatically classifies stem filenames (e.g., `kick.wav`, `bass_808.wav`, `pad.wav`, `lead.wav`, `vox.wav`, `riser_fx.wav`) — with manual role override in the GUI — and measures RMS energy across each song section to learn `active` and `gainScale` rules.
- **MIDI Stem Analysis**: Pure-Python SMF Type 0/1 parser extracting BPM range, bar count, track roles (name + channel 10 drums + pitch), and per-section note/velocity activity.
- **Zero Required Dependencies**: Pure Python standard library (`tkinter`, `json`, `struct`, `math`, `threading`). Automatically uses `numpy` if installed for faster FFT spectral analysis.
- **FKSstudio-Compatible Output**: Exports `.pgbrain` v1 JSON ready for **PlasticGen -> `LOAD BRAIN`**.

## Running the Desktop App (GUI)
```bash
python3 brain_creator.py
```
1. Click **Add Files...** or **Add Folder...** to load your `.mid` / `.midi` / `.wav` stems.
2. Optionally select any stem and set a **Role Override** (`KickDrums`, `BassSub`, `ChordsKeys`, `LeadSynth`, `Vocals`, `FXAmbience`).
3. Enter a **Brain Name**, pick a **Base Genre**, and click **GENERATE BRAIN**.
4. Inspect the JSON preview, then click **EXPORT .PGBRAIN...**.

## Running Headless (CLI)
```bash
python3 brain_creator.py --input ./my_stems --name "Warehouse Techno" --genre "Techno" --output warehouse_techno.pgbrain
```

## Optional: Package as a Standalone Executable
If you want a single `.exe` / `.app` binary with PyInstaller:
```bash
pip install pyinstaller numpy
pyinstaller --onefile --windowed --name PlasticGenBrainCreator brain_creator.py
```
