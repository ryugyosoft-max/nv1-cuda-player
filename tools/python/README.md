# Python prototypes

The first versions of the engine, kept as a readable reference.

- `nv1play.py` — NVBK bank parser and CPU reference renderer (`python nv1play.py BANK song.mid out.wav [--reverb 40]`)
- `dlsbank.py` — DLS Level 1 parser (Windows `gm.dls`) with the same bank interface
- `nv1cuda.py` — whole-song GPU renderer with CuPy (same kernel as the Rust offline renderer)

Requirements: `numpy`, `mido`; `nv1cuda.py` also needs `cupy-cuda12x` / `cupy-cuda13x`.
