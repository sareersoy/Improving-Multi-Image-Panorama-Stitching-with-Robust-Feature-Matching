# RoMaProje

This project compares two multi-image panorama stitching pipelines:

- `panorama.py`: a classical baseline using SIFT, FLANN, and RANSAC
- `roma_panorama.py`: a RoMa-based pipeline using dense learned correspondences

The goal is to study whether dense matching improves panorama quality, especially on longer image sequences where sequential alignment errors can accumulate.

## Project Structure

```text
RoMaProje/
├── panorama.py
├── roma_panorama.py
├── dataset/
│   └── dataset/
│       ├── carmel/
│       ├── fishbowl/
│       ├── goldengate/
│       ├── hotel/
│       └── yard/
├── outputs/
│   ├── classical_results/
│   └── roma_results/
├── report/
│   ├── main.tex
│   └── main.pdf
├── docs/
│   └── CMP682_SareNazErsoy_CeyhanDogan_proposal.pdf
└── archive/
    └── roma_panorama.before_h_sanity.py
```

## Requirements

Install the base Python dependencies:

```powershell
pip install -r requirements.txt
```

For the RoMa-based pipeline, install `romatch` separately if it is not already available:

```powershell
pip install romatch
```

If you use a local RoMa checkout, place it in a folder named `RoMa/` next to `roma_panorama.py`.

## How To Run

Run the classical pipeline on all default sequences:

```powershell
python panorama.py --dataset-dir dataset
```

Run the classical pipeline on a single sequence:

```powershell
python panorama.py carmel --dataset-dir dataset
```

Run the RoMa pipeline on all default sequences:

```powershell
python roma_panorama.py --dataset-dir dataset --no-gpu
```

Run the RoMa pipeline on a single sequence:

```powershell
python roma_panorama.py carmel --dataset-dir dataset --no-gpu
```

If a CUDA-enabled GPU is available, remove `--no-gpu`.

## Outputs

- Sample classical outputs are stored in `outputs/classical_results/`
- Sample RoMa outputs are stored in `outputs/roma_results/`
- The final report is in `report/main.pdf`

## Notes

- The provided dataset layout is `dataset/dataset/...`; both scripts already handle this layout.
- RoMa downloads or caches model files under `.runtime_cache/`, which is ignored for GitHub.
