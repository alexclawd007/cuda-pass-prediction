# CUDA SGP4-Style Pass Predictor

GPU-accelerated satellite pass prediction from TLEs.

## Included points
- SGP4-style near-Earth propagation pipeline on CUDA
- Atmospheric refraction correction (Bennett)
- Minimum elevation mask (configurable)
- Optional sunlit-only filtering (Earth shadow test)
- Multi-satellite batch prediction in one kernel launch

## Build

```bash
nvcc -O3 -std=c++17 main.cu -o pass_predict
```

## Input format
TLE file in repeating 3-line blocks:

1. Name
2. Line 1
3. Line 2

Example is provided in `tles.txt`.

## Run

```bash
./pass_predict tles.txt [lat_deg lon_deg alt_km duration_h step_s mask_deg sunlit_only refraction]
```

Defaults:
- `lat_deg=12.9716`
- `lon_deg=77.5946`
- `alt_km=0.92`
- `duration_h=24`
- `step_s=10`
- `mask_deg=10`
- `sunlit_only=1`
- `refraction=1`

Example:

```bash
./pass_predict tles.txt 12.9716 77.5946 0.92 24 10 10 1 1
```

## Notes
This implementation is optimized for pass scanning throughput and includes commonly requested practical filters.
If you need strict Vallado-reference parity (deep-space branches, full drag model), use a validated full SGP4 implementation and compare against official test vectors.
