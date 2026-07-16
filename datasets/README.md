# Datasets

This directory is intentionally **excluded from version control** (see
`.gitignore`). Only this README and empty `.gitkeep` placeholders are
tracked. The platform auto-detects whatever you place here at runtime
via `ai_engine/detection/dataset_locator.py`.

## Expected layout

```
datasets/
├── MOT17/
│   ├── MOT17-02-FRCNN/
│   │   ├── img1/            # sequence frames
│   │   └── seqinfo.ini
│   └── MOT17-04-FRCNN/
│       ├── img1/
│       └── seqinfo.ini
├── MOT20/
│   └── MOT20-01/
│       ├── img1/
│       └── seqinfo.ini
└── custom_videos/
    ├── camera_1.mp4
    └── lobby_entrance.avi
```

## How to get data

1. **MOT17 / MOT20** — download from https://motchallenge.net/ and
   extract each sequence folder (containing `img1/` and
   `seqinfo.ini`) directly into `datasets/MOT17/` or
   `datasets/MOT20/` respectively.
2. **Custom videos** — copy any `.mp4`, `.avi`, `.mov`, or `.mkv` file
   into `datasets/custom_videos/`.
3. **RTSP streams** — no files needed. Configure the stream URL via
   the `RTSP_STREAM_URL` environment variable or through the
   `/api/streams` endpoint once that route is added to the backend.

## What happens if nothing is found

The platform never crashes on a missing dataset. On startup (or when
you run `python scripts/check_datasets.py`), it scans this directory
and:

- If it finds sequences/videos, it lists them and makes them
  selectable from the dashboard.
- If it finds nothing, it prints clear instructions (the same ones
  above) explaining exactly what to download and where to put it.
