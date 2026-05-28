# Video QC Checker

MVP Windows desktop/CLI tool for checking product videos before upload.

## Current MVP

- Input: one product video and one reference product image.
- Samples frames with OpenCV.
- Checks visual product similarity with OpenCLIP when available, otherwise a CPU-friendly OpenCV matcher that scores multiple product-focused crops per frame.
- Uses PaddleOCR when installed for video text scanning.
- Detects TikTok/Douyin watermark text, visible usernames/handles/IDs, off-platform logo/text cues such as CapCut, phone/contact keywords, Zalo/social IDs, explicit addresses, external websites outside Shopee when paired with buying/contact context, off-platform direction phrases, bank/account text, QR text, decodable QR codes, and visual off-platform logos from the `video_qc_checker/logo_*` templates beyond just the corners.
- Produces `PASS`, `FAIL`, or `NEED_MANUAL_REVIEW`.
- Saves JSON, Excel, SQLite history, and evidence frames when review/failure evidence is needed, including low-score product frames on product mismatch.

## Run CLI

```powershell
python run_qc.py --video test\yen_mach.mp4 --image test\yen_mach.png --product-name "Yen mach can mong" --keywords "yen mach,DK Harvest"
```

## Run GUI

```powershell
python -m video_qc_checker.app
```

The GUI lets you choose a product video, choose one reference product image,
enter product name/keywords, run QC in the background, and view:

- Final status: `PASS`, `FAIL`, or `NEED_MANUAL_REVIEW`
- Product match score
- TikTok/Douyin watermark result
- Contact information result
- OCR availability
- Evidence frame preview
- JSON/Excel report shortcuts

## Notes

The repository is ready to run without PaddleOCR, but OCR-dependent checks will be marked unverified and the final status may become `NEED_MANUAL_REVIEW`. Install PaddleOCR for production watermark/contact verification.
