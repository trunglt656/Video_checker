# AGENTS.md

## Project Name

Video QC Checker

## Project Goal

Build a Windows desktop tool that checks product review videos before uploading them to Shopee, TikTok, Facebook, or other affiliate platforms.

The tool must verify:

1. The video visually matches the target product.
2. The video does not contain TikTok/Douyin watermark or username.
3. The video does not contain phone numbers, Zalo, hotline, WhatsApp, Telegram, or other contact information.
4. The tool must generate a clear PASS / FAIL / NEED_MANUAL_REVIEW result.
5. The tool must save evidence frames when a video fails.

The application should be practical, stable, and suitable for batch-checking many videos.

---

## Main Use Case

The user has many product videos and wants to check them automatically before uploading.

Input:

- Video file
- Product reference image
- Product name
- Product keywords
- Optional product link
- Optional Excel file for batch checking

Output:

- Product match score
- TikTok/Douyin watermark detection result
- Phone/contact detection result
- Final QC status
- Failed frame screenshots
- Excel and JSON report

---

## Technology Stack

Use the following technologies:

- Python 3.10+
- PySide6 for desktop GUI
- OpenCV for video frame processing
- FFmpeg for optional video/frame extraction
- PaddleOCR for OCR
- OpenCLIP or CLIP for product-image similarity
- Regex for phone/contact detection
- SQLite for local history
- openpyxl for Excel import/export
- PyYAML for config file
- PyInstaller for packaging Windows executable

Avoid building a web app in the MVP version.

---

## Target Platform

Primary platform:

- Windows 10
- Windows 11

The tool should work on machines without GPU, but should support GPU acceleration if available.


My computer configuration:
- CPU: i5 12500h 2.5GHz
- RAM: 32GB
- NVIDIA GPU 3050 4g with CUDA support
