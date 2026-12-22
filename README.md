# DocTriage — .NET sample (ASP.NET Core Web API + ONNX Runtime)

Classify a scanned business document page into one of **16 document types** (invoice, resume, questionnaire, memo, form, budget, presentation, email, letter, ...), locally on CPU, using a fine-tuned **DiT-base** (Document Image Transformer) exported to **ONNX**.

This is the .NET companion to the Kaggle project:

- **Notebook (training + evaluation + ONNX export):** https://www.kaggle.com/code/singhsandeep01/doctriage-document-type-classifier
- **Model (87 MB ONNX):** https://www.kaggle.com/models/singhsandeep01/doctriage-dit-base — variation `Onnx / doctriage-dit-base-int8` (current version 4). **79.4% validation accuracy** (int8) on 640 held-out pages (40 per class); fp32 ONNX: 80.8%. These are the numbers from public notebook run v8; re-running the notebook with the same seed gives slightly different results (observed fp32 range 79.5%–81.1%) because some GPU kernels are non-deterministic.
- **Dataset:** `vaclavpechtor/rvl-cdip-small-200` (3,200 images, 16 classes, sampled from RVL-CDIP)
- **Base model:** `microsoft/dit-base` (MIT)

> **License / usage note:** RVL-CDIP is a research benchmark; the Kaggle dataset page marks the license as *Unknown*. Treat this as a **portfolio / demo** model. For commercial use, fine-tune on data you are licensed to use (your own or your client's documents).

## How it works

`DocumentClassifier` loads the ONNX model once and runs single-page inference with ONNX Runtime:

1. Decode the image with SkiaSharp and convert to **luminance grayscale** (ITU-R BT.601).
2. Resize the grayscale page to **224 × 224** with a Pillow-compatible antialiased bicubic resampler (the same kernel and support scaling as `Image.resize(..., Image.BICUBIC)` in the training notebook), replicated to 3 channels.
3. Scale `x / 255`, then `(x - 0.5) / 0.5` → `[-1, 1]`.
4. Run ONNX input `pixel_values` `[1, 3, 224, 224]` → output `logits` `[1, 16]`, softmax, return top-3.

This matches the preprocessing used in the training notebook. (SkiaSharp is used only to decode images; the resize is implemented directly in `DocumentClassifier.cs` because Skia's cubic resampler produced a noticeably different image and ~8 points lower accuracy than the notebook's Pillow pipeline.)

## Project layout

```
DocTriage.Api.csproj   ASP.NET Core Web API + ONNX Runtime + SkiaSharp
DocumentClassifier.cs  ONNX session, preprocessing, softmax + top-k
Program.cs             Web API (/health, /classify) and CLI (classify)
models/
  class_names.json                  ordered class list + preprocessing metadata
  doctriage-dit-base-int8.onnx      model weights (not committed — download separately)
```

## Getting the model

Put these two files in `models/`:

- `doctriage-dit-base-int8.onnx` — from the [Kaggle Model page](https://www.kaggle.com/models/singhsandeep01/doctriage-dit-base) (87 MB; the notebook Output tab also has it)
- `class_names.json` — included in this repo

If the model is somewhere else, point the app at it with environment variables:

```
set DOCTRIAGE_MODEL=C:\path\to\doctriage-dit-base-int8.onnx
set DOCTRIAGE_CLASS_NAMES=C:\path\to\class_names.json
```

## Quick start

Requirements: .NET 10 SDK. The first build downloads NuGet packages (`Microsoft.ML.OnnxRuntime`, `SkiaSharp`).

```powershell
# Web API on http://localhost:5088
dotnet run -c Release

# Health check
curl http://localhost:5088/health

# Classify a page (multipart/form-data, field name "file")
curl -X POST -F "file=@invoice.png" http://localhost:5088/classify
```

Example response:

```json
{
  "fileName": "invoice.png",
  "prediction": "invoice",
  "confidence": 0.9223,
  "top3": [
    { "label": "invoice", "confidence": 0.9223 },
    { "label": "letter", "confidence": 0.0231 },
    { "label": "form", "confidence": 0.0132 }
  ],
  "latencyMs": 375,
  "model": "doctriage-dit-base-int8.onnx"
}
```

CLI mode (no web server):

```powershell
dotnet run -c Release -- classify page1.png page2.jpg
```

Accepted image formats: PNG, JPEG, WebP, BMP (SkiaSharp). For TIFF scans or PDFs, convert the page to PNG/JPEG first.

## Configuration

| Environment variable | Default | Purpose |
|---|---|---|
| `DOCTRIAGE_MODEL` | `models/doctriage-dit-base-int8.onnx` (next to the app) | ONNX model path |
| `DOCTRIAGE_CLASS_NAMES` | `models/class_names.json` (next to the app) | class list JSON |
| `DOCTRIAGE_URLS` | `http://localhost:5088` | API listen URL(s) |

## End-to-end verification (.NET)

All 640 held-out validation pages were converted to PNG and classified through the built CLI (`DocTriage.Api.exe classify ...`) with the published v8 int8 ONNX weights:

- **Accuracy: 79.7% (510/640)**, macro F1 0.798 — identical predictions to Python ONNX Runtime on the same PNGs; the notebook's v8 int8 run was 79.4% (508/640), a small ORT version/CPU difference.
- **Latency: median 348 ms/page, mean 383 ms** (min 272 ms, max 2.3 s), including image decode and resize on CPU.
- Note: an earlier version used SkiaSharp's built-in cubic canvas resampling and scored only 71.1% (455/640) on the same pages; grayscale-first Pillow-compatible bicubic resampling fixed the gap.

## Notes and limitations

- This is a **demo**, not a production classifier. The training set had only 160 images per class; accuracy on unseen real-world scans will be lower than the validation numbers.
- 16 generic classes only (no bank statements, ID cards, purchase orders, GST invoices, etc.).
- Image-only model (no OCR / layout features). Borderline classes (e.g. `budget` vs `invoice` vs `form`, `questionnaire` vs `letter`) are where mistakes happen.
- Confidence is a softmax score and is not calibrated; do not use a fixed threshold without checking on your own data.
- Measured on the dev machine: ~0.3–0.6 s per page end-to-end in CLI mode after model load (decode + resize + inference, CPU); inference-only in the Kaggle notebook was ~166 ms/page for int8 vs ~213 ms for fp32.

## License

- **Source code in this repo:** MIT — see [LICENSE](LICENSE).
- **Model weights and training data:** research / demo artifact. The model was trained on `vaclavpechtor/rvl-cdip-small-200` (sampled from RVL-CDIP, a research benchmark; the Kaggle dataset page lists the license as *Unknown*). For commercial use, retrain on documents you are licensed to use. See the [model card on Kaggle](https://www.kaggle.com/models/singhsandeep01/doctriage-dit-base).
