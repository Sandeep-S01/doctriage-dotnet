using System.Text.Json;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using SkiaSharp;

namespace DocTriage.Api;

public sealed record Prediction(string Label, double Confidence);

/// <summary>
/// Loads the exported DocTriage ONNX model (DiT-base, 16 document classes) and runs
/// single-page inference on the CPU with ONNX Runtime.
///
/// Preprocessing matches the training notebook exactly:
///   1. Decode image, draw it into 224 x 224 with high-quality cubic resampling.
///   2. Convert to luminance grayscale (ITU-R BT.601), replicate to 3 channels.
///   3. Scale: x / 255, then (x - 0.5) / 0.5  -> range [-1, 1].
///   4. Feed float32 tensor [1, 3, 224, 224] as "pixel_values"; read "logits" [1, 16].
/// </summary>
public sealed class DocumentClassifier : IDisposable
{
    public const int ImageSize = 224;

    private readonly InferenceSession _session;
    private readonly string[] _classNames;
    private readonly string _inputName;
    private readonly string _outputName;

    public DocumentClassifier(string modelPath, string classNamesPath)
    {
        var options = new Microsoft.ML.OnnxRuntime.SessionOptions
        {
            GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
            IntraOpNumThreads = Math.Max(1, Environment.ProcessorCount),
        };
        _session = new InferenceSession(modelPath, options);
        _inputName = _session.InputMetadata.Keys.First();
        _outputName = _session.OutputMetadata.Keys.First();

        using var doc = JsonDocument.Parse(File.ReadAllText(classNamesPath));
        _classNames = doc.RootElement.GetProperty("class_names")
            .EnumerateArray()
            .Select(e => e.GetString() ?? string.Empty)
            .ToArray();
    }

    public IReadOnlyList<string> ClassNames => _classNames;

    public IReadOnlyList<Prediction> Predict(Stream imageStream, int topK = 3)
    {
        using var source = SKBitmap.Decode(imageStream)
            ?? throw new InvalidOperationException("Could not decode image. Use PNG, JPEG, WebP or BMP.");
        return Predict(source, topK);
    }

    public IReadOnlyList<Prediction> Predict(string imagePath, int topK = 3)
    {
        using var fs = File.OpenRead(imagePath);
        return Predict(fs, topK);
    }

    public IReadOnlyList<Prediction> Predict(SKBitmap source, int topK = 3)
    {
        if (topK < 1) topK = 1;
        if (topK > _classNames.Length) topK = _classNames.Length;

        var pixels = PreparePixels(source);                 // (3 * 224 * 224) channel-major
        var tensor = new DenseTensor<float>(pixels, new[] { 1, 3, ImageSize, ImageSize });

        var inputs = new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor(_inputName, tensor) };
        using var results = _session.Run(inputs);
        var logits = results.First().AsEnumerable<float>().ToArray();

        // Numerically stable softmax
        float max = logits.Max();
        double sum = 0;
        var exps = new double[logits.Length];
        for (int i = 0; i < logits.Length; i++)
        {
            exps[i] = Math.Exp(logits[i] - max);
            sum += exps[i];
        }

        var ranked = new List<Prediction>(logits.Length);
        for (int i = 0; i < logits.Length; i++)
            ranked.Add(new Prediction(_classNames[i], exps[i] / sum));

        return ranked.OrderByDescending(p => p.Confidence).Take(topK).ToList();
    }

    private static float[] PreparePixels(SKBitmap source)
    {
        const int n = ImageSize * ImageSize;
        var data = new float[3 * n];

        var info = new SKImageInfo(ImageSize, ImageSize, SKColorType.Rgba8888, SKAlphaType.Unpremul);
        using var resized = new SKBitmap(info);
        using (var canvas = new SKCanvas(resized))
        {
            canvas.Clear(SKColors.White);
            using var paint = new SKPaint { IsAntialias = true };
            canvas.DrawBitmap(source, SKRect.Create(0, 0, ImageSize, ImageSize),
                new SKSamplingOptions(SKCubicResampler.Mitchell), paint);
            canvas.Flush();
        }

        var colors = resized.Pixels; // SKColor[] of length n
        for (int i = 0; i < n; i++)
        {
            var c = colors[i];
            float lum = (0.299f * c.Red + 0.587f * c.Green + 0.114f * c.Blue) / 255f;
            float v = (lum - 0.5f) / 0.5f;
            data[i] = v;
            data[n + i] = v;
            data[2 * n + i] = v;
        }
        return data;
    }

    public void Dispose() => _session.Dispose();
}
