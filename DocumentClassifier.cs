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
/// Preprocessing matches the training notebook (Pillow `Image.open(...).convert("L").resize((224, 224), Image.BICUBIC)`):
///   1. Decode image, convert to luminance grayscale (ITU-R BT.601).
///   2. Resize the grayscale image to 224 x 224 with Pillow-compatible antialiased bicubic resampling.
///   3. Scale: x / 255, then (x - 0.5) / 0.5  -> range [-1, 1]; replicate to 3 channels.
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
        int sw = source.Width;
        int sh = source.Height;

        // 1) Grayscale first, like Pillow's convert("L").
        var colors = source.Pixels;
        var gray = new byte[sw * sh];
        for (int i = 0; i < gray.Length; i++)
        {
            var c = colors[i];
            if (c.Red == c.Green && c.Green == c.Blue)
                gray[i] = c.Red;
            else
                gray[i] = ToByte(0.299f * c.Red + 0.587f * c.Green + 0.114f * c.Blue);
        }

        // 2) Pillow-compatible antialiased bicubic resize (separable, grayscale only).
        var hcoef = ResampleCoeffs(sw, ImageSize);
        var vcoef = ResampleCoeffs(sh, ImageSize);
        var tmp = new byte[sh * ImageSize];
        for (int y = 0; y < sh; y++)
        {
            int row = y * sw;
            for (int x = 0; x < ImageSize; x++)
            {
                var (start, weights) = hcoef[x];
                float sum = 0f;
                for (int k = 0; k < weights.Length; k++)
                    sum += gray[row + start + k] * weights[k];
                tmp[y * ImageSize + x] = ToByte(sum);
            }
        }

        var pixels = new float[3 * n];
        for (int y = 0; y < ImageSize; y++)
        {
            var (start, weights) = vcoef[y];
            for (int x = 0; x < ImageSize; x++)
            {
                float sum = 0f;
                for (int k = 0; k < weights.Length; k++)
                    sum += tmp[(start + k) * ImageSize + x] * weights[k];
                byte grayValue = ToByte(sum);
                float v = grayValue / 255f;
                v = (v - 0.5f) / 0.5f;
                int idx = y * ImageSize + x;
                pixels[idx] = v;
                pixels[n + idx] = v;
                pixels[2 * n + idx] = v;
            }
        }
        return pixels;
    }

    private static byte ToByte(float value)
    {
        int rounded = (int)MathF.Round(value);
        return (byte)(rounded < 0 ? 0 : rounded > 255 ? 255 : rounded);
    }

    // Pillow's BICUBIC filter kernel (Catmull-Rom-style a = -0.5, support 2).
    private static float Bicubic(float x)
    {
        x = MathF.Abs(x);
        if (x < 1f) return (1.5f * x - 2.5f) * x * x + 1f;
        if (x < 2f) return ((-0.5f * x + 2.5f) * x - 4f) * x + 2f;
        return 0f;
    }

    private static (int Start, float[] Weights)[] ResampleCoeffs(int inSize, int outSize)
    {
        double scale = (double)inSize / outSize;
        double filterScale = Math.Max(scale, 1.0);
        double support = 2.0 * filterScale;
        var result = new (int, float[])[outSize];
        for (int xx = 0; xx < outSize; xx++)
        {
            double center = (xx + 0.5) * scale;
            int xmin = (int)Math.Floor(center - support + 0.5);
            if (xmin < 0) xmin = 0;
            int xmax = (int)Math.Floor(center + support + 0.5);
            if (xmax > inSize) xmax = inSize;
            int count = xmax - xmin;
            var weights = new float[count];
            double total = 0;
            for (int x = 0; x < count; x++)
            {
                double w = Bicubic((float)((x + xmin - center + 0.5) / filterScale));
                weights[x] = (float)w;
                total += w;
            }
            if (total != 0)
                for (int x = 0; x < count; x++)
                    weights[x] = (float)(weights[x] / total);
            result[xx] = (xmin, weights);
        }
        return result;
    }

    public void Dispose() => _session.Dispose();
}
