using System.Diagnostics;
using System.Text.Json;
using DocTriage.Api;
using SkiaSharp;

var baseDir = AppContext.BaseDirectory;
var modelPath = Environment.GetEnvironmentVariable("DOCTRIAGE_MODEL")
                ?? Path.Combine(baseDir, "models", "doctriage-dit-base-int8.onnx");
var namesPath = Environment.GetEnvironmentVariable("DOCTRIAGE_CLASS_NAMES")
                ?? Path.Combine(baseDir, "models", "class_names.json");

// CLI mode:  dotnet run -- classify page1.png page2.jpg
if (args.Length > 0 && args[0].Equals("classify", StringComparison.OrdinalIgnoreCase))
{
    using var clf = new DocumentClassifier(modelPath, namesPath);
    Console.WriteLine($"model: {Path.GetFileName(modelPath)} | classes: {clf.ClassNames.Count}");
    foreach (var file in args.Skip(1))
    {
        var sw = Stopwatch.StartNew();
        var top = clf.Predict(file, 3);
        sw.Stop();
        Console.WriteLine(JsonSerializer.Serialize(new
        {
            file = Path.GetFileName(file),
            prediction = top[0].Label,
            confidence = Math.Round(top[0].Confidence, 4),
            top3 = top.Select(p => new { label = p.Label, confidence = Math.Round(p.Confidence, 4) }),
            latencyMs = sw.ElapsedMilliseconds,
        }));
    }
    return;
}

// Web API mode:  dotnet run  ->  POST http://localhost:5088/classify  (multipart form field "file")
var builder = WebApplication.CreateBuilder(args);
builder.Logging.SetMinimumLevel(LogLevel.Warning);
builder.WebHost.UseUrls(Environment.GetEnvironmentVariable("DOCTRIAGE_URLS") ?? "http://localhost:5088");
var app = builder.Build();

using var classifier = new DocumentClassifier(modelPath, namesPath);

// Warm up ONNX Runtime + Skia so the first request is not slow.
using (var warm = new SKBitmap(DocumentClassifier.ImageSize, DocumentClassifier.ImageSize))
    _ = classifier.Predict(warm, 1);

app.MapGet("/health", () => Results.Ok(new
{
    status = "ok",
    model = Path.GetFileName(modelPath),
    classes = classifier.ClassNames.Count,
    imageSize = DocumentClassifier.ImageSize,
}));

app.MapGet("/", () => Results.Text(
    "DocTriage API\n\n" +
    "GET  /health\n" +
    "POST /classify   multipart/form-data with a 'file' field (PNG / JPEG / WebP / BMP)\n", "text/plain"));

app.MapPost("/classify", async (HttpRequest request) =>
{
    if (!request.HasFormContentType)
        return Results.BadRequest(new { error = "Use multipart/form-data with a 'file' field." });

    var form = await request.ReadFormAsync();
    var file = form.Files.GetFile("file") ?? form.Files.FirstOrDefault();
    if (file is null || file.Length == 0)
        return Results.BadRequest(new { error = "No file uploaded." });

    try
    {
        await using var stream = file.OpenReadStream();
        var sw = Stopwatch.StartNew();
        var top = classifier.Predict(stream, 3);
        sw.Stop();
        return Results.Ok(new
        {
            fileName = file.FileName,
            prediction = top[0].Label,
            confidence = Math.Round(top[0].Confidence, 4),
            top3 = top.Select(p => new { label = p.Label, confidence = Math.Round(p.Confidence, 4) }),
            latencyMs = sw.ElapsedMilliseconds,
            model = Path.GetFileName(modelPath),
        });
    }
    catch (InvalidOperationException ex)
    {
        return Results.BadRequest(new { error = ex.Message });
    }
});

app.Run();
