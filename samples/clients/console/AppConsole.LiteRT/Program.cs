using TestUseCasesConsumers.LiteRT.v20261215;

int smokeTestResult = Smoke.RunTest();
if (smokeTestResult != 0)
{
    return smokeTestResult;
}

if (args.Length > 0 && args[0] == "--llm-smoke-test")
{
    return Smoke.RunTest(args.Length > 1 ? args[1] : null);
}

if (args.Length > 0 && args[0] == "--asr")
{
    return SpeechRecognition.RunTest(args[1..]);
}

if (args.Length > 0 && args[0] == "--asr-moonshine")
{
    return SpeechRecognition.RunTestMoonshine(args[1..]);
}

if (args.Length > 0 && args[0] == "--ocr")
{
    return OcrText.RunTest(args[1..]);
}


Console.WriteLine();
int tensorInferenceResult = TensorInference.RunTest(args);
if (tensorInferenceResult != 0)
{
    return tensorInferenceResult;
}

Console.WriteLine();
int segmentationResult = Segmentation.RunTest();
if (segmentationResult != 0)
{
    return segmentationResult;
}

Console.WriteLine();
return OcrText.RunTest([]);

