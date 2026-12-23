using System.Text;
using System.Text.Json;
using Core.Data.Science.ArtificialIntelligence.Generative.InferenceProvidersRuntimesBackends.LLamaCPP;
using Core.Data.Science.ArtificialIntelligence.Generative.InferenceProvidersRuntimesBackends.LLamaCPP.Batch;

namespace AppMAUI.LLamaCPP;

public partial class MainPage : ContentPage
{
	private const int MaxNewTokens = 128;
	private const uint ContextSize = 2048;
	private const uint BatchSize = 512;
	private const string DefaultPrompt = "What is the capital of France?";
	private const string DefaultToolPrompt = "Call the add tool with integers 17 and 25. Return tool call only.";

	public MainPage()
	{
		InitializeComponent();
		ModelPathEntry.Text = FindDefaultModelPath();
		PromptEntry.Text = DefaultPrompt;
	}

	private async void OnRunClicked(object? sender, EventArgs e)
	{
		RunButton.IsEnabled = false;
		RunToolButton.IsEnabled = false;
		StatusLabel.Text = "Running...";
		StatusLabel.TextColor = Colors.Gray;
		OutputEditor.Text = string.Empty;

		string modelPath = ModelPathEntry.Text ?? string.Empty;
		(bool success, string statusText, string log) = await Task.Run(() => RunSmokeTest(modelPath));

		StatusLabel.Text = statusText;
		StatusLabel.TextColor = success ? Colors.Green : Colors.Red;
		OutputEditor.Text = log;
		RunButton.IsEnabled = true;
		RunToolButton.IsEnabled = true;
	}

	// Lets a model already on the device/simulator (pushed there by the developer, since a
	// multi-gigabyte .gguf is never bundled into the app package) be selected without typing a raw
	// path. On the iOS Simulator this isn't strictly required -- the simulator process can read any
	// absolute Mac path -- but it is the only practical option on a real device or an Android
	// emulator, where the model has to be pushed somewhere the FilePicker/SAF can reach.
	private async void OnBrowseModelClicked(object? sender, EventArgs e)
	{
		try
		{
			FileResult? result = await FilePicker.Default.PickAsync(PickOptions.Default);
			if (result is not null)
			{
				ModelPathEntry.Text = result.FullPath;
			}
		}
		catch (Exception ex)
		{
			await DisplayAlertAsync("Browse failed", ex.Message, "OK");
		}
	}

	private async void OnRunToolClicked(object? sender, EventArgs e)
	{
		RunButton.IsEnabled = false;
		RunToolButton.IsEnabled = false;
		StatusLabel.Text = "Running tool smoke...";
		StatusLabel.TextColor = Colors.Gray;
		OutputEditor.Text = string.Empty;

		string modelPath = ModelPathEntry.Text ?? string.Empty;
		string prompt = string.IsNullOrWhiteSpace(PromptEntry.Text) ? DefaultToolPrompt : PromptEntry.Text;
		(bool success, string log) = await Task.Run(() => RunToolSmokeTest(modelPath, prompt));

		StatusLabel.Text = success ? "PASS (tool)" : "FAIL (tool)";
		StatusLabel.TextColor = success ? Colors.Green : Colors.Red;
		OutputEditor.Text = log;
		RunButton.IsEnabled = true;
		RunToolButton.IsEnabled = true;
	}

	// Mirrors AppConsole.LLamaCPP/Program.cs: Tier-1 (no model) backend/batch checks, then,
	// if a model path is given and exists, a real Tier-2 prompt generation. The StatusText
	// distinguishes a Tier-1-only pass from a full pass in the status label itself -- a bare
	// "PASS" would otherwise look identical whether or not the model prompt test ever ran.
	private static (bool Success, string StatusText, string Log) RunSmokeTest(string modelPath)
	{
		StringBuilder log = new();

		if (Environment.GetEnvironmentVariable("LLAMACPP_VERBOSE") is null)
		{
			LlamaBackend.SetLogCallback((_, _) => { });
		}

		LlamaBackend.Init();
		try
		{
			if (!RunTier1(log))
			{
				return (false, "FAIL", log.ToString());
			}

			if (string.IsNullOrWhiteSpace(modelPath))
			{
				log.AppendLine();
				log.AppendLine("No model path given -- Tier-1 only.");
				return (true, "PASS (Tier-1 only)", log.ToString());
			}

			if (!File.Exists(modelPath))
			{
				log.AppendLine();
				log.AppendLine($"Model not found at '{modelPath}' -- Tier-1 only.");
				return (true, "PASS (Tier-1 only)", log.ToString());
			}

			log.AppendLine();
			(bool success, string message) = RunTier2(modelPath, DefaultPrompt);
			log.AppendLine(message);
			return (success, success ? "PASS" : "FAIL", log.ToString());
		}
		finally
		{
			LlamaBackend.Free();
		}
	}

	private static bool RunTier1(StringBuilder log)
	{
		try
		{
			log.AppendLine($"llama.cpp version: {LlamaBackend.Version}");
			log.AppendLine($"Supports mmap: {LlamaBackend.SupportsMmap}");
			log.AppendLine($"Supports mlock: {LlamaBackend.SupportsMlock}");
			log.AppendLine($"Supports GPU offload: {LlamaBackend.SupportsGpuOffload}");
			log.AppendLine();
			log.AppendLine(LlamaBackend.SystemInfo);

			using (LlamaBatch batch = LlamaBatch.Init(nTokens: 16))
			{
				int[] prompt = [1, 2, 3, 4, 5];
				batch.SetSingleSequence(prompt);
				if (batch.TokenCount != prompt.Length)
				{
					throw new InvalidOperationException($"Expected TokenCount {prompt.Length}, got {batch.TokenCount}.");
				}

				int[] nextTokens = [6, 7];
				batch.SetSingleSequence(nextTokens);
				if (batch.TokenCount != nextTokens.Length)
				{
					throw new InvalidOperationException($"Expected TokenCount {nextTokens.Length}, got {batch.TokenCount}.");
				}

				try
				{
					batch.SetSingleSequence(new int[100]);
					throw new InvalidOperationException("Expected an ArgumentOutOfRangeException for a batch over capacity.");
				}
				catch (ArgumentOutOfRangeException)
				{
					// expected: 100 tokens exceeds the 16-token capacity requested above.
				}

				log.AppendLine("LlamaBatch allocate/fill/capacity-check round trip passed.");
			}

			log.AppendLine("LLamaCPP Tier-1 smoke test passed.");
			return true;
		}
		catch (Exception ex)
		{
			log.AppendLine($"FAIL: {ex.Message}");
			return false;
		}
	}

	private static (bool Success, string Message) RunTier2(string modelPath, string prompt)
	{
		try
		{
			using LlamaModel model = LlamaModel.Load(modelPath);
			using LlamaContext context = LlamaContext.Create(model, nCtx: ContextSize, nBatch: BatchSize, nThreads: 4);
			using LlamaSamplerChain sampler = LlamaSamplerChain.CreateGreedy();

			string formattedPrompt;
			bool usedChatTemplate;
			try
			{
				formattedPrompt = model.ApplyChatTemplate([("user", prompt)]);
				usedChatTemplate = true;
			}
			catch (LlamaException)
			{
				formattedPrompt = prompt;
				usedChatTemplate = false;
			}

			int[] promptTokens = context.Tokenize(formattedPrompt);
			if (promptTokens.Length > BatchSize)
			{
				return (false, $"FAIL: prompt tokenized to {promptTokens.Length} tokens, exceeding this sample's {BatchSize}-token batch capacity.");
			}

			if (promptTokens.Length + MaxNewTokens > ContextSize)
			{
				return (false, $"FAIL: prompt ({promptTokens.Length} tokens) + the {MaxNewTokens}-token generation budget would exceed this sample's {ContextSize}-token context.");
			}

			using LlamaBatch batch = LlamaBatch.Init(nTokens: promptTokens.Length);
			batch.SetSingleSequence(promptTokens);
			context.Decode(batch);

			StringBuilder response = new();
			for (int i = 0; i < MaxNewTokens; i++)
			{
				int nextToken = sampler.Sample(context);
				if (model.IsEndOfGeneration(nextToken))
				{
					break;
				}

				response.Append(context.TokenToPiece(nextToken));

				if (i == MaxNewTokens - 1)
				{
					break;
				}

				batch.SetSingleSequence([nextToken]);
				context.Decode(batch);
			}

			string templateNote = usedChatTemplate ? "chat template applied" : "no chat template available -- raw completion fallback used";
			if (response.Length == 0)
			{
				return (false, $"FAIL: model produced an empty response ({templateNote}).");
			}

			return (true, $"PASS ({templateNote})\nResponse: {response}");
		}
		catch (Exception ex)
		{
			return (false, $"FAIL: {ex.Message}");
		}
	}

	private static (bool Success, string Log) RunToolSmokeTest(string modelPath, string prompt)
	{
		if (string.IsNullOrWhiteSpace(modelPath) || !File.Exists(modelPath))
		{
			return (false, $"FAIL: model file not found at '{modelPath}'.");
		}

		const string toolsJson =
			"""
			[{"name":"add","description":"Add two integers","parameters":{"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"integer"}},"required":["a","b"]}}]
			""";

		try
		{
			using LlamaModel model = LlamaModel.Load(modelPath);
			using LlamaContext context = LlamaContext.Create(model, nCtx: ContextSize, nBatch: BatchSize, nThreads: 4);
			using LlamaSamplerChain sampler = LlamaSamplerChain.CreateGreedy();

			string systemPrompt = LlamaToolCallResponse.BuildToolSystemPrompt(toolsJson);
			string formattedPrompt = model.ApplyChatTemplate([("system", systemPrompt), ("user", prompt)], addAssistant: true);

			int[] promptTokens = context.Tokenize(formattedPrompt);
			using LlamaBatch batch = LlamaBatch.Init(nTokens: promptTokens.Length);
			batch.SetSingleSequence(promptTokens);
			context.Decode(batch);

			StringBuilder response = new();
			for (int i = 0; i < MaxNewTokens; i++)
			{
				int nextToken = sampler.Sample(context);
				if (model.IsEndOfGeneration(nextToken))
				{
					break;
				}

				response.Append(context.TokenToPiece(nextToken));
				if (i == MaxNewTokens - 1)
				{
					break;
				}

				batch.SetSingleSequence([nextToken]);
				context.Decode(batch);
			}

			LlamaToolCallResponse result = LlamaToolCallResponse.Parse(response.ToString());
			if (result.ToolCall is null)
			{
				return (false, $"FAIL: no parseable tool call.\nResponse: {result.Text ?? "<empty>"}");
			}

			if (!string.Equals(result.ToolCall.Name, "add", StringComparison.Ordinal) ||
				!result.ToolCall.Arguments.TryGetProperty("a", out JsonElement aElement) ||
				!result.ToolCall.Arguments.TryGetProperty("b", out JsonElement bElement))
			{
				return (false, $"FAIL: unexpected tool call '{result.ToolCall.Name}'.");
			}

			int sum = aElement.GetInt32() + bElement.GetInt32();
			return (true, $"PASS: add({aElement.GetInt32()}, {bElement.GetInt32()}) = {sum}");
		}
		catch (Exception ex)
		{
			return (false, $"FAIL: {ex.Message}");
		}
	}

	// MacCatalyst runs as a real Mac process with filesystem access to the dev machine's repo
	// checkout, so the console apps' .git-walk-up trick still works there as a dev-convenience
	// default. On Android/iOS this just returns null quickly (no ".git" ever found inside the
	// app sandbox), leaving the Entry blank so the UI falls back to a Tier-1-only run.
	private static string FindDefaultModelPath()
	{
		const string DefaultRelativeModelPath = "externals/models/gguf/bartowski__HuggingFaceTB_SmolLM3-3B-GGUF/HuggingFaceTB_SmolLM3-3B-Q4_K_M.gguf";

		string? repoRoot = FindRepoRoot(AppContext.BaseDirectory);
		return repoRoot is null ? string.Empty : Path.Combine(repoRoot, DefaultRelativeModelPath);
	}

	private static string? FindRepoRoot(string startDirectory)
	{
		DirectoryInfo? directory = new(startDirectory);
		// 20, not the console samples' 12: MacCatalyst's build output nests much deeper
		// (bin/Debug/net11.0-maccatalyst/maccatalyst-arm64/<App>.app/Contents/MonoBundle/) than
		// a console app's (bin/Debug/net11.0/), so 12 silently falls one level short of the
		// actual repo root and this always returns null on MacCatalyst (confirmed empirically).
		for (int i = 0; i < 20 && directory is not null; i++)
		{
			if (Directory.Exists(Path.Combine(directory.FullName, ".git")) || File.Exists(Path.Combine(directory.FullName, ".git")))
			{
				return directory.FullName;
			}

			directory = directory.Parent;
		}

		return null;
	}
}
