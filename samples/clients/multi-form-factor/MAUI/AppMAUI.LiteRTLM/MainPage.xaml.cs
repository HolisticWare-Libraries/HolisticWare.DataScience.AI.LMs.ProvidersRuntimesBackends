using System.Runtime.InteropServices;
using System.Text.Json;
using Core.Data.Science.ArtificialIntelligence.Generative.InferenceProvidersRuntimesBackends.LiteRTLM;

namespace AppMAUI.LiteRTLM;

public partial class MainPage : ContentPage
{
	private const string DefaultPrompt = "What is the capital of France?";
	private const string DefaultToolPrompt = "Call the add tool with integers 17 and 25. Return tool call only.";

	// 2026-12-21 update: the "no Apple native build at all" claim this comment used to make was
	// stale -- a built-but-undeployed Apple xcframework was found under
	// externals/native/build/LiteRT-LM/xcframework/ and wired up the same way LiteRT/LLamaCPP's
	// own Apple builds already are (see NativeLibraryResolver.cs and this app's .csproj). The
	// engine is therefore no longer unconditionally gated off on iOS/MacCatalyst below -- but
	// this has not yet been run-verified end-to-end against a real .litertlm model on either
	// platform (no physical device/provisioning profile available during this pass; build +
	// embed + the native library actually loading was confirmed, a full model run was not).
	// Android, meanwhile, is no longer x64-only: the 2026-12-09 native-build pass added real, architecture-verified
	// arm64/arm .so files alongside the original x64 one (fixed a real NDK-clang-naming bug in
	// tokenizers-cpp's own upstream CMakeLists.txt to get there -- see
	// externals/native/overlays/LiteRT-LM/cmake/packages/tokenizers/tokenizers_patcher.cmake),
	// and AndroidNativeLibrary items for both were added to this app's own .csproj in the same
	// pass. android-x86 is excluded on purpose: this SDK's Android workload has no CoreCLR
	// runtime pack for it (NETSDK1181), same reasoning as every other backend's .csproj here.
	private readonly bool _nativeEngineAvailable;

	public MainPage()
	{
		InitializeComponent();

		PromptEntry.Text = DefaultPrompt;

		if (DeviceInfo.Platform == DevicePlatform.iOS || DeviceInfo.Platform == DevicePlatform.MacCatalyst)
		{
			_nativeEngineAvailable = true;
			PlatformNoteLabel.Text = "LiteRT-LM's Apple native library was wired up on 2026-12-21 and run-verified end-to-end on iOS Simulator (arm64) and MacCatalyst (arm64): the native library loads and a bogus model path correctly surfaces as a clean LiteRtLmException, not a crash. Not yet tried against a real .litertlm model file or on a physical device.";
			PlatformNoteLabel.IsVisible = true;
		}
		else if (DeviceInfo.Platform == DevicePlatform.Android
			&& RuntimeInformation.ProcessArchitecture is not (Architecture.X64 or Architecture.Arm64 or Architecture.Arm))
		{
			_nativeEngineAvailable = false;
			PlatformNoteLabel.Text = $"LiteRT-LM has no staged Android native library for this device's architecture ({RuntimeInformation.ProcessArchitecture}); only x64/arm64/arm are staged (android-x86 has no CoreCLR runtime pack), so the engine cannot be initialized here.";
			PlatformNoteLabel.IsVisible = true;
		}
		else if (DeviceInfo.Platform == DevicePlatform.Android)
		{
			_nativeEngineAvailable = true;
			PlatformNoteLabel.Text = $"Android {RuntimeInformation.ProcessArchitecture} native library staged; arm64/arm were added and architecture-verified in the 2026-12-09 build pass but not yet exercised live on-device until now -- a PASS here is the first real confirmation for this ABI.";
			PlatformNoteLabel.IsVisible = true;
		}
		else
		{
			_nativeEngineAvailable = true;
		}

		// Only pre-fill a model path when the engine can actually use it: on a platform with no
		// native build at all (or the wrong Android ABI), showing a real-looking repo-relative
		// path next to "UNAVAILABLE" falsely implies the app is one tap away from working there.
		if (_nativeEngineAvailable)
		{
			ModelPathEntry.Text = FindDefaultModelPath();
		}
	}

	private async void OnRunClicked(object? sender, EventArgs e)
	{
		if (!_nativeEngineAvailable)
		{
			StatusLabel.Text = "UNAVAILABLE";
			StatusLabel.TextColor = Colors.DarkOrange;
			OutputEditor.Text = PlatformNoteLabel.Text;
			return;
		}

		RunButton.IsEnabled = false;
		RunToolButton.IsEnabled = false;
		StatusLabel.Text = "Running...";
		StatusLabel.TextColor = Colors.Gray;
		OutputEditor.Text = string.Empty;

		string modelPath = ModelPathEntry.Text ?? string.Empty;
		string prompt = string.IsNullOrWhiteSpace(PromptEntry.Text) ? DefaultPrompt : PromptEntry.Text;

		(bool success, string log) = await Task.Run(() => RunSmokeTest(modelPath, prompt));

		StatusLabel.Text = success ? "PASS" : "FAIL";
		StatusLabel.TextColor = success ? Colors.Green : Colors.Red;
		OutputEditor.Text = log;
		RunButton.IsEnabled = true;
		RunToolButton.IsEnabled = true;
	}

	// See AppMAUI.LLamaCPP's MainPage.xaml.cs for why this exists: a .litertlm model is never
	// bundled into the app package, so the only way onto a real device or Android emulator is for
	// the developer to push it somewhere reachable first, then pick it here instead of typing a path.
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
		if (!_nativeEngineAvailable)
		{
			StatusLabel.Text = "UNAVAILABLE";
			StatusLabel.TextColor = Colors.DarkOrange;
			OutputEditor.Text = PlatformNoteLabel.Text;
			return;
		}

		RunButton.IsEnabled = false;
		RunToolButton.IsEnabled = false;
		StatusLabel.Text = "Running tool smoke...";
		StatusLabel.TextColor = Colors.Gray;
		OutputEditor.Text = string.Empty;

		string modelPath = string.IsNullOrWhiteSpace(ModelPathEntry.Text)
			? FindDefaultToolModelPath()
			: ModelPathEntry.Text!;
		string prompt = string.IsNullOrWhiteSpace(PromptEntry.Text) ? DefaultToolPrompt : PromptEntry.Text;
		(bool success, string log) = await Task.Run(() => RunToolSmokeTest(modelPath, prompt));

		StatusLabel.Text = success ? "PASS (tool)" : "FAIL (tool)";
		StatusLabel.TextColor = success ? Colors.Green : Colors.Red;
		OutputEditor.Text = log;
		RunButton.IsEnabled = true;
		RunToolButton.IsEnabled = true;
	}

	// Mirrors AppConsole.LiteRTLM/Program.cs: LiteRtLmEngine.Create -> CreateSession ->
	// GenerateContent is the entire pipeline, no manual tokenize/decode loop.
	private static (bool Success, string Log) RunSmokeTest(string modelPath, string prompt)
	{
		if (string.IsNullOrWhiteSpace(modelPath) || !File.Exists(modelPath))
		{
			return (false, $"FAIL: model file not found at '{modelPath}'.");
		}

		try
		{
			using LiteRtLmEngine engine = LiteRtLmEngine.Create(modelPath);
			using LiteRtLmSession session = engine.CreateSession(maxOutputTokens: 256);

			string response = session.GenerateContent(prompt);
			if (string.IsNullOrEmpty(response))
			{
				return (false, "FAIL: model produced an empty response.");
			}

			return (true, $"PASS\nResponse: {response}");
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
			[{"type":"function","function":{"name":"add","description":"Add two integers","parameters":{"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"integer"}},"required":["a","b"]}}}]
			""";

		try
		{
			using LiteRtLmEngine engine = LiteRtLmEngine.Create(modelPath);
			using LiteRtLmConversation conversation = engine.CreateConversation(toolsJson, maxOutputTokens: 128);

			string messageJson = JsonSerializer.Serialize(new { role = "user", content = prompt });
			string rawResponseJson = conversation.SendMessage(messageJson);
			LiteRtLmToolCallResponse response = LiteRtLmToolCallResponse.Parse(rawResponseJson);
			if (response.ToolCall is null)
			{
				return (false, $"FAIL: no parseable tool call.\nResponse: {response.Text ?? "<empty>"}\nRaw: {rawResponseJson}");
			}

			if (!string.Equals(response.ToolCall.Name, "add", StringComparison.Ordinal) ||
				!response.ToolCall.Arguments.TryGetProperty("a", out JsonElement aElement) ||
				!response.ToolCall.Arguments.TryGetProperty("b", out JsonElement bElement))
			{
				return (false, $"FAIL: unexpected tool call '{response.ToolCall.Name}'.");
			}

			int sum = aElement.GetInt32() + bElement.GetInt32();
			return (true, $"PASS: add({aElement.GetInt32()}, {bElement.GetInt32()}) = {sum}");
		}
		catch (Exception ex)
		{
			return (false, $"FAIL: {ex.Message}");
		}
	}

	// MacCatalyst-only dev convenience, same reasoning as AppMAUI.LLamaCPP's MainPage: a real
	// Mac process can still reach the dev machine's own repo checkout; Android/iOS cannot.
	private static string FindDefaultModelPath()
	{
		const string DefaultRelativeModelPath = "externals/models/litertlm/litert-community__SmolLM3-3B/SmolLM3-3B.litertlm";

		string? repoRoot = FindRepoRoot(AppContext.BaseDirectory);
		return repoRoot is null ? string.Empty : Path.Combine(repoRoot, DefaultRelativeModelPath);
	}

	private static string FindDefaultToolModelPath() => FindDefaultModelPath();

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
