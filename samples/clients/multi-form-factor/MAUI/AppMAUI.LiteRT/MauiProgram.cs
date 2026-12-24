using Core.Data.Science.ArtificialIntelligence.Generative.InferenceProvidersRuntimesBackends.LiteRT;
using Microsoft.Extensions.Logging;

namespace AppMAUI.LiteRT;

public static class MauiProgram
{
	public static MauiApp CreateMauiApp()
	{
#if ANDROID
		// See LiteRtEnvironment.AndroidNativeLibraryDirectory's doc comment: the backend has no
		// Android-specific API access of its own to find this, since it is always consumed at a
		// plain, non-Android TargetFramework. Must be set before any LiteRtEnvironment call, so
		// it happens here, as early in startup as possible.
		LiteRtEnvironment.AndroidNativeLibraryDirectory = global::Android.App.Application.Context.ApplicationInfo!.NativeLibraryDir;
#endif

		var builder = MauiApp.CreateBuilder();
		builder
			.UseMauiApp<App>()
			.ConfigureFonts(fonts =>
			{
				fonts.AddFont("OpenSans-Regular.ttf", "OpenSansRegular");
				fonts.AddFont("OpenSans-Semibold.ttf", "OpenSansSemibold");
			});

#if DEBUG
		builder.Logging.AddDebug();
#endif

		return builder.Build();
	}
}
