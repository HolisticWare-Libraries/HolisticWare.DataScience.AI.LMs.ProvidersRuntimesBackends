# HolisticWare.DataScience.AI.LMs.ProvidersRuntimesBackends


*   status

    *   currently samples only

        *   Console

        *   MAUI

    *   nugets ust be downloaded with script

        scripts/download-nuget-packages-from-google-drive.cs

    *   models must be downloaded with script

        scripts/download-models.cs

*   purpose/mission

    *   C/C++ native PInvoke bindings of ML (DL, LLM) runtimes for .NET including MAUI

        *   runtimes

            *	llama.cpp (I am aware of LlamaSharp)

            *	Google's LiteRT (DL) 
            
            *	Google's LiteRT-LM (LLM)

            *	Alibaba's MNN Core (DL)

            *	Alibaba's MNN-LLM (LLM)

        *   platforms/idioms/form-factors

            *   desktop

                *   MacOSX

                *   Linux

                *   Windows

            *   mobile

                *   Andorid

                *   iOS

    *   experimentation

        *   native builds in 4 profiles/flavors

            *   balanced

                ```
                -O2 -g
                ```

            *   debug

                ```
                -O0 -g` | `-debug`
                ```

            *   space optimized (size)

                ```
                -Os -ffunction-sections -fdata-sections
                ```

                *   for downloads/installation

            *   time optimized (speed)

                ```
                -O3 --with-lto=thin --enable-optimizations
                ```

                *   performance + minimal energy

        *   tradeoffs investigation

            *   use cases:

                *   multiple models x 1 runtime N x 1 x 4 (profiles/flavors) 

                *   single model x N runtimes 1 x N x 4 (profiles/flavors) 

*   limitations

    *   nuget sizes

        https://github.com/NuGet/NuGetGallery/issues/9473#issuecomment-7847795965

        https://github.com/NuGet/NuGetGallery/issues/9473

*   todos

    *   AI slur cleanup

    *   infrastructure

        *   HolisticWare web

            *   neglected last 10 years

            *   from scratch - Blazor

        *   nuget server/feed installation

            *   https://github.com/HolisticWare-Infrastrucutre/BaGetter

                *   https://github.com/loic-sharma/BaGet

            *   https://www.nuget.org/packages/NuGet.Server/

            *   https://github.com/nuget/nugetgallery

    *   tests
    

