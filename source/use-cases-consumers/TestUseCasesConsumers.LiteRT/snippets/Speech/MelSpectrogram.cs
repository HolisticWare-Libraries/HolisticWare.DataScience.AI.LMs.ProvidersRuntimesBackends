namespace TestUseCasesConsumers.LiteRT.v20261215.Speech;

/*
Whisper's log-mel front end, implemented directly against the exact recipe
litert-community/whisper-tiny's own model card documents for this Tier-1 pipeline
(see docs/prompts/p20261212-1658-sample-smoke-test-tts-demo/cloud-frontier/
anthropic-claude-code/sonnet-5/20261220-tts-stt-asr-runtime-support-report.md's
"Tier 1" section, and that report's references list): 16 kHz mono input, a
400-point Hann STFT (25 ms window, 10 ms hop, 3000 frames for a 30 s window), an
80-bin Slaney power mel filterbank (mel_floor = 1e-10), and OpenAI Whisper's own
published dynamic-range log normalization. None of these five parameters are
guessed -- all five are quoted verbatim on that model card. The exact numeric
formulas below (Slaney mel-scale conversion, the log-normalization clamp/offset/
scale constants) are OpenAI's own published `whisper/audio.py` algorithm and
Malcolm Slaney's Auditory Toolbox mel-scale formulas (also what librosa's
`melfilters(..., norm="slaney", htk=False)` implements) -- public, stable,
widely-reproduced formulas, not reverse-engineered from this file.

A direct (non-FFT) real-input DFT is used, limited to exactly the 201 frequency
bins the 80-bin filterbank actually needs, rather than a general-purpose FFT --
simpler to get right for a one-shot 3000-frame batch, and fast enough for a
single short clip (no need for O(n log n) here).
*/
public static class
                                        MelSpectrogram
{
    public const int SampleRate = 16000;
    public const int NFft = 400;
    public const int HopLength = 160;
    public const int NMels = 80;
    public const int NFrames = 3000;
    public const int NSamples = NFrames * HopLength; // 480,000 = 30s @ 16kHz
    private const int NFreqBins = NFft / 2 + 1; // 201

    // Row-major [NMels, NFrames] (mel bin index varies slowest), matching
    // encode_args_0's [1, 80, 3000] tensor layout exactly.
    public static
        float[]
                                        Compute
                                        (
                                            float[] samples
                                        )
    {
        float[] padded = PadOrTrim(samples);
        float[] reflectPadded = ReflectPad(padded, NFft / 2);

        double[] window = HannWindowPeriodic(NFft);
        (double[,] cosTable, double[,] sinTable) = BuildDftTables();

        // power[frame, freqBin]
        double[,] power = new double[NFrames, NFreqBins];
        double[] frame = new double[NFft];
        for (int t = 0; t < NFrames; t++)
        {
            int start = t * HopLength;
            for (int n = 0; n < NFft; n++)
            {
                frame[n] = reflectPadded[start + n] * window[n];
            }

            for (int k = 0; k < NFreqBins; k++)
            {
                double real = 0.0;
                double imag = 0.0;
                for (int n = 0; n < NFft; n++)
                {
                    real += frame[n] * cosTable[k, n];
                    imag += frame[n] * sinTable[k, n];
                }

                power[t, k] = real * real + imag * imag;
            }
        }

        double[,] melFilters = BuildSlaneyMelFilterbank();

        float[] melSpec = new float[NMels * NFrames];
        double globalMax = double.NegativeInfinity;
        double[,] logSpec = new double[NMels, NFrames];
        for (int m = 0; m < NMels; m++)
        {
            for (int t = 0; t < NFrames; t++)
            {
                double acc = 0.0;
                for (int k = 0; k < NFreqBins; k++)
                {
                    acc += melFilters[m, k] * power[t, k];
                }

                double logValue = Math.Log10(Math.Max(acc, 1e-10));
                logSpec[m, t] = logValue;
                if (logValue > globalMax)
                {
                    globalMax = logValue;
                }
            }
        }

        double floor = globalMax - 8.0;
        for (int m = 0; m < NMels; m++)
        {
            for (int t = 0; t < NFrames; t++)
            {
                double clamped = Math.Max(logSpec[m, t], floor);
                melSpec[m * NFrames + t] = (float)((clamped + 4.0) / 4.0);
            }
        }

        return melSpec;
    }

    private static
        float[]
                                        PadOrTrim
                                        (
                                            float[] samples
                                        )
    {
        float[] result = new float[NSamples];
        int count = Math.Min(samples.Length, NSamples);
        Array.Copy(samples, result, count);
        // Remaining entries stay 0 (silence) if the clip is shorter than 30s.
        return result;
    }

    // numpy/torch "reflect" padding (mode='reflect'): mirrors around the edge
    // sample without repeating it -- pad[-1] == signal[1], not signal[0].
    private static
        float[]
                                        ReflectPad
                                        (
                                            float[] signal,
                                            int pad
                                        )
    {
        float[] result = new float[signal.Length + 2 * pad];
        for (int i = 0; i < pad; i++)
        {
            result[i] = signal[pad - i];
        }

        Array.Copy(signal, 0, result, pad, signal.Length);

        for (int i = 0; i < pad; i++)
        {
            result[pad + signal.Length + i] = signal[signal.Length - 2 - i];
        }

        return result;
    }

    private static
        double[]
                                        HannWindowPeriodic
                                        (
                                            int n
                                        )
    {
        double[] window = new double[n];
        for (int i = 0; i < n; i++)
        {
            window[i] = 0.5 - 0.5 * Math.Cos(2.0 * Math.PI * i / n);
        }

        return window;
    }

    private static
        (double[,] Cos, double[,] Sin)
                                        BuildDftTables
                                        (
                                        )
    {
        double[,] cos = new double[NFreqBins, NFft];
        double[,] sin = new double[NFreqBins, NFft];
        for (int k = 0; k < NFreqBins; k++)
        {
            for (int n = 0; n < NFft; n++)
            {
                double angle = 2.0 * Math.PI * k * n / NFft;
                cos[k, n] = Math.Cos(angle);
                sin[k, n] = -Math.Sin(angle);
            }
        }

        return (cos, sin);
    }

    // Malcolm Slaney's Auditory Toolbox mel scale (the "Slaney" convention
    // librosa's melfilters(..., htk=False) implements; OpenAI's whisper/audio.py
    // loads a precomputed filterbank built with these exact same formulas).
    private static
        double
                                        HzToMel
                                        (
                                            double hz
                                        )
    {
        const double fSp = 200.0 / 3.0;
        const double minLogHz = 1000.0;
        const double minLogMel = minLogHz / fSp; // 15.0
        double logStep = Math.Log(6.4) / 27.0;

        return hz < minLogHz ? hz / fSp : minLogMel + Math.Log(hz / minLogHz) / logStep;
    }

    private static
        double
                                        MelToHz
                                        (
                                            double mel
                                        )
    {
        const double fSp = 200.0 / 3.0;
        const double minLogHz = 1000.0;
        const double minLogMel = minLogHz / fSp;
        double logStep = Math.Log(6.4) / 27.0;

        return mel < minLogMel ? fSp * mel : minLogHz * Math.Exp(logStep * (mel - minLogMel));
    }

    // [NMels, NFreqBins] triangular filterbank, Slaney-area-normalized.
    private static
        double[,]
                                        BuildSlaneyMelFilterbank
                                        (
                                        )
    {
        double melMin = HzToMel(0.0);
        double melMax = HzToMel(SampleRate / 2.0);

        double[] melPoints = new double[NMels + 2];
        for (int i = 0; i < melPoints.Length; i++)
        {
            melPoints[i] = melMin + (melMax - melMin) * i / (NMels + 1);
        }

        double[] hzPoints = new double[NMels + 2];
        for (int i = 0; i < hzPoints.Length; i++)
        {
            hzPoints[i] = MelToHz(melPoints[i]);
        }

        double[] fftFreqs = new double[NFreqBins];
        for (int k = 0; k < NFreqBins; k++)
        {
            fftFreqs[k] = k * (double)SampleRate / NFft;
        }

        double[,] filters = new double[NMels, NFreqBins];
        for (int m = 0; m < NMels; m++)
        {
            double lower = hzPoints[m];
            double center = hzPoints[m + 1];
            double upper = hzPoints[m + 2];

            for (int k = 0; k < NFreqBins; k++)
            {
                double freq = fftFreqs[k];
                double weight;
                if (freq >= lower && freq <= center && center > lower)
                {
                    weight = (freq - lower) / (center - lower);
                }
                else if (freq > center && freq <= upper && upper > center)
                {
                    weight = (upper - freq) / (upper - center);
                }
                else
                {
                    weight = 0.0;
                }

                filters[m, k] = weight;
            }

            // Slaney-style area normalization: each filter is scaled so its
            // triangle has constant area regardless of bandwidth.
            double enorm = 2.0 / (upper - lower);
            for (int k = 0; k < NFreqBins; k++)
            {
                filters[m, k] *= enorm;
            }
        }

        return filters;
    }
}
