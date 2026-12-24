using System.Runtime.InteropServices;
using Core.Data.Science.ArtificialIntelligence.Generative.InferenceProvidersRuntimesBackends.LiteRT;
using Core.Data.Science.ArtificialIntelligence.Generative.InferenceProvidersRuntimesBackends.LiteRT.Native;

namespace TestUseCasesConsumers.LiteRT.v20261215.Speech;

/*
Drives litert-community/whisper-tiny's exported "encode"/"decode" signatures
directly through this repo's existing raw-tensor LiteRT binding -- no new native
code or P/Invoke. Signature shapes below were read empirically from the real
model file (see tmp/scripts/InspectTflite, this session's scratch inspector),
not guessed; the decode-loop token layout (4-token start prefix, 128-token fixed
window, additive causal mask, greedy argmax, stop at <|endoftext|>) is taken
directly from litert-community/whisper-tiny's own model card (quoted in full in
the Tier-1 report's References section).

Why a single static causal mask works for every decode step without being
rebuilt each time: this decoder is stateless (the full window is re-submitted
every step), and the caller only ever reads the logits row at index
(currentLength - 1). A causal mask's row i already excludes every column j > i
-- so it also excludes every not-yet-filled padding position beyond the current
length, since those columns are by construction greater than i. The padding
tokens' actual (unused) ids therefore never affect the one row this code reads.
*/
public sealed class
                                        WhisperAsr
                                        :
                                        IDisposable
{
    private const int DecodeWindowLength = 128;
    private const int VocabSize = 51865;
    private const int EncoderFrames = 1500;
    private const int EncoderHiddenSize = 384;

    private readonly
        LiteRtEnvironment
                                        _environment;

    private readonly
        LiteRtModel
                                        _model;

    private readonly
        LiteRtCompiledModel
                                        _compiledModel;

    private readonly
        int
                                        _encodeSignature;

    private readonly
        int
                                        _decodeSignature;

    private
                                        WhisperAsr
                                        (
                                            LiteRtEnvironment environment,
                                            LiteRtModel model,
                                            LiteRtCompiledModel compiledModel,
                                            int encodeSignature,
                                            int decodeSignature
                                        )
    {
        _environment = environment;
        _model = model;
        _compiledModel = compiledModel;
        _encodeSignature = encodeSignature;
        _decodeSignature = decodeSignature;
    }

    public static
        WhisperAsr
                                        Load
                                        (
                                            string modelPath
                                        )
    {
        LiteRtEnvironment environment = LiteRtEnvironment.Create();
        LiteRtModel model = environment.LoadModelFromFile(modelPath);

        int encodeSignature = -1;
        int decodeSignature = -1;
        for (int s = 0; s < model.SignatureCount; s++)
        {
            string key = model.GetSignatureInfo(s).Key;
            if (key == "encode")
            {
                encodeSignature = s;
            }
            else if (key == "decode")
            {
                decodeSignature = s;
            }
        }

        if (encodeSignature < 0 || decodeSignature < 0)
        {
            throw new InvalidOperationException($"'{modelPath}' does not expose both an 'encode' and a 'decode' signature.");
        }

        LiteRtCompiledModel compiledModel = LiteRtCompiledModel.Create(environment, model);
        return new WhisperAsr(environment, model, compiledModel, encodeSignature, decodeSignature);
    }

    public
        List<int>
                                        Transcribe
                                        (
                                            float[] logMelSpectrogram,
                                            int[] startTokenIds
                                        )
    {
        using LiteRtTensorBuffer encoderInput = LiteRtTensorBuffer.CreateHostMemory
                                                            (
                                                                _environment,
                                                                LiteRtElementType.Float32,
                                                                [1, MelSpectrogram.NMels, MelSpectrogram.NFrames],
                                                                (nuint)(logMelSpectrogram.Length * sizeof(float))
                                                            );
        encoderInput.Write(MemoryMarshal.AsBytes<float>(logMelSpectrogram));

        using LiteRtTensorBuffer encoderOutput = LiteRtTensorBuffer.CreateHostMemory
                                                            (
                                                                _environment,
                                                                LiteRtElementType.Float32,
                                                                [1, EncoderFrames, EncoderHiddenSize],
                                                                (nuint)(EncoderFrames * EncoderHiddenSize * sizeof(float))
                                                            );

        _compiledModel.Run(_encodeSignature, [encoderInput], [encoderOutput]);

        using LiteRtTensorBuffer tokenIdsBuffer = LiteRtTensorBuffer.CreateHostMemory
                                                            (
                                                                _environment,
                                                                LiteRtElementType.Int32,
                                                                [1, DecodeWindowLength],
                                                                (nuint)(DecodeWindowLength * sizeof(int))
                                                            );

        using LiteRtTensorBuffer maskBuffer = LiteRtTensorBuffer.CreateHostMemory
                                                            (
                                                                _environment,
                                                                LiteRtElementType.Float32,
                                                                [1, 1, DecodeWindowLength, DecodeWindowLength],
                                                                (nuint)(DecodeWindowLength * DecodeWindowLength * sizeof(float))
                                                            );
        maskBuffer.Write(MemoryMarshal.AsBytes<float>(BuildStaticCausalMask()));

        using LiteRtTensorBuffer logitsBuffer = LiteRtTensorBuffer.CreateHostMemory
                                                            (
                                                                _environment,
                                                                LiteRtElementType.Float32,
                                                                [1, DecodeWindowLength, VocabSize],
                                                                (nuint)(DecodeWindowLength * VocabSize * sizeof(float))
                                                            );

        int[] window = new int[DecodeWindowLength];
        Array.Copy(startTokenIds, window, startTokenIds.Length);
        int length = startTokenIds.Length;

        List<int> generated = new();
        float[] logitsRow = new float[VocabSize];
        byte[] logitsBytes = new byte[DecodeWindowLength * VocabSize * sizeof(float)];

        while (length < DecodeWindowLength)
        {
            tokenIdsBuffer.Write(MemoryMarshal.AsBytes<int>(window));

            _compiledModel.Run(_decodeSignature, [encoderOutput, tokenIdsBuffer, maskBuffer], [logitsBuffer]);

            logitsBuffer.Read(logitsBytes);
            int rowOffset = (length - 1) * VocabSize * sizeof(float);
            Buffer.BlockCopy(logitsBytes, rowOffset, logitsRow, 0, VocabSize * sizeof(float));

            int bestId = ArgMax(logitsRow);
            if (bestId == WhisperTokenizer.EndOfTextTokenId)
            {
                break;
            }

            generated.Add(bestId);
            window[length] = bestId;
            length++;
        }

        return generated;
    }

    private static
        float[]
                                        BuildStaticCausalMask
                                        (
                                        )
    {
        float[] mask = new float[DecodeWindowLength * DecodeWindowLength];
        for (int i = 0; i < DecodeWindowLength; i++)
        {
            for (int j = 0; j < DecodeWindowLength; j++)
            {
                mask[i * DecodeWindowLength + j] = j <= i ? 0f : -1e9f;
            }
        }

        return mask;
    }

    private static
        int
                                        ArgMax
                                        (
                                            float[] values
                                        )
    {
        int best = 0;
        float bestValue = values[0];
        for (int i = 1; i < values.Length; i++)
        {
            if (values[i] > bestValue)
            {
                bestValue = values[i];
                best = i;
            }
        }

        return best;
    }

    public
        void
                                        Dispose
                                        (
                                        )
    {
        _compiledModel.Dispose();
        _model.Dispose();
        _environment.Dispose();
    }
}
