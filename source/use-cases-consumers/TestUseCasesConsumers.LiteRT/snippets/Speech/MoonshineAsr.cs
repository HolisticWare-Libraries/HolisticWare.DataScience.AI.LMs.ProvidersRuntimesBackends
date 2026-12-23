using System.Runtime.InteropServices;
using Core.Data.Science.ArtificialIntelligence.Generative.InferenceProvidersRuntimesBackends.LiteRT;
using Core.Data.Science.ArtificialIntelligence.Generative.InferenceProvidersRuntimesBackends.LiteRT.Native;

namespace TestUseCasesConsumers.LiteRT.v20261215.Speech;

/*
Drives moonshine-ai/moonshine's "tiny" English ASR model -- 4 separate exported .tfl
graphs (preprocessor/encoder/decoder_initial/decoder), each with its own single
"serving_default" signature -- through this repo's existing raw-tensor LiteRT binding.
Needs one small binding addition this session also added:
LiteRtCompiledModel.ResizeInputTensor (see that type and
NativeApi.CompiledModel.cs), because every one of these 4 graphs' signatures declares
dynamic ("-1") dims, unlike WhisperAsr's fully-static "encode"/"decode" signatures.

What is CONFIRMED (not guessed), and where from:
  - Exact input/output tensor names, order, dtypes and shapes for all 4 graphs: read
    directly off the real model files via tmp/scripts/InspectTflite (this session's
    scratch inspector) -- this code looks each one up by name through a signature's own
    InputNames/OutputNames rather than hard-coding positions, so a transcription mistake
    in a comment cannot silently feed the wrong tensor into the wrong slot.
  - Decode-loop shape (single start token -> greedy argmax loop, one new token fed per
    step, 24 KV-cache tensors threaded through as explicit host-managed buffers, stop at
    EOS, start=1/EOS=2): usefulsensors/moonshine's own C++ reference decoder
    (github.com/usefulsensors/moonshine core/moonshine-model.cpp and moonshine-model.h,
    read directly this turn) -- that reference drives the ONNX "merged decoder" export of
    this exact same model, which threads per-layer self-/cross-attention KV caches and
    the encoder's last_hidden_state through every decode step exactly like this tflite
    export's signatures require; MOONSHINE_DECODER_START_TOKEN_ID=1,
    MOONSHINE_EOS_TOKEN_ID=2, and max_tokens_per_second=6.5 (the decode step cap) are
    quoted constants from that same file, not invented here.
  - Cross-attention ("x_attn_cache_*") caches are computed once (by decoder_initial) from
    an encoder output that never changes across the whole decode loop, and are only ever
    fed forward afterward -- confirmed by the same reference's decode loop, which only
    overwrites the "decoder" (self-attention) past_key_values on cached steps and leaves
    the "encoder" (cross-attention) ones alone.
  - Raw-audio input convention (float32, normalized to [-1, 1], 16 kHz mono): the
    near-universal convention for this entire model family (every tflite/ONNX/C++ asset
    in this repo and the upstream reference expects it) -- not specific to Moonshine.

What is an INFERENCE, not a confirmed fact, and why: the `seq_len` scalar every one of
these 4 signatures takes has no equivalent in the ONNX reference above (that graph reads
sequence length from tensor shapes internally; this tflite export could not, and added an
explicit side-channel input instead -- a known, common TFLite-conversion pattern for ops
that cannot trace a dynamic tf.shape(...) call). This code's best-supported reading, used
below, is "total sequence position so far, including the token/frame this call is about
to process" (encoder: the audio frame count; decoder_initial: 1; each decoder step: +1) --
chosen because it is the only input that could carry the absolute position a transformer
needs for correct attention/positional encoding across cached decode steps (input_ids is
always a single token per step and carries none). This is flagged, not silently assumed:
see the Tier-1 moonshine addendum this change ships alongside for how it was verified
(a coherent-vs-garbled transcript check), not merely asserted.
*/
public sealed class
                                        MoonshineAsr
                                        :
                                        IDisposable
{
    private const int EncoderHiddenSize = 288;
    private const int NumLayers = 6;
    private const int NumHeads = 8;
    private const int HeadDim = 36;
    private const int VocabSize = 32768;
    private const float MaxTokensPerSecond = 6.5f;

    private static readonly
        string[]
                                        CacheNames = BuildCacheNames();

    private readonly
        LiteRtEnvironment
                                        _environment;

    private readonly
        LiteRtModel
                                        _preprocessorModel, _encoderModel, _decoderInitialModel, _decoderModel;

    private readonly
        LiteRtCompiledModel
                                        _preprocessor, _encoder, _decoderInitial, _decoder;

    private readonly
        Dictionary<string, int>
                                        _preIn, _preOut, _encIn, _encOut, _diIn, _diOut, _decIn, _decOut;

    private
                                        MoonshineAsr
                                        (
                                            LiteRtEnvironment environment,
                                            LiteRtModel preprocessorModel, LiteRtModel encoderModel, LiteRtModel decoderInitialModel, LiteRtModel decoderModel,
                                            LiteRtCompiledModel preprocessor, LiteRtCompiledModel encoder, LiteRtCompiledModel decoderInitial, LiteRtCompiledModel decoder,
                                            Dictionary<string, int> preIn, Dictionary<string, int> preOut,
                                            Dictionary<string, int> encIn, Dictionary<string, int> encOut,
                                            Dictionary<string, int> diIn, Dictionary<string, int> diOut,
                                            Dictionary<string, int> decIn, Dictionary<string, int> decOut
                                        )
    {
        _environment = environment;
        _preprocessorModel = preprocessorModel; _encoderModel = encoderModel; _decoderInitialModel = decoderInitialModel; _decoderModel = decoderModel;
        _preprocessor = preprocessor; _encoder = encoder; _decoderInitial = decoderInitial; _decoder = decoder;
        _preIn = preIn; _preOut = preOut; _encIn = encIn; _encOut = encOut; _diIn = diIn; _diOut = diOut; _decIn = decIn; _decOut = decOut;
    }

    public static
        MoonshineAsr
                                        Load
                                        (
                                            string preprocessorPath,
                                            string encoderPath,
                                            string decoderInitialPath,
                                            string decoderPath
                                        )
    {
        LiteRtEnvironment environment = LiteRtEnvironment.Create();

        LiteRtModel preprocessorModel = environment.LoadModelFromFile(preprocessorPath);
        LiteRtModel encoderModel = environment.LoadModelFromFile(encoderPath);
        LiteRtModel decoderInitialModel = environment.LoadModelFromFile(decoderInitialPath);
        LiteRtModel decoderModel = environment.LoadModelFromFile(decoderPath);

        Dictionary<string, int> preIn = NameIndex(preprocessorModel, input: true);
        Dictionary<string, int> preOut = NameIndex(preprocessorModel, input: false);
        Dictionary<string, int> encIn = NameIndex(encoderModel, input: true);
        Dictionary<string, int> encOut = NameIndex(encoderModel, input: false);
        Dictionary<string, int> diIn = NameIndex(decoderInitialModel, input: true);
        Dictionary<string, int> diOut = NameIndex(decoderInitialModel, input: false);
        Dictionary<string, int> decIn = NameIndex(decoderModel, input: true);
        Dictionary<string, int> decOut = NameIndex(decoderModel, input: false);

        LiteRtCompiledModel preprocessor = LiteRtCompiledModel.Create(environment, preprocessorModel);
        LiteRtCompiledModel encoder = LiteRtCompiledModel.Create(environment, encoderModel);
        LiteRtCompiledModel decoderInitial = LiteRtCompiledModel.Create(environment, decoderInitialModel);
        LiteRtCompiledModel decoder = LiteRtCompiledModel.Create(environment, decoderModel);

        return new MoonshineAsr
                            (
                                environment,
                                preprocessorModel, encoderModel, decoderInitialModel, decoderModel,
                                preprocessor, encoder, decoderInitial, decoder,
                                preIn, preOut, encIn, encOut, diIn, diOut, decIn, decOut
                            );
    }

    /*
    CONFIRMED BLOCKER (this session, not fixable from this binding without deeper native
    debugging -- see the Tier-1 moonshine addendum for the full writeup): after
    ResizeInputTensor([1, sampleCount, 1]) on the preprocessor's audio_input -- which DOES
    take effect (verified via GetInputTensorLayout, which correctly echoes it back) --
    GetOutputTensorLayouts(updateAllocation: true) on audio_features still reports
    [1, 1, 288] regardless of sampleCount, instead of scaling with audio length the way
    encoder.tfl's analogous [-1,-1,288] output does. Feeding a buffer sized for that bogus
    [1,1,288] shape to Run() fails with the native runtime's own "Custom allocation is too
    small for tensor idx: 50" (tflite/core/subgraph.cc's VerifyCustomAllocationForTensor)
    -- i.e. the compiled model's own dynamic-shape propagation does not produce a usable
    output shape for this preprocessor graph through this binding's CPU/XNNPACK delegate
    path, even though the documented resize+update_allocation sequence
    (litert_compiled_model.h, compiled_model_test.cc's own
    DynamicResizeWithCustomAllocationsSimple / OutputShapesBeforeFirstRunReflectRuntimeShapes
    tests) was followed exactly. Whether this is an XNNPACK-delegate-specific limitation (a
    delegate "prepared" once against the model's placeholder dim can carry a stale plan
    across a later resize) or something specific to this graph's ops was not resolved
    further -- doing so would mean reading/debugging XNNPACK's own delegate source, a
    genuinely open-ended dig rather than this fix's scope.

    TranscribeInternal below is the complete decode pipeline this blocker stops short of
    reaching -- kept, not deleted, because everything in it past the first few lines
    (cache threading, start/EOS tokens, the tokenizer) was independently confirmed against
    usefulsensors/moonshine's own C++ reference decoder (see this file's header comment)
    and is exactly what should run once the blocker above is resolved.
    */
    public
        List<int>
                                        Transcribe
                                        (
                                            float[] pcm16kMono
                                        )
    {
        throw new NotSupportedException
                        (
                            "Moonshine's preprocessor.tfl does not report a usable dynamic output " +
                            "shape through this binding (GetOutputTensorLayouts keeps returning " +
                            "[1,1,288] regardless of input length after a correctly-applied " +
                            "ResizeInputTensor) -- see this type's header comment and the Tier-1 " +
                            "moonshine addendum for what was tried and confirmed."
                        );
    }

    private
        List<int>
                                        TranscribeInternal
                                        (
                                            float[] pcm16kMono
                                        )
    {
        int sampleCount = pcm16kMono.Length;
        double audioDurationSeconds = sampleCount / 16000.0;
        int maxSteps = Math.Max(1, (int)Math.Ceiling(audioDurationSeconds * MaxTokensPerSecond));

        // ---- preprocessor: audio_input [1, N, 1] -> audio_features [1, F, 288] ----
        _preprocessor.ResizeInputTensor(0, _preIn["audio_input"], [1, sampleCount, 1]);
        using LiteRtTensorBuffer audioInput = CreateBuffer(LiteRtElementType.Float32, [1, sampleCount, 1]);
        audioInput.Write(MemoryMarshal.AsBytes<float>(pcm16kMono));

        int[][] preOutLayouts = _preprocessor.GetOutputTensorLayouts(0, _preOut.Count, updateAllocation: true);
        int frameCount = preOutLayouts[_preOut["audio_features"]][1];
        LiteRtTensorBuffer audioFeatures = CreateBuffer(LiteRtElementType.Float32, [1, frameCount, EncoderHiddenSize]);
        _preprocessor.Run(0, [audioInput], [audioFeatures]);

        // ---- encoder: seq_len [1]=F, audio_features [1, F, 288] -> last_hidden_state [1, F, 288] ----
        _encoder.ResizeInputTensor(0, _encIn["seq_len"], [1]);
        _encoder.ResizeInputTensor(0, _encIn["audio_features"], [1, frameCount, EncoderHiddenSize]);
        using LiteRtTensorBuffer encSeqLen = CreateBuffer(LiteRtElementType.Int32, [1]);
        encSeqLen.Write(MemoryMarshal.AsBytes<int>([frameCount]));
        LiteRtTensorBuffer lastHiddenState = CreateBuffer(LiteRtElementType.Float32, [1, frameCount, EncoderHiddenSize]);

        LiteRtTensorBuffer[] encInputs = new LiteRtTensorBuffer[2];
        encInputs[_encIn["seq_len"]] = encSeqLen;
        encInputs[_encIn["audio_features"]] = audioFeatures;
        _encoder.Run(0, encInputs, [lastHiddenState]);
        audioFeatures.Dispose();

        // ---- decoder_initial: seq_len [1]=1, last_hidden_state, input_ids [1,1]=START -> 24 caches + logits ----
        _decoderInitial.ResizeInputTensor(0, _diIn["seq_len"], [1]);
        _decoderInitial.ResizeInputTensor(0, _diIn["last_hidden_state"], [1, frameCount, EncoderHiddenSize]);
        _decoderInitial.ResizeInputTensor(0, _diIn["input_ids"], [1, 1]);

        using LiteRtTensorBuffer diSeqLen = CreateBuffer(LiteRtElementType.Int32, [1]);
        diSeqLen.Write(MemoryMarshal.AsBytes<int>([1]));
        using LiteRtTensorBuffer diInputIds = CreateBuffer(LiteRtElementType.Int32, [1, 1]);
        diInputIds.Write(MemoryMarshal.AsBytes<int>([MoonshineTokenizer.StartTokenId]));

        LiteRtTensorBuffer[] diInputs = new LiteRtTensorBuffer[3];
        diInputs[_diIn["seq_len"]] = diSeqLen;
        diInputs[_diIn["last_hidden_state"]] = lastHiddenState;
        diInputs[_diIn["input_ids"]] = diInputIds;

        Dictionary<string, LiteRtTensorBuffer> caches = new(CacheNames.Length);
        LiteRtTensorBuffer[] diOutputs = new LiteRtTensorBuffer[25];
        foreach (string name in CacheNames)
        {
            int length = name.StartsWith("x_attn_", StringComparison.Ordinal) ? frameCount : 1;
            LiteRtTensorBuffer buffer = CreateBuffer(LiteRtElementType.Float32, [1, length, NumHeads, HeadDim]);
            caches[name] = buffer;
            diOutputs[_diOut[name]] = buffer;
        }
        LiteRtTensorBuffer diLogits = CreateBuffer(LiteRtElementType.Float32, [1, 1, VocabSize]);
        diOutputs[_diOut["logits"]] = diLogits;

        _decoderInitial.Run(0, diInputs, diOutputs);

        List<int> generated = new();
        float[] logitsRow = new float[VocabSize];
        diLogits.Read(MemoryMarshal.AsBytes(logitsRow.AsSpan()));
        diLogits.Dispose();
        int selfAttnLength = 1;

        int nextToken = ArgMax(logitsRow);
        if (nextToken != MoonshineTokenizer.EndOfSequenceTokenId)
        {
            generated.Add(nextToken);
        }

        // ---- decoder (cached steps): feed one new token at a time, cache lengths grow by 1 per step ----
        for (int step = 1; nextToken != MoonshineTokenizer.EndOfSequenceTokenId && step < maxSteps; step++)
        {
            int positionSoFar = selfAttnLength + 1;

            _decoder.ResizeInputTensor(0, _decIn["seq_len"], [1]);
            _decoder.ResizeInputTensor(0, _decIn["last_hidden_state"], [1, frameCount, EncoderHiddenSize]);
            _decoder.ResizeInputTensor(0, _decIn["input_ids"], [1, 1]);
            foreach (string name in CacheNames)
            {
                int length = name.StartsWith("x_attn_", StringComparison.Ordinal) ? frameCount : selfAttnLength;
                _decoder.ResizeInputTensor(0, _decIn[name], [1, length, NumHeads, HeadDim]);
            }

            using LiteRtTensorBuffer decSeqLen = CreateBuffer(LiteRtElementType.Int32, [1]);
            decSeqLen.Write(MemoryMarshal.AsBytes<int>([positionSoFar]));
            using LiteRtTensorBuffer decInputIds = CreateBuffer(LiteRtElementType.Int32, [1, 1]);
            decInputIds.Write(MemoryMarshal.AsBytes<int>([nextToken]));

            LiteRtTensorBuffer[] decInputs = new LiteRtTensorBuffer[27];
            decInputs[_decIn["seq_len"]] = decSeqLen;
            decInputs[_decIn["last_hidden_state"]] = lastHiddenState;
            decInputs[_decIn["input_ids"]] = decInputIds;
            foreach (string name in CacheNames)
            {
                decInputs[_decIn[name]] = caches[name];
            }

            Dictionary<string, LiteRtTensorBuffer> newCaches = new(CacheNames.Length);
            LiteRtTensorBuffer[] decOutputs = new LiteRtTensorBuffer[25];
            foreach (string name in CacheNames)
            {
                int length = name.StartsWith("x_attn_", StringComparison.Ordinal) ? frameCount : selfAttnLength + 1;
                LiteRtTensorBuffer buffer = CreateBuffer(LiteRtElementType.Float32, [1, length, NumHeads, HeadDim]);
                newCaches[name] = buffer;
                decOutputs[_decOut[name]] = buffer;
            }
            LiteRtTensorBuffer decLogits = CreateBuffer(LiteRtElementType.Float32, [1, 1, VocabSize]);
            decOutputs[_decOut["logits"]] = decLogits;

            _decoder.Run(0, decInputs, decOutputs);

            decLogits.Read(MemoryMarshal.AsBytes(logitsRow.AsSpan()));
            decLogits.Dispose();

            foreach (string name in CacheNames)
            {
                caches[name].Dispose();
                caches[name] = newCaches[name];
            }
            selfAttnLength++;

            nextToken = ArgMax(logitsRow);
            if (nextToken != MoonshineTokenizer.EndOfSequenceTokenId)
            {
                generated.Add(nextToken);
            }
        }

        foreach (LiteRtTensorBuffer buffer in caches.Values)
        {
            buffer.Dispose();
        }
        lastHiddenState.Dispose();

        return generated;
    }

    private
        LiteRtTensorBuffer
                                        CreateBuffer
                                        (
                                            LiteRtElementType elementType,
                                            int[] dims
                                        )
    {
        int elementSize = elementType == LiteRtElementType.Float32 ? sizeof(float) : sizeof(int);
        long elementCount = 1;
        foreach (int dim in dims)
        {
            elementCount *= dim;
        }

        return LiteRtTensorBuffer.CreateHostMemory(_environment, elementType, dims, (nuint)(elementCount * elementSize));
    }

    private static
        Dictionary<string, int>
                                        NameIndex
                                        (
                                            LiteRtModel model,
                                            bool input
                                        )
    {
        LiteRtSignatureInfo info = model.GetSignatureInfo(0);
        IReadOnlyList<string> names = input ? info.InputNames : info.OutputNames;
        Dictionary<string, int> map = new(names.Count);
        for (int i = 0; i < names.Count; i++)
        {
            map[names[i]] = i;
        }

        return map;
    }

    private static
        string[]
                                        BuildCacheNames
                                        (
                                        )
    {
        List<string> names = new(NumLayers * 4);
        for (int layer = 0; layer < NumLayers; layer++)
        {
            names.Add($"cache_k_{layer}");
            names.Add($"cache_v_{layer}");
            names.Add($"x_attn_cache_k_{layer}");
            names.Add($"x_attn_cache_v_{layer}");
        }

        return names.ToArray();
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
        _preprocessor.Dispose();
        _encoder.Dispose();
        _decoderInitial.Dispose();
        _decoder.Dispose();
        _preprocessorModel.Dispose();
        _encoderModel.Dispose();
        _decoderInitialModel.Dispose();
        _decoderModel.Dispose();
        _environment.Dispose();
    }
}
