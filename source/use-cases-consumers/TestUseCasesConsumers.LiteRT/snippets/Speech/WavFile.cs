namespace TestUseCasesConsumers.LiteRT.v20261215.Speech;

/*
Minimal PCM WAV reader -- just enough to load the 16 kHz mono 16-bit fixtures this
Tier-1 ASR path uses (see docs/prompts/p20261212-1658-sample-smoke-test-tts-demo/...
tts-stt-asr-runtime-support-report.md). Deliberately does not resample or
upmix/downmix -- Whisper's own preprocessing expects 16 kHz mono, and silently
resampling a caller-supplied file would hide a real mismatch rather than report it.
*/
public static class
                                        WavFile
{
    public static
        float[]
                                        ReadMono16kPcm16
                                        (
                                            string path
                                        )
    {
        byte[] bytes = File.ReadAllBytes(path);
        using MemoryStream stream = new(bytes);
        using BinaryReader reader = new(stream);

        string riff = new(reader.ReadChars(4));
        if (riff != "RIFF")
        {
            throw new InvalidDataException($"'{path}' is not a RIFF/WAV file (missing 'RIFF' tag).");
        }

        reader.ReadUInt32(); // chunk size, unused
        string wave = new(reader.ReadChars(4));
        if (wave != "WAVE")
        {
            throw new InvalidDataException($"'{path}' is not a WAVE file (missing 'WAVE' tag).");
        }

        ushort channels = 0;
        uint sampleRate = 0;
        ushort bitsPerSample = 0;
        byte[]? dataBytes = null;

        while (stream.Position + 8 <= stream.Length)
        {
            string chunkId = new(reader.ReadChars(4));
            uint chunkSize = reader.ReadUInt32();
            long chunkStart = stream.Position;

            if (chunkId == "fmt ")
            {
                ushort audioFormat = reader.ReadUInt16();
                channels = reader.ReadUInt16();
                sampleRate = reader.ReadUInt32();
                reader.ReadUInt32(); // byte rate
                reader.ReadUInt16(); // block align
                bitsPerSample = reader.ReadUInt16();
                if (audioFormat != 1)
                {
                    throw new InvalidDataException($"'{path}' uses WAV format tag {audioFormat}; only PCM (1) is supported by this reader.");
                }
            }
            else if (chunkId == "data")
            {
                dataBytes = reader.ReadBytes(checked((int)chunkSize));
                if (dataBytes.Length != chunkSize)
                {
                    throw new InvalidDataException($"'{path}' is truncated: its 'data' chunk declares {chunkSize} bytes but only {dataBytes.Length} were present.");
                }
            }

            // Chunks are padded to an even byte count.
            long consumed = stream.Position - chunkStart;
            if (consumed > chunkSize)
            {
                throw new InvalidDataException($"'{path}' has a corrupt '{chunkId}' chunk: it declares a {chunkSize}-byte size, too small for the fields this reader already consumed ({consumed} bytes).");
            }

            long padding = chunkSize - consumed + (chunkSize % 2);
            if (padding > 0)
            {
                stream.Seek(padding, SeekOrigin.Current);
            }
        }

        if (dataBytes is null)
        {
            throw new InvalidDataException($"'{path}' has no 'data' chunk.");
        }

        if (channels != 1 || sampleRate != 16000 || bitsPerSample != 16)
        {
            throw new InvalidDataException
                            (
                                $"'{path}' is {channels}ch/{sampleRate}Hz/{bitsPerSample}-bit; this Tier-1 " +
                                "Whisper path requires 16 kHz mono 16-bit PCM exactly (no resampler is " +
                                "implemented -- see the SpeechRecognition snippet's own header comment)."
                            );
        }

        int sampleCount = dataBytes.Length / 2;
        float[] samples = new float[sampleCount];
        for (int i = 0; i < sampleCount; i++)
        {
            short s = BitConverter.ToInt16(dataBytes, i * 2);
            samples[i] = s / 32768f;
        }

        return samples;
    }
}
