using System.Text.Json;

namespace TestUseCasesConsumers.LiteRT.v20261215.Speech;

/*
Decode-only reader for the standard Whisper multilingual BPE vocabulary, fetched
via `dotnet run scripts/download-models.cs -- --model whisper-tiny-tokenizer` into
externals/models/tflite/openai__whisper-tiny/ (see that catalog entry's own note
for why this lives in a different repo folder than the .tflite model itself, and
the Tier-1 report's References section for where the 51,865-id layout was
confirmed). Only decoding is implemented -- this pipeline never needs to
*tokenize* arbitrary text, only to turn generated ids back into a transcript.

vocab.json ids 0..50256 are GPT-2 byte-level BPE pieces; id 50257 is the literal
string "<|endoftext|>". added_tokens.json ids 50258..51864 are control tokens
(language/task/notimestamps/timestamps) that never belong in the transcript text.
*/
public sealed class
                                        WhisperTokenizer
{
    public const int EndOfTextTokenId = 50257;
    public const int StartOfTranscriptTokenId = 50258;
    public const int EnglishLanguageTokenId = 50259;
    public const int TranscribeTaskTokenId = 50359;
    public const int NoTimestampsTokenId = 50363;

    private readonly
        Dictionary<int, string>
                                        _vocabById;

    private readonly
        Dictionary<char, byte>
                                        _unicodeToByte;

    private
                                        WhisperTokenizer
                                        (
                                            Dictionary<int, string> vocabById
                                        )
    {
        _vocabById = vocabById;
        _unicodeToByte = BuildUnicodeToByteMap();
    }

    public static
        WhisperTokenizer
                                        Load
                                        (
                                            string vocabJsonPath
                                        )
    {
        using FileStream stream = File.OpenRead(vocabJsonPath);
        Dictionary<string, int>? pieceToId = JsonSerializer.Deserialize<Dictionary<string, int>>(stream);
        if (pieceToId is null)
        {
            throw new InvalidDataException($"'{vocabJsonPath}' did not parse as a {{piece: id}} JSON object.");
        }

        Dictionary<int, string> vocabById = new(pieceToId.Count);
        foreach ((string piece, int id) in pieceToId)
        {
            vocabById[id] = piece;
        }

        return new WhisperTokenizer(vocabById);
    }

    // Decodes a sequence of generated token ids into text. Ids >= EndOfTextTokenId
    // (the literal "<|endoftext|>" entry and every added/control token above it)
    // are skipped rather than rendered -- none of them are transcript content.
    public
        string
                                        Decode
                                        (
                                            IReadOnlyList<int> tokenIds
                                        )
    {
        List<byte> bytes = new();
        foreach (int id in tokenIds)
        {
            if (id >= EndOfTextTokenId)
            {
                continue;
            }

            if (!_vocabById.TryGetValue(id, out string? piece))
            {
                continue;
            }

            foreach (char c in piece)
            {
                if (_unicodeToByte.TryGetValue(c, out byte b))
                {
                    bytes.Add(b);
                }
            }
        }

        return System.Text.Encoding.UTF8.GetString(bytes.ToArray());
    }

    // Inverse of GPT-2's own bytes_to_unicode() (OpenAI's original gpt-2 repo,
    // also what Hugging Face's ByteLevel BPE pre-tokenizer implements): maps the
    // printable-looking characters stored in vocab.json back to the raw byte
    // values they stand in for. Generated from the same algorithm as the
    // original, not a hand-copied table.
    private static
        Dictionary<char, byte>
                                        BuildUnicodeToByteMap
                                        (
                                        )
    {
        List<int> byteValues = new();
        for (int b = '!'; b <= '~'; b++)
        {
            byteValues.Add(b);
        }

        for (int b = 0xA1; b <= 0xAC; b++)
        {
            byteValues.Add(b);
        }

        for (int b = 0xAE; b <= 0xFF; b++)
        {
            byteValues.Add(b);
        }

        List<int> codepoints = new(byteValues);
        int extra = 0;
        for (int b = 0; b < 256; b++)
        {
            if (!byteValues.Contains(b))
            {
                byteValues.Add(b);
                codepoints.Add(256 + extra);
                extra++;
            }
        }

        Dictionary<char, byte> map = new(byteValues.Count);
        for (int i = 0; i < byteValues.Count; i++)
        {
            map[(char)codepoints[i]] = (byte)byteValues[i];
        }

        return map;
    }
}
