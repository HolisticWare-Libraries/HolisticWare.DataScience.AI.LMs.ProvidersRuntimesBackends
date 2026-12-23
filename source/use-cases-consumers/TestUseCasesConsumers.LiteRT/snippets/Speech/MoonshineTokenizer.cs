using System.Text;
using System.Text.Json;

namespace TestUseCasesConsumers.LiteRT.v20261215.Speech;

/*
Decode-only tokenizer for moonshine-ai/moonshine's "tiny" English ASR model. This is a
standard SentencePiece-with-byte-fallback vocabulary (the same family Llama/Mistral use),
NOT Whisper's GPT-2 byte-level BPE -- confirmed directly against this exact model's own
checked-in assets and reference decode loop, not guessed:
  - ctranslate2/tiny/vocabulary.json is a flat JSON array of 32768 piece strings indexed by
    id. Inspected directly: id 0 = "<unk>", id 1 = "<s>", id 2 = "</s>", ids 3..258 = literal
    "0x00".."0xFF" byte-fallback pieces, ids 300..~32000 = ordinary SentencePiece word
    pieces (space marker U+2581 '▁'), ids 32000..32767 = "<<ST_n>>" reserved/multilingual
    placeholder tokens that this English-only tiny model should never emit.
  - usefulsensors/moonshine's own C++ reference decoder (core/moonshine-model.cpp, read
    directly from the upstream GitHub repo this turn) defines
    MOONSHINE_DECODER_START_TOKEN_ID=1 and MOONSHINE_EOS_TOKEN_ID=2, and stops its decode
    loop exactly at the EOS id -- matching the vocabulary's own "<s>"/"</s>" ids 1/2.
See MoonshineAsr.cs for where these two ids feed the decode loop itself.
*/
public sealed class
                                        MoonshineTokenizer
{
    public const int StartTokenId = 1;
    public const int EndOfSequenceTokenId = 2;
    private const int ReservedTokenIdStart = 32000;

    private readonly
        string[]
                                        _idToPiece;

    private
                                        MoonshineTokenizer
                                        (
                                            string[] idToPiece
                                        )
    {
        _idToPiece = idToPiece;
    }

    public static
        MoonshineTokenizer
                                        Load
                                        (
                                            string vocabularyJsonPath
                                        )
    {
        using FileStream stream = File.OpenRead(vocabularyJsonPath);
        string[]? idToPiece = JsonSerializer.Deserialize<string[]>(stream);
        if (idToPiece is null || idToPiece.Length == 0)
        {
            throw new InvalidDataException($"'{vocabularyJsonPath}' did not parse as a non-empty JSON array of piece strings.");
        }

        return new MoonshineTokenizer(idToPiece);
    }

    public
        string
                                        Decode
                                        (
                                            IReadOnlyList<int> tokenIds
                                        )
    {
        StringBuilder text = new();
        List<byte> pendingBytes = new();

        void FlushPendingBytes()
        {
            if (pendingBytes.Count > 0)
            {
                text.Append(Encoding.UTF8.GetString(pendingBytes.ToArray()));
                pendingBytes.Clear();
            }
        }

        foreach (int id in tokenIds)
        {
            if (id == StartTokenId || id == EndOfSequenceTokenId || id >= ReservedTokenIdStart || id < 0 || id >= _idToPiece.Length)
            {
                continue;
            }

            string piece = _idToPiece[id];
            if (piece.Length == 4 && piece.StartsWith("0x", StringComparison.Ordinal)
                && byte.TryParse(piece.AsSpan(2), System.Globalization.NumberStyles.HexNumber, null, out byte literalByte))
            {
                // Byte-fallback piece: a raw byte that didn't form a whole UTF-8 character on
                // its own -- buffered until a non-byte-fallback piece (or the end of the
                // sequence) completes the UTF-8 sequence, same reasoning as
                // WhisperTokenizer.Decode's byte accumulation.
                pendingBytes.Add(literalByte);
                continue;
            }

            FlushPendingBytes();
            text.Append(piece.Replace('\u2581', ' '));
        }

        FlushPendingBytes();

        string result = text.ToString();
        return result.StartsWith(' ') ? result[1..] : result;
    }
}
