"""Check SentencePiece IDs and special tokens in native COMET vocab artifacts."""

import json
from pathlib import Path
import shutil

from sentencepiece import SentencePieceProcessor

from eole.bin.convert.convert_COMET import _build_vocab


def test_comet_vocab_preserves_sentencepiece_ids_and_special_tokens(tmp_path):
    source = tmp_path / "encoder"
    source.mkdir()
    sentencepiece = source / "sentencepiece.bpe.model"
    shutil.copyfile(Path(__file__).parent / "data/sample.sp.model", sentencepiece)
    processor = SentencePieceProcessor(model_file=str(sentencepiece))
    special_tokens = {
        "bos_token": processor.id_to_piece(processor.bos_id()),
        "eos_token": processor.id_to_piece(processor.eos_id()),
        "unk_token": processor.id_to_piece(processor.unk_id()),
    }
    (source / "special_tokens_map.json").write_text(json.dumps(special_tokens), encoding="utf-8")
    output = tmp_path / "converted"
    output.mkdir()

    _build_vocab(source, output, token=None)

    tokens = [processor.id_to_piece(i) for i in range(processor.vocab_size())]
    vocab = json.loads((output / "vocab.json").read_text(encoding="utf-8"))
    assert vocab["src"] == vocab["tgt"] == tokens
    assert vocab["specials"] == special_tokens
    assert (output / "vocab.txt").read_text(encoding="utf-8").splitlines() == tokens


def test_checkpoint_vocab_io_preserves_newline_tokens_and_legacy_imports(tmp_path):
    import pyonmttok

    from eole.bin.convert import convert_HF
    from eole.constants import DefaultTokens
    from eole.inputters import inputter, vocab_io

    assert inputter.vocabs_to_dict is vocab_io.vocabs_to_dict
    assert inputter.dict_to_vocabs is vocab_io.dict_to_vocabs
    assert convert_HF.get_sentencepiece_vocab is vocab_io.get_sentencepiece_vocab
    assert convert_HF.save_vocab is vocab_io.save_vocab

    tokens = ["<unk>", "é", "line\nbreak"]
    vocab = pyonmttok.build_vocab_from_tokens(tokens)
    vocab_io.save_vocab({"specials": {"unk_token": "<unk>"}}, vocab, tmp_path)

    expected = {
        "src": tokens,
        "tgt": tokens,
        "decoder_start_token": DefaultTokens.BOS,
        "specials": {"unk_token": "<unk>"},
    }
    assert (tmp_path / "vocab.json").read_bytes() == json.dumps(expected, indent=2, ensure_ascii=False).encode("utf-8")
    assert (tmp_path / "vocab.txt").read_bytes() == f"<unk>\né\nline{DefaultTokens.SEP}break\n".encode("utf-8")
    restored = vocab_io.dict_to_vocabs(expected)
    assert restored["src"].ids_to_tokens == tokens
    assert restored["tgt"] is restored["src"]
