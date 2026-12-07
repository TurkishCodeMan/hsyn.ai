"""Byte-level BPE tokenizer: eğitim, yükleme, sıkıştırma oranı."""
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

EOT = "<|endoftext|>"


def train_tokenizer(texts, vocab_size=8192):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=[EOT],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(texts, trainer=trainer)
    return tok


def load_tokenizer(path):
    return Tokenizer.from_file(path)


def compression_ratio(tok, texts):
    """Ortalama bayt / token (CS336 Ödev 1). Yüksek = daha iyi sıkıştırma, daha kısa diziler."""
    n_bytes = sum(len(t.encode("utf-8")) for t in texts)
    n_tok = sum(len(e.ids) for e in tok.encode_batch(texts))
    return n_bytes / max(n_tok, 1), n_bytes, n_tok
