"""Byte-level BPE for prose and formulas."""

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIALS = ["<pad>", "<bos>", "<eos>"]
MIN_VOCAB = 256 + len(SPECIALS)

class GenesisTokenizer:
    pad_id, bos_id, eos_id = range(3)

    def __init__(self, backend):
        if [backend.token_to_id(s) for s in SPECIALS] != [0, 1, 2]:
            raise ValueError("Unexpected special token IDs.")
        # Literal strings like "<eos>" in a book must remain ordinary text.
        backend.encode_special_tokens = True
        self.backend = backend

    @classmethod
    def train(cls, texts, vocab_size=4096):
        if vocab_size < MIN_VOCAB:
            raise ValueError(f"Byte-level BPE needs at least {MIN_VOCAB} tokens.")
        backend = Tokenizer(models.BPE())
        backend.pre_tokenizer = pre_tokenizers.Sequence(
            [
                pre_tokenizers.Digits(individual_digits=True),
                pre_tokenizers.ByteLevel(add_prefix_space=False),
            ]
        )
        backend.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=2,
            special_tokens=SPECIALS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        backend.train_from_iterator(texts, trainer)
        return cls(backend)

    @property
    def vocab_size(self):
        return self.backend.get_vocab_size()

    def encode(self, text, *, bos=False, eos=False):
        ids = self.backend.encode(text).ids
        if bos:
            ids.insert(0, self.bos_id)
        if eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids):
        return self.backend.decode(list(ids), skip_special_tokens=True)

    def save(self, path):
        self.backend.save(str(path))

    @classmethod
    def load(cls, path):
        return cls(Tokenizer.from_file(str(path)))
