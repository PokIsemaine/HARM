from pathlib import Path
from typing import Optional, Self
from loguru import logger
from tokenizers import Tokenizer, normalizers
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer


class OperatorTokenizer:
    def __init__(self, tokenizer_path: Optional[Path] = None):
        self.tokenizer = None
        if tokenizer_path:
            self.tokenizer = Tokenizer.from_file(tokenizer_path.as_posix())

    def train_tokenizer(self, files, vocab_size=30000) -> Self:
        self.tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
        self.tokenizer.normalizer = normalizers.Sequence([normalizers.NFKC()])
        trainer = BpeTrainer(
            vocab_size=vocab_size, min_frequency=1, special_tokens=["[UNK]", "[PAD]", "[CLS]", "[SEP]", "[MASK]"]
        )
        self.tokenizer.train(files, trainer)
        logger.info(f"Tokenizer trained, vocabulary size: {vocab_size}")
        return self

    def save_tokenizer(self, path):
        if not self.tokenizer:
            logger.error("Tokenizer not initialized or trained, cannot save")
            return
        self.tokenizer.save(path)
        logger.info(f"Tokenizer saved to: {path}")

    def tokenize(self, expressions: list[str]):
        if not self.tokenizer:
            raise ValueError("Tokenizer not initialized")
        return [self.tokenizer.encode(expr).tokens for expr in expressions]

    def encode(self, expression):
        if not self.tokenizer:
            raise ValueError("Tokenizer not initialized")
        return self.tokenizer.encode(expression).tokens
