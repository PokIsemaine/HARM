from pathlib import Path
from gensim.models import Word2Vec
from loguru import logger
import numpy as np
from typing import Optional, Self
from concurrent.futures import ThreadPoolExecutor

from predict_model.word2vec.tokenizer import OperatorTokenizer


class Word2VecModule:
    VEC_SIZE = 10  # Default Word2Vec vector dimension

    def __init__(self, model_path: Optional[Path] = None, tokenizer_path: Optional[Path] = None):
        self.tokenizer = OperatorTokenizer(tokenizer_path) if tokenizer_path else None
        self.model = Word2Vec.load(model_path.as_posix()) if model_path else None

    def train_word2vec(self, dataset_file_path: Path, vector_size=VEC_SIZE, window=5, workers=4, sg=1) -> Self:
        sentences = dataset_file_path.read_text().splitlines()
        tokenized_sentences = self.tokenizer.tokenize(sentences) if self.tokenizer else sentences
        self.model = Word2Vec(
            sentences=tokenized_sentences,
            vector_size=vector_size,
            window=window,
            min_count=1,
            workers=workers,
            sg=sg,
        )
        logger.info(f"Word2Vec model trained, vocabulary size: {len(self.model.wv)}")
        return self

    def save_word2vec(self, path: Path):
        if not self.model:
            logger.error("Word2Vec model not initialized or trained, cannot save")
            return
        self.model.save(path.as_posix())
        logger.info(f"Word2Vec model saved to {path}")

    def _tokens_to_vector(self, tokens: list[str]) -> np.ndarray:
        if not self.model or not self.tokenizer:
            raise ValueError("Model or tokenizer is not initialized.")
        vecs = [
            self.model.wv[token] if token in self.model.wv else np.zeros(self.model.vector_size) for token in tokens
        ]
        return np.mean(vecs, axis=0) if vecs else np.zeros(self.model.vector_size)

    def get_vector(self, expression: str) -> np.ndarray:
        if not self.tokenizer:
            raise ValueError("tokenizer is not initialized.")
        tokens = self.tokenizer.encode(expression)
        return self._tokens_to_vector(tokens)

    def get_batch_vectors(self, batch_exprs: list[str], max_workers: int = 4) -> np.ndarray:
        if not self.tokenizer:
            raise ValueError("tokenizer is not initialized.")
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(self._tokens_to_vector, self.tokenizer.tokenize([expr])) for expr in batch_exprs]
            return np.array([future.result() for future in futures])
