"""Class path retained for the serialized Davis vocabularies."""

import pickle


class WordVocab:
    @staticmethod
    def load_vocab(vocab_path):
        with open(vocab_path, "rb") as handle:
            return pickle.load(handle)
