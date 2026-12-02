"""Unified fit/get_embeddings model factories for random-walk embeddings."""
from __future__ import annotations

import os

from .models.deepwalk import DeepWalk
from .models.node2vec import Node2Vec


DEFAULTS = {
    "embed_size": 128,
    "walk_length": 40,
    "num_walks": 80,
    "window_size": 10,
    "epochs": 5,
    "walk_workers": 2,
    "word2vec_workers": min(8, max(2, (os.cpu_count() or 1) // 2)),
}


class _WalkEmbedding:
    model_class = None

    def __init__(self, **config):
        self.config = dict(DEFAULTS)
        self.config.update(config)
        self.embeddings = {}
        self.model = None

    def fit(self, graph):
        args = {
            "walk_length": self.config["walk_length"],
            "num_walks": self.config["num_walks"],
            "workers": self.config["walk_workers"],
            "seed": self.config.get("seed"),
        }
        if self.model_class is Node2Vec:
            args.update(p=self.config.get("p", 1.0), q=self.config.get("q", 1.0),
                        use_rejection_sampling=self.config.get("use_rejection_sampling", False))
        self.model = self.model_class(graph, **args)
        self.model.train(embed_size=self.config["embed_size"],
                         window_size=self.config["window_size"],
                         workers=self.config["word2vec_workers"],
                         iter=self.config["epochs"],
                         seed=self.config.get("seed"))
        self.embeddings = self.model.get_embeddings()
        return self

    def get_embeddings(self):
        return self.embeddings


class _DeepWalkEmbedding(_WalkEmbedding):
    model_class = DeepWalk


class _Node2VecEmbedding(_WalkEmbedding):
    model_class = Node2Vec


MODELS = {
    "deepwalk": lambda **config: _DeepWalkEmbedding(**config),
    "node2vec": lambda **config: _Node2VecEmbedding(**config),
}
