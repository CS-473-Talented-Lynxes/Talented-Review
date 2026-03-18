__all__ = ["SemanticItemSearcher"]


def __getattr__(name):
    if name == "SemanticItemSearcher":
        from src.semantic.search import SemanticItemSearcher
        return SemanticItemSearcher
    raise AttributeError(f"module 'src.semantic' has no attribute {name!r}")
