"""Data package."""
from assistant.data.loader import DataStore, StudentNotFoundError, data_store

__all__ = ["DataStore", "StudentNotFoundError", "data_store"]
