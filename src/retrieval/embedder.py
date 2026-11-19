
"""
Text embedding module.

Converts text into numerical vectors using Sentence Transformers.
"""

from sentence_transformers import SentenceTransformer


class TextEmbedder:
    """Generate embeddings for text using a Sentence Transformer model."""

    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def generate_embeddings(self, texts):
        """
        Convert a list of text strings into numerical embeddings.

        Returns a NumPy array containing one embedding per input text.
        """

        if not texts:
            raise ValueError("At least one text is required.")

        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("All inputs must be non-empty strings.")

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=True
        )

        return embeddings

    def get_embedding_dimension(self):
        """Return the number of dimensions in each embedding vector."""

        return self.model.get_embedding_dimension()
