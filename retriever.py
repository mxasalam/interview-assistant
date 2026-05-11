import os
import re
import numpy as np
from pathlib import Path
from openai import OpenAI

CONTEXT_DIR = Path("context")

class ContextRetriever:
    """Embed your prep once at startup, retrieve top-k chunks per query.

    The Q&A library is chunked by Q/A pairs so each chunk contains the full
    question + its complete answer (including follow-ups). Other markdown
    files fall back to paragraph-based chunking.
    """

    def __init__(self, embed_model="text-embedding-3-small", chunk_size=400):
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.embed_model = embed_model
        self.chunks: list[str] = []
        self.embeddings: np.ndarray = np.zeros((0, 1536))
        self._build_index(chunk_size)

    def _chunk_qa_library(self, text: str) -> list[str]:
        """Split Q&A library into chunks where each chunk is one Q + its full
        answer block (including continuation A: lines and follow-ups)."""
        lines = text.split("\n")
        chunks = []
        current_chunk_lines = []

        for line in lines:
            # New question starts a new chunk
            if line.startswith("Q:"):
                if current_chunk_lines:
                    block = "\n".join(current_chunk_lines).strip()
                    if block:
                        chunks.append(block)
                current_chunk_lines = [line]
            # Heading lines: flush current chunk, add heading as context prefix
            elif line.startswith("#"):
                if current_chunk_lines:
                    block = "\n".join(current_chunk_lines).strip()
                    if block:
                        chunks.append(block)
                    current_chunk_lines = []
                # Don't create a standalone chunk for headings, they'll prefix next Q
                current_chunk_lines = [line]
            else:
                current_chunk_lines.append(line)

        # Flush last chunk
        if current_chunk_lines:
            block = "\n".join(current_chunk_lines).strip()
            if block:
                chunks.append(block)

        return [c for c in chunks if len(c) > 20]

    def _chunk_markdown(self, text: str, size: int) -> list[str]:
        """Paragraph-based chunking for non-QA files."""
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        chunks, current = [], ""
        for p in paragraphs:
            if len(current) + len(p) + 2 <= size:
                current = (current + "\n\n" + p).strip()
            else:
                if current:
                    chunks.append(current)
                current = p
        if current:
            chunks.append(current)
        return chunks

    def _build_index(self, chunk_size: int):
        all_chunks = []

        # Q&A library gets special chunking by Q/A pairs
        qa_path = CONTEXT_DIR / "qa_library.md"
        if qa_path.exists():
            all_chunks.extend(self._chunk_qa_library(qa_path.read_text()))

        # Other context files use paragraph chunking
        for fname in ["facts.md", "current_meeting.md"]:
            p = CONTEXT_DIR / fname
            if p.exists():
                all_chunks.extend(self._chunk_markdown(p.read_text(), chunk_size))

        if not all_chunks:
            return
        resp = self.client.embeddings.create(model=self.embed_model, input=all_chunks)
        self.chunks = all_chunks
        self.embeddings = np.array([d.embedding for d in resp.data])

    def top_k(self, query: str, k: int = 4) -> list[str]:
        if not self.chunks:
            return []
        q = self.client.embeddings.create(
            model=self.embed_model, input=[query]
        ).data[0].embedding
        q = np.array(q)
        sims = self.embeddings @ q / (
            np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(q) + 1e-9
        )
        top_idx = np.argsort(sims)[::-1][:k]
        return [self.chunks[i] for i in top_idx]
