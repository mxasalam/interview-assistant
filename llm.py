import os
from pathlib import Path
from openai import OpenAI

CONTEXT_DIR = Path("context")

class Coach:
    def __init__(self, retriever, model="gpt-5.4-nano"):
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.model = model
        self.retriever = retriever
        self.system_prompt = (CONTEXT_DIR / "system_prompt.md").read_text()
        self.history = []

    def respond(self, question: str):
        chunks = self.retriever.top_k(question, k=4)
        context_block = "\n\n---\n\n".join(chunks)
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "system", "content": f"RETRIEVED CONTEXT:\n{context_block}"},
            *self.history,
            {"role": "user", "content": f"They asked: {question}"},
        ]
        stream = self.client.chat.completions.create(
            model=self.model, messages=messages, stream=True, temperature=0.5
        )
        full = ""
        for chunk in stream:
            delta = chunk.choices[0].delta.content or ""
            full += delta
            yield delta
        self.history.append({"role": "user", "content": question})
        self.history.append({"role": "assistant", "content": full})
        self.history = self.history[-12:]
