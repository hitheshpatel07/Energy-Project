# src/chat_agent.py
"""
Gemini RAG client (TF-IDF retrieval) extended to accept extra computed context
and optional image metadata so the model can generate a ChatGPT-style answer.

- answer(query, top_k, response_style, extra_context, image_info)
  - extra_context: optional string with computed facts (e.g., "Top growth: India +34% from 2010-2020")
  - image_info: optional list of dicts: [{"path":"/tmp/plot.png","caption":"India energy trend 2010-2024"}]
The prompt includes retrieved snippets, extra_context, and notes about attached images.
"""

import os
from typing import List, Tuple, Optional, Dict
import numpy as np

try:
    from google import genai
    _HAS_GENAI = True
except Exception:
    genai = None
    _HAS_GENAI = False

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import textwrap

class GeminiRAGClient:
    def __init__(self, model: str = "gemini-2.0-flash"):
        self.vectorizer = TfidfVectorizer(max_features=2000, stop_words="english")
        self.tfidf_matrix = None
        self.docs: List[str] = []

        self.model = model
        self.use_genai = _HAS_GENAI and (os.getenv("GOOGLE_API_KEY") is not None)
        self.client = None
        if self.use_genai:
            try:
                self.client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
            except Exception:
                self.client = None
                self.use_genai = False

    def build_index(self, docs: List[str]):
        self.docs = docs
        if len(docs) == 0:
            self.tfidf_matrix = None
            return
        self.tfidf_matrix = self.vectorizer.fit_transform(docs).astype("float32")

    def retrieve(self, query: str, top_k: int = 5) -> List[Tuple[str, float]]:
        if not self.docs or self.tfidf_matrix is None:
            return []
        qv = self.vectorizer.transform([query]).astype("float32")
        sims = cosine_similarity(self.tfidf_matrix, qv).reshape(-1)
        idx = np.argsort(sims)[::-1][:top_k]
        results = [(self.docs[i], float(sims[i])) for i in idx if i < len(self.docs)]
        return results

    def _build_prompt(self,
                      query: str,
                      retrieved: List[Tuple[str, float]],
                      response_style: str = "paragraph",
                      extra_context: Optional[str] = None,
                      image_info: Optional[List[Dict[str, str]]] = None,
                      max_chars: int = 3000) -> str:
        """
        Build a strong prompt that supplies:
         - system instruction
         - retrieved snippets
         - explicit computed facts (extra_context)
         - descriptions of attached images (image_info)
         - user question
         - formatting instruction (response_style)
        """
        style_instructions = {
            "paragraph": "Answer in 1-3 concise paragraphs.",
            "bullets": "Answer using 4-8 short bullet points (start each with a hyphen).",
            "numbered": "Answer using a numbered list (1., 2., ...).",
            "summary": "Provide a 2-4 sentence summary with a clear key takeaway."
        }
        style_text = style_instructions.get(response_style, style_instructions["paragraph"])

        header = (
            "You are a helpful data analyst. Use ONLY the provided information (snippets + computed facts + attached image captions) to answer. "
            "If something is not available, say you don't know.\n\n"
        )

        # snippets
        parts = []
        total = 0
        for i, (doc, score) in enumerate(retrieved, start=1):
            snippet = f"SNIPPET {i} (score={score:.4f}):\n{doc}\n\n"
            if total + len(snippet) > max_chars:
                break
            parts.append(snippet)
            total += len(snippet)
        snippets_text = "\n".join(parts) if parts else "No retrieved snippets."

        # extra computed context
        extra_text = f"\n\nCOMPUTED FACTS:\n{extra_context}\n" if extra_context else ""

        # images info
        images_text = ""
        if image_info:
            images_text = "\n\nATTACHED IMAGES:\n"
            for i, info in enumerate(image_info, start=1):
                # include caption and path hint (model won't access the image; give caption and mention it's attached)
                images_text += f"- IMAGE {i}: caption: {info.get('caption','')}. filename: {info.get('path','')}\n"
            images_text += "\n"

        prompt = (
            f"{header}"
            f"RETRIEVED SNIPPETS:\n{snippets_text}\n"
            f"{extra_text}"
            f"{images_text}"
            f"QUESTION: {query}\n\n"
            f"{style_text}\n\n"
            "Cite which snippet(s) or computed facts you used (e.g., 'snippet 1', 'computed fact 2').\n"
        )
        return prompt

    def _format_fallback(self, retrieved: List[Tuple[str, float]], extra_context: Optional[str], response_style: str = "paragraph") -> str:
        # Format a friendly fallback answer using computed facts if present
        out = ""
        if extra_context:
            out += "COMPUTED FACTS:\n" + extra_context + "\n\n"
        out += "Retrieved snippets summary:\n"
        for i, (doc, score) in enumerate(retrieved, start=1):
            t = doc.strip().split("\n")[0]
            out += f"- Snippet {i} (score={score:.4f}): {t}\n"
        # Format according to style (simple)
        if response_style in ("bullets", "numbered"):
            return out
        else:
            return out

    def answer(self,
               query: str,
               top_k: int = 5,
               response_style: str = "paragraph",
               extra_context: Optional[str] = None,
               image_info: Optional[List[Dict[str, str]]] = None,
               max_output_chars: int = 1500,
               temperature: float = 0.0) -> dict:
        """
        Retrieve + (optionally) generate an answer using Gemini with extra computed context and images.
        Returns dict with answer, retrieved, raw.
        """
        retrieved = self.retrieve(query, top_k=top_k)
        if len(retrieved) == 0 and not extra_context:
            return {"answer": "No documents indexed or no retrieval results and no computed facts.", "retrieved": [], "raw": None}

        # Build prompt including computed facts and image captions
        prompt = self._build_prompt(query, retrieved, response_style=response_style, extra_context=extra_context, image_info=image_info)

        # If Gemini available, call it
        if self.use_genai and self.client is not None:
            try:
                resp = self.client.models.generate_content(model=self.model, contents=prompt)
                answer_text = getattr(resp, "text", None) or (resp.get("text") if isinstance(resp, dict) else None)
                if answer_text is None:
                    if isinstance(resp, dict) and resp.get("candidates"):
                        answer_text = resp["candidates"][0].get("content", "")
                    else:
                        answer_text = str(resp)
                if max_output_chars and len(answer_text) > max_output_chars:
                    answer_text = answer_text[:max_output_chars].rsplit("\n", 0)[0] + "..."
                return {"answer": answer_text.strip(), "retrieved": retrieved, "raw": resp}
            except Exception as e:
                # Fall back to formatted result with error note
                fallback = self._format_fallback(retrieved, extra_context, response_style)
                return {"answer": f"Gemini call failed: {e}\n\nFallback:\n{fallback}", "retrieved": retrieved, "raw": None}

        # No Gemini: format fallback using computed facts + retrieval
        fallback = self._format_fallback(retrieved, extra_context, response_style)
        return {"answer": fallback, "retrieved": retrieved, "raw": None}
