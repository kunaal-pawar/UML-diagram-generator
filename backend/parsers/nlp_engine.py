

import logging
from typing import List, Tuple, Dict, Optional
from functools import lru_cache

logger = logging.getLogger(__name__)

try:
    import spacy
    from spacy.tokens import Doc, Span, Token
    SPACY_AVAILABLE = True
except ImportError:
    SPACY_AVAILABLE = False
    logger.warning("spaCy not installed. Falling back to regex-only parsing.")


class NLPEngine:
    """Singleton NLP engine wrapping spaCy."""

    _instance: Optional['NLPEngine'] = None
    _nlp = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self._doc_cache: Dict[str, object] = {}

        if SPACY_AVAILABLE:
            try:
                self._nlp = spacy.load("en_core_web_sm")
                logger.info("spaCy model 'en_core_web_sm' loaded successfully.")
            except OSError:
                logger.warning(
                    "spaCy model 'en_core_web_sm' not found. "
                    "Run: python -m spacy download en_core_web_sm"
                )
                self._nlp = None
        else:
            self._nlp = None

    @property
    def is_available(self) -> bool:
        return self._nlp is not None

    def parse(self, text: str):
        """Parse text and return spaCy Doc (cached)."""
        if not self.is_available:
            return None

        cache_key = text[:500]  # cache key on first 500 chars
        if cache_key not in self._doc_cache:
            self._doc_cache[cache_key] = self._nlp(text)
        return self._doc_cache[cache_key]

    def get_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        doc = self.parse(text)
        if doc is not None:
            return [sent.text.strip() for sent in doc.sents if sent.text.strip()]
        # Fallback: split on period
        import re
        return [s.strip() for s in re.split(r'[.!?]+', text) if s.strip()]

    def get_noun_chunks(self, text: str) -> List[str]:
        """Extract noun phrases from text."""
        doc = self.parse(text)
        if doc is not None:
            return [chunk.text for chunk in doc.noun_chunks]
        # Fallback
        return []

    def get_entities(self, text: str) -> List[Tuple[str, str]]:
        """Extract named entities as (text, label) tuples."""
        doc = self.parse(text)
        if doc is not None:
            return [(ent.text, ent.label_) for ent in doc.ents]
        return []

    def get_svo_triples(self, text: str) -> List[Tuple[str, str, str]]:
        """
        Extract Subject-Verb-Object triples from text using dependency parsing.
        Returns list of (subject, verb, object) tuples.
        """
        doc = self.parse(text)
        if doc is None:
            return self._regex_svo_fallback(text)

        triples = []
        for sent in doc.sents:
            # Find verbs
            for token in sent:
                if token.pos_ == "VERB":
                    verb = token.lemma_

                    # Find subject
                    subject = ""
                    for child in token.children:
                        if child.dep_ in ("nsubj", "nsubjpass"):
                            subject = self._get_compound_text(child)
                            break

                    # Find object
                    obj = ""
                    for child in token.children:
                        if child.dep_ in ("dobj", "attr", "pobj"):
                            obj = self._get_compound_text(child)
                            break
                        # Also check prepositions for indirect objects
                        if child.dep_ == "prep":
                            for grandchild in child.children:
                                if grandchild.dep_ == "pobj":
                                    obj = self._get_compound_text(grandchild)
                                    break

                    if subject and verb:
                        triples.append((subject, verb, obj))

        return triples

    def get_tokens_by_pos(self, text: str, pos_tags: List[str]) -> List[str]:
        """Get all tokens matching given POS tags."""
        doc = self.parse(text)
        if doc is None:
            return []
        return [token.lemma_ for token in doc if token.pos_ in pos_tags]

    def _get_compound_text(self, token) -> str:
        """Get compound noun text (e.g., 'shopping cart' from 'cart')."""
        compounds = []
        for child in token.children:
            if child.dep_ == "compound":
                compounds.append(child.text)
        compounds.append(token.text)
        return " ".join(compounds)

    def _regex_svo_fallback(self, text: str) -> List[Tuple[str, str, str]]:
        """Simple regex fallback for SVO extraction."""
        import re
        triples = []
        sentences = re.split(r'[.!?]+', text)
        for sent in sentences:
            # Very basic: look for "X verb Y" patterns
            match = re.search(
                r'(?:the\s+|a\s+|an\s+)?(\w+)\s+(can\s+)?(has|have|is|are|uses?|depends?|contains?|manages?|creates?|sends?|views?|extends?|inherits?)\s+(?:a\s+|an\s+|the\s+)?(\w+)',
                sent, re.IGNORECASE
            )
            if match:
                subj = match.group(1)
                verb = match.group(3)
                obj = match.group(4)
                triples.append((subj, verb, obj))
        return triples

    def clear_cache(self):
        """Clear document cache."""
        self._doc_cache.clear()
