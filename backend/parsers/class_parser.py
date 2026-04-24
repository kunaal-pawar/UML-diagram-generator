

import re
import logging
from typing import List, Dict, Set, Tuple

from models.uml_models import UMLClass, UMLAttribute, UMLMethod
from parsers.nlp_engine import NLPEngine

logger = logging.getLogger(__name__)

# Words that are never classes
STOP_CLASSES = {
    # Pronouns & determiners
    'system', 'it', 'they', 'he', 'she', 'we', 'this', 'that', 'these',
    'those', 'each', 'every', 'all', 'some', 'any', 'both', 'the', 'a', 'an',
    # Question words
    'which', 'what', 'where', 'when', 'how', 'who', 'whom',
    # Filler / generic words
    'thing', 'stuff', 'data', 'info', 'way', 'time', 'process', 'total',
    'example', 'case', 'type', 'kind', 'instance', 'function', 'result',
    'value', 'number', 'list', 'set', 'group', 'part', 'other',
    # Common attribute-like words (should be attrs, not classes)
    'name', 'email', 'title', 'code', 'description', 'password', 'address',
    'phone', 'status', 'price', 'cost', 'amount', 'quantity', 'count',
    'date', 'id', 'key', 'label', 'text', 'message', 'note', 'comment',
    'size', 'color', 'weight', 'height', 'width', 'length', 'age',
    'rate', 'score', 'grade', 'level', 'balance', 'salary', 'fee',
    'department', 'seat', 'seats', 'hour', 'hours', 'credit', 'credits',
    # Prepositions / conjunctions / articles
    'in', 'on', 'at', 'to', 'for', 'from', 'by', 'with', 'of', 'and',
    'or', 'but', 'not', 'nor', 'yet', 'so', 'if', 'then', 'than',
    # Common verbs that aren't classes
    'manage', 'manages', 'create', 'creates', 'use', 'uses',
    'view', 'views', 'send', 'sends', 'get', 'gets', 'make', 'makes',
    'take', 'takes', 'give', 'gives', 'find', 'finds', 'show', 'shows',
    'available', 'new', 'old', 'first', 'last',
}

# Type inference patterns
TYPE_PATTERNS = {
    r'(?:name|title|description|label|text|email|address|code|status|department)': 'string',
    r'(?:price|cost|amount|total|subtotal|salary|fee|rate|balance)': 'float',
    r'(?:count|quantity|number|age|id|size|seats?|hours?|credits?)': 'int',
    r'(?:is_|has_|can_|active|enabled|valid|available|visible)': 'boolean',
    r'(?:date|time|created|updated|timestamp|deadline|dob)': 'datetime',
    r'(?:list|items|collection|array)': 'List',
}

# Verb → method name mapping
VERB_BLACKLIST = {
    'is', 'are', 'was', 'were', 'be', 'been', 'being',
    'has', 'have', 'had', 'having',
    'do', 'does', 'did',
    'can', 'could', 'will', 'would', 'shall', 'should',
    'may', 'might', 'must',
    'need', 'depend', 'contain', 'include', 'extend', 'inherit',
}


class ClassParser:
    """Extract UML classes with attributes and methods from natural language."""

    def __init__(self, nlp_engine: NLPEngine):
        self.nlp = nlp_engine

    def parse(self, text: str) -> List[UMLClass]:
        """Main entry point: extract all classes from text."""
        logger.info("Extracting classes from text...")

        # Step 1: Find candidate class names
        candidates = self._extract_class_candidates(text)
        logger.info(f"Candidate classes: {candidates}")

        # Step 2: Build class objects with attributes and methods
        classes = []
        for name, confidence in candidates.items():
            attrs = self._extract_attributes(text, name)
            methods = self._extract_methods(text, name)
            stereotype = self._detect_stereotype(text, name)

            cls = UMLClass(
                name=self._to_pascal_case(name),
                attributes=attrs,
                methods=methods,
                stereotype=stereotype,
                confidence=confidence
            )
            classes.append(cls)

        # Step 3: Ensure no empty classes by inferring from relationships
        classes = self._enrich_empty_classes(text, classes)

        logger.info(f"Extracted {len(classes)} classes")
        return classes

    def _extract_class_candidates(self, text: str) -> Dict[str, float]:
        """
        Find class name candidates using multiple strategies.
        Returns {name: confidence_score}.
        """
        candidates: Dict[str, float] = {}

        # Strategy 1: Explicit class-indicating patterns (highest confidence)
        explicit_patterns = [
            r'(?:a|the|each|every)\s+(\w+)\s+(?:has|have|contains?|includes?)',
            r'(\w+)\s+(?:is a|extends?|inherits?\s+from)',
            r'(?:class|entity|object|model)\s+(\w+)',
            r'(\w+)\s+(?:manages?|creates?|stores?|handles?)\s+(\w+)',
            r'(?:a|the|each)\s+(\w+)\s+(?:can|will|should)\s+\w+',
        ]

        for pattern in explicit_patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                for group_idx in range(1, match.lastindex + 1 if match.lastindex else 2):
                    try:
                        word = match.group(group_idx)
                        if word and self._is_valid_class(word):
                            key = word.lower()
                            candidates[key] = max(candidates.get(key, 0), 0.9)
                    except IndexError:
                        continue

        # Strategy 2: NLP noun chunks (good confidence)
        if self.nlp.is_available:
            doc = self.nlp.parse(text)
            if doc:
                for chunk in doc.noun_chunks:
                    # Get the head noun of the chunk
                    head = chunk.root.text
                    if self._is_valid_class(head) and head.lower() not in STOP_CLASSES:
                        key = head.lower()
                        candidates[key] = max(candidates.get(key, 0), 0.7)

                # Also check for proper nouns
                for token in doc:
                    if token.pos_ == "PROPN" and self._is_valid_class(token.text):
                        key = token.text.lower()
                        candidates[key] = max(candidates.get(key, 0), 0.8)

        # Strategy 3: Capitalized nouns in text (medium confidence)
        cap_pattern = r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b'
        for match in re.finditer(cap_pattern, text):
            word = match.group(1)
            # Filter out sentence starters by checking if preceded by '. ' or start of text
            pos = match.start()
            if pos > 0 and text[pos - 1] not in '.!?\n':
                compound = word.replace(" ", "")
                if self._is_valid_class(compound):
                    key = compound.lower()
                    candidates[key] = max(candidates.get(key, 0), 0.6)

        # Strategy 4: Subject/object nouns from SVO triples
        triples = self.nlp.get_svo_triples(text)
        for subj, verb, obj in triples:
            for word in [subj, obj]:
                if word and self._is_valid_class(word):
                    key = word.lower().replace(" ", "")
                    # Only add if it looks like an entity (not an attribute)
                    if key not in STOP_CLASSES:
                        candidates[key] = max(candidates.get(key, 0), 0.7)

        # Post-processing: remove candidates that are clearly attributes of other candidates
        # If candidate X was found as an attribute of candidate Y, remove X
        attr_words = set()
        lower_text = text.lower()
        for cand in list(candidates.keys()):
            has_pattern = rf'{cand}s?\s+(?:has|have|contains?)\s+(?:a\s+)?(.+?)(?:\.|;|$)'
            for match in re.finditer(has_pattern, lower_text):
                attr_text = match.group(1)
                parts = re.split(r',\s*(?:and\s+)?|\s+and\s+', attr_text)
                for part in parts:
                    part = part.strip()
                    part = re.sub(r'^(?:a|an|the)\s+', '', part)
                    w = part.split()[0] if part.split() else ''
                    if w and len(w) > 1:
                        attr_words.add(w.lower())

        # Remove attribute words from candidates
        for attr in attr_words:
            if attr in candidates and candidates[attr] < 0.8:
                del candidates[attr]

        return candidates

    def _extract_attributes(self, text: str, class_name: str) -> List[UMLAttribute]:
        """Extract attributes for a specific class from text."""
        attrs: List[UMLAttribute] = []
        seen: Set[str] = set()
        lower_text = text.lower()
        lower_cls = class_name.lower()

        # Pattern 1: "X has a name, email, and password"
        has_pattern = rf'{lower_cls}\s+(?:has|have|contains?|includes?)\s+(?:a\s+)?(.+?)(?:\.|;|$)'
        for match in re.finditer(has_pattern, lower_text):
            attr_text = match.group(1)
            # Split on commas, "and"
            parts = re.split(r',\s*(?:and\s+)?|\s+and\s+', attr_text)
            for part in parts:
                part = part.strip()
                # Remove articles
                part = re.sub(r'^(?:a|an|the)\s+', '', part)
                word = part.split()[0] if part.split() else ''
                if word and len(word) > 1 and word not in seen:
                    seen.add(word)
                    attr_type = self._infer_type(word)
                    attrs.append(UMLAttribute(
                        name=self._to_camel_case(word),
                        type=attr_type,
                        visibility="-"
                    ))

        # Pattern 2: "X with properties: name, email..."
        prop_pattern = rf'{lower_cls}\s+(?:with|having)\s+(?:properties|fields|attributes)?\s*:?\s*(.+?)(?:\.|;|$)'
        for match in re.finditer(prop_pattern, lower_text):
            attr_text = match.group(1)
            parts = re.split(r',\s*(?:and\s+)?|\s+and\s+', attr_text)
            for part in parts:
                part = part.strip()
                part = re.sub(r'^(?:a|an|the)\s+', '', part)
                word = part.split()[0] if part.split() else ''
                if word and len(word) > 1 and word not in seen:
                    seen.add(word)
                    attrs.append(UMLAttribute(
                        name=self._to_camel_case(word),
                        type=self._infer_type(word),
                        visibility="-"
                    ))

        # Pattern 3: "each X has quantity and subtotal"
        each_pattern = rf'each\s+{lower_cls}\s+has\s+(.+?)(?:\.|;|$)'
        for match in re.finditer(each_pattern, lower_text):
            attr_text = match.group(1)
            parts = re.split(r',\s*(?:and\s+)?|\s+and\s+', attr_text)
            for part in parts:
                part = part.strip()
                part = re.sub(r'^(?:a|an|the)\s+', '', part)
                word = part.split()[0] if part.split() else ''
                if word and len(word) > 1 and word not in seen:
                    seen.add(word)
                    attrs.append(UMLAttribute(
                        name=self._to_camel_case(word),
                        type=self._infer_type(word),
                        visibility="-"
                    ))

        return attrs

    def _extract_methods(self, text: str, class_name: str) -> List[UMLMethod]:
        """Extract methods for a specific class from text."""
        methods: List[UMLMethod] = []
        seen: Set[str] = set()
        lower_text = text.lower()
        lower_cls = class_name.lower()

        # Pluralize class name for matching ("users can login")
        plural_cls = lower_cls + 's' if not lower_cls.endswith('s') else lower_cls

        # Pattern 1: "X can verb1, verb2, and verb3"
        can_pattern = rf'(?:{lower_cls}|{plural_cls})\s+(?:can|will|should|must|may)\s+(.+?)(?:\.|;|$)'
        for match in re.finditer(can_pattern, lower_text):
            verb_text = match.group(1)
            parts = re.split(r',\s*(?:and\s+)?|\s+and\s+', verb_text)
            for part in parts:
                part = part.strip()
                words = part.split()
                if words:
                    verb = words[0]
                    if verb not in VERB_BLACKLIST and verb not in seen and len(verb) > 2:
                        seen.add(verb)
                        # Create method name from verb + optional object
                        method_name = self._verb_to_method(words)
                        methods.append(UMLMethod(name=method_name))

        # Pattern 2: "X verbs Y" (active voice)
        svo_triples = self.nlp.get_svo_triples(text)
        for subj, verb, obj in svo_triples:
            subj_clean = subj.lower().replace(" ", "")
            if subj_clean == lower_cls or subj_clean == plural_cls:
                if verb not in VERB_BLACKLIST and verb not in seen and len(verb) > 2:
                    seen.add(verb)
                    method_name = self._to_camel_case(verb)
                    if obj and obj.lower() not in STOP_CLASSES:
                        method_name = self._to_camel_case(verb) + self._to_pascal_case(obj)
                    methods.append(UMLMethod(name=method_name))

        # Pattern 3: "X manages/creates/sends Y"
        action_pattern = rf'(?:{lower_cls}|{plural_cls})\s+(manages?|creates?|sends?|calculates?|processes?|validates?|generates?|updates?|deletes?|adds?|edits?|removes?|views?|displays?|logs?)\s+(\w+)'
        for match in re.finditer(action_pattern, lower_text):
            verb = match.group(1)
            obj_word = match.group(2)
            base_verb = re.sub(r'e?s$', '', verb)  # Simple stemming
            if base_verb not in seen:
                seen.add(base_verb)
                method_name = self._to_camel_case(base_verb)
                if obj_word.lower() not in STOP_CLASSES:
                    method_name += self._to_pascal_case(obj_word)
                methods.append(UMLMethod(name=method_name))

        return methods

    def _detect_stereotype(self, text: str, class_name: str) -> str:
        """Detect if a class is an interface, abstract, or enum."""
        lower_text = text.lower()
        lower_cls = class_name.lower()

        patterns = {
            'interface': rf'(?:interface|api|contract)\s+{lower_cls}|{lower_cls}\s+interface',
            'abstract': rf'abstract\s+{lower_cls}|{lower_cls}\s+(?:is\s+)?abstract',
            'enum': rf'enum(?:eration)?\s+{lower_cls}|{lower_cls}\s+enum',
        }

        for stereotype, pattern in patterns.items():
            if re.search(pattern, lower_text):
                return stereotype

        # Heuristic: classes named Gateway, Service, Handler often are interfaces
        if any(marker in lower_cls for marker in ['gateway', 'interface', 'api', 'contract']):
            return 'interface'

        return ""

    def _enrich_empty_classes(self, text: str, classes: List[UMLClass]) -> List[UMLClass]:
        """Try to give empty classes a method from context. Remove if truly empty."""
        enriched = []
        for cls in classes:
            if cls.is_empty():
                # Try to find any verb associated with this class in text
                lower_text = text.lower()
                lower_name = cls.name.lower()
                pattern = rf'{lower_name}s?\s+(\w+s?)'
                match = re.search(pattern, lower_text)
                if match:
                    verb = match.group(1)
                    if verb not in VERB_BLACKLIST and verb.lower() not in STOP_CLASSES and len(verb) > 2:
                        cls.methods.append(UMLMethod(name=self._to_camel_case(verb)))
                # If still empty, lower confidence significantly
                if cls.is_empty():
                    cls.confidence *= 0.3
            enriched.append(cls)
        # Filter out very low confidence empty classes
        return [c for c in enriched if not c.is_empty() or c.confidence >= 0.5]

    # ── Utility Methods ──────────────────────────────────────────────

    @staticmethod
    def _is_valid_class(word: str) -> bool:
        """Check if a word can be a valid class name."""
        if not word or len(word) < 3:
            return False
        lower = word.lower()
        if lower in STOP_CLASSES:
            return False
        if not word[0].isalpha():
            return False
        if lower in VERB_BLACKLIST:
            return False
        # Reject pure plurals of stop words
        if lower.endswith('s') and lower[:-1] in STOP_CLASSES:
            return False
        return True

    @staticmethod
    def _to_pascal_case(text: str) -> str:
        """Convert text to PascalCase."""
        words = re.split(r'[\s_\-]+', text.strip())
        return ''.join(w.capitalize() for w in words if w)

    @staticmethod
    def _to_camel_case(text: str) -> str:
        """Convert text to camelCase."""
        words = re.split(r'[\s_\-]+', text.strip())
        if not words:
            return text
        return words[0].lower() + ''.join(w.capitalize() for w in words[1:])

    @staticmethod
    def _infer_type(name: str) -> str:
        """Infer attribute type from its name."""
        lower = name.lower()
        for pattern, type_name in TYPE_PATTERNS.items():
            if re.search(pattern, lower):
                return type_name
        return "string"

    @staticmethod
    def _verb_to_method(words: List[str]) -> str:
        """Convert a verb phrase to a method name."""
        if len(words) == 1:
            return words[0]
        # Combine verb + object: "view products" → "viewProducts"
        result = words[0].lower()
        for w in words[1:]:
            clean = re.sub(r'[^a-zA-Z]', '', w)
            if clean and clean.lower() not in STOP_CLASSES:
                result += clean.capitalize()
                break
        return result
