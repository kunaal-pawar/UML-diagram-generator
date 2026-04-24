

import re
import logging
from typing import List, Dict, Set, Tuple

from models.uml_models import Relationship, UMLClass
from parsers.nlp_engine import NLPEngine

logger = logging.getLogger(__name__)

# Relationship detection patterns: (regex_pattern, rel_type, confidence)
RELATIONSHIP_PATTERNS = [
    # Inheritance (highest priority)
    (r'(\w+)\s+(?:is\s+a(?:n)?|extends?|inherits?\s+(?:from)?|is\s+a\s+type\s+of|is\s+a\s+kind\s+of)\s+(\w+)', 'inheritance', 0.95),
    (r'(\w+)\s+(?:is\s+a\s+subclass\s+of|derives?\s+from|specializes?)\s+(\w+)', 'inheritance', 0.95),

    # Composition (strong ownership — part cannot exist without whole)
    (r'(\w+)\s+(?:is\s+(?:a\s+)?part\s+of|belongs?\s+to|is\s+composed\s+of)\s+(\w+)', 'composition', 0.9),
    (r'(\w+)\s+(?:owns?|is\s+made\s+(?:up\s+)?of)\s+(\w+)', 'composition', 0.85),

    # Aggregation (weak ownership — part can exist independently)
    (r'(\w+)\s+(?:has\s+a(?:n)?|has\s+|have\s+(?:a\s+)?|contains?\s+|includes?\s+|holds?\s+)\s*(?:a\s+|an\s+)?(\w+)', 'aggregation', 0.85),
    (r'(\w+)\s+(?:consists?\s+of|is\s+comprised\s+of)\s+(\w+)', 'aggregation', 0.85),

    # Dependency (uses / depends on)
    (r'(\w+)\s+(?:uses?|depends?\s+on|requires?|relies?\s+on|needs?)\s+(?:a\s+|an\s+|the\s+)?(\w+)', 'dependency', 0.85),

    # Association (general)
    (r'(\w+)\s+(?:interacts?\s+with|communicates?\s+with|connects?\s+to|is\s+associated\s+with)\s+(?:a\s+|an\s+|the\s+)?(\w+)', 'association', 0.7),
    (r'(\w+)\s+(?:manages?|creates?|sends?|receives?|processes?|handles?|views?|updates?|reads?|writes?)\s+(?:a\s+|an\s+|the\s+)?(\w+)', 'association', 0.6),
]

# Multiplicity detection patterns
MULTIPLICITY_PATTERNS = [
    (r'(?:each|every|one)\s+(\w+)', '1'),
    (r'(?:multiple|many|several|various)\s+(\w+)', '*'),
    (r'(?:zero\s+or\s+more|any\s+number\s+of)\s+(\w+)', '0..*'),
    (r'(?:one\s+or\s+more|at\s+least\s+one)\s+(\w+)', '1..*'),
    (r'(\w+)s\b', '*'),   # Plural nouns often indicate "many"
]


class RelationshipParser:
    """Extract UML relationships from natural language text."""

    def __init__(self, nlp_engine: NLPEngine):
        self.nlp = nlp_engine

    def parse(self, text: str, class_names: List[str]) -> List[Relationship]:
        """
        Extract relationships from text.
        Only creates relationships between known classes.
        """
        logger.info("Extracting relationships...")

        # Normalize class names for matching
        class_lookup = self._build_class_lookup(class_names)

        relationships: List[Relationship] = []
        seen: Set[str] = set()

        # Strategy 1: Pattern-based extraction
        pattern_rels = self._extract_by_patterns(text, class_lookup)
        for rel in pattern_rels:
            key = self._rel_key(rel)
            if key not in seen:
                seen.add(key)
                relationships.append(rel)

        # Strategy 2: SVO-based extraction (from NLP)
        svo_rels = self._extract_by_svo(text, class_lookup)
        for rel in svo_rels:
            key = self._rel_key(rel)
            if key not in seen:
                seen.add(key)
                relationships.append(rel)

        # Strategy 3: Infer multiplicities
        relationships = self._infer_multiplicities(text, relationships)

        # Deduplicate and resolve conflicts
        relationships = self._resolve_conflicts(relationships)

        logger.info(f"Extracted {len(relationships)} relationships")
        return relationships

    def _extract_by_patterns(self, text: str, class_lookup: Dict[str, str]) -> List[Relationship]:
        """Extract relationships using regex patterns."""
        results = []
        lower_text = text.lower()

        for pattern, rel_type, confidence in RELATIONSHIP_PATTERNS:
            for match in re.finditer(pattern, lower_text):
                src_raw = match.group(1).strip()
                tgt_raw = match.group(2).strip()

                src = self._resolve_class(src_raw, class_lookup)
                tgt = self._resolve_class(tgt_raw, class_lookup)

                if src and tgt and src != tgt:
                    # For "is part of" patterns, swap direction
                    if 'part of' in match.group(0) or 'belongs to' in match.group(0):
                        src, tgt = tgt, src

                    label = rel_type
                    results.append(Relationship(
                        source=src,
                        target=tgt,
                        rel_type=rel_type,
                        label=label,
                        confidence=confidence
                    ))

        return results

    def _extract_by_svo(self, text: str, class_lookup: Dict[str, str]) -> List[Relationship]:
        """Extract relationships from Subject-Verb-Object triples."""
        results = []
        triples = self.nlp.get_svo_triples(text)

        for subj, verb, obj in triples:
            src = self._resolve_class(subj, class_lookup)
            tgt = self._resolve_class(obj, class_lookup)

            if not src or not tgt or src == tgt:
                continue

            # Determine relationship type from verb
            rel_type = self._verb_to_relationship(verb)
            results.append(Relationship(
                source=src,
                target=tgt,
                rel_type=rel_type,
                label=verb,
                confidence=0.6
            ))

        return results

    def _verb_to_relationship(self, verb: str) -> str:
        """Map a verb to a relationship type."""
        verb = verb.lower()

        inheritance_verbs = {'is', 'extend', 'inherit', 'specialize', 'generalize'}
        composition_verbs = {'own', 'compose', 'comprise'}
        aggregation_verbs = {'has', 'have', 'contain', 'include', 'hold', 'consist'}
        dependency_verbs = {'use', 'depend', 'require', 'rely', 'need', 'import'}

        # Check verb stem
        for v in inheritance_verbs:
            if verb.startswith(v):
                return 'inheritance'
        for v in composition_verbs:
            if verb.startswith(v):
                return 'composition'
        for v in aggregation_verbs:
            if verb.startswith(v):
                return 'aggregation'
        for v in dependency_verbs:
            if verb.startswith(v):
                return 'dependency'

        return 'association'

    def _infer_multiplicities(self, text: str, relationships: List[Relationship]) -> List[Relationship]:
        """Infer multiplicities from text context."""
        lower_text = text.lower()

        for rel in relationships:
            src_lower = rel.source.lower()
            tgt_lower = rel.target.lower()

            # Check for explicit multiplicity clues
            for pattern, mult in MULTIPLICITY_PATTERNS:
                for match in re.finditer(pattern, lower_text):
                    word = match.group(1).lower()
                    if word == tgt_lower or word == tgt_lower + 's':
                        if not rel.multiplicity_tgt:
                            rel.multiplicity_tgt = mult
                    if word == src_lower or word == src_lower + 's':
                        if not rel.multiplicity_src:
                            rel.multiplicity_src = mult

            # Default multiplicities based on relationship type
            if rel.rel_type == 'composition' and not rel.multiplicity_src:
                rel.multiplicity_src = '1'
            if rel.rel_type == 'inheritance':
                rel.multiplicity_src = ''
                rel.multiplicity_tgt = ''

        return relationships

    def _resolve_conflicts(self, relationships: List[Relationship]) -> List[Relationship]:
        """
        Resolve conflicting relationships:
        - If A→B has both inheritance and association, keep inheritance
        - Remove self-referencing relationships
        - Remove duplicates
        """
        # Priority: inheritance > composition > aggregation > dependency > association
        PRIORITY = {
            'inheritance': 5,
            'composition': 4,
            'aggregation': 3,
            'dependency': 2,
            'association': 1,
        }

        # Group by source-target pair
        pair_map: Dict[str, List[Relationship]] = {}
        for rel in relationships:
            key = f"{rel.source}:{rel.target}"
            reverse_key = f"{rel.target}:{rel.source}"

            # Skip self-referencing
            if rel.source == rel.target:
                continue

            if key not in pair_map:
                pair_map[key] = []
            pair_map[key].append(rel)

        # For each pair, keep highest priority
        resolved = []
        for key, rels in pair_map.items():
            best = max(rels, key=lambda r: (PRIORITY.get(r.rel_type, 0), r.confidence))
            resolved.append(best)

        return resolved

    def _build_class_lookup(self, class_names: List[str]) -> Dict[str, str]:
        """Build a case-insensitive lookup: lowercase → PascalCase name."""
        lookup = {}
        for name in class_names:
            lookup[name.lower()] = name
            # Also add plural form
            lookup[name.lower() + 's'] = name
            # Also add without trailing 's' for already-plural names
            if name.lower().endswith('s') and len(name) > 3:
                lookup[name.lower()[:-1]] = name
        return lookup

    def _resolve_class(self, word: str, class_lookup: Dict[str, str]) -> str:
        """Try to match a word to a known class name."""
        if not word:
            return ""
        word = word.strip().lower().replace(" ", "")
        # Direct match
        if word in class_lookup:
            return class_lookup[word]
        # Singular/plural
        if word + 's' in class_lookup:
            return class_lookup[word + 's']
        if word.endswith('s') and word[:-1] in class_lookup:
            return class_lookup[word[:-1]]
        return ""

    @staticmethod
    def _rel_key(rel: Relationship) -> str:
        """Generate unique key for a relationship."""
        return f"{rel.rel_type}:{rel.source}:{rel.target}"
