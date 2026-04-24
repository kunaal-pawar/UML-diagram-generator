

import re
import logging
from typing import List, Dict, Set

from models.uml_models import Actor
from parsers.nlp_engine import NLPEngine

logger = logging.getLogger(__name__)

# Known actor-indicating words
ACTOR_KEYWORDS = {
    'user', 'admin', 'administrator', 'manager', 'customer', 'client',
    'student', 'teacher', 'professor', 'instructor', 'doctor', 'patient',
    'employee', 'staff', 'operator', 'guest', 'visitor', 'member',
    'moderator', 'owner', 'buyer', 'seller', 'vendor', 'supplier',
    'librarian', 'registrar', 'clerk', 'cashier', 'accountant',
    'developer', 'tester', 'analyst', 'designer', 'architect',
    'receptionist', 'nurse', 'pharmacist', 'driver', 'passenger',
}

# Words that indicate external systems (secondary actors)
SYSTEM_ACTORS = {
    'gateway', 'api', 'server', 'database', 'service',
    'payment gateway', 'email service', 'notification service',
    'external system', 'third party',
}


class ActorParser:
    """Extract actors and map them to use cases."""

    def __init__(self, nlp_engine: NLPEngine):
        self.nlp = nlp_engine

    def parse(self, text: str, class_names: List[str]) -> List[Actor]:
        """
        Extract actors from text.
        Uses both keyword detection and NLP-based subject analysis.
        """
        logger.info("Extracting actors...")

        actors: Dict[str, Actor] = {}

        # Strategy 1: Keyword-based detection
        self._extract_by_keywords(text, actors)

        # Strategy 2: Subject analysis from SVO triples
        self._extract_from_svo(text, actors)

        # Strategy 3: Check class names for actor-like names
        self._extract_from_classes(class_names, actors)

        # Map use cases to actors
        self._map_use_cases(text, actors)

        # Ensure we have at least one actor
        if not actors:
            actors['User'] = Actor(name='User', use_cases=[], is_primary=True)
            self._map_use_cases(text, actors)

        result = list(actors.values())
        logger.info(f"Extracted {len(result)} actors")
        return result

    def _extract_by_keywords(self, text: str, actors: Dict[str, Actor]):
        """Find actor keywords in text."""
        lower_text = text.lower()

        for keyword in ACTOR_KEYWORDS:
            # Check if the keyword appears in text
            pattern = rf'\b{keyword}s?\b'
            if re.search(pattern, lower_text):
                name = keyword.capitalize()
                if name not in actors:
                    actors[name] = Actor(
                        name=name,
                        use_cases=[],
                        is_primary=True,
                        confidence=0.9
                    )

        # Check for system actors
        for sys_actor in SYSTEM_ACTORS:
            if sys_actor in lower_text:
                name = sys_actor.title().replace(' ', '')
                if name not in actors:
                    actors[name] = Actor(
                        name=name,
                        use_cases=[],
                        is_primary=False,
                        confidence=0.7
                    )

    def _extract_from_svo(self, text: str, actors: Dict[str, Actor]):
        """Extract actors from subjects of action sentences."""
        triples = self.nlp.get_svo_triples(text)

        for subj, verb, obj in triples:
            subj_lower = subj.lower().rstrip('s')
            if subj_lower in ACTOR_KEYWORDS:
                name = subj_lower.capitalize()
                if name not in actors:
                    actors[name] = Actor(
                        name=name,
                        use_cases=[],
                        is_primary=True,
                        confidence=0.8
                    )

    def _extract_from_classes(self, class_names: List[str], actors: Dict[str, Actor]):
        """Check if any class names look like actors."""
        for cls in class_names:
            cls_lower = cls.lower()
            if cls_lower in ACTOR_KEYWORDS or cls_lower.rstrip('s') in ACTOR_KEYWORDS:
                if cls not in actors:
                    actors[cls] = Actor(
                        name=cls,
                        use_cases=[],
                        is_primary=True,
                        confidence=0.85
                    )

    def _map_use_cases(self, text: str, actors: Dict[str, Actor]):
        """Map use cases (actions) to actors."""
        lower_text = text.lower()

        for actor_name, actor in actors.items():
            actor_lower = actor_name.lower()
            plural = actor_lower + 's'

            # Pattern 1: "Actor can verb1, verb2, and verb3"
            can_pattern = rf'(?:{actor_lower}|{plural})\s+(?:can|will|should|must|may)\s+(.+?)(?:\.|;|$)'
            for match in re.finditer(can_pattern, lower_text):
                actions = match.group(1)
                parts = re.split(r',\s*(?:and\s+)?|\s+and\s+', actions)
                for part in parts:
                    part = part.strip()
                    if part and len(part) > 2:
                        use_case = self._action_to_use_case(part)
                        if use_case and use_case not in actor.use_cases:
                            actor.use_cases.append(use_case)

            # Pattern 2: "Actor verbs Y" (direct action)
            action_verbs = [
                'manages?', 'creates?', 'views?', 'edits?', 'deletes?',
                'adds?', 'removes?', 'updates?', 'sends?', 'receives?',
                'processes?', 'handles?', 'generates?', 'validates?',
                'reviews?', 'approves?', 'rejects?', 'submits?',
                'registers?', r'logs?\s+(?:in|out)', r'signs?\s+(?:up|in|out)',
                'searches?', 'browses?', 'orders?', 'pays?', r'checks?\s+out',
                'uploads?', 'downloads?', 'prints?', 'exports?', 'imports?',
            ]

            for verb_pattern in action_verbs:
                full_pattern = rf'(?:{actor_lower}|{plural})\s+({verb_pattern})\s*(?:(?:a|an|the)\s+)?(\w+)?'
                for match in re.finditer(full_pattern, lower_text):
                    verb = match.group(1).strip()
                    obj_word = match.group(2) if match.lastindex >= 2 else ''

                    use_case = self._verb_obj_to_use_case(verb, obj_word)
                    if use_case and use_case not in actor.use_cases:
                        actor.use_cases.append(use_case)

        # Assign generic use cases to actors with none
        all_use_cases = self._extract_generic_use_cases(text)
        for actor in actors.values():
            if not actor.use_cases and all_use_cases:
                # Assign first few generic ones
                actor.use_cases = all_use_cases[:3]

    def _extract_generic_use_cases(self, text: str) -> List[str]:
        """Extract use cases not tied to a specific actor."""
        use_cases = []
        lower_text = text.lower()

        # Look for process/workflow verbs
        process_pattern = r'(?:the\s+)?(?:system|application|platform)\s+(?:can|will|should)?\s*(\w+)\s+(\w+)'
        for match in re.finditer(process_pattern, lower_text):
            verb = match.group(1)
            obj_word = match.group(2)
            uc = self._verb_obj_to_use_case(verb, obj_word)
            if uc and uc not in use_cases:
                use_cases.append(uc)

        return use_cases

    @staticmethod
    def _action_to_use_case(action: str) -> str:
        """Convert an action phrase to a use case name."""
        # Clean up
        action = action.strip()
        action = re.sub(r'^(?:to\s+)', '', action)

        words = action.split()
        if not words:
            return ""

        # Title case
        return ' '.join(w.capitalize() for w in words[:4])

    @staticmethod
    def _verb_obj_to_use_case(verb: str, obj_word: str = '') -> str:
        """Convert verb + object to use case name."""
        verb = verb.strip()
        # Clean verb
        verb = re.sub(r'e?s$', '', verb)  # Remove trailing s/es

        if obj_word and len(obj_word) > 2:
            return f"{verb.capitalize()} {obj_word.capitalize()}"
        return verb.capitalize()
