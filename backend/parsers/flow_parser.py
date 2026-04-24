

import re
import logging
from typing import List, Tuple, Dict

from models.uml_models import FlowStep, Message, StateTransition
from parsers.nlp_engine import NLPEngine

logger = logging.getLogger(__name__)

# Decision indicator words
DECISION_WORDS = {
    'if', 'when', 'whether', 'either', 'unless', 'depending',
    'check', 'verify', 'validate', 'decide', 'determine',
}

# Sequence indicator words
SEQUENCE_WORDS = {
    'then', 'after', 'next', 'finally', 'first', 'second',
    'subsequently', 'followed by', 'once', 'before',
}


class FlowParser:
    """Extract workflow steps, message sequences, and state transitions."""

    def __init__(self, nlp_engine: NLPEngine):
        self.nlp = nlp_engine

    # ── Activity Flow Extraction ─────────────────────────────────────

    def parse_flow_steps(self, text: str, class_names: List[str]) -> List[FlowStep]:
        """Extract ordered workflow steps for activity diagrams."""
        logger.info("Extracting flow steps...")

        steps: List[FlowStep] = []
        sentences = self.nlp.get_sentences(text)

        for sent in sentences:
            sent_lower = sent.lower().strip()

            # Check if this is a decision point
            if self._is_decision(sent_lower):
                decision = self._parse_decision(sent, sent_lower)
                if decision:
                    steps.append(decision)
            else:
                # Extract action steps from sentence
                actions = self._extract_actions(sent, class_names)
                for action in actions:
                    steps.append(FlowStep(action=action, step_type="action"))

        # Ensure we have at least start and end
        if not steps:
            steps = self._fallback_flow(text, class_names)

        logger.info(f"Extracted {len(steps)} flow steps")
        return steps

    def _is_decision(self, sent_lower: str) -> bool:
        """Check if a sentence represents a decision point."""
        for word in DECISION_WORDS:
            if word in sent_lower:
                return True
        return False

    def _parse_decision(self, sent: str, sent_lower: str) -> FlowStep:
        """Parse a decision sentence into a FlowStep with branches."""
        # Try to extract the condition
        condition = ""

        # Pattern: "if X then Y else Z"
        if_match = re.search(r'if\s+(.+?)(?:\s*,\s*|\s+then\s+)(.+?)(?:\s*(?:else|otherwise)\s+(.+))?$', sent_lower)
        if if_match:
            condition = if_match.group(1).strip()
            yes_action = if_match.group(2).strip()
            no_action = if_match.group(3).strip() if if_match.group(3) else ""

            step = FlowStep(
                action=condition.capitalize(),
                step_type="decision",
                condition=condition,
                yes_branch=[FlowStep(action=yes_action.capitalize(), step_type="action")],
                no_branch=[FlowStep(action=no_action.capitalize(), step_type="action")] if no_action else []
            )
            return step

        # Simpler pattern: just mark as decision with condition extracted
        for word in DECISION_WORDS:
            idx = sent_lower.find(word)
            if idx >= 0:
                condition = sent_lower[idx:].strip()
                break

        if condition:
            return FlowStep(
                action=condition.capitalize(),
                step_type="decision",
                condition=condition
            )

        return FlowStep(action=sent.strip(), step_type="decision")

    def _extract_actions(self, sent: str, class_names: List[str]) -> List[str]:
        """Extract action phrases from a sentence."""
        actions = []

        # Get SVO triples
        triples = self.nlp.get_svo_triples(sent)
        for subj, verb, obj in triples:
            if obj:
                action = f"{verb.capitalize()} {obj}"
            else:
                action = verb.capitalize()
            if len(action) > 3 and action not in actions:
                actions.append(action)

        # Fallback: extract verb phrases using regex
        if not actions:
            verb_pattern = r'(?:can|will|should|must)?\s*(\w+(?:s|es|ed|ing)?)\s+([\w\s]+?)(?:\.|,|;|$)'
            for match in re.finditer(verb_pattern, sent, re.IGNORECASE):
                verb = match.group(1).strip()
                rest = match.group(2).strip()
                if len(verb) > 2 and verb.lower() not in {'the', 'and', 'has', 'have', 'was', 'were', 'are', 'is'}:
                    action = f"{verb.capitalize()} {rest}".strip()
                    if len(action) > 4:
                        actions.append(action[:50])  # Limit length

        return actions[:3]  # Max 3 actions per sentence

    def _fallback_flow(self, text: str, class_names: List[str]) -> List[FlowStep]:
        """Generate fallback flow from class methods."""
        steps = []
        # Use class names and their implied actions
        for cls in class_names[:6]:
            steps.append(FlowStep(action=f"Process {cls}", step_type="action"))
        return steps if steps else [FlowStep(action="Start Process", step_type="action")]

    # ── Sequence Message Extraction ──────────────────────────────────

    def parse_messages(self, text: str, class_names: List[str]) -> List[Message]:
        """Extract ordered messages between objects for sequence diagrams."""
        logger.info("Extracting sequence messages...")

        messages: List[Message] = []
        order = 0
        class_lookup = {c.lower(): c for c in class_names}
        # Also add plural forms
        for c in class_names:
            class_lookup[c.lower() + 's'] = c

        # Strategy 1: SVO triples → messages
        triples = self.nlp.get_svo_triples(text)
        for subj, verb, obj in triples:
            sender = self._match_class(subj, class_lookup)
            receiver = self._match_class(obj, class_lookup)

            if sender and receiver and sender != receiver:
                order += 1
                messages.append(Message(
                    sender=sender,
                    receiver=receiver,
                    content=f"{verb}()",
                    order=order
                ))

        # Strategy 2: Pattern "X sends/calls/requests Y"
        comm_pattern = r'(\w+)\s+(?:sends?|calls?|requests?|notifies?|triggers?|invokes?)\s+(?:a\s+|an\s+|the\s+)?(\w+)\s+(?:to|from|for)\s+(?:the\s+)?(\w+)'
        for match in re.finditer(comm_pattern, text, re.IGNORECASE):
            sender_raw = match.group(1)
            msg = match.group(2)
            receiver_raw = match.group(3)

            sender = self._match_class(sender_raw, class_lookup)
            receiver = self._match_class(receiver_raw, class_lookup)

            if sender and receiver and sender != receiver:
                order += 1
                messages.append(Message(
                    sender=sender,
                    receiver=receiver,
                    content=msg,
                    order=order
                ))

        # Strategy 3: method-based inference
        if len(messages) < 3:
            messages = self._infer_messages_from_methods(text, class_names, messages, order)

        logger.info(f"Extracted {len(messages)} messages")
        return messages

    def _infer_messages_from_methods(self, text: str, class_names: List[str],
                                      existing: List[Message], start_order: int) -> List[Message]:
        """Infer messages from class method relationships."""
        messages = list(existing)
        order = start_order
        existing_pairs = {(m.sender, m.receiver) for m in existing}

        # Look for interaction patterns between classes
        lower_text = text.lower()
        for i, cls1 in enumerate(class_names):
            for cls2 in class_names[i+1:]:
                if (cls1, cls2) in existing_pairs or (cls2, cls1) in existing_pairs:
                    continue

                cls1_lower = cls1.lower()
                cls2_lower = cls2.lower()

                # Check if both mentioned near each other
                # Pattern: "cls1 ... verb ... cls2"
                pattern = rf'{cls1_lower}\w*\s+(\w+)\s+.*?{cls2_lower}'
                match = re.search(pattern, lower_text)
                if match:
                    verb = match.group(1)
                    if len(verb) > 2:
                        order += 1
                        messages.append(Message(
                            sender=cls1,
                            receiver=cls2,
                            content=f"{verb}()",
                            order=order
                        ))

        return messages

    # ── State Transition Extraction ──────────────────────────────────

    def parse_state_transitions(self, text: str, class_names: List[str]) -> List[StateTransition]:
        """Extract state transitions for state diagrams."""
        logger.info("Extracting state transitions...")

        transitions: List[StateTransition] = []
        lower_text = text.lower()

        # Strategy 1: Explicit state change patterns
        state_patterns = [
            r'(\w+)\s+(?:becomes?|changes?\s+to|transitions?\s+to|moves?\s+to|goes?\s+to)\s+(\w+)',
            r'(?:from|in)\s+(\w+)\s+(?:state|mode|status)?\s*(?:to|→|->)\s+(\w+)',
            r'(\w+)\s+(?:state|mode|status)\s+(?:changes?\s+to|becomes?)\s+(\w+)',
        ]

        for pattern in state_patterns:
            for match in re.finditer(pattern, lower_text):
                from_state = match.group(1).capitalize()
                to_state = match.group(2).capitalize()
                transitions.append(StateTransition(
                    from_state=from_state,
                    to_state=to_state
                ))

        # Strategy 2: Infer states from class lifecycle
        if not transitions:
            transitions = self._infer_states_from_classes(text, class_names)

        logger.info(f"Extracted {len(transitions)} state transitions")
        return transitions

    def _infer_states_from_classes(self, text: str, class_names: List[str]) -> List[StateTransition]:
        """Infer state machine from class names and their methods."""
        transitions = []

        # Common lifecycle states
        lifecycle_states = [
            ("Created", "Active"),
            ("Active", "Processing"),
            ("Processing", "Completed"),
        ]

        # Map classes to implied states
        method_states = []
        lower_text = text.lower()

        for cls in class_names[:5]:
            cls_lower = cls.lower()

            # Look for verbs associated with this class
            verb_pattern = rf'{cls_lower}s?\s+(?:can\s+)?(\w+)'
            for match in re.finditer(verb_pattern, lower_text):
                verb = match.group(1)
                if verb not in {'has', 'have', 'is', 'are', 'the', 'a', 'an'}:
                    state = f"{verb.capitalize()}ing"
                    method_states.append(state)

        if method_states:
            # Build transitions from inferred states
            all_states = ["Idle"] + list(dict.fromkeys(method_states))[:6] + ["Complete"]
            for i in range(len(all_states) - 1):
                transitions.append(StateTransition(
                    from_state=all_states[i],
                    to_state=all_states[i + 1]
                ))
        else:
            # Default lifecycle
            for from_s, to_s in lifecycle_states:
                transitions.append(StateTransition(from_state=from_s, to_state=to_s))

        return transitions

    def _match_class(self, word: str, class_lookup: Dict[str, str]) -> str:
        """Match a word to a known class name."""
        if not word:
            return ""
        word_lower = word.lower().strip().replace(" ", "")
        if word_lower in class_lookup:
            return class_lookup[word_lower]
        if word_lower + 's' in class_lookup:
            return class_lookup[word_lower + 's']
        if word_lower.endswith('s') and word_lower[:-1] in class_lookup:
            return class_lookup[word_lower[:-1]]
        return ""
