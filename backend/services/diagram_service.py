"""
Diagram Service — Orchestrates the full pipeline:
  Input Text → Preprocess → NLP Parse → Validate → Generate PlantUML

This is the single entry point for the business logic layer.
"""

import logging
from typing import Dict, List, Any

from models.uml_models import UMLContext
from parsers.nlp_engine import NLPEngine
from parsers.class_parser import ClassParser
from parsers.relationship_parser import RelationshipParser
from parsers.actor_parser import ActorParser
from parsers.flow_parser import FlowParser
from validators.uml_validator import UMLValidator
from generators import (
    ClassDiagramGenerator,
    UseCaseDiagramGenerator,
    SequenceDiagramGenerator,
    ActivityDiagramGenerator,
    StateDiagramGenerator,
    ComponentDiagramGenerator,
    DeploymentDiagramGenerator,
    ObjectDiagramGenerator,
    PackageDiagramGenerator,
    CommunicationDiagramGenerator,
)
from utils.text_utils import TextPreprocessor
from utils.plantuml_utils import PlantUMLEncoder

logger = logging.getLogger(__name__)


class DiagramService:
    """Orchestrates text → UML diagram pipeline."""

    DIAGRAM_TYPES = {
        'class_diagram':         ('Class Diagram',         'Shows class structure and relationships'),
        'usecase_diagram':       ('Use Case Diagram',      'Shows system functionality from user perspective'),
        'sequence_diagram':      ('Sequence Diagram',      'Shows object interactions over time'),
        'activity_diagram':      ('Activity Diagram',      'Shows workflow or process flow'),
        'state_diagram':         ('State Diagram',         'Shows object states and transitions'),
        'component_diagram':     ('Component Diagram',     'Shows system components and dependencies'),
        'deployment_diagram':    ('Deployment Diagram',    'Shows hardware and software deployment'),
        'object_diagram':        ('Object Diagram',        'Shows object instances at a point in time'),
        'package_diagram':       ('Package Diagram',       'Shows organization of system elements'),
        'communication_diagram': ('Communication Diagram', 'Shows object interactions with messages'),
    }

    def __init__(self):
        # Initialize NLP engine (singleton)
        self.nlp = NLPEngine()

        # Initialize parsers
        self.class_parser = ClassParser(self.nlp)
        self.relationship_parser = RelationshipParser(self.nlp)
        self.actor_parser = ActorParser(self.nlp)
        self.flow_parser = FlowParser(self.nlp)

        # Validator
        self.validator = UMLValidator()

        # Generators
        self.generators = {
            'class_diagram':         ClassDiagramGenerator(),
            'usecase_diagram':       UseCaseDiagramGenerator(),
            'sequence_diagram':      SequenceDiagramGenerator(),
            'activity_diagram':      ActivityDiagramGenerator(),
            'state_diagram':         StateDiagramGenerator(),
            'component_diagram':     ComponentDiagramGenerator(),
            'deployment_diagram':    DeploymentDiagramGenerator(),
            'object_diagram':        ObjectDiagramGenerator(),
            'package_diagram':       PackageDiagramGenerator(),
            'communication_diagram': CommunicationDiagramGenerator(),
        }

        # PlantUML encoder
        self.encoder = PlantUMLEncoder()

        logger.info("DiagramService initialized")

    def process(self, text: str) -> Dict[str, Any]:
        """
        Full pipeline: text → parsed entities → validated → diagrams.

        Returns:
            {
                'success': True,
                'diagrams': { 'class_diagram': {'plantuml': '...', 'svg_url': '...'}, ... },
                'classes': [...],
                'relationships': [...],
                'actors': [...],
                'confidence': 0.85,
                'warnings': [...],
                'system_name': 'System'
            }
        """
        logger.info("Processing input text...")

        # 1. Preprocess
        clean_text = TextPreprocessor.preprocess(text)
        system_name = TextPreprocessor.extract_system_name(text)
        logger.info(f"System name: {system_name}")

        # 2. Parse
        classes = self.class_parser.parse(clean_text)
        class_names = [c.name for c in classes]

        relationships = self.relationship_parser.parse(clean_text, class_names)
        actors = self.actor_parser.parse(clean_text, class_names)
        flow_steps = self.flow_parser.parse_flow_steps(clean_text, class_names)
        messages = self.flow_parser.parse_messages(clean_text, class_names)
        state_transitions = self.flow_parser.parse_state_transitions(clean_text, class_names)

        # 3. Build context
        context = UMLContext(
            classes=classes,
            relationships=relationships,
            actors=actors,
            flow_steps=flow_steps,
            messages=messages,
            state_transitions=state_transitions,
            raw_text=clean_text,
            system_name=system_name,
        )

        # 4. Validate
        context = self.validator.validate(context)

        # 5. Generate all diagram types
        diagrams = {}
        for diagram_id, generator in self.generators.items():
            try:
                plantuml_text = generator.generate(context)
                encoded = self.encoder.encode(plantuml_text)
                diagrams[diagram_id] = {
                    'plantuml': plantuml_text,
                    'svg_url': self.encoder.get_svg_url(encoded),
                    'png_url': self.encoder.get_png_url(encoded),
                }
            except Exception as e:
                logger.error(f"Error generating {diagram_id}: {e}", exc_info=True)
                error_puml = f"@startuml\nnote \"Error generating {diagram_id}: {str(e)}\" as N1\n@enduml"
                encoded = self.encoder.encode(error_puml)
                diagrams[diagram_id] = {
                    'plantuml': error_puml,
                    'svg_url': self.encoder.get_svg_url(encoded),
                    'png_url': self.encoder.get_png_url(encoded),
                }

        # 6. Build response
        return {
            'success': True,
            'diagrams': diagrams,
            'classes': [
                {
                    'name': c.name,
                    'attributes': [a.to_plantuml() for a in c.attributes],
                    'methods': [m.to_plantuml() for m in c.methods],
                    'stereotype': c.stereotype,
                    'confidence': c.confidence,
                }
                for c in context.classes
            ],
            'relationships': [
                {
                    'source': r.source,
                    'target': r.target,
                    'type': r.rel_type,
                    'label': r.label,
                    'multiplicity_src': r.multiplicity_src,
                    'multiplicity_tgt': r.multiplicity_tgt,
                    'confidence': r.confidence,
                }
                for r in context.relationships
            ],
            'actors': [
                {
                    'name': a.name,
                    'use_cases': a.use_cases,
                    'is_primary': a.is_primary,
                }
                for a in context.actors
            ],
            'confidence': context.confidence,
            'warnings': context.warnings,
            'system_name': context.system_name,
        }

    def get_diagram_types(self) -> List[Dict[str, str]]:
        """Get list of available diagram types."""
        return [
            {'id': did, 'name': info[0], 'description': info[1]}
            for did, info in self.DIAGRAM_TYPES.items()
        ]

    def get_example_text(self) -> str:
        """Get example requirement text."""
        return (
            "The University System manages students and courses. "
            "A student has a name, email, and student ID. "
            "Students can enroll in courses and view grades. "
            "A course has a title, code, and credit hours. "
            "Professors teach courses. Each professor has a name and department. "
            "The registrar manages enrollment. "
            "Enrollment depends on available seats."
        )
