"""
Clinical Entity Extractor.

Extracts medical entities from clinical questions using LLM.
Based on DALK methodology for entity extraction.
"""

import os
import re
import json
from dataclasses import dataclass
from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.language_models.chat_models import BaseChatModel

from cura.llm import get_llm
from .kg_config import get_active_kg_config, KGConfig


# =============================================================================
# Entity Data Structure
# =============================================================================

@dataclass
class ExtractedEntity:
    """Represents an extracted entity."""
    name: str
    entity_type: str
    confidence: float = 1.0
    aliases: list[str] = None

    def __post_init__(self):
        if self.aliases is None:
            self.aliases = []


# =============================================================================
# Entity Extraction Prompts
# =============================================================================

ENTITY_EXTRACTION_PROMPT = """You are a medical entity extraction expert. Extract all biomedical entities from the following clinical question.

Entity Types to Extract:
{entity_types}

Question: {question}

Instructions:
1. Extract all medical/biomedical entities mentioned in the question
2. For each entity, provide its name and type
3. Include diseases, symptoms, drugs, genes, anatomical structures, lab tests, procedures
4. Be comprehensive but precise

Output Format (JSON array):
[
  {{"name": "entity name", "type": "entity type"}},
  ...
]

Extracted Entities:"""

# Simpler prompt for direct extraction (DALK-style)
SIMPLE_EXTRACTION_PROMPT = """Extract all the biomedicine-related entities from the following question and choices.
Output each entity in a single line with a serial number (1., 2., ...)

Question: {question}

The extracted entities are:"""


# =============================================================================
# Clinical Entity Extractor
# =============================================================================

class ClinicalEntityExtractor:
    """
    Extracts medical entities from clinical questions.

    Uses LLM to identify and extract biomedical entities that can be
    matched against a knowledge graph.
    """

    def __init__(
        self,
        llm: BaseChatModel | None = None,
        model: str | None = None,
        kg_config: KGConfig | None = None,
        use_simple_prompt: bool = False,
    ):
        """
        Initialize the entity extractor.

        Args:
            llm: Pre-configured LLM instance
            model: Model name to use (if llm is None)
            kg_config: KG configuration (for entity types)
            use_simple_prompt: Use simpler DALK-style prompt
        """
        if llm is not None:
            self.llm = llm
        else:
            model = model or os.getenv("CURA_LLM", "azure-gpt-4.1")
            self.llm = get_llm(model=model, temperature=0.0)

        self.kg_config = kg_config or get_active_kg_config()
        self.use_simple_prompt = use_simple_prompt

    def extract(self, question: str) -> list[ExtractedEntity]:
        """
        Extract entities from a clinical question.

        Args:
            question: The clinical question

        Returns:
            List of extracted entities
        """
        if self.use_simple_prompt:
            return self._extract_simple(question)
        else:
            return self._extract_structured(question)

    def _extract_structured(self, question: str) -> list[ExtractedEntity]:
        """Extract entities using structured JSON output."""
        entity_types = ", ".join(self.kg_config.entity_types) if self.kg_config.entity_types else "Disease, Symptom, Drug, Gene, Procedure, LabTest, Anatomy"

        prompt = ENTITY_EXTRACTION_PROMPT.format(
            entity_types=entity_types,
            question=question,
        )

        messages = [
            SystemMessage(content="You are a medical entity extraction expert. Output valid JSON only."),
            HumanMessage(content=prompt),
        ]

        try:
            response = self.llm.invoke(messages)
            content = response.content.strip()

            # Try to parse JSON
            # Handle potential markdown code blocks
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0].strip()
            elif "```" in content:
                content = content.split("```")[1].split("```")[0].strip()

            entities_data = json.loads(content)

            entities = []
            for item in entities_data:
                entity = ExtractedEntity(
                    name=item.get("name", ""),
                    entity_type=item.get("type", "Unknown"),
                )
                if entity.name:
                    entities.append(entity)

            return entities

        except (json.JSONDecodeError, Exception) as e:
            # Fallback to simple extraction
            print(f"Structured extraction failed: {e}, falling back to simple extraction")
            return self._extract_simple(question)

    def _extract_simple(self, question: str) -> list[ExtractedEntity]:
        """Extract entities using simple numbered list format (DALK-style)."""
        prompt = SIMPLE_EXTRACTION_PROMPT.format(question=question)

        messages = [
            HumanMessage(content=prompt),
        ]

        try:
            response = self.llm.invoke(messages)
            content = response.content.strip()

            # Parse numbered list
            entities = []
            lines = content.split("\n")

            for line in lines:
                line = line.strip()
                if not line:
                    continue

                # Try to extract entity from numbered line (e.g., "1. Hypertension")
                match = re.match(r"^\d+\.\s*(.+)$", line)
                if match:
                    entity_name = match.group(1).strip()
                    entity = ExtractedEntity(
                        name=entity_name,
                        entity_type="Unknown",  # Type not provided in simple format
                    )
                    entities.append(entity)

            return entities

        except Exception as e:
            print(f"Simple extraction failed: {e}")
            return []

    async def extract_async(self, question: str) -> list[ExtractedEntity]:
        """Async version of extract."""
        import asyncio
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.extract, question)


# =============================================================================
# Convenience Function
# =============================================================================

def extract_entities(
    question: str,
    model: str | None = None,
    use_simple_prompt: bool = False,
) -> list[ExtractedEntity]:
    """
    Convenience function to extract entities from a question.

    Args:
        question: The clinical question
        model: Model to use for extraction
        use_simple_prompt: Use simpler extraction prompt

    Returns:
        List of extracted entities

    Example:
        >>> entities = extract_entities(
        ...     "What medications treat hypertension in diabetic patients?"
        ... )
        >>> for e in entities:
        ...     print(f"{e.name} ({e.entity_type})")
    """
    extractor = ClinicalEntityExtractor(
        model=model,
        use_simple_prompt=use_simple_prompt,
    )
    return extractor.extract(question)


# =============================================================================
# Testing
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Clinical Entity Extractor Test")
    print("=" * 60)

    test_questions = [
        "What medications treat hypertension in diabetic patients?",
        "A 65-year-old with Alzheimer's disease presents with memory loss. What are the treatment options?",
        "What are the drug interactions between metformin and ACE inhibitors?",
    ]

    for q in test_questions:
        print(f"\nQuestion: {q}")
        print("-" * 40)

        # This will fail without LLM API configured, which is expected
        try:
            entities = extract_entities(q, use_simple_prompt=True)
            for e in entities:
                print(f"  - {e.name} ({e.entity_type})")
        except Exception as e:
            print(f"  [Skipped - LLM not configured: {e}]")
