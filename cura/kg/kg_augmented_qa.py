"""
KG-Augmented Question Answering.

Integrates all KG components to provide knowledge-augmented answers.
Based on DALK methodology for KG-augmented LLM inference.
"""

import os
import base64
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Optional, Any

from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_core.language_models.chat_models import BaseChatModel

from cura.llm import get_llm
from .kg_config import (
    KGConfig,
    KG_ENABLED,
    KG_ENTITY_EXTRACTION_ENABLED,
    KG_PATH_FINDING_ENABLED,
    KG_NEIGHBOR_RETRIEVAL_ENABLED,
    KG_RERANKING_ENABLED,
    MC_PATH_FINDING_ENABLED,
    select_kg,
    is_kg_enabled,
)
from .entity_extractor import ClinicalEntityExtractor, ExtractedEntity
from .entity_matcher import EntityMatcher, EntityMatch
from .graph_retriever import GraphRetriever, KGPath, KGNeighbor
from .knowledge_reranker import KnowledgeReranker, RerankedKnowledge


# =============================================================================
# Image Encoding Helpers
# =============================================================================

def encode_image_to_base64(image_path: str) -> str:
    """Encode an image file to base64 string."""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def get_image_media_type(image_path: str) -> str:
    """Get the media type for an image based on file extension."""
    ext = Path(image_path).suffix.lower()
    media_types = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".gif": "image/gif",
        ".webp": "image/webp",
    }
    return media_types.get(ext, "image/png")


def create_multimodal_content(text: str, image_path: str | None) -> list[dict] | str:
    """Create multimodal message content if image is available."""
    if not image_path:
        return text

    image_base64 = encode_image_to_base64(image_path)
    media_type = get_image_media_type(image_path)

    return [
        {
            "type": "image_url",
            "image_url": {
                "url": f"data:{media_type};base64,{image_base64}",
                "detail": "high"
            }
        },
        {
            "type": "text",
            "text": text
        }
    ]


# =============================================================================
# KG Context Data Structure
# =============================================================================

@dataclass
class KGContext:
    """Knowledge graph context for answering a question."""
    question: str
    extracted_entities: list[ExtractedEntity] = field(default_factory=list)
    matched_entities: list[EntityMatch] = field(default_factory=list)
    paths: list[KGPath] = field(default_factory=list)
    neighbors: list[KGNeighbor] = field(default_factory=list)
    path_knowledge: str = ""
    neighbor_knowledge: str = ""
    reranked_knowledge: RerankedKnowledge | None = None
    kg_config: KGConfig | None = None

    def get_knowledge_context(self) -> str:
        """Get combined knowledge context string."""
        parts = []

        if self.path_knowledge:
            parts.append("### Path-based Knowledge:")
            parts.append(self.path_knowledge)

        if self.neighbor_knowledge:
            parts.append("\n### Neighbor-based Knowledge:")
            parts.append(self.neighbor_knowledge)

        if self.reranked_knowledge and self.reranked_knowledge.reranked_triples:
            parts.append("\n### Key Knowledge Triples:")
            for t in self.reranked_knowledge.reranked_triples:
                parts.append(f"- {t}")

        return "\n".join(parts) if parts else ""

    def has_knowledge(self) -> bool:
        """Check if any knowledge was retrieved."""
        return bool(
            self.paths or
            self.neighbors or
            (self.reranked_knowledge and self.reranked_knowledge.reranked_triples)
        )


@dataclass
class KGAugmentedAnswer:
    """Result of KG-augmented question answering."""
    question: str
    answer: str
    reasoning: str = ""
    kg_context: KGContext | None = None
    kg_used: bool = False
    model: str = ""


# =============================================================================
# Answer Generation Prompts
# =============================================================================

ANSWER_WITH_KG_PROMPT = """You are a medical expert answering a clinical question.

Question: {question}

The following knowledge graph information may be relevant:
{kg_knowledge}

Instructions:
1. Consider the knowledge graph information IF it is relevant and accurate
2. Rely on your own medical knowledge if the KG information seems incomplete, irrelevant, or contradictory
3. Choose the best answer from the given options

Put your final answer in double brackets, like [[A]] or [[B]]."""


# =============================================================================
# KG-Augmented QA
# =============================================================================

class KGAugmentedQA:
    """
    Knowledge Graph Augmented Question Answering.

    Orchestrates the full pipeline:
    1. Entity extraction from question
    2. Entity matching to KG entities
    3. Path finding between matched entities
    4. Neighbor retrieval for context
    5. Knowledge reranking
    6. Answer generation with KG context
    """

    def __init__(
        self,
        llm: BaseChatModel | None = None,
        model: str | None = None,
        kg_config: KGConfig | None = None,
        entity_embeddings_path: str | None = None,
    ):
        """
        Initialize KG-Augmented QA.

        Args:
            llm: Pre-configured LLM instance
            model: Model name to use
            kg_config: KG configuration (if None, uses active config)
            entity_embeddings_path: Path to entity embeddings
        """
        self.model_name = model or os.getenv("CURA_LLM", "azure-gpt-4.1")

        if llm is not None:
            self.llm = llm
        else:
            self.llm = get_llm(model=self.model_name, temperature=0)

        self.kg_config = kg_config

        # Initialize components lazily
        self._entity_extractor: ClinicalEntityExtractor | None = None
        self._entity_matcher: EntityMatcher | None = None
        self._graph_retriever: GraphRetriever | None = None
        self._knowledge_reranker: KnowledgeReranker | None = None
        self._monte_carlo_retriever = None  # Lazy: MonteCarloRetriever

        self.entity_embeddings_path = entity_embeddings_path

    def _get_entity_extractor(self) -> ClinicalEntityExtractor:
        """Lazy load entity extractor."""
        if self._entity_extractor is None:
            self._entity_extractor = ClinicalEntityExtractor(
                llm=self.llm,
                kg_config=self.kg_config,
            )
        return self._entity_extractor

    def _get_entity_matcher(self) -> EntityMatcher:
        """Lazy load entity matcher."""
        if self._entity_matcher is None:
            self._entity_matcher = EntityMatcher(
                kg_config=self.kg_config,
                entity_embeddings_path=self.entity_embeddings_path,
            )
        return self._entity_matcher

    def _get_graph_retriever(self) -> GraphRetriever:
        """Lazy load graph retriever."""
        if self._graph_retriever is None:
            self._graph_retriever = GraphRetriever(kg_config=self.kg_config)
        return self._graph_retriever

    def _get_knowledge_reranker(self) -> KnowledgeReranker:
        """Lazy load knowledge reranker."""
        if self._knowledge_reranker is None:
            self._knowledge_reranker = KnowledgeReranker(llm=self.llm)
        return self._knowledge_reranker

    def _get_monte_carlo_retriever(self):
        """Lazy load Monte Carlo retriever."""
        if self._monte_carlo_retriever is None:
            from .monte_carlo_retriever import MonteCarloRetriever
            self._monte_carlo_retriever = MonteCarloRetriever(
                graph_retriever=self._get_graph_retriever(),
                kg_config=self.kg_config,
            )
        return self._monte_carlo_retriever

    def retrieve_kg_context(self, question: str) -> KGContext:
        """
        Retrieve knowledge graph context for a question.

        Args:
            question: The clinical question

        Returns:
            KGContext with retrieved knowledge
        """
        # Select appropriate KG
        if self.kg_config is None:
            self.kg_config = select_kg(question)

        context = KGContext(question=question, kg_config=self.kg_config)

        # Step 1: Extract entities
        if KG_ENTITY_EXTRACTION_ENABLED:
            try:
                extractor = self._get_entity_extractor()
                context.extracted_entities = extractor.extract(question)
                print(f"  Extracted {len(context.extracted_entities)} entities")
            except Exception as e:
                print(f"  Entity extraction failed: {e}")

        # Step 2: Match entities to KG
        if context.extracted_entities:
            try:
                matcher = self._get_entity_matcher()
                context.matched_entities = matcher.match(
                    context.extracted_entities,
                    top_k=2,
                    threshold=0.5,
                )
                print(f"  Matched {len(context.matched_entities)} entities")
            except Exception as e:
                print(f"  Entity matching failed: {e}")

        # Get matched entity names
        matched_names = [m.matched_entity for m in context.matched_entities]

        # Step 3: Find paths between entities
        if KG_PATH_FINDING_ENABLED and len(matched_names) >= 2:
            try:
                if MC_PATH_FINDING_ENABLED:
                    # Use Monte Carlo random walk path finding (all entity pairs)
                    mc_retriever = self._get_monte_carlo_retriever()
                    for name_a, name_b in combinations(matched_names, 2):
                        paths = mc_retriever.find_paths_monte_carlo(
                            name_a,
                            name_b,
                        )
                        context.paths.extend(paths)
                    print(f"  Found {len(context.paths)} paths (Monte Carlo)")
                else:
                    # Use standard shortest-path finding (all entity pairs)
                    retriever = self._get_graph_retriever()
                    for name_a, name_b in combinations(matched_names, 2):
                        paths = retriever.find_shortest_paths(
                            name_a,
                            name_b,
                        )
                        context.paths.extend(paths)
                    print(f"  Found {len(context.paths)} paths")
            except Exception as e:
                print(f"  Path finding failed: {e}")

        # Step 4: Get neighbors
        if KG_NEIGHBOR_RETRIEVAL_ENABLED and matched_names:
            try:
                retriever = self._get_graph_retriever()
                for entity in matched_names:
                    neighbors = retriever.get_neighbors(entity)
                    context.neighbors.extend(neighbors)
                print(f"  Retrieved {len(context.neighbors)} neighbor groups")
            except Exception as e:
                print(f"  Neighbor retrieval failed: {e}")

        # Convert to strings for reranking
        all_triples = []
        for path in context.paths:
            all_triples.append(path.to_string())
        for neighbor in context.neighbors:
            all_triples.append(neighbor.to_string())

        # Step 5: Rerank knowledge
        if KG_RERANKING_ENABLED and all_triples:
            try:
                reranker = self._get_knowledge_reranker()
                context.reranked_knowledge = reranker.rerank(
                    question, all_triples
                )
                print(f"  Reranked to {len(context.reranked_knowledge.reranked_triples)} triples")
            except Exception as e:
                print(f"  Reranking failed: {e}")

        # Build knowledge strings
        if context.paths:
            context.path_knowledge = "\n".join([p.to_string() for p in context.paths[:5]])
        if context.neighbors:
            context.neighbor_knowledge = "\n".join([n.to_string() for n in context.neighbors[:5]])

        return context

    def answer(
        self,
        question: str,
        patient_context: dict[str, Any] | None = None,
        use_kg: bool = True,
        image_path: str | None = None,
    ) -> KGAugmentedAnswer:
        """
        Answer a clinical question with KG augmentation.

        Args:
            question: The clinical question
            patient_context: Optional patient information
            use_kg: Whether to use KG augmentation
            image_path: Optional path to an image file for vision-based questions

        Returns:
            KGAugmentedAnswer with the response
        """
        print(f"\n[KG-Augmented QA] Processing question...")

        # Store image path for use in message generation
        self._current_image_path = image_path

        # Build full question with context
        full_question = question
        if patient_context:
            context_str = "\n".join([f"- {k}: {v}" for k, v in patient_context.items()])
            full_question = f"{question}\n\nPatient Context:\n{context_str}"

        # Retrieve KG context if enabled
        kg_context = None
        kg_knowledge = ""

        if use_kg and is_kg_enabled():
            print("  Retrieving KG context...")
            kg_context = self.retrieve_kg_context(question)
            kg_knowledge = kg_context.get_knowledge_context()

        # Generate answer
        if kg_knowledge:
            print("  Generating answer with KG context...")
            answer, reasoning = self._generate_answer_with_kg(full_question, kg_knowledge)
            kg_used = True
        else:
            print("  Generating answer without KG context...")
            answer, reasoning = self._generate_answer_direct(full_question)
            kg_used = False

        return KGAugmentedAnswer(
            question=question,
            answer=answer,
            reasoning=reasoning,
            kg_context=kg_context,
            kg_used=kg_used,
            model=self.model_name,
        )

    def _generate_answer_with_kg(
        self,
        question: str,
        kg_knowledge: str,
    ) -> tuple[str, str]:
        """Generate answer using KG knowledge in a single call."""
        prompt_text = ANSWER_WITH_KG_PROMPT.format(
            question=question,
            kg_knowledge=kg_knowledge,
        )

        # Create multimodal content if image is available
        image_path = getattr(self, '_current_image_path', None)
        prompt_content = create_multimodal_content(prompt_text, image_path)

        messages = [
            HumanMessage(content=prompt_content),
        ]

        try:
            response = self.llm.invoke(messages)
            answer = response.content
        except Exception as e:
            answer = f"Answer generation failed: {e}"

        return answer, answer

    def _generate_answer_direct(self, question: str) -> tuple[str, str]:
        """Generate answer without KG knowledge."""
        # Create multimodal content if image is available
        image_path = getattr(self, '_current_image_path', None)
        prompt_text = f"Question: {question}\n\nAnswer: Let's think step by step."
        prompt_content = create_multimodal_content(prompt_text, image_path)

        messages = [
            SystemMessage(content="You are an excellent medical AI assistant."),
            HumanMessage(content=prompt_content),
        ]

        try:
            response = self.llm.invoke(messages)
            reasoning = response.content
        except Exception as e:
            reasoning = f"Reasoning failed: {e}"

        # Final answer
        messages.append(AIMessage(content=reasoning))
        messages.append(HumanMessage(content="Based on the analysis, provide a concise final answer:"))

        try:
            response = self.llm.invoke(messages)
            answer = response.content
        except Exception as e:
            answer = f"Answer generation failed: {e}"

        return answer, reasoning

    async def answer_async(
        self,
        question: str,
        patient_context: dict[str, Any] | None = None,
        use_kg: bool = True,
    ) -> KGAugmentedAnswer:
        """Async version of answer."""
        import asyncio
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, self.answer, question, patient_context, use_kg
        )

    def close(self):
        """Clean up resources."""
        if self._graph_retriever:
            self._graph_retriever.close()


# =============================================================================
# Convenience Function
# =============================================================================

def answer_with_kg(
    question: str,
    patient_context: dict[str, Any] | None = None,
    model: str | None = None,
    use_kg: bool = True,
    image_path: str | None = None,
) -> KGAugmentedAnswer:
    """
    Convenience function for KG-augmented question answering.

    Args:
        question: The clinical question
        patient_context: Optional patient information
        model: Model to use
        use_kg: Whether to use KG augmentation
        image_path: Optional path to an image file for vision-based questions

    Returns:
        KGAugmentedAnswer

    Example:
        >>> result = answer_with_kg(
        ...     "Based on this chest X-ray, what abnormalities are present?",
        ...     image_path="/path/to/xray.png"
        ... )
        >>> print(result.answer)
    """
    qa = KGAugmentedQA(model=model)
    try:
        return qa.answer(question, patient_context, use_kg, image_path)
    finally:
        qa.close()


# =============================================================================
# Testing
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("KG-Augmented QA Test")
    print("=" * 60)

    test_question = "What are the key factors in Alzheimer's disease progression?"
    test_context = {"age": 75, "diagnosis": "MCI"}

    print(f"\nQuestion: {test_question}")
    print(f"Context: {test_context}")

    print("\n[Note: Full test requires LLM API and Neo4j connection]")
    print("[Skipping actual API calls in test mode]")

    # Demo output structure
    demo_result = KGAugmentedAnswer(
        question=test_question,
        answer="Alzheimer's disease progression involves multiple factors...",
        reasoning="Based on the KG knowledge, tau protein and amyloid beta...",
        kg_used=True,
        model="demo",
    )

    print(f"\nDemo Answer (kg_used={demo_result.kg_used}):")
    print(demo_result.answer[:200] + "...")
