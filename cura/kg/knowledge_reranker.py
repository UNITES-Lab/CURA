"""
Knowledge Reranker.

Uses LLM to rerank and filter retrieved knowledge for relevance.
Based on DALK methodology for self-knowledge retrieval reranking.
"""

import os
from dataclasses import dataclass
from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.language_models.chat_models import BaseChatModel

from cura.llm import get_llm
from .kg_config import KG_TOP_K_RERANK


# =============================================================================
# Reranking Prompts
# =============================================================================

RERANKING_PROMPT = """You are a medical knowledge relevance expert. Given a clinical question and knowledge graph triples, select and rank the most relevant triples.

Question: {question}

Knowledge Triples (entity -> relation -> entity format):
{triples}

Instructions:
1. Analyze each triple for relevance to answering the question
2. Select the top {top_k} most important and relevant triples
3. Rank them by relevance (most relevant first)
4. Output only the selected triples, one per line

Reranked Triples (most relevant first):"""

FILTERING_PROMPT = """You are a medical knowledge expert. Filter out noisy or irrelevant knowledge from the given triples that are not useful for answering the question.

Question: {question}

Knowledge Triples:
{triples}

Instructions:
1. Identify triples that are directly relevant to the question
2. Remove triples that are unrelated or provide no useful information
3. Keep triples that provide useful context or supporting information
4. Output only the relevant triples

Filtered Knowledge:"""


# =============================================================================
# Reranked Knowledge Data Structure
# =============================================================================

@dataclass
class RerankedKnowledge:
    """Represents reranked knowledge."""
    original_triples: list[str]
    reranked_triples: list[str]
    question: str
    method: str = "llm_rerank"  # llm_rerank, filter, or passthrough


# =============================================================================
# Knowledge Reranker
# =============================================================================

class KnowledgeReranker:
    """
    Reranks knowledge graph triples for relevance using LLM.

    Takes retrieved paths and neighbors and uses an LLM to select
    and rank the most relevant pieces of knowledge.
    """

    def __init__(
        self,
        llm: BaseChatModel | None = None,
        model: str | None = None,
    ):
        """
        Initialize the knowledge reranker.

        Args:
            llm: Pre-configured LLM instance
            model: Model name to use (if llm is None)
        """
        if llm is not None:
            self.llm = llm
        else:
            model = model or os.getenv("CURA_LLM", "azure-gpt-4.1")
            self.llm = get_llm(model=model, temperature=0.0)

    def rerank(
        self,
        question: str,
        triples: list[str],
        top_k: int | None = None,
    ) -> RerankedKnowledge:
        """
        Rerank knowledge triples for relevance to the question.

        Args:
            question: The clinical question
            triples: List of knowledge triples (as strings)
            top_k: Number of top triples to keep

        Returns:
            RerankedKnowledge object with selected triples
        """
        top_k = top_k or KG_TOP_K_RERANK

        if not triples:
            return RerankedKnowledge(
                original_triples=[],
                reranked_triples=[],
                question=question,
                method="passthrough",
            )

        # If fewer triples than top_k, return all
        if len(triples) <= top_k:
            return RerankedKnowledge(
                original_triples=triples,
                reranked_triples=triples,
                question=question,
                method="passthrough",
            )

        # Format triples for prompt
        triples_str = "\n".join([f"- {t}" for t in triples])

        prompt = RERANKING_PROMPT.format(
            question=question,
            triples=triples_str,
            top_k=top_k,
        )

        messages = [
            SystemMessage(content="You are a medical knowledge relevance expert."),
            HumanMessage(content=prompt),
        ]

        try:
            response = self.llm.invoke(messages)
            content = response.content.strip()

            # Parse response - extract lines that look like triples
            reranked = []
            for line in content.split("\n"):
                line = line.strip()
                if not line:
                    continue
                # Remove bullet points, numbers, etc.
                if line.startswith("-"):
                    line = line[1:].strip()
                elif line[0].isdigit() and "." in line[:3]:
                    line = line.split(".", 1)[1].strip()
                elif line.startswith("*"):
                    line = line[1:].strip()

                if line and "->" in line:
                    reranked.append(line)

            # Limit to top_k
            reranked = reranked[:top_k]

            return RerankedKnowledge(
                original_triples=triples,
                reranked_triples=reranked if reranked else triples[:top_k],
                question=question,
                method="llm_rerank",
            )

        except Exception as e:
            print(f"Reranking failed: {e}, returning original")
            return RerankedKnowledge(
                original_triples=triples,
                reranked_triples=triples[:top_k],
                question=question,
                method="passthrough",
            )

    def filter_noise(
        self,
        question: str,
        triples: list[str],
    ) -> RerankedKnowledge:
        """
        Filter out noisy/irrelevant knowledge.

        Args:
            question: The clinical question
            triples: List of knowledge triples

        Returns:
            RerankedKnowledge with filtered triples
        """
        if not triples:
            return RerankedKnowledge(
                original_triples=[],
                reranked_triples=[],
                question=question,
                method="filter",
            )

        triples_str = "\n".join([f"- {t}" for t in triples])

        prompt = FILTERING_PROMPT.format(
            question=question,
            triples=triples_str,
        )

        messages = [
            SystemMessage(content="You are a medical knowledge expert."),
            HumanMessage(content=prompt),
        ]

        try:
            response = self.llm.invoke(messages)
            content = response.content.strip()

            # Parse filtered triples
            filtered = []
            for line in content.split("\n"):
                line = line.strip()
                if not line:
                    continue
                if line.startswith("-"):
                    line = line[1:].strip()
                if line and "->" in line:
                    filtered.append(line)

            return RerankedKnowledge(
                original_triples=triples,
                reranked_triples=filtered if filtered else triples,
                question=question,
                method="filter",
            )

        except Exception as e:
            print(f"Filtering failed: {e}, returning original")
            return RerankedKnowledge(
                original_triples=triples,
                reranked_triples=triples,
                question=question,
                method="passthrough",
            )

    async def rerank_async(
        self,
        question: str,
        triples: list[str],
        top_k: int | None = None,
    ) -> RerankedKnowledge:
        """Async version of rerank."""
        import asyncio
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, self.rerank, question, triples, top_k
        )


# =============================================================================
# Convenience Function
# =============================================================================

def rerank_knowledge(
    question: str,
    triples: list[str],
    top_k: int = 5,
    model: str | None = None,
) -> RerankedKnowledge:
    """
    Convenience function to rerank knowledge.

    Args:
        question: The clinical question
        triples: List of knowledge triples
        top_k: Number of top triples to keep
        model: Model to use for reranking

    Returns:
        RerankedKnowledge object

    Example:
        >>> triples = [
        ...     "Alzheimer's -> associated_with -> tau",
        ...     "tau -> causes -> neurodegeneration",
        ...     "aspirin -> treats -> headache",
        ... ]
        >>> result = rerank_knowledge(
        ...     "What causes Alzheimer's disease?",
        ...     triples, top_k=2
        ... )
        >>> print(result.reranked_triples)
    """
    reranker = KnowledgeReranker(model=model)
    return reranker.rerank(question, triples, top_k=top_k)


# =============================================================================
# Testing
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Knowledge Reranker Test")
    print("=" * 60)

    # Demo data
    demo_triples = [
        "Alzheimer's disease -> associated_with -> tau protein",
        "tau protein -> causes -> neurodegeneration",
        "amyloid beta -> accumulates_in -> brain",
        "aspirin -> treats -> headache",
        "diabetes -> increases_risk -> Alzheimer's disease",
        "APOE4 -> risk_factor_for -> Alzheimer's disease",
    ]

    demo_question = "What are the key factors in Alzheimer's disease progression?"

    print(f"\nQuestion: {demo_question}")
    print("\nOriginal triples:")
    for t in demo_triples:
        print(f"  - {t}")

    # Note: Actual reranking requires LLM API
    print("\n[Skipping actual LLM call in test mode]")

    # Demo output structure
    demo_result = RerankedKnowledge(
        original_triples=demo_triples,
        reranked_triples=[
            "Alzheimer's disease -> associated_with -> tau protein",
            "tau protein -> causes -> neurodegeneration",
            "APOE4 -> risk_factor_for -> Alzheimer's disease",
        ],
        question=demo_question,
        method="demo",
    )

    print(f"\nReranked triples (demo):")
    for t in demo_result.reranked_triples:
        print(f"  - {t}")
