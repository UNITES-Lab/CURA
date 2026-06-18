#!/usr/bin/env python3
"""
FastAPI Server for Clinical Orchestrator (CURA-based).

Provides REST API endpoints for the clinical orchestrator service,
powered by CURA's ReAct agent architecture.

Run with:
    uvicorn server:app --host 0.0.0.0 --port 8000 --reload

Or production:
    uvicorn server:app --host 0.0.0.0 --port 8000 --workers 4
"""

import os
import asyncio
import uuid
import shutil
import json
import time
from datetime import datetime, timedelta
import threading
from typing import Any
from contextlib import asynccontextmanager
from pathlib import Path

# Load environment variables
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from fastapi import FastAPI, HTTPException, Depends, Header, Request, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
import aiofiles

# Simple logger
import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# History bank for persistent user conversation storage
from cura.history import history_bank

# Expert panel for multi-expert discussion simulation
from cura.expert_panel import ExpertPanel, run_expert_discussion

# Bayesian belief aggregation for calibrated uncertainty
from cura.aggregation.bayesian import BayesianAggregator, BayesianResult

# Configuration for optional features
from cura.kg.kg_config import BAYESIAN_AGGREGATION_ENABLED

# Knowledge Graph augmentation
from cura.kg import (
    get_active_kg_config,
    ClinicalEntityExtractor,
    EntityMatcher,
    GraphRetriever,
    KnowledgeReranker,
    KGType,
)

# =============================================================================
# Configuration
# =============================================================================

# API Key for authentication (default for development)
API_KEY = os.getenv("ORCHESTRATOR_API_KEY", "")

# Request timeout in seconds (5 minutes for long-running tool calls)
REQUEST_TIMEOUT_SECONDS = int(os.getenv("REQUEST_TIMEOUT_SECONDS", "300"))

# Upload directory configuration
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", os.path.join(os.path.dirname(__file__), "uploads")))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# Allowed file extensions for medical imaging
ALLOWED_EXTENSIONS = {".nii", ".nii.gz", ".dcm", ".dicom", ".png", ".jpg", ".jpeg", ".json", ".csv"}

# Maximum file size (500MB for large CT scans)
MAX_FILE_SIZE = int(os.getenv("MAX_FILE_SIZE", str(500 * 1024 * 1024)))

# Auto-compression settings
AUTO_COMPRESS_MIN_MESSAGES = int(os.getenv("AUTO_COMPRESS_MIN_MESSAGES", "4"))  # Minimum messages before auto-compress
AUTO_COMPRESS_ENABLED = os.getenv("AUTO_COMPRESS_ENABLED", "true").lower() == "true"
AUTO_COMPRESS_TIMEOUT_MINUTES = int(os.getenv("AUTO_COMPRESS_TIMEOUT_MINUTES", "10"))  # Minutes of inactivity before compress


# =============================================================================
# Session Activity Tracking & Background Tasks
# =============================================================================

# Track session activity: session_id -> {"last_active": datetime, "user_id": str, "compressed": bool}
_session_activity: dict[str, dict] = {}
_session_activity_lock = threading.Lock()


def update_session_activity(session_id: str, user_id: str):
    """Update session last activity time."""
    with _session_activity_lock:
        _session_activity[session_id] = {
            "last_active": datetime.utcnow(),
            "user_id": user_id,
            "compressed": _session_activity.get(session_id, {}).get("compressed", False)
        }


def mark_session_compressed(session_id: str):
    """Mark session as already compressed."""
    with _session_activity_lock:
        if session_id in _session_activity:
            _session_activity[session_id]["compressed"] = True


async def check_and_compress_inactive_sessions():
    """
    Background task to check for inactive sessions and compress them.
    Runs periodically to find sessions inactive for AUTO_COMPRESS_TIMEOUT_MINUTES.
    """
    while True:
        try:
            await asyncio.sleep(60)  # Check every minute

            if not AUTO_COMPRESS_ENABLED:
                continue

            now = datetime.utcnow()
            timeout_delta = timedelta(minutes=AUTO_COMPRESS_TIMEOUT_MINUTES)

            sessions_to_compress = []
            with _session_activity_lock:
                for session_id, info in list(_session_activity.items()):
                    if info.get("compressed"):
                        continue
                    last_active = info.get("last_active")
                    if last_active and (now - last_active) >= timeout_delta:
                        sessions_to_compress.append((session_id, info.get("user_id")))

            for session_id, user_id in sessions_to_compress:
                await auto_compress_session_background(session_id, user_id)

        except Exception as e:
            logger.warning(f"Session inactivity check failed: {e}")


async def auto_compress_session_background(session_id: str, user_id: str):
    """
    Background task to auto-compress session to user profile.

    This runs when a session has been inactive for AUTO_COMPRESS_TIMEOUT_MINUTES.
    Extracts clinical information and saves to user's profile.
    """
    try:
        # Check if session has enough messages
        messages = history_bank.get_session_messages(session_id)
        if len(messages) < AUTO_COMPRESS_MIN_MESSAGES:
            logger.debug(f"Session {session_id} has only {len(messages)} messages, skipping auto-compress")
            mark_session_compressed(session_id)  # Mark to avoid repeated checks
            return

        # Run compression
        logger.info(f"Auto-compressing inactive session {session_id} for user {user_id}")
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            lambda: history_bank.compress_session_to_profile(
                session_id=session_id,
                user_id=user_id,
                llm_call=None
            )
        )

        if result.get("success"):
            logger.info(f"Auto-compression successful: {result.get('added_count', 0)} items added to profile")
        else:
            logger.debug(f"Auto-compression skipped: {result.get('reason', 'unknown')}")

        # Mark session as compressed
        mark_session_compressed(session_id)

    except Exception as e:
        logger.warning(f"Auto-compression background task failed: {e}")


# =============================================================================
# CURA Agent Wrapper
# =============================================================================

class CURARunner:
    """
    Wrapper for CURA's react agent to handle clinical orchestration.
    Integrates KG retrieval, expert panel discussion, and tool execution.
    """

    def __init__(self):
        """Initialize the CURA runner."""
        self._agent = None
        self._sessions: dict[str, list] = {}  # session_id -> message history
        self._initialized = False
        # KG components (initialized lazily)
        self._kg_entity_extractor = None
        self._kg_entity_matcher = None
        self._kg_graph_retriever = None
        self._kg_reranker = None
        self._kg_initialized = False

    def initialize(self):
        """Initialize the CURA agent."""
        if self._initialized:
            return

        try:
            from cura.agent.react import react
            from cura.config import CURAConfig

            # Create config with clinical settings
            config = CURAConfig()

            # Initialize the react agent
            self._agent = react(
                path=config.path,
                llm=config.llm,
                use_tool_retriever=config.use_tool_retriever,
                timeout_seconds=config.timeout_seconds,
            )

            # Configure the agent with clinical-appropriate settings
            self._agent.configure(
                plan=True,
                reflect=True,
                data_lake=False,
                library_access=True,
            )

            self._initialized = True
            logger.info("CURA agent initialized successfully")

        except Exception as e:
            logger.error(f"Failed to initialize CURA agent: {e}")
            raise

    def initialize_kg(self):
        """Initialize KG components for knowledge graph augmentation."""
        if self._kg_initialized:
            return

        try:
            kg_config = get_active_kg_config()

            if kg_config is None or kg_config.kg_type == KGType.NONE:
                logger.info("KG augmentation disabled (no active KG)")
                return

            # Initialize components
            self._kg_entity_extractor = ClinicalEntityExtractor()
            self._kg_entity_matcher = EntityMatcher(kg_config=kg_config)
            self._kg_graph_retriever = GraphRetriever(kg_config=kg_config)
            self._kg_reranker = KnowledgeReranker()

            self._kg_initialized = True
            logger.info(f"KG components initialized with {kg_config.kg_type.value}")

        except Exception as e:
            logger.warning(f"Failed to initialize KG components: {e}")
            # Continue without KG - it's optional

    def retrieve_kg_context(self, question: str, top_k: int = 10) -> dict[str, Any]:
        """
        Retrieve knowledge graph context for a question.

        Args:
            question: The user's question
            top_k: Number of top knowledge triples to return

        Returns:
            Dictionary with extracted entities, matched entities, and knowledge triples
        """
        if not self._kg_initialized:
            self.initialize_kg()

        if not self._kg_initialized:
            return {
                "extracted_entities": [],
                "matched_entities": [],
                "knowledge_triples": [],
                "kg_type": "",
                "retrieval_time_ms": 0,
            }

        start_time = time.time()

        try:
            # Step 1: Extract entities from question
            extracted_entities = self._kg_entity_extractor.extract_simple(question)
            logger.info(f"Extracted entities: {extracted_entities}")

            if not extracted_entities:
                return {
                    "extracted_entities": [],
                    "matched_entities": [],
                    "knowledge_triples": [],
                    "kg_type": get_active_kg_config().kg_type.value if get_active_kg_config() else "",
                    "retrieval_time_ms": int((time.time() - start_time) * 1000),
                }

            # Step 2: Match entities to KG
            matched_entities = self._kg_entity_matcher.match_entities(
                extracted_entities, top_k=3
            )
            matched_entity_names = [m["entity"] for m in matched_entities]
            logger.info(f"Matched entities: {matched_entity_names}")

            # Step 3: Retrieve neighbors from graph
            all_triples = []
            for entity in matched_entity_names:
                neighbors = self._kg_graph_retriever.get_neighbors(entity, max_depth=1)
                for neighbor in neighbors:
                    if isinstance(neighbor, dict) and "relation" in neighbor:
                        all_triples.append({
                            "head": entity,
                            "relation": neighbor.get("relation", ""),
                            "tail": neighbor.get("entity", ""),
                        })
                    elif isinstance(neighbor, tuple) and len(neighbor) == 3:
                        all_triples.append({
                            "head": neighbor[0],
                            "relation": neighbor[1],
                            "tail": neighbor[2],
                        })

            # Step 4: Rerank triples by relevance
            if all_triples:
                ranked_triples = self._kg_reranker.rerank(
                    question=question,
                    triples=all_triples,
                    top_k=top_k
                )
            else:
                ranked_triples = []

            retrieval_time_ms = int((time.time() - start_time) * 1000)

            return {
                "extracted_entities": extracted_entities,
                "matched_entities": matched_entity_names,
                "knowledge_triples": [
                    {
                        "head": t.get("head", t[0] if isinstance(t, tuple) else ""),
                        "relation": t.get("relation", t[1] if isinstance(t, tuple) else ""),
                        "tail": t.get("tail", t[2] if isinstance(t, tuple) else ""),
                        "score": t.get("score", 0.0),
                    }
                    for t in ranked_triples
                ],
                "kg_type": get_active_kg_config().kg_type.value if get_active_kg_config() else "",
                "retrieval_time_ms": retrieval_time_ms,
            }

        except Exception as e:
            logger.error(f"KG retrieval failed: {e}")
            return {
                "extracted_entities": [],
                "matched_entities": [],
                "knowledge_triples": [],
                "kg_type": "",
                "retrieval_time_ms": int((time.time() - start_time) * 1000),
            }

    def get_tool_count(self) -> int:
        """Get the number of available tools."""
        if self._agent and hasattr(self._agent, 'tools'):
            return len(self._agent.tools)
        return 0

    def get_tools(self) -> list[dict]:
        """Get list of available tools."""
        if not self._agent:
            return []

        tools = []
        for tool in self._agent.tools:
            tools.append({
                "name": getattr(tool, "name", "unknown"),
                "description": getattr(tool, "description", "")[:200],
            })
        return tools

    async def run_turn(
        self,
        user_message: str,
        session_id: str | None = None,
        user_role: str = "physician",
        patient_context: dict[str, Any] | None = None,
        profile_context: str = "",
        chat_history: list | None = None,
        use_kg: bool = True,
        use_expert_panel: bool = True,
        num_experts: int = 2,
        use_bayesian: bool = False,
    ) -> dict[str, Any]:
        """
        Run a single turn of conversation with integrated KG retrieval and expert panel.

        Flow:
        1. KG Retrieval (if use_kg=True): Extract entities -> Match to KG -> Retrieve triples
        2. Expert Panel (if use_expert_panel=True): Multi-agent discussion for clinical questions
        3. Tool Execution: ReAct agent executes tools with KG and expert context

        Args:
            user_message: The user's message
            session_id: Optional session ID for multi-turn conversation
            user_role: The user's role
            patient_context: Optional patient context
            profile_context: User profile summary for context
            chat_history: Optional list of previous messages in the session
            use_kg: Whether to use KG augmentation (default: True)
            use_expert_panel: Whether to use multi-expert discussion panel (default: True)
            num_experts: Number of experts in the panel (1-5)
            use_bayesian: Whether to use Bayesian belief aggregation (default: False)

        Returns:
            Response dictionary with session_id, response, kg_context, expert opinions, and tool_results
        """
        if not self._initialized:
            self.initialize()

        # Generate or use existing session ID
        if session_id is None:
            session_id = str(uuid.uuid4())

        # Initialize result structure
        kg_context = {
            "extracted_entities": [],
            "matched_entities": [],
            "knowledge_triples": [],
            "kg_type": "",
            "retrieval_time_ms": 0,
        }
        expert_opinions = []
        panel_synthesis = ""

        try:
            # =================================================================
            # Step 1: KG Retrieval (if enabled)
            # =================================================================
            if use_kg:
                logger.info("Starting KG retrieval...")
                loop = asyncio.get_event_loop()
                kg_context = await loop.run_in_executor(
                    None,
                    self.retrieve_kg_context,
                    user_message,
                    10,  # top_k
                )
                logger.info(f"KG retrieval completed: {len(kg_context.get('knowledge_triples', []))} triples found")

            # =================================================================
            # Step 1.5: Extract Image Preview for Multimodal Input
            # =================================================================
            image_preview_path = None
            attached_files = patient_context.get("attached_files", []) if patient_context else []
            if attached_files:
                image_preview_path = get_first_image_preview(attached_files)
                if image_preview_path:
                    logger.info(f"Extracted image preview for multimodal input: {image_preview_path}")

            # =================================================================
            # Step 2: Expert Panel Discussion (if enabled)
            # =================================================================
            bayesian_data = {"enabled": False, "uncertainty": 0.0, "confidence": 0.0}
            if use_expert_panel:
                logger.info(f"Starting expert panel discussion with {num_experts} experts (bayesian={use_bayesian})...")
                expert_result = await self._run_expert_panel(
                    user_message=user_message,
                    session_id=session_id,
                    user_role=user_role,
                    patient_context=patient_context,
                    profile_context=profile_context,
                    num_experts=num_experts,
                    kg_context=kg_context,  # Pass KG context to experts
                    image_path=image_preview_path,  # Pass image for vision analysis
                    use_bayesian=use_bayesian,
                )
                expert_opinions = expert_result.get("expert_opinions", [])
                panel_synthesis = expert_result.get("panel_synthesis", "")
                bayesian_data = expert_result.get("bayesian", {"enabled": False, "uncertainty": 0.0, "confidence": 0.0})
                logger.info(f"Expert panel completed: {len(expert_opinions)} opinions")

            # =================================================================
            # Step 3: Build Context-Enriched Prompt
            # =================================================================
            full_prompt = self._build_prompt(
                user_message=user_message,
                user_role=user_role,
                patient_context=patient_context,
                profile_context=profile_context,
                kg_context=kg_context,
                expert_synthesis=panel_synthesis,
            )

            # =================================================================
            # Step 4: Run ReAct Agent with Full Context
            # =================================================================
            logger.info("Running ReAct agent...")
            if image_preview_path:
                logger.info(f"ReAct agent will receive image: {image_preview_path}")
            if chat_history:
                logger.info(f"ReAct agent will receive {len(chat_history)} historical messages")
            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                None,
                lambda: self._run_agent_sync(
                    full_prompt,
                    image_path=image_preview_path,
                    chat_history=chat_history
                ),
            )
            logger.info("ReAct agent completed")

            return {
                "session_id": session_id,
                "response": response,
                "intent": self._detect_intent(user_message),
                "tool_results": [],  # TODO: Extract tool results from agent log
                "state": {},
                "structured_findings": {},
                "judge": {"passed": True},
                "kg_context": kg_context,
                "expert_opinions": expert_opinions,
                "panel_synthesis": panel_synthesis,
                "bayesian": bayesian_data,
            }

        except Exception as e:
            logger.error(f"Agent execution failed: {e}")
            return {
                "session_id": session_id,
                "response": f"I apologize, but I encountered an error while processing your request: {str(e)}",
                "intent": "error",
                "tool_results": [],
                "state": {},
                "structured_findings": {},
                "judge": {"passed": False},
                "kg_context": kg_context,
                "expert_opinions": expert_opinions,
                "panel_synthesis": panel_synthesis,
                "bayesian": {"enabled": False, "uncertainty": 0.0, "confidence": 0.0},
            }

    async def _run_expert_panel(
        self,
        user_message: str,
        session_id: str,
        user_role: str,
        patient_context: dict[str, Any] | None,
        profile_context: str,
        num_experts: int,
        kg_context: dict[str, Any] | None = None,
        image_path: str | None = None,
        use_bayesian: bool = False,
    ) -> dict[str, Any]:
        """
        Run a multi-expert discussion panel with optional Bayesian aggregation.

        Args:
            user_message: The clinical question
            session_id: Session ID
            user_role: User's role
            patient_context: Patient context
            profile_context: User profile context
            num_experts: Number of experts to include
            kg_context: Knowledge Graph context to inform experts
            image_path: Optional path to an image for vision-based analysis
            use_bayesian: Whether to use Bayesian belief aggregation for calibrated uncertainty

        Returns:
            Response with expert opinions, synthesis, and optional Bayesian uncertainty
        """
        try:
            logger.info(f"Starting expert panel discussion with {num_experts} experts (bayesian={use_bayesian})")

            # Add profile context and KG context to patient context
            full_context = dict(patient_context or {})
            if profile_context:
                full_context["profile_summary"] = profile_context

            # Add KG knowledge to context for experts
            if kg_context and kg_context.get("knowledge_triples"):
                kg_knowledge = []
                for triple in kg_context["knowledge_triples"][:5]:  # Top 5 for experts
                    kg_knowledge.append(f"{triple['head']} - {triple['relation']} - {triple['tail']}")
                if kg_knowledge:
                    full_context["knowledge_graph_evidence"] = kg_knowledge

            # Run the expert panel in a separate thread
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                None,
                lambda: run_expert_discussion(
                    question=user_message,
                    patient_context=full_context if full_context else None,
                    num_experts=num_experts,
                    include_moderator=True,
                    image_path=image_path,
                )
            )

            # Format expert opinions for response
            expert_opinions = [
                {
                    "expert_name": op["expert_name"],
                    "expert_title": op["expert_title"],
                    "specialty": op["specialty"],
                    "response": op["response"],
                    "order": op["order"],
                    "weight": op.get("weight", 1.0),
                }
                for op in result.get("expert_opinions", [])
            ]

            # Build the final response combining synthesis and summary
            synthesis = result.get("synthesis", "")
            summary = result.get("discussion_summary", "")

            # Bayesian aggregation results (defaults)
            bayesian_data = {
                "enabled": False,
                "uncertainty": 0.0,
                "confidence": 0.0,
                "posterior_probabilities": {},
                "safety_flag": False,
                "safety_concern": "",
            }

            # Run Bayesian aggregation if enabled
            if use_bayesian or BAYESIAN_AGGREGATION_ENABLED:
                try:
                    aggregator = BayesianAggregator()
                    # For open-ended questions, we don't have fixed choices
                    # Use a simplified approach: extract consensus level from expert opinions
                    # For MCQ-style questions (detected by synthesis content), extract choices
                    import re
                    # Check if this looks like a multiple choice question
                    choice_pattern = r'\b([A-D])\)'
                    choices_found = re.findall(choice_pattern, user_message)
                    if choices_found:
                        choices = sorted(set(choices_found))
                        bayesian_result = aggregator.aggregate(result, choices)
                        bayesian_data = {
                            "enabled": True,
                            "uncertainty": bayesian_result.uncertainty,
                            "confidence": bayesian_result.confidence,
                            "posterior_probabilities": bayesian_result.posterior_probabilities,
                            "safety_flag": bayesian_result.safety_flag,
                            "safety_concern": bayesian_result.safety_concern,
                            "selected_answer": bayesian_result.selected_answer,
                        }
                        logger.info(f"Bayesian aggregation: conf={bayesian_result.confidence:.2f}, "
                                    f"uncertainty={bayesian_result.uncertainty:.2f}")
                    else:
                        # For open-ended questions, compute uncertainty from safety veto
                        safety_veto = result.get("safety_veto", {})
                        bayesian_data = {
                            "enabled": True,
                            "uncertainty": 0.5 if safety_veto.get("triggered") else 0.2,
                            "confidence": 0.5 if safety_veto.get("triggered") else 0.8,
                            "posterior_probabilities": {},
                            "safety_flag": safety_veto.get("triggered", False),
                            "safety_concern": safety_veto.get("reason", ""),
                        }
                except Exception as e:
                    logger.warning(f"Bayesian aggregation failed: {e}")

            # Format the response text for display
            response_parts = []
            if synthesis:
                response_parts.append(synthesis)
            if summary:
                response_parts.append(f"\n\n---\n{summary}")

            final_response = "\n".join(response_parts) if response_parts else "Expert panel discussion completed."

            logger.info(f"Expert panel completed: {len(expert_opinions)} opinions generated")

            return {
                "session_id": session_id,
                "response": final_response,
                "intent": "expert_panel_discussion",
                "tool_results": [],
                "state": {},
                "structured_findings": {},
                "judge": {"passed": True},
                "expert_opinions": expert_opinions,
                "panel_synthesis": synthesis,
                "bayesian": bayesian_data,
            }

        except Exception as e:
            logger.error(f"Expert panel execution failed: {e}")
            return {
                "session_id": session_id,
                "response": f"Expert panel discussion failed: {str(e)}",
                "intent": "error",
                "tool_results": [],
                "state": {},
                "structured_findings": {},
                "judge": {"passed": False},
                "expert_opinions": [],
                "panel_synthesis": "",
                "bayesian": {"enabled": False, "uncertainty": 0.0, "confidence": 0.0},
            }

    def _build_prompt(
        self,
        user_message: str,
        user_role: str,
        patient_context: dict[str, Any] | None,
        profile_context: str = "",
        kg_context: dict[str, Any] | None = None,
        expert_synthesis: str = "",
    ) -> str:
        """Build the full prompt with all available context (KG, experts, profile)."""
        prompt_parts = []

        # Add role context
        prompt_parts.append(f"[User Role: {user_role}]")

        # Add user profile/history summary if available
        if profile_context:
            prompt_parts.append(f"\n{profile_context}")

        # Add patient context if provided
        if patient_context:
            context_str = json.dumps(patient_context, indent=2, default=str)
            prompt_parts.append(f"\n[Patient Context]\n{context_str}\n")

        # Add Knowledge Graph context if available
        if kg_context and kg_context.get("knowledge_triples"):
            kg_parts = ["\n[Knowledge Graph Evidence]"]
            kg_parts.append(f"Source: {kg_context.get('kg_type', 'Unknown KG')}")
            kg_parts.append(f"Matched Entities: {', '.join(kg_context.get('matched_entities', []))}")
            kg_parts.append("Relevant Knowledge:")
            for triple in kg_context["knowledge_triples"][:10]:  # Top 10 triples
                kg_parts.append(f"  - {triple['head']} --[{triple['relation']}]--> {triple['tail']}")
            prompt_parts.append("\n".join(kg_parts))

        # Add expert panel synthesis if available
        if expert_synthesis:
            prompt_parts.append(f"\n[Expert Panel Consensus]\n{expert_synthesis}\n")

        # Add the user's message
        prompt_parts.append(f"\n[Question]\n{user_message}")

        # Add instruction to use the provided context
        if kg_context and kg_context.get("knowledge_triples"):
            prompt_parts.append("\n[Instruction: Use the Knowledge Graph evidence and expert consensus above to inform your response. Cite relevant knowledge when applicable.]")

        return "\n".join(prompt_parts)

    def _run_agent_sync(
        self,
        prompt: str,
        image_path: str | None = None,
        chat_history: list | None = None
    ) -> str:
        """Run the agent synchronously.

        Args:
            prompt: The text prompt for the agent
            image_path: Optional path to an image for multimodal input
            chat_history: Optional list of previous messages in the session
        """
        try:
            self._agent.go(prompt, image_path=image_path, chat_history=chat_history)

            # Extract the final response from the agent's log
            if self._agent.log:
                # Get the last non-tool message
                for entry in reversed(self._agent.log):
                    if isinstance(entry, str) and not entry.startswith("Tool:"):
                        return entry

            return "I was unable to generate a response. Please try rephrasing your question."

        except Exception as e:
            logger.error(f"Agent run failed: {e}")
            raise

    def _detect_intent(self, message: str) -> str:
        """Simple intent detection based on keywords."""
        message_lower = message.lower()

        if any(word in message_lower for word in ["risk", "assessment", "predict"]):
            return "risk_assessment"
        elif any(word in message_lower for word in ["medication", "drug", "therapy", "prescribe"]):
            return "medication"
        elif any(word in message_lower for word in ["lab", "test", "result", "imaging"]):
            return "laboratory"
        elif any(word in message_lower for word in ["genetic", "gene", "hereditary", "mutation"]):
            return "genetics"
        elif any(word in message_lower for word in ["note", "document", "summary", "report"]):
            return "note_drafting"
        elif any(word in message_lower for word in ["calculate", "score", "formula"]):
            return "calculation"
        else:
            return "general"


# =============================================================================
# Lifespan Management
# =============================================================================

# Global runner instance
runner: CURARunner | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifespan."""
    global runner

    logger.info("Starting Clinical Orchestrator API server (CURA-based)...")

    # Initialize runner on startup
    runner = CURARunner()
    try:
        runner.initialize()
        tool_count = runner.get_tool_count()
        logger.info(f"Server initialized with {tool_count} tools")
    except Exception as e:
        logger.error(f"Failed to initialize runner: {e}")
        # Continue anyway - tools may still work

    # Start background task for session inactivity compression
    if AUTO_COMPRESS_ENABLED:
        compression_task = asyncio.create_task(check_and_compress_inactive_sessions())
        logger.info(f"Auto-compression enabled: sessions will be compressed after {AUTO_COMPRESS_TIMEOUT_MINUTES} minutes of inactivity")

    yield

    # Cleanup on shutdown
    if AUTO_COMPRESS_ENABLED and 'compression_task' in locals():
        compression_task.cancel()
    logger.info("Shutting down Clinical Orchestrator API server...")


# =============================================================================
# FastAPI App
# =============================================================================

app = FastAPI(
    title="Clinical Orchestrator API (CURA)",
    description="""
    A conversational Clinical Orchestrator Agent for healthcare AI assistance.
    Powered by CURA's ReAct agent architecture.

    ## Features
    - Multi-turn conversation support
    - Risk assessment tools (cardiovascular, genetic)
    - Medical calculations (BMI, eGFR, MELD)
    - Drug information and ICD-10 lookup
    - Literature search (PubMed, Wikipedia)
    - Clinical note drafting

    ## Authentication
    All endpoints require an API key passed via the `X-API-Key` header.
    """,
    version="2.0.0",
    lifespan=lifespan,
)

# CORS middleware for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =============================================================================
# Request/Response Models
# =============================================================================

class ChatRequest(BaseModel):
    """Request model for chat endpoint."""
    message: str = Field(..., description="User's message or clinical question")
    session_id: str | None = Field(None, description="Session ID for multi-turn conversation")
    user_id: str = Field("default_user", description="User ID for history tracking")
    user_role: str = Field("physician", description="User role: physician, researcher, coordinator")
    patient_context: dict[str, Any] = Field(default_factory=dict, description="Patient clinical context")
    attached_files: list[str] = Field(default_factory=list, description="List of attached file IDs")
    # KG augmentation settings
    use_kg: bool = Field(True, description="Use Knowledge Graph augmentation for answers")
    # Expert panel settings
    use_expert_panel: bool = Field(True, description="Use multi-expert discussion panel")
    num_experts: int = Field(2, description="Number of experts in the panel (1-5)", ge=1, le=5)
    # Bayesian aggregation settings
    use_bayesian: bool = Field(False, description="Use Bayesian belief aggregation for calibrated uncertainty")


class ToolResult(BaseModel):
    """Tool execution result."""
    tool_name: str
    ok: bool
    data: Any | None = None
    error: str | None = None
    latency_ms: int = 0


class ExpertOpinion(BaseModel):
    """Individual expert opinion in panel discussion."""
    expert_name: str
    expert_title: str
    specialty: str
    response: str
    order: int


class KGTriple(BaseModel):
    """Knowledge Graph triple (subject-relation-object)."""
    head: str
    relation: str
    tail: str
    score: float = 0.0


class KGContext(BaseModel):
    """Knowledge Graph context for response."""
    extracted_entities: list[str] = []
    matched_entities: list[str] = []
    knowledge_triples: list[KGTriple] = []
    kg_type: str = ""
    retrieval_time_ms: int = 0


class BayesianData(BaseModel):
    """Bayesian belief aggregation results."""
    enabled: bool = False
    uncertainty: float = Field(0.0, description="Normalized Shannon entropy (0=certain, 1=uniform)")
    confidence: float = Field(0.0, description="Confidence in selected answer")
    posterior_probabilities: dict[str, float] = Field(default_factory=dict, description="Posterior probabilities per choice")
    safety_flag: bool = Field(False, description="Whether safety concern was detected")
    safety_concern: str = Field("", description="Safety concern description if any")


class ChatResponse(BaseModel):
    """Response model for chat endpoint."""
    session_id: str = Field(..., description="Session ID for continuation")
    response: str = Field(..., description="Assistant's response")
    intent: str = Field("", description="Detected intent")
    tool_results: list[ToolResult] = Field(default_factory=list, description="Tool execution results")
    clinical_summary: str = Field("", description="Clinical summary if available")
    recommendations: list[str] = Field(default_factory=list, description="Clinical recommendations")
    structured_findings: dict[str, Any] = Field(default_factory=dict, description="Structured findings")
    judge_passed: bool = Field(True, description="Quality check result")
    # KG augmentation results
    kg_context: KGContext = Field(default_factory=KGContext, description="Knowledge Graph context used for answer")
    # Expert panel results
    expert_opinions: list[ExpertOpinion] = Field(default_factory=list, description="Expert panel opinions")
    panel_synthesis: str = Field("", description="Synthesized recommendation from expert panel")
    # Bayesian aggregation results
    bayesian: BayesianData = Field(default_factory=BayesianData, description="Bayesian belief aggregation results")


class ToolInfo(BaseModel):
    """Tool information model."""
    name: str
    description: str
    tool_type: str = "CURA Tool"


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    timestamp: str
    version: str
    tools_loaded: int


class ErrorResponse(BaseModel):
    """Error response model."""
    error: str
    detail: str | None = None
    timestamp: str


class FileInfo(BaseModel):
    """File information model."""
    id: str
    filename: str
    original_filename: str
    file_type: str
    size_bytes: int
    size_human: str
    uploaded_at: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class FileUploadResponse(BaseModel):
    """File upload response model."""
    success: bool
    file: FileInfo | None = None
    error: str | None = None


class FileListResponse(BaseModel):
    """File list response model."""
    files: list[FileInfo]
    total_count: int
    total_size_bytes: int


# =============================================================================
# File Utilities
# =============================================================================

def get_file_extension(filename: str) -> str:
    """Get file extension, handling .nii.gz specially."""
    if filename.lower().endswith('.nii.gz'):
        return '.nii.gz'
    return Path(filename).suffix.lower()


def is_allowed_file(filename: str) -> bool:
    """Check if file extension is allowed."""
    ext = get_file_extension(filename)
    return ext in ALLOWED_EXTENSIONS


def human_readable_size(size_bytes: int) -> str:
    """Convert bytes to human readable size."""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} TB"


def generate_file_id() -> str:
    """Generate a unique file ID."""
    return f"{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"


async def get_nifti_metadata(file_path: Path) -> dict[str, Any]:
    """Extract metadata from NIfTI file."""
    try:
        import nibabel as nib

        img = nib.load(str(file_path))
        header = img.header
        data_shape = img.shape

        dimensions = [int(d) for d in data_shape]
        voxel_size = [float(v) for v in header.get_zooms()[:3]] if hasattr(header, 'get_zooms') else [1.0, 1.0, 1.0]

        return {
            "dimensions": dimensions,
            "voxel_size": voxel_size,
            "data_type": str(header.get_data_dtype()),
            "num_slices": int(data_shape[2]) if len(data_shape) >= 3 else 1,
            "viewer_type": "volumetric",
        }
    except Exception as e:
        logger.warning(f"Failed to extract NIfTI metadata: {e}")
        return {}


async def get_dicom_metadata(file_path: Path) -> dict[str, Any]:
    """Extract metadata from DICOM file."""
    try:
        import pydicom

        ds = pydicom.dcmread(str(file_path), stop_before_pixels=True)

        metadata = {
            "viewer_type": "dicom",
            "modality": getattr(ds, 'Modality', 'Unknown'),
            "patient_name": str(getattr(ds, 'PatientName', 'Unknown')),
            "study_description": getattr(ds, 'StudyDescription', ''),
            "series_description": getattr(ds, 'SeriesDescription', ''),
        }

        # Get image dimensions
        rows = getattr(ds, 'Rows', 0)
        cols = getattr(ds, 'Columns', 0)
        metadata["dimensions"] = [int(cols), int(rows)]

        # Check for multi-frame (like ECHO videos)
        num_frames = int(getattr(ds, 'NumberOfFrames', 1))
        metadata["num_frames"] = num_frames
        metadata["is_multiframe"] = num_frames > 1

        # Window settings
        metadata["window_center"] = float(getattr(ds, 'WindowCenter', 40) if not isinstance(getattr(ds, 'WindowCenter', 40), pydicom.multival.MultiValue) else getattr(ds, 'WindowCenter', [40])[0])
        metadata["window_width"] = float(getattr(ds, 'WindowWidth', 400) if not isinstance(getattr(ds, 'WindowWidth', 400), pydicom.multival.MultiValue) else getattr(ds, 'WindowWidth', [400])[0])

        return metadata
    except Exception as e:
        logger.warning(f"Failed to extract DICOM metadata: {e}")
        return {"viewer_type": "dicom"}


async def get_image_metadata(file_path: Path) -> dict[str, Any]:
    """Extract metadata from regular image file (PNG, JPG, etc.)."""
    try:
        from PIL import Image

        with Image.open(str(file_path)) as img:
            width, height = img.size
            return {
                "viewer_type": "image",
                "dimensions": [width, height],
                "mode": img.mode,
                "format": img.format,
            }
    except Exception as e:
        logger.warning(f"Failed to extract image metadata: {e}")
        return {"viewer_type": "image"}


# =============================================================================
# Image Preview Extraction for Multimodal Input
# =============================================================================

def extract_preview_image(file_path: str, file_type: str, output_dir: Path | None = None) -> str | None:
    """
    Extract a preview image from various file types for multimodal LLM input.

    For regular images (PNG, JPG): returns the original path
    For NIfTI files: extracts middle slice and saves as PNG
    For DICOM files: extracts first/middle frame and saves as PNG

    Args:
        file_path: Path to the file
        file_type: File extension (e.g., '.png', '.nii', '.dcm')
        output_dir: Directory to save extracted previews (defaults to UPLOAD_DIR/previews)

    Returns:
        Path to the preview image, or None if extraction fails
    """
    if output_dir is None:
        output_dir = UPLOAD_DIR / "previews"
    output_dir.mkdir(parents=True, exist_ok=True)

    file_path = Path(file_path)

    # Regular images - return as-is
    if file_type in {'.png', '.jpg', '.jpeg', '.gif', '.webp'}:
        return str(file_path)

    # NIfTI files - extract middle slice
    if file_type in {'.nii', '.nii.gz'}:
        return _extract_nifti_preview(file_path, output_dir)

    # DICOM files - extract frame
    if file_type in {'.dcm', '.dicom'}:
        return _extract_dicom_preview(file_path, output_dir)

    return None


def _extract_nifti_preview(file_path: Path, output_dir: Path) -> str | None:
    """Extract middle axial slice from NIfTI file."""
    try:
        import nibabel as nib
        import numpy as np
        from PIL import Image

        img = nib.load(str(file_path))
        data = img.get_fdata()

        # Get middle slice along each axis and create a 3-panel view
        if len(data.shape) >= 3:
            # Get middle indices
            mid_x = data.shape[0] // 2
            mid_y = data.shape[1] // 2
            mid_z = data.shape[2] // 2

            # Extract slices
            sagittal = np.rot90(data[mid_x, :, :])
            coronal = np.rot90(data[:, mid_y, :])
            axial = np.rot90(data[:, :, mid_z])

            # Normalize each slice
            def normalize_slice(s):
                s = s.astype(np.float64)
                s_min, s_max = np.percentile(s, [2, 98])  # Use percentiles to handle outliers
                if s_max > s_min:
                    s = np.clip(s, s_min, s_max)
                    s = ((s - s_min) / (s_max - s_min) * 255).astype(np.uint8)
                else:
                    s = np.zeros_like(s, dtype=np.uint8)
                return s

            sagittal = normalize_slice(sagittal)
            coronal = normalize_slice(coronal)
            axial = normalize_slice(axial)

            # Resize slices to same height for concatenation
            target_height = max(sagittal.shape[0], coronal.shape[0], axial.shape[0])

            def resize_to_height(arr, target_h):
                pil_img = Image.fromarray(arr, mode='L')
                aspect = arr.shape[1] / arr.shape[0]
                new_width = int(target_h * aspect)
                return np.array(pil_img.resize((new_width, target_h), Image.Resampling.LANCZOS))

            sagittal = resize_to_height(sagittal, target_height)
            coronal = resize_to_height(coronal, target_height)
            axial = resize_to_height(axial, target_height)

            # Concatenate horizontally with small gaps
            gap = 10
            total_width = sagittal.shape[1] + coronal.shape[1] + axial.shape[1] + 2 * gap
            combined = np.zeros((target_height, total_width), dtype=np.uint8)

            x_offset = 0
            combined[:, x_offset:x_offset + sagittal.shape[1]] = sagittal
            x_offset += sagittal.shape[1] + gap
            combined[:, x_offset:x_offset + coronal.shape[1]] = coronal
            x_offset += coronal.shape[1] + gap
            combined[:, x_offset:x_offset + axial.shape[1]] = axial

            # Save combined preview
            preview_path = output_dir / f"{file_path.stem}_preview.png"
            Image.fromarray(combined, mode='L').save(str(preview_path))

            logger.info(f"Extracted NIfTI preview: {preview_path}")
            return str(preview_path)
        else:
            # 2D NIfTI
            slice_data = np.rot90(data)
            slice_data = slice_data.astype(np.float64)
            s_min, s_max = np.percentile(slice_data, [2, 98])
            if s_max > s_min:
                slice_data = np.clip(slice_data, s_min, s_max)
                slice_data = ((slice_data - s_min) / (s_max - s_min) * 255).astype(np.uint8)
            else:
                slice_data = np.zeros_like(slice_data, dtype=np.uint8)

            preview_path = output_dir / f"{file_path.stem}_preview.png"
            Image.fromarray(slice_data, mode='L').save(str(preview_path))
            return str(preview_path)

    except Exception as e:
        logger.warning(f"Failed to extract NIfTI preview: {e}")
        return None


def _extract_dicom_preview(file_path: Path, output_dir: Path) -> str | None:
    """Extract preview frame from DICOM file."""
    try:
        import pydicom
        import numpy as np
        from PIL import Image

        ds = pydicom.dcmread(str(file_path))
        pixel_array = ds.pixel_array

        # Handle multi-frame DICOM
        num_frames = int(getattr(ds, 'NumberOfFrames', 1))
        samples_per_pixel = int(getattr(ds, 'SamplesPerPixel', 1))
        is_color = samples_per_pixel > 1

        if num_frames > 1:
            # Multi-frame: use middle frame
            mid_frame = num_frames // 2
            if len(pixel_array.shape) == 4:  # (frames, rows, cols, samples)
                frame_data = pixel_array[mid_frame]
            elif len(pixel_array.shape) == 3:  # (frames, rows, cols)
                frame_data = pixel_array[mid_frame]
            else:
                frame_data = pixel_array
        else:
            frame_data = pixel_array

        if is_color or (len(frame_data.shape) == 3 and frame_data.shape[2] in [3, 4]):
            # Color image
            if frame_data.dtype != np.uint8:
                frame_data = ((frame_data - frame_data.min()) / (frame_data.max() - frame_data.min() + 1e-8) * 255).astype(np.uint8)
            if frame_data.shape[2] == 3:
                image = Image.fromarray(frame_data, mode='RGB')
            else:
                image = Image.fromarray(frame_data, mode='RGBA')
        else:
            # Grayscale - apply windowing
            frame_data = frame_data.astype(np.float64)

            # Apply rescale
            rescale_slope = float(getattr(ds, 'RescaleSlope', 1))
            rescale_intercept = float(getattr(ds, 'RescaleIntercept', 0))
            frame_data = frame_data * rescale_slope + rescale_intercept

            # Get window settings
            wc = getattr(ds, 'WindowCenter', None)
            ww = getattr(ds, 'WindowWidth', None)

            if wc is not None and ww is not None:
                if hasattr(wc, '__iter__'):
                    wc = float(wc[0])
                else:
                    wc = float(wc)
                if hasattr(ww, '__iter__'):
                    ww = float(ww[0])
                else:
                    ww = float(ww)
                frame_data = np.clip(frame_data, wc - ww/2, wc + ww/2)

            # Normalize
            f_min, f_max = frame_data.min(), frame_data.max()
            if f_max > f_min:
                frame_data = ((frame_data - f_min) / (f_max - f_min) * 255).astype(np.uint8)
            else:
                frame_data = np.zeros_like(frame_data, dtype=np.uint8)

            image = Image.fromarray(frame_data, mode='L')

        preview_path = output_dir / f"{file_path.stem}_preview.png"
        image.save(str(preview_path))

        logger.info(f"Extracted DICOM preview: {preview_path}")
        return str(preview_path)

    except Exception as e:
        logger.warning(f"Failed to extract DICOM preview: {e}")
        return None


def get_first_image_preview(attached_files: list[dict]) -> str | None:
    """
    Get the first available preview image from attached files.

    Args:
        attached_files: List of attached file info dictionaries

    Returns:
        Path to preview image, or None if no suitable image found
    """
    for file_info in attached_files:
        file_path = file_info.get("file_path")
        file_type = file_info.get("file_type", "").lower()

        if not file_path or not os.path.exists(file_path):
            continue

        preview = extract_preview_image(file_path, file_type)
        if preview:
            return preview

    return None


# =============================================================================
# Authentication
# =============================================================================

async def verify_api_key(x_api_key: str = Header(..., alias="X-API-Key")) -> str:
    """Verify API key from header."""
    if x_api_key != API_KEY:
        logger.warning("Invalid API key attempt")
        raise HTTPException(
            status_code=401,
            detail="Invalid API key"
        )
    return x_api_key


# =============================================================================
# Endpoints
# =============================================================================

@app.get("/", include_in_schema=False)
async def root():
    """Serve the frontend."""
    static_dir = os.path.join(os.path.dirname(__file__), "static")
    index_path = os.path.join(static_dir, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "Clinical Orchestrator API (CURA-based)", "docs": "/docs"}


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Health check endpoint."""
    global runner
    tool_count = runner.get_tool_count() if runner else 0

    return HealthResponse(
        status="healthy",
        timestamp=datetime.utcnow().isoformat(),
        version="2.0.0",
        tools_loaded=tool_count
    )


@app.get("/tools", response_model=list[ToolInfo], tags=["System"])
async def list_tools(api_key: str = Depends(verify_api_key)):
    """List all available tools."""
    global runner

    if not runner:
        return []

    tools = runner.get_tools()

    # Clinical remote tools
    clinical_tools = {
        "assess_cvd_risk", "assess_genetic_risk", "recommend_medication_therapy",
        "assess_interventional_needs", "analyze_lab_3d", "analyze_bioinformatics",
        "draft_clinical_note", "query_clinical_orchestrator", "evaluate_clinical_response",
        "aim2b_analysis"
    }

    return [
        ToolInfo(
            name=tool["name"],
            description=tool["description"][:200] + "..." if len(tool["description"]) > 200 else tool["description"],
            tool_type="Clinical Remote" if tool["name"] in clinical_tools else "CURA Tool"
        )
        for tool in tools
    ]


@app.post("/chat", response_model=ChatResponse, tags=["Chat"])
async def chat(
    request: ChatRequest,
    api_key: str = Depends(verify_api_key)
):
    """Process a chat message."""
    global runner

    if runner is None:
        raise HTTPException(
            status_code=503,
            detail="Server not fully initialized"
        )

    request_id = str(uuid.uuid4())[:8]

    logger.info(f"Chat request received: {request_id}")

    # Generate session_id if not provided
    if not request.session_id:
        request.session_id = str(uuid.uuid4())

    # Create/update session in history bank
    history_bank.create_session(
        user_id=request.user_id,
        session_id=request.session_id,
        metadata={"user_role": request.user_role}
    )

    # Save user message to history
    history_bank.add_message(
        session_id=request.session_id,
        role="user",
        content=request.message,
        metadata={"attached_files": request.attached_files}
    )

    # Resolve attached file IDs to file paths
    attached_file_info = []
    for file_id in request.attached_files:
        meta_path = UPLOAD_DIR / f"{file_id}.meta.json"
        if meta_path.exists():
            try:
                async with aiofiles.open(meta_path, 'r') as f:
                    content = await f.read()
                    file_data = json.loads(content)
                    file_path = UPLOAD_DIR / file_data['filename']
                    if file_path.exists():
                        attached_file_info.append({
                            "file_id": file_id,
                            "file_path": str(file_path.absolute()),
                            "original_filename": file_data['original_filename'],
                            "file_type": file_data['file_type'],
                            "metadata": file_data.get('metadata', {})
                        })
            except Exception as e:
                logger.warning(f"Failed to resolve file {file_id}: {e}")

    # Build patient context with attached files
    patient_context = dict(request.patient_context)
    patient_context["attached_files"] = attached_file_info

    # Add file context to message
    if attached_file_info:
        file_descriptions = []
        for f in attached_file_info:
            desc = f"- {f['original_filename']} ({f['file_type']}, path: {f['file_path']})"
            file_descriptions.append(desc)
        file_context = "\n\n[Attached Files]\n" + "\n".join(file_descriptions)
    else:
        file_context = ""

    augmented_message = request.message + file_context

    # Get user profile context for injection into new sessions
    profile_context = history_bank.get_profile_context(request.user_id)

    # Get chat history for multi-turn conversation within the session
    chat_history = []
    if request.session_id:
        session_messages = history_bank.get_session_messages(request.session_id)
        # Convert to format expected by agent (exclude current message which will be added)
        for msg in session_messages:
            chat_history.append({
                "role": msg.get("role", "user"),
                "content": msg.get("content", "")
            })
        if chat_history:
            logger.info(f"Retrieved {len(chat_history)} historical messages for session {request.session_id}")

    try:
        # Log enabled features
        if request.use_kg:
            logger.info(f"KG augmentation enabled")
        if request.use_expert_panel:
            logger.info(f"Expert panel mode enabled with {request.num_experts} experts")
        if request.use_bayesian:
            logger.info(f"Bayesian belief aggregation enabled")

        result = await asyncio.wait_for(
            runner.run_turn(
                user_message=augmented_message,
                session_id=request.session_id,
                user_role=request.user_role,
                patient_context=patient_context,
                profile_context=profile_context,
                chat_history=chat_history,
                use_kg=request.use_kg,
                use_expert_panel=request.use_expert_panel,
                num_experts=request.num_experts,
                use_bayesian=request.use_bayesian,
            ),
            timeout=REQUEST_TIMEOUT_SECONDS
        )

        tool_results = [
            ToolResult(**tr) for tr in result.get("tool_results", [])
        ]

        logger.info(f"Chat request completed: {request_id}")

        response_text = result.get("response", "")

        # Build KG context for response
        kg_context_data = result.get("kg_context", {})
        kg_context = KGContext(
            extracted_entities=kg_context_data.get("extracted_entities", []),
            matched_entities=kg_context_data.get("matched_entities", []),
            knowledge_triples=[
                KGTriple(**t) for t in kg_context_data.get("knowledge_triples", [])
            ],
            kg_type=kg_context_data.get("kg_type", ""),
            retrieval_time_ms=kg_context_data.get("retrieval_time_ms", 0),
        )

        # Save assistant response to history
        history_bank.add_message(
            session_id=request.session_id,
            role="assistant",
            content=response_text,
            tool_calls=[tr.dict() for tr in tool_results],
            metadata={
                "intent": result.get("intent", ""),
                "clinical_summary": result.get("state", {}).get("clinical_summary", ""),
                "use_kg": request.use_kg,
                "kg_type": kg_context_data.get("kg_type", ""),
                "kg_triples_count": len(kg_context_data.get("knowledge_triples", [])),
                "expert_panel": request.use_expert_panel,
                "num_experts": request.num_experts if request.use_expert_panel else 0,
            }
        )

        # Auto-generate session title from first message
        session_messages = history_bank.get_session_messages(request.session_id, limit=2)
        if len(session_messages) <= 2:
            # This is a new session, set title from first user message
            title = request.message[:50] + ("..." if len(request.message) > 50 else "")
            history_bank.update_session_title(request.session_id, title)

        # Track session activity for timeout-based auto-compression
        if AUTO_COMPRESS_ENABLED:
            update_session_activity(request.session_id, request.user_id)

        # Build expert opinions for response
        expert_opinions = [
            ExpertOpinion(**op) for op in result.get("expert_opinions", [])
        ]

        # Build Bayesian data for response
        bayesian_raw = result.get("bayesian", {})
        bayesian_data = BayesianData(
            enabled=bayesian_raw.get("enabled", False),
            uncertainty=bayesian_raw.get("uncertainty", 0.0),
            confidence=bayesian_raw.get("confidence", 0.0),
            posterior_probabilities=bayesian_raw.get("posterior_probabilities", {}),
            safety_flag=bayesian_raw.get("safety_flag", False),
            safety_concern=bayesian_raw.get("safety_concern", ""),
        )

        return ChatResponse(
            session_id=request.session_id,
            response=response_text,
            intent=result.get("intent", ""),
            tool_results=tool_results,
            clinical_summary=result.get("state", {}).get("clinical_summary", ""),
            recommendations=result.get("state", {}).get("draft_recommendations", []),
            structured_findings=result.get("structured_findings", {}),
            judge_passed=result.get("judge", {}).get("passed", True),
            kg_context=kg_context,
            expert_opinions=expert_opinions,
            panel_synthesis=result.get("panel_synthesis", ""),
            bayesian=bayesian_data,
        )

    except asyncio.TimeoutError:
        logger.error(f"Request timeout: {request_id}")
        raise HTTPException(
            status_code=504,
            detail=f"Request timed out after {REQUEST_TIMEOUT_SECONDS} seconds"
        )
    except Exception as e:
        logger.error(f"Chat request failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error: {str(e)}"
        )


@app.post("/chat/stream", tags=["Chat"])
async def chat_stream(
    request: ChatRequest,
    api_key: str = Depends(verify_api_key)
):
    """Stream chat response (placeholder)."""
    return await chat(request, api_key)


# =============================================================================
# File Management Endpoints
# =============================================================================

@app.post("/files/upload", response_model=FileUploadResponse, tags=["Files"])
async def upload_file(
    file: UploadFile = File(...),
    api_key: str = Depends(verify_api_key)
):
    """Upload a medical imaging file."""
    try:
        if not file.filename:
            raise HTTPException(status_code=400, detail="No filename provided")

        if not is_allowed_file(file.filename):
            raise HTTPException(
                status_code=400,
                detail=f"File type not allowed. Allowed types: {', '.join(ALLOWED_EXTENSIONS)}"
            )

        file.file.seek(0, 2)
        file_size = file.file.tell()
        file.file.seek(0)

        if file_size > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail=f"File too large. Maximum size: {human_readable_size(MAX_FILE_SIZE)}"
            )

        file_id = generate_file_id()
        file_ext = get_file_extension(file.filename)
        safe_filename = f"{file_id}{file_ext}"
        file_path = UPLOAD_DIR / safe_filename

        async with aiofiles.open(file_path, 'wb') as out_file:
            while chunk := await file.read(1024 * 1024):
                await out_file.write(chunk)

        metadata = {}
        if file_ext in {'.nii', '.nii.gz'}:
            metadata = await get_nifti_metadata(file_path)
        elif file_ext in {'.dcm', '.dicom'}:
            metadata = await get_dicom_metadata(file_path)
        elif file_ext in {'.png', '.jpg', '.jpeg'}:
            metadata = await get_image_metadata(file_path)

        file_info = FileInfo(
            id=file_id,
            filename=safe_filename,
            original_filename=file.filename,
            file_type=file_ext,
            size_bytes=file_size,
            size_human=human_readable_size(file_size),
            uploaded_at=datetime.utcnow().isoformat(),
            metadata=metadata
        )

        metadata_path = UPLOAD_DIR / f"{file_id}.meta.json"
        async with aiofiles.open(metadata_path, 'w') as meta_file:
            await meta_file.write(json.dumps(file_info.model_dump(), indent=2))

        logger.info(f"File uploaded: {file_id}")

        return FileUploadResponse(success=True, file=file_info)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"File upload failed: {e}")
        return FileUploadResponse(success=False, error=str(e))


@app.get("/files", response_model=FileListResponse, tags=["Files"])
async def list_files(api_key: str = Depends(verify_api_key)):
    """List all uploaded files."""
    try:
        files = []
        total_size = 0

        for meta_file in UPLOAD_DIR.glob("*.meta.json"):
            try:
                async with aiofiles.open(meta_file, 'r') as f:
                    content = await f.read()
                    file_data = json.loads(content)

                    actual_file = UPLOAD_DIR / file_data['filename']
                    if actual_file.exists():
                        files.append(FileInfo(**file_data))
                        total_size += file_data['size_bytes']
            except Exception as e:
                logger.warning(f"Failed to read metadata file {meta_file}: {e}")
                continue

        files.sort(key=lambda x: x.uploaded_at, reverse=True)

        return FileListResponse(
            files=files,
            total_count=len(files),
            total_size_bytes=total_size
        )

    except Exception as e:
        logger.error(f"Failed to list files: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/files/{file_id}", tags=["Files"])
async def download_file(
    file_id: str,
    api_key: str = Depends(verify_api_key)
):
    """Download a file by its ID."""
    try:
        meta_path = UPLOAD_DIR / f"{file_id}.meta.json"
        if not meta_path.exists():
            raise HTTPException(status_code=404, detail="File not found")

        async with aiofiles.open(meta_path, 'r') as f:
            content = await f.read()
            file_data = json.loads(content)

        file_path = UPLOAD_DIR / file_data['filename']
        if not file_path.exists():
            raise HTTPException(status_code=404, detail="File not found")

        return FileResponse(
            path=str(file_path),
            filename=file_data['original_filename'],
            media_type='application/octet-stream'
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"File download failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/files/{file_id}", tags=["Files"])
async def delete_file(
    file_id: str,
    api_key: str = Depends(verify_api_key)
):
    """Delete a file by its ID."""
    try:
        meta_path = UPLOAD_DIR / f"{file_id}.meta.json"
        if not meta_path.exists():
            raise HTTPException(status_code=404, detail="File not found")

        async with aiofiles.open(meta_path, 'r') as f:
            content = await f.read()
            file_data = json.loads(content)

        trash_dir = UPLOAD_DIR / "trash"
        trash_dir.mkdir(exist_ok=True)

        file_path = UPLOAD_DIR / file_data['filename']
        if file_path.exists():
            shutil.move(str(file_path), str(trash_dir / file_data['filename']))

        if meta_path.exists():
            shutil.move(str(meta_path), str(trash_dir / meta_path.name))

        logger.info(f"File deleted: {file_id}")

        return {"success": True, "message": "File deleted successfully"}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"File deletion failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/files/{file_id}/slice/{axis}/{index}", tags=["Files"])
async def get_nifti_slice(
    file_id: str,
    axis: str,
    index: int,
    window_center: int = 40,
    window_width: int = 400,
    api_key: str = Depends(verify_api_key)
):
    """Get a specific slice from a NIfTI file as a PNG image."""
    try:
        import numpy as np
        from io import BytesIO

        meta_path = UPLOAD_DIR / f"{file_id}.meta.json"
        if not meta_path.exists():
            raise HTTPException(status_code=404, detail="File not found")

        async with aiofiles.open(meta_path, 'r') as f:
            content = await f.read()
            file_data = json.loads(content)

        if file_data['file_type'] not in {'.nii', '.nii.gz'}:
            raise HTTPException(status_code=400, detail="File is not a NIfTI file")

        file_path = UPLOAD_DIR / file_data['filename']
        if not file_path.exists():
            raise HTTPException(status_code=404, detail="File not found")

        import nibabel as nib
        img = nib.load(str(file_path))
        data = img.get_fdata()

        axis_map = {'axial': 2, 'coronal': 1, 'sagittal': 0}
        if axis not in axis_map:
            raise HTTPException(status_code=400, detail="Invalid axis")

        axis_idx = axis_map[axis]
        max_index = data.shape[axis_idx] - 1

        if index < 0 or index > max_index:
            raise HTTPException(status_code=400, detail=f"Index out of range: 0-{max_index}")

        if axis == 'axial':
            slice_data = data[:, :, index]
        elif axis == 'coronal':
            slice_data = data[:, index, :]
        else:
            slice_data = data[index, :, :]

        slice_data = np.clip(slice_data, window_center - window_width/2, window_center + window_width/2)

        slice_min = slice_data.min()
        slice_max = slice_data.max()
        if slice_max > slice_min:
            slice_data = ((slice_data - slice_min) / (slice_max - slice_min) * 255).astype(np.uint8)
        else:
            slice_data = np.zeros_like(slice_data, dtype=np.uint8)

        slice_data = np.rot90(slice_data)

        from PIL import Image
        image = Image.fromarray(slice_data, mode='L')

        buffer = BytesIO()
        image.save(buffer, format='PNG')
        buffer.seek(0)

        return StreamingResponse(
            buffer,
            media_type="image/png",
            headers={"Content-Disposition": f"inline; filename=slice_{axis}_{index}.png"}
        )

    except HTTPException:
        raise
    except ImportError as e:
        logger.error(f"Missing dependency: {e}")
        raise HTTPException(status_code=500, detail="NIfTI processing not available")
    except Exception as e:
        logger.error(f"Get slice failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/files/{file_id}/image", tags=["Files"])
async def get_image(
    file_id: str,
    api_key: str = Depends(verify_api_key)
):
    """Get a regular image file (PNG, JPG, JPEG) for display in viewer."""
    try:
        meta_path = UPLOAD_DIR / f"{file_id}.meta.json"
        if not meta_path.exists():
            raise HTTPException(status_code=404, detail="File not found")

        async with aiofiles.open(meta_path, 'r') as f:
            content = await f.read()
            file_data = json.loads(content)

        if file_data['file_type'] not in {'.png', '.jpg', '.jpeg'}:
            raise HTTPException(status_code=400, detail="File is not an image file")

        file_path = UPLOAD_DIR / file_data['filename']
        if not file_path.exists():
            raise HTTPException(status_code=404, detail="File not found")

        # Determine media type
        media_types = {'.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg'}
        media_type = media_types.get(file_data['file_type'], 'image/png')

        # URL encode filename for Content-Disposition header to handle special characters
        from urllib.parse import quote
        safe_filename = quote(file_data['original_filename'], safe='')
        return FileResponse(
            path=str(file_path),
            media_type=media_type,
            headers={"Content-Disposition": f"inline; filename*=UTF-8''{safe_filename}"}
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Get image failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/files/{file_id}/dicom/frame/{frame_index}", tags=["Files"])
async def get_dicom_frame(
    file_id: str,
    frame_index: int = 0,
    window_center: int = None,
    window_width: int = None,
    api_key: str = Depends(verify_api_key)
):
    """Get a specific frame from a DICOM file as a PNG image."""
    try:
        import numpy as np
        from io import BytesIO

        meta_path = UPLOAD_DIR / f"{file_id}.meta.json"
        if not meta_path.exists():
            raise HTTPException(status_code=404, detail="File not found")

        async with aiofiles.open(meta_path, 'r') as f:
            content = await f.read()
            file_data = json.loads(content)

        if file_data['file_type'] not in {'.dcm', '.dicom'}:
            raise HTTPException(status_code=400, detail="File is not a DICOM file")

        file_path = UPLOAD_DIR / file_data['filename']
        if not file_path.exists():
            raise HTTPException(status_code=404, detail="File not found")

        import pydicom

        ds = pydicom.dcmread(str(file_path))
        pixel_array = ds.pixel_array

        # Determine if this is multi-frame or RGB
        # Multi-frame: shape = (frames, rows, cols) or (frames, rows, cols, samples)
        # Single RGB: shape = (rows, cols, 3) or (rows, cols, 4)
        # Single grayscale: shape = (rows, cols)
        num_frames = int(getattr(ds, 'NumberOfFrames', 1))
        samples_per_pixel = int(getattr(ds, 'SamplesPerPixel', 1))
        is_color = samples_per_pixel > 1

        # Extract the frame
        if num_frames > 1:
            # Multi-frame DICOM
            if frame_index < 0 or frame_index >= num_frames:
                raise HTTPException(status_code=400, detail=f"Frame index out of range: 0-{num_frames-1}")
            if len(pixel_array.shape) == 4:  # (frames, rows, cols, samples)
                frame_data = pixel_array[frame_index]
            elif len(pixel_array.shape) == 3:  # (frames, rows, cols)
                frame_data = pixel_array[frame_index]
            else:
                frame_data = pixel_array
        else:
            # Single frame
            if frame_index != 0:
                raise HTTPException(status_code=400, detail="Single frame DICOM, use frame_index=0")
            frame_data = pixel_array

        from PIL import Image

        # Handle color vs grayscale
        if is_color or (len(frame_data.shape) == 3 and frame_data.shape[2] in [3, 4]):
            # Color image - convert directly without windowing
            if frame_data.dtype != np.uint8:
                frame_data = ((frame_data - frame_data.min()) / (frame_data.max() - frame_data.min() + 1e-8) * 255).astype(np.uint8)
            if frame_data.shape[2] == 3:
                image = Image.fromarray(frame_data, mode='RGB')
            else:
                image = Image.fromarray(frame_data, mode='RGBA')
        else:
            # Grayscale - apply windowing
            if window_center is None:
                wc = file_data.get('metadata', {}).get('window_center', 40)
            else:
                wc = window_center

            if window_width is None:
                ww = file_data.get('metadata', {}).get('window_width', 400)
            else:
                ww = window_width

            # Convert to float for processing
            frame_data = frame_data.astype(np.float64)

            # Apply rescale slope/intercept if present
            rescale_slope = float(getattr(ds, 'RescaleSlope', 1))
            rescale_intercept = float(getattr(ds, 'RescaleIntercept', 0))
            frame_data = frame_data * rescale_slope + rescale_intercept

            # Apply window/level
            frame_data = np.clip(frame_data, wc - ww/2, wc + ww/2)

            # Normalize to 0-255
            frame_min = frame_data.min()
            frame_max = frame_data.max()
            if frame_max > frame_min:
                frame_data = ((frame_data - frame_min) / (frame_max - frame_min) * 255).astype(np.uint8)
            else:
                frame_data = np.zeros_like(frame_data, dtype=np.uint8)

            image = Image.fromarray(frame_data, mode='L')

        buffer = BytesIO()
        image.save(buffer, format='PNG')
        buffer.seek(0)

        return StreamingResponse(
            buffer,
            media_type="image/png",
            headers={"Content-Disposition": f"inline; filename=frame_{frame_index}.png"}
        )

    except HTTPException:
        raise
    except ImportError as e:
        logger.error(f"Missing dependency: {e}")
        raise HTTPException(status_code=500, detail="DICOM processing not available. Install pydicom.")
    except Exception as e:
        logger.error(f"Get DICOM frame failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# =============================================================================
# History Endpoints
# =============================================================================

class SessionInfo(BaseModel):
    """Session information."""
    session_id: str
    user_id: str
    created_at: str
    last_active: str
    title: str
    message_count: int = 0


class MessageInfo(BaseModel):
    """Message information."""
    id: int
    session_id: str
    role: str
    content: str
    timestamp: str
    tool_calls: list = []


class UserStats(BaseModel):
    """User statistics."""
    user_id: str
    created_at: str
    last_active: str
    total_sessions: int
    total_messages: int


@app.get("/history/sessions", response_model=list[SessionInfo], tags=["History"])
async def get_user_sessions(
    user_id: str = "default_user",
    limit: int = 50,
    offset: int = 0,
    api_key: str = Depends(verify_api_key)
):
    """Get all sessions for a user."""
    sessions = history_bank.get_user_sessions(user_id, limit=limit, offset=offset)
    return [SessionInfo(**s) for s in sessions]


@app.get("/history/sessions/{session_id}/messages", response_model=list[MessageInfo], tags=["History"])
async def get_session_messages(
    session_id: str,
    limit: int = None,
    offset: int = 0,
    api_key: str = Depends(verify_api_key)
):
    """Get all messages in a session."""
    messages = history_bank.get_session_messages(session_id, limit=limit, offset=offset)
    return [MessageInfo(**m) for m in messages]


@app.put("/history/sessions/{session_id}/title", tags=["History"])
async def update_session_title(
    session_id: str,
    title: str,
    api_key: str = Depends(verify_api_key)
):
    """Update a session's title."""
    success = history_bank.update_session_title(session_id, title)
    if not success:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"success": True, "session_id": session_id, "title": title}


@app.delete("/history/sessions/{session_id}", tags=["History"])
async def delete_session(
    session_id: str,
    api_key: str = Depends(verify_api_key)
):
    """Delete a session and all its messages."""
    success = history_bank.delete_session(session_id)
    if not success:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"success": True, "session_id": session_id}


@app.get("/history/search", tags=["History"])
async def search_messages(
    user_id: str = "default_user",
    query: str = "",
    limit: int = 20,
    api_key: str = Depends(verify_api_key)
):
    """Search messages across all user sessions."""
    if not query:
        raise HTTPException(status_code=400, detail="Query parameter required")
    results = history_bank.search_messages(user_id, query, limit=limit)
    return {"query": query, "results": results, "count": len(results)}


@app.get("/history/stats", response_model=UserStats, tags=["History"])
async def get_user_stats(
    user_id: str = "default_user",
    api_key: str = Depends(verify_api_key)
):
    """Get statistics for a user."""
    stats = history_bank.get_user_stats(user_id)
    if "error" in stats:
        raise HTTPException(status_code=404, detail=stats["error"])
    return UserStats(**stats)


@app.get("/history/export", tags=["History"])
async def export_user_history(
    user_id: str = "default_user",
    api_key: str = Depends(verify_api_key)
):
    """Export all history for a user."""
    data = history_bank.export_user_history(user_id)
    return data


# =============================================================================
# Profile Endpoints
# =============================================================================

class ProfileData(BaseModel):
    """Profile data model."""
    diagnoses: list[str] = []
    risk_assessments: list[str] = []
    medications: list[str] = []
    allergies: list[str] = []
    lab_findings: list[str] = []
    imaging_findings: list[str] = []
    procedures: list[str] = []
    notes: list[str] = []


class ProfileResponse(BaseModel):
    """Profile response model."""
    user_id: str
    profile_data: ProfileData
    summary: str = ""
    updated_at: str | None = None


class ProfileUpdateRequest(BaseModel):
    """Profile update request model."""
    category: str
    item: str


@app.get("/profile", response_model=ProfileResponse, tags=["Profile"])
async def get_user_profile(
    user_id: str = "default_user",
    api_key: str = Depends(verify_api_key)
):
    """Get user's profile/memory data."""
    profile = history_bank.get_user_profile(user_id)
    return ProfileResponse(
        user_id=profile["user_id"],
        profile_data=ProfileData(**profile["profile_data"]),
        summary=profile["summary"],
        updated_at=profile["updated_at"]
    )


@app.get("/profile/context", tags=["Profile"])
async def get_profile_context(
    user_id: str = "default_user",
    api_key: str = Depends(verify_api_key)
):
    """Get formatted profile context for injection into prompts."""
    context = history_bank.get_profile_context(user_id)
    return {"user_id": user_id, "context": context}


@app.post("/profile/add", tags=["Profile"])
async def add_to_profile(
    user_id: str = "default_user",
    request: ProfileUpdateRequest = None,
    api_key: str = Depends(verify_api_key)
):
    """Add an item to a profile category."""
    if not request:
        raise HTTPException(status_code=400, detail="Request body required")

    valid_categories = [
        "diagnoses", "risk_assessments", "medications", "allergies",
        "lab_findings", "imaging_findings", "procedures", "notes"
    ]

    if request.category not in valid_categories:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid category. Valid categories: {', '.join(valid_categories)}"
        )

    success = history_bank.add_to_profile(user_id, request.category, request.item)
    if success:
        profile = history_bank.get_user_profile(user_id)
        return {
            "success": True,
            "user_id": user_id,
            "category": request.category,
            "item": request.item,
            "summary": profile["summary"]
        }

    raise HTTPException(status_code=500, detail="Failed to add to profile")


class ProfileItemDeleteRequest(BaseModel):
    """Request model for deleting a profile item."""
    category: str
    item_index: int


class ProfileItemUpdateRequest(BaseModel):
    """Request model for updating a profile item."""
    category: str
    item_index: int
    new_value: str


@app.delete("/profile/item", tags=["Profile"])
async def delete_profile_item(
    user_id: str = "default_user",
    request: ProfileItemDeleteRequest = None,
    api_key: str = Depends(verify_api_key)
):
    """Delete a single item from a profile category."""
    if not request:
        raise HTTPException(status_code=400, detail="Request body required")

    valid_categories = [
        "diagnoses", "risk_assessments", "medications", "allergies",
        "lab_findings", "imaging_findings", "procedures", "notes"
    ]

    if request.category not in valid_categories:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid category. Valid categories: {', '.join(valid_categories)}"
        )

    success = history_bank.remove_from_profile(user_id, request.category, request.item_index)
    if success:
        profile = history_bank.get_user_profile(user_id)
        return {
            "success": True,
            "user_id": user_id,
            "category": request.category,
            "item_index": request.item_index,
            "summary": profile["summary"]
        }

    raise HTTPException(status_code=400, detail="Failed to delete item: index out of range")


@app.put("/profile/item", tags=["Profile"])
async def update_profile_item(
    user_id: str = "default_user",
    request: ProfileItemUpdateRequest = None,
    api_key: str = Depends(verify_api_key)
):
    """Update a single item in a profile category."""
    if not request:
        raise HTTPException(status_code=400, detail="Request body required")

    valid_categories = [
        "diagnoses", "risk_assessments", "medications", "allergies",
        "lab_findings", "imaging_findings", "procedures", "notes"
    ]

    if request.category not in valid_categories:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid category. Valid categories: {', '.join(valid_categories)}"
        )

    if not request.new_value.strip():
        raise HTTPException(status_code=400, detail="New value cannot be empty")

    success = history_bank.update_profile_item(user_id, request.category, request.item_index, request.new_value)
    if success:
        profile = history_bank.get_user_profile(user_id)
        return {
            "success": True,
            "user_id": user_id,
            "category": request.category,
            "item_index": request.item_index,
            "new_value": request.new_value.strip(),
            "summary": profile["summary"]
        }

    raise HTTPException(status_code=400, detail="Failed to update item: index out of range")


@app.put("/profile", tags=["Profile"])
async def update_profile(
    user_id: str = "default_user",
    profile_data: ProfileData = None,
    api_key: str = Depends(verify_api_key)
):
    """Update full profile data."""
    if not profile_data:
        raise HTTPException(status_code=400, detail="Profile data required")

    success = history_bank.update_user_profile(
        user_id,
        profile_data=profile_data.model_dump()
    )

    if success:
        # Regenerate summary
        history_bank._regenerate_profile_summary(user_id)
        profile = history_bank.get_user_profile(user_id)
        return {
            "success": True,
            "user_id": user_id,
            "summary": profile["summary"]
        }

    raise HTTPException(status_code=500, detail="Failed to update profile")


@app.delete("/profile", tags=["Profile"])
async def clear_profile(
    user_id: str = "default_user",
    api_key: str = Depends(verify_api_key)
):
    """Clear all profile data for a user."""
    success = history_bank.clear_user_profile(user_id)
    if success:
        return {"success": True, "user_id": user_id, "message": "Profile cleared"}

    raise HTTPException(status_code=500, detail="Failed to clear profile")


class CompressSessionRequest(BaseModel):
    """Request model for session compression."""
    session_id: str = Field(..., description="Session ID to compress")
    user_id: str = Field("default_user", description="User ID for profile update")


class CompressSessionResponse(BaseModel):
    """Response model for session compression."""
    success: bool
    session_id: str
    user_id: str
    reason: str = ""
    extracted: dict = {}
    added_count: int = 0
    updated_summary: str = ""


@app.post("/profile/compress", response_model=CompressSessionResponse, tags=["Profile"])
async def compress_session_to_profile(
    request: CompressSessionRequest,
    api_key: str = Depends(verify_api_key)
):
    """
    Compress a session's conversation into the user's profile.

    Extracts key clinical information (diagnoses, medications, allergies, etc.)
    from the session conversation and adds them to the user's profile.
    """
    try:
        # Run compression in executor to avoid blocking
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            lambda: history_bank.compress_session_to_profile(
                session_id=request.session_id,
                user_id=request.user_id,
                llm_call=None  # Use default LLM
            )
        )

        # Get updated profile summary
        profile = history_bank.get_user_profile(request.user_id)

        return CompressSessionResponse(
            success=result.get("success", False),
            session_id=request.session_id,
            user_id=request.user_id,
            reason=result.get("reason", ""),
            extracted=result.get("extracted", {}),
            added_count=result.get("added_count", 0),
            updated_summary=profile.get("summary", "")
        )

    except Exception as e:
        logger.error(f"Session compression failed: {e}")
        return CompressSessionResponse(
            success=False,
            session_id=request.session_id,
            user_id=request.user_id,
            reason=f"Error: {str(e)}",
            extracted={},
            added_count=0,
            updated_summary=""
        )


@app.post("/profile/compress/{session_id}", response_model=CompressSessionResponse, tags=["Profile"])
async def compress_session_by_id(
    session_id: str,
    user_id: str = "default_user",
    api_key: str = Depends(verify_api_key)
):
    """
    Compress a specific session into the user's profile (convenience endpoint).

    This is a simpler endpoint that takes session_id as a path parameter.
    """
    request = CompressSessionRequest(session_id=session_id, user_id=user_id)
    return await compress_session_to_profile(request, api_key)


# =============================================================================
# Error Handlers
# =============================================================================

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """Handle HTTP exceptions."""
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error=exc.detail,
            timestamp=datetime.utcnow().isoformat()
        ).model_dump()
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Handle unexpected exceptions."""
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="Internal server error",
            detail=str(exc) if os.getenv("DEBUG") else None,
            timestamp=datetime.utcnow().isoformat()
        ).model_dump()
    )


# =============================================================================
# Static Files (Frontend)
# =============================================================================

static_dir = os.path.join(os.path.dirname(__file__), "static")
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")


# =============================================================================
# Main
# =============================================================================

def main():
    """Main entry point for running the server."""
    import uvicorn

    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)

    port = int(os.getenv("PORT", "8000"))
    host = os.getenv("HOST", "0.0.0.0")
    workers = int(os.getenv("WORKERS", "1"))
    reload = os.getenv("RELOAD", "false").lower() == "true"

    print(f"""
+-----------------------------------------------------------+
|  Clinical Orchestrator API Server (CURA-based)          |
|                                                           |
|  URL: http://{host}:{port}                                 |
|  Docs: http://{host}:{port}/docs                           |
|  Frontend: http://{host}:{port}/                           |
|  API Key: {API_KEY[:20]}...                                |
|  Workers: {workers}                                        |
+-----------------------------------------------------------+
""")

    if workers > 1:
        uvicorn.run(
            "server:app",
            host=host,
            port=port,
            workers=workers,
            reload=False,
            log_level="info"
        )
    else:
        uvicorn.run(
            app,
            host=host,
            port=port,
            reload=reload,
            log_level="info"
        )


if __name__ == "__main__":
    main()
