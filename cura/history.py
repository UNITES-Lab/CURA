"""
User History Record Bank.

Provides persistent storage for user conversation history across sessions.
Each user has their own history bank that stores all their conversations.

Also includes a User Profile/Memory system that maintains a short summary
of key information (diagnoses, conditions, medications) for context in new sessions.

Auto-compression feature: Automatically extracts key clinical information
from session conversations and updates the user's profile.
"""

import copy
import json
import logging
import os
import sqlite3
import threading
from datetime import datetime
from typing import Any, Optional, Callable
from contextlib import contextmanager

logger = logging.getLogger(__name__)


# Default profile template
DEFAULT_PROFILE_TEMPLATE = {
    "diagnoses": [],           # List of diagnosed conditions
    "risk_assessments": [],    # CVD risk, genetic risk, etc.
    "medications": [],         # Current medications
    "allergies": [],           # Known allergies
    "lab_findings": [],        # Key lab results
    "imaging_findings": [],    # Key imaging findings
    "procedures": [],          # Past procedures
    "notes": [],               # Other important notes
}

# Prompt template for session compression
SESSION_COMPRESSION_PROMPT = """You are a clinical information extraction assistant. Analyze the following conversation between a patient/user and a medical assistant, and extract key clinical information.

Extract information into these categories (return empty list [] if none found for a category):

1. **diagnoses**: Diagnosed conditions mentioned (e.g., "Type 2 Diabetes", "Grade 1 Hypertension", "Hyperlipidemia")
2. **risk_assessments**: Risk evaluations mentioned (e.g., "High CVD risk", "Moderate stroke risk", "10-year ASCVD risk 15%")
3. **medications**: Medications discussed or prescribed (e.g., "Amlodipine 5mg", "Metformin 500mg bid", "Lisinopril")
4. **allergies**: Any allergies mentioned (e.g., "Penicillin allergy", "Sulfa drugs", "Shellfish")
5. **lab_findings**: Key lab results mentioned (e.g., "HbA1c 7.2%", "LDL 145 mg/dL", "eGFR 65")
6. **imaging_findings**: Imaging results mentioned (e.g., "Chest X-ray normal", "CT shows mild cardiomegaly")
7. **procedures**: Procedures done or planned (e.g., "Colonoscopy scheduled", "Cardiac catheterization completed")
8. **notes**: Other clinically relevant information (e.g., "Patient prefers non-pharmacological treatment", "Family history of heart disease")

**Important guidelines:**
- Only extract information that is clearly stated or confirmed in the conversation
- Do NOT include speculative or hypothetical information
- Use concise, standardized medical terminology
- Include dosages for medications when mentioned
- Include specific values for lab results when mentioned

**Conversation:**
{conversation}

**Output format (JSON only, no other text):**
{{
    "diagnoses": ["item1", "item2"],
    "risk_assessments": ["item1"],
    "medications": ["item1", "item2"],
    "allergies": [],
    "lab_findings": ["item1"],
    "imaging_findings": [],
    "procedures": [],
    "notes": ["item1"]
}}

Extract and return ONLY the JSON object:"""


class HistoryBank:
    """
    Persistent history storage for user conversations.

    Uses SQLite for reliable, file-based storage that persists across
    server restarts and supports concurrent access.
    """

    _instance = None
    _lock = threading.Lock()

    def __new__(cls, db_path: str = None):
        """Singleton pattern for shared database connection."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self, db_path: str = None):
        """Initialize the history bank.

        Args:
            db_path: Path to SQLite database file. Defaults to ./data/history.db
        """
        if self._initialized:
            return

        self.db_path = db_path or os.path.join(
            os.path.dirname(__file__), "..", "data", "history.db"
        )
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)

        self._local = threading.local()
        self._init_database()
        self._initialized = True

    @contextmanager
    def _get_connection(self):
        """Get a thread-local database connection."""
        if not hasattr(self._local, 'conn') or self._local.conn is None:
            self._local.conn = sqlite3.connect(self.db_path, check_same_thread=False)
            self._local.conn.row_factory = sqlite3.Row
        try:
            yield self._local.conn
        except Exception:
            self._local.conn.rollback()
            raise

    def _init_database(self):
        """Initialize database schema."""
        with self._get_connection() as conn:
            cursor = conn.cursor()

            # Users table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    last_active TEXT NOT NULL,
                    metadata TEXT DEFAULT '{}'
                )
            """)

            # Sessions table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    last_active TEXT NOT NULL,
                    title TEXT DEFAULT 'New Conversation',
                    metadata TEXT DEFAULT '{}',
                    FOREIGN KEY (user_id) REFERENCES users(user_id)
                )
            """)

            # Messages table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    tool_calls TEXT DEFAULT '[]',
                    metadata TEXT DEFAULT '{}',
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id)
                )
            """)

            # User profiles table - stores summarized clinical information
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS profiles (
                    user_id TEXT PRIMARY KEY,
                    profile_data TEXT NOT NULL DEFAULT '{}',
                    summary TEXT DEFAULT '',
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(user_id)
                )
            """)

            # Indexes for faster queries
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_sessions_user
                ON sessions(user_id)
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_messages_session
                ON messages(session_id)
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_messages_timestamp
                ON messages(timestamp)
            """)

            conn.commit()

    def get_or_create_user(self, user_id: str, metadata: dict = None) -> dict:
        """Get or create a user record.

        Args:
            user_id: Unique user identifier
            metadata: Optional user metadata

        Returns:
            User record dict
        """
        now = datetime.utcnow().isoformat()
        metadata = metadata or {}

        with self._get_connection() as conn:
            cursor = conn.cursor()

            # Try to get existing user
            cursor.execute(
                "SELECT * FROM users WHERE user_id = ?",
                (user_id,)
            )
            row = cursor.fetchone()

            if row:
                # Update last active
                cursor.execute(
                    "UPDATE users SET last_active = ? WHERE user_id = ?",
                    (now, user_id)
                )
                conn.commit()
                return dict(row)

            # Create new user
            cursor.execute(
                """INSERT INTO users (user_id, created_at, last_active, metadata)
                   VALUES (?, ?, ?, ?)""",
                (user_id, now, now, json.dumps(metadata))
            )
            conn.commit()

            return {
                "user_id": user_id,
                "created_at": now,
                "last_active": now,
                "metadata": metadata
            }

    def create_session(
        self,
        user_id: str,
        session_id: str,
        title: str = None,
        metadata: dict = None
    ) -> dict:
        """Create a new conversation session.

        Args:
            user_id: User identifier
            session_id: Unique session identifier
            title: Optional session title
            metadata: Optional session metadata

        Returns:
            Session record dict
        """
        now = datetime.utcnow().isoformat()
        title = title or "New Conversation"
        metadata = metadata or {}

        # Ensure user exists
        self.get_or_create_user(user_id)

        with self._get_connection() as conn:
            cursor = conn.cursor()

            # Check if session exists
            cursor.execute(
                "SELECT * FROM sessions WHERE session_id = ?",
                (session_id,)
            )
            row = cursor.fetchone()

            if row:
                # Update existing session
                cursor.execute(
                    "UPDATE sessions SET last_active = ? WHERE session_id = ?",
                    (now, session_id)
                )
                conn.commit()
                return dict(row)

            # Create new session
            cursor.execute(
                """INSERT INTO sessions
                   (session_id, user_id, created_at, last_active, title, metadata)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (session_id, user_id, now, now, title, json.dumps(metadata))
            )
            conn.commit()

            return {
                "session_id": session_id,
                "user_id": user_id,
                "created_at": now,
                "last_active": now,
                "title": title,
                "metadata": metadata
            }

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        tool_calls: list = None,
        metadata: dict = None
    ) -> dict:
        """Add a message to a session.

        Args:
            session_id: Session identifier
            role: Message role (user, assistant, system)
            content: Message content
            tool_calls: Optional list of tool calls
            metadata: Optional message metadata

        Returns:
            Message record dict
        """
        now = datetime.utcnow().isoformat()
        tool_calls = tool_calls or []
        metadata = metadata or {}

        with self._get_connection() as conn:
            cursor = conn.cursor()

            # Insert message
            cursor.execute(
                """INSERT INTO messages
                   (session_id, role, content, timestamp, tool_calls, metadata)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (session_id, role, content, now,
                 json.dumps(tool_calls), json.dumps(metadata))
            )

            # Update session last_active
            cursor.execute(
                "UPDATE sessions SET last_active = ? WHERE session_id = ?",
                (now, session_id)
            )

            conn.commit()

            return {
                "id": cursor.lastrowid,
                "session_id": session_id,
                "role": role,
                "content": content,
                "timestamp": now,
                "tool_calls": tool_calls,
                "metadata": metadata
            }

    def get_session_messages(
        self,
        session_id: str,
        limit: int = None,
        offset: int = 0
    ) -> list[dict]:
        """Get all messages in a session.

        Args:
            session_id: Session identifier
            limit: Maximum number of messages to return
            offset: Number of messages to skip

        Returns:
            List of message dicts
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()

            query = """
                SELECT * FROM messages
                WHERE session_id = ?
                ORDER BY timestamp ASC
            """
            params = [session_id]

            if limit:
                query += " LIMIT ? OFFSET ?"
                params.extend([limit, offset])

            cursor.execute(query, params)
            rows = cursor.fetchall()

            messages = []
            for row in rows:
                msg = dict(row)
                msg["tool_calls"] = json.loads(msg["tool_calls"])
                msg["metadata"] = json.loads(msg["metadata"])
                messages.append(msg)

            return messages

    def get_user_sessions(
        self,
        user_id: str,
        limit: int = 50,
        offset: int = 0
    ) -> list[dict]:
        """Get all sessions for a user.

        Args:
            user_id: User identifier
            limit: Maximum number of sessions to return
            offset: Number of sessions to skip

        Returns:
            List of session dicts with message counts
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()

            cursor.execute("""
                SELECT s.*, COUNT(m.id) as message_count
                FROM sessions s
                LEFT JOIN messages m ON s.session_id = m.session_id
                WHERE s.user_id = ?
                GROUP BY s.session_id
                ORDER BY s.last_active DESC
                LIMIT ? OFFSET ?
            """, (user_id, limit, offset))

            rows = cursor.fetchall()

            sessions = []
            for row in rows:
                sess = dict(row)
                sess["metadata"] = json.loads(sess["metadata"])
                sessions.append(sess)

            return sessions

    def update_session_title(self, session_id: str, title: str) -> bool:
        """Update a session's title.

        Args:
            session_id: Session identifier
            title: New title

        Returns:
            True if updated successfully
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE sessions SET title = ? WHERE session_id = ?",
                (title, session_id)
            )
            conn.commit()
            return cursor.rowcount > 0

    def delete_session(self, session_id: str) -> bool:
        """Delete a session and all its messages.

        Args:
            session_id: Session identifier

        Returns:
            True if deleted successfully
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()

            # Delete messages first
            cursor.execute(
                "DELETE FROM messages WHERE session_id = ?",
                (session_id,)
            )

            # Delete session
            cursor.execute(
                "DELETE FROM sessions WHERE session_id = ?",
                (session_id,)
            )

            conn.commit()
            return cursor.rowcount > 0

    def search_messages(
        self,
        user_id: str,
        query: str,
        limit: int = 20
    ) -> list[dict]:
        """Search messages across all user sessions.

        Args:
            user_id: User identifier
            query: Search query string
            limit: Maximum results to return

        Returns:
            List of matching messages with session info
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()

            cursor.execute("""
                SELECT m.*, s.title as session_title
                FROM messages m
                JOIN sessions s ON m.session_id = s.session_id
                WHERE s.user_id = ? AND m.content LIKE ?
                ORDER BY m.timestamp DESC
                LIMIT ?
            """, (user_id, f"%{query}%", limit))

            rows = cursor.fetchall()

            results = []
            for row in rows:
                msg = dict(row)
                msg["tool_calls"] = json.loads(msg["tool_calls"])
                msg["metadata"] = json.loads(msg["metadata"])
                results.append(msg)

            return results

    def get_user_stats(self, user_id: str) -> dict:
        """Get statistics for a user.

        Args:
            user_id: User identifier

        Returns:
            Dict with user statistics
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()

            # Get session count
            cursor.execute(
                "SELECT COUNT(*) FROM sessions WHERE user_id = ?",
                (user_id,)
            )
            session_count = cursor.fetchone()[0]

            # Get message count
            cursor.execute("""
                SELECT COUNT(*) FROM messages m
                JOIN sessions s ON m.session_id = s.session_id
                WHERE s.user_id = ?
            """, (user_id,))
            message_count = cursor.fetchone()[0]

            # Get user info
            cursor.execute(
                "SELECT * FROM users WHERE user_id = ?",
                (user_id,)
            )
            user = cursor.fetchone()

            if not user:
                return {"error": "User not found"}

            return {
                "user_id": user_id,
                "created_at": user["created_at"],
                "last_active": user["last_active"],
                "total_sessions": session_count,
                "total_messages": message_count
            }

    def export_user_history(self, user_id: str) -> dict:
        """Export all history for a user.

        Args:
            user_id: User identifier

        Returns:
            Complete user history as dict
        """
        sessions = self.get_user_sessions(user_id, limit=1000)

        for session in sessions:
            session["messages"] = self.get_session_messages(session["session_id"])

        return {
            "user_id": user_id,
            "exported_at": datetime.utcnow().isoformat(),
            "sessions": sessions
        }

    # =========================================================================
    # User Profile / Memory System
    # =========================================================================

    def get_user_profile(self, user_id: str) -> dict:
        """Get user's profile data.

        Args:
            user_id: User identifier

        Returns:
            Profile data dict with categories
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT profile_data, summary, updated_at FROM profiles WHERE user_id = ?",
                (user_id,)
            )
            row = cursor.fetchone()

            if row:
                return {
                    "user_id": user_id,
                    "profile_data": json.loads(row["profile_data"]),
                    "summary": row["summary"],
                    "updated_at": row["updated_at"]
                }

            # Return default empty profile
            return {
                "user_id": user_id,
                "profile_data": copy.deepcopy(DEFAULT_PROFILE_TEMPLATE),
                "summary": "",
                "updated_at": None
            }

    def update_user_profile(
        self,
        user_id: str,
        profile_data: dict = None,
        summary: str = None
    ) -> bool:
        """Update user's profile.

        Args:
            user_id: User identifier
            profile_data: Full profile data dict (optional)
            summary: Short summary text (optional)

        Returns:
            True if updated successfully
        """
        now = datetime.utcnow().isoformat()

        # Ensure user exists
        self.get_or_create_user(user_id)

        with self._get_connection() as conn:
            cursor = conn.cursor()

            # Check if profile exists
            cursor.execute(
                "SELECT user_id FROM profiles WHERE user_id = ?",
                (user_id,)
            )
            exists = cursor.fetchone() is not None

            if exists:
                # Update existing profile
                if profile_data is not None and summary is not None:
                    cursor.execute(
                        """UPDATE profiles
                           SET profile_data = ?, summary = ?, updated_at = ?
                           WHERE user_id = ?""",
                        (json.dumps(profile_data), summary, now, user_id)
                    )
                elif profile_data is not None:
                    cursor.execute(
                        """UPDATE profiles
                           SET profile_data = ?, updated_at = ?
                           WHERE user_id = ?""",
                        (json.dumps(profile_data), now, user_id)
                    )
                elif summary is not None:
                    cursor.execute(
                        """UPDATE profiles
                           SET summary = ?, updated_at = ?
                           WHERE user_id = ?""",
                        (summary, now, user_id)
                    )
            else:
                # Create new profile
                profile_data = profile_data or copy.deepcopy(DEFAULT_PROFILE_TEMPLATE)
                summary = summary or ""
                cursor.execute(
                    """INSERT INTO profiles (user_id, profile_data, summary, updated_at)
                       VALUES (?, ?, ?, ?)""",
                    (user_id, json.dumps(profile_data), summary, now)
                )

            conn.commit()
            return True

    def add_to_profile(
        self,
        user_id: str,
        category: str,
        item: str,
        deduplicate: bool = True
    ) -> bool:
        """Add an item to a profile category.

        Args:
            user_id: User identifier
            category: Category name (diagnoses, medications, etc.)
            item: Item to add
            deduplicate: If True, won't add duplicate items

        Returns:
            True if added successfully
        """
        profile = self.get_user_profile(user_id)
        profile_data = profile["profile_data"]

        if category not in profile_data:
            profile_data[category] = []

        # Check for duplicates
        if deduplicate:
            item_lower = item.lower().strip()
            existing = [i.lower().strip() for i in profile_data[category]]
            if item_lower in existing:
                return True  # Already exists

        profile_data[category].append(item)

        # Update profile and regenerate summary
        self.update_user_profile(user_id, profile_data=profile_data)
        self._regenerate_profile_summary(user_id)

        return True

    def remove_from_profile(
        self,
        user_id: str,
        category: str,
        item_index: int
    ) -> bool:
        """Remove an item from a profile category by index.

        Args:
            user_id: User identifier
            category: Category name (diagnoses, medications, etc.)
            item_index: Index of the item to remove (0-based)

        Returns:
            True if removed successfully, False if index out of range
        """
        profile = self.get_user_profile(user_id)
        profile_data = profile["profile_data"]

        if category not in profile_data:
            return False

        items = profile_data[category]
        if item_index < 0 or item_index >= len(items):
            return False

        # Remove the item
        items.pop(item_index)

        # Update profile and regenerate summary
        self.update_user_profile(user_id, profile_data=profile_data)
        self._regenerate_profile_summary(user_id)

        return True

    def update_profile_item(
        self,
        user_id: str,
        category: str,
        item_index: int,
        new_value: str
    ) -> bool:
        """Update an item in a profile category.

        Args:
            user_id: User identifier
            category: Category name (diagnoses, medications, etc.)
            item_index: Index of the item to update (0-based)
            new_value: New value for the item

        Returns:
            True if updated successfully, False if index out of range
        """
        profile = self.get_user_profile(user_id)
        profile_data = profile["profile_data"]

        if category not in profile_data:
            return False

        items = profile_data[category]
        if item_index < 0 or item_index >= len(items):
            return False

        # Update the item
        items[item_index] = new_value.strip()

        # Update profile and regenerate summary
        self.update_user_profile(user_id, profile_data=profile_data)
        self._regenerate_profile_summary(user_id)

        return True

    def _regenerate_profile_summary(self, user_id: str) -> str:
        """Regenerate the short summary text from profile data.

        Args:
            user_id: User identifier

        Returns:
            Generated summary string
        """
        profile = self.get_user_profile(user_id)
        profile_data = profile["profile_data"]

        summary_parts = []

        # Diagnoses
        if profile_data.get("diagnoses"):
            diagnoses = profile_data["diagnoses"][:5]  # Limit to 5 most recent
            summary_parts.append(f"Diagnoses: {', '.join(diagnoses)}")

        # Risk assessments
        if profile_data.get("risk_assessments"):
            risks = profile_data["risk_assessments"][:3]
            summary_parts.append(f"Risk: {', '.join(risks)}")

        # Medications
        if profile_data.get("medications"):
            meds = profile_data["medications"][:5]
            summary_parts.append(f"Medications: {', '.join(meds)}")

        # Allergies
        if profile_data.get("allergies"):
            allergies = profile_data["allergies"]
            summary_parts.append(f"Allergies: {', '.join(allergies)}")

        # Key lab findings
        if profile_data.get("lab_findings"):
            labs = profile_data["lab_findings"][:3]
            summary_parts.append(f"Labs: {', '.join(labs)}")

        # Key imaging findings
        if profile_data.get("imaging_findings"):
            imaging = profile_data["imaging_findings"][:3]
            summary_parts.append(f"Imaging: {', '.join(imaging)}")

        # Procedures
        if profile_data.get("procedures"):
            procs = profile_data["procedures"][:3]
            summary_parts.append(f"Procedures: {', '.join(procs)}")

        # Notes
        if profile_data.get("notes"):
            notes = profile_data["notes"][:2]
            summary_parts.append(f"Notes: {'; '.join(notes)}")

        summary = ". ".join(summary_parts) if summary_parts else ""

        # Update summary in database
        self.update_user_profile(user_id, summary=summary)

        return summary

    def get_profile_context(self, user_id: str) -> str:
        """Get a formatted context string for injection into new sessions.

        Args:
            user_id: User identifier

        Returns:
            Formatted context string for LLM prompt
        """
        profile = self.get_user_profile(user_id)

        if not profile["summary"] and not any(profile["profile_data"].values()):
            return ""

        # Regenerate summary if empty but data exists
        if not profile["summary"] and any(profile["profile_data"].values()):
            profile["summary"] = self._regenerate_profile_summary(user_id)

        if not profile["summary"]:
            return ""

        return f"[Patient History Summary]\n{profile['summary']}\n"

    def clear_user_profile(self, user_id: str) -> bool:
        """Clear all profile data for a user.

        Args:
            user_id: User identifier

        Returns:
            True if cleared successfully
        """
        return self.update_user_profile(
            user_id,
            profile_data=copy.deepcopy(DEFAULT_PROFILE_TEMPLATE),
            summary=""
        )

    # =========================================================================
    # Session Auto-Compression to Profile
    # =========================================================================

    def compress_session_to_profile(
        self,
        session_id: str,
        user_id: str,
        llm_call: Optional[Callable[[str], str]] = None
    ) -> dict:
        """
        Compress a session's conversation into the user's profile.

        Extracts key clinical information from the session messages
        and updates the user's profile with new findings.

        Args:
            session_id: Session identifier
            user_id: User identifier
            llm_call: Optional LLM function that takes a prompt and returns response.
                      If None, will try to use default LLM from environment.

        Returns:
            Dict with extraction results and stats
        """
        # Get session messages
        messages = self.get_session_messages(session_id)

        if not messages or len(messages) < 2:
            logger.info(f"Session {session_id} has too few messages to compress")
            return {
                "success": False,
                "reason": "Insufficient messages",
                "extracted": {},
                "added_count": 0
            }

        # Format conversation for extraction
        conversation_text = self._format_messages_for_extraction(messages)

        if not conversation_text.strip():
            logger.info(f"Session {session_id} has no meaningful content to compress")
            return {
                "success": False,
                "reason": "No meaningful content",
                "extracted": {},
                "added_count": 0
            }

        # Get or create LLM call function
        if llm_call is None:
            llm_call = self._get_default_llm_call()
            if llm_call is None:
                logger.warning("No LLM available for session compression")
                return {
                    "success": False,
                    "reason": "No LLM available",
                    "extracted": {},
                    "added_count": 0
                }

        # Build extraction prompt
        prompt = SESSION_COMPRESSION_PROMPT.format(conversation=conversation_text)

        try:
            # Call LLM for extraction
            logger.info(f"Compressing session {session_id} to profile for user {user_id}")
            response = llm_call(prompt)

            # Parse JSON response
            extracted = self._parse_extraction_response(response)

            if not extracted:
                logger.warning(f"Failed to parse extraction response for session {session_id}")
                return {
                    "success": False,
                    "reason": "Failed to parse LLM response",
                    "extracted": {},
                    "added_count": 0
                }

            # Add extracted items to profile
            added_count = 0
            for category, items in extracted.items():
                if category in DEFAULT_PROFILE_TEMPLATE and items:
                    for item in items:
                        if item and isinstance(item, str) and item.strip():
                            self.add_to_profile(user_id, category, item.strip())
                            added_count += 1

            logger.info(f"Compression complete: {added_count} items added to profile for user {user_id}")

            return {
                "success": True,
                "reason": "Compression successful",
                "extracted": extracted,
                "added_count": added_count
            }

        except Exception as e:
            logger.error(f"Error during session compression: {str(e)}")
            return {
                "success": False,
                "reason": f"Error: {str(e)}",
                "extracted": {},
                "added_count": 0
            }

    def _format_messages_for_extraction(self, messages: list[dict]) -> str:
        """
        Format session messages into a conversation string for extraction.

        Args:
            messages: List of message dicts

        Returns:
            Formatted conversation string
        """
        conversation_parts = []

        for msg in messages:
            role = msg.get("role", "unknown")
            content = msg.get("content", "")

            # Skip empty or system messages
            if not content or role == "system":
                continue

            # Format role label
            if role == "user":
                role_label = "Patient/User"
            elif role == "assistant":
                role_label = "Medical Assistant"
            else:
                role_label = role.capitalize()

            conversation_parts.append(f"{role_label}: {content}")

        return "\n\n".join(conversation_parts)

    def _parse_extraction_response(self, response: str) -> Optional[dict]:
        """
        Parse the LLM extraction response into a dict.

        Args:
            response: Raw LLM response string

        Returns:
            Parsed dict or None if parsing fails
        """
        if not response:
            return None

        try:
            # Try direct JSON parsing
            return json.loads(response.strip())
        except json.JSONDecodeError:
            pass

        # Try to extract JSON from response (may have extra text)
        try:
            # Find JSON object in response
            start_idx = response.find("{")
            end_idx = response.rfind("}") + 1

            if start_idx >= 0 and end_idx > start_idx:
                json_str = response[start_idx:end_idx]
                return json.loads(json_str)
        except json.JSONDecodeError:
            pass

        # Try to fix common JSON issues
        try:
            # Replace single quotes with double quotes
            fixed = response.replace("'", '"')
            start_idx = fixed.find("{")
            end_idx = fixed.rfind("}") + 1

            if start_idx >= 0 and end_idx > start_idx:
                json_str = fixed[start_idx:end_idx]
                return json.loads(json_str)
        except (json.JSONDecodeError, Exception):
            pass

        logger.warning(f"Could not parse extraction response: {response[:200]}...")
        return None

    def _get_default_llm_call(self) -> Optional[Callable[[str], str]]:
        """
        Get a default LLM call function using available environment config.

        Returns:
            LLM call function or None if not available
        """
        try:
            # Try to use Azure OpenAI from environment
            # Check multiple possible env var names
            import os
            from openai import AzureOpenAI

            azure_endpoint = os.getenv("AZURE_OPENAI_ENDPOINT") or os.getenv("OPENAI_ENDPOINT")
            azure_api_key = os.getenv("AZURE_OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")
            azure_deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4.1")

            # Check if endpoint looks like Azure (contains .azure.)
            if azure_endpoint and azure_api_key and ".azure." in azure_endpoint:
                logger.debug(f"Using Azure OpenAI endpoint: {azure_endpoint}")
                client = AzureOpenAI(
                    azure_endpoint=azure_endpoint,
                    api_key=azure_api_key,
                    api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")
                )

                def llm_call(prompt: str) -> str:
                    response = client.chat.completions.create(
                        model=azure_deployment,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0.1,  # Low temperature for extraction
                        max_tokens=1000
                    )
                    return response.choices[0].message.content

                return llm_call
        except ImportError:
            logger.debug("OpenAI library not available")
        except Exception as e:
            logger.debug(f"Could not initialize Azure OpenAI: {e}")

        try:
            # Try to use standard OpenAI
            import os
            from openai import OpenAI

            openai_api_key = os.getenv("OPENAI_API_KEY")
            openai_model = os.getenv("OPENAI_MODEL", "gpt-4")

            if openai_api_key:
                client = OpenAI(api_key=openai_api_key)

                def llm_call(prompt: str) -> str:
                    response = client.chat.completions.create(
                        model=openai_model,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0.1,
                        max_tokens=1000
                    )
                    return response.choices[0].message.content

                return llm_call
        except ImportError:
            logger.debug("OpenAI library not available")
        except Exception as e:
            logger.debug(f"Could not initialize OpenAI: {e}")

        return None

    def get_session_user_id(self, session_id: str) -> Optional[str]:
        """
        Get the user_id associated with a session.

        Args:
            session_id: Session identifier

        Returns:
            User ID or None if session not found
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT user_id FROM sessions WHERE session_id = ?",
                (session_id,)
            )
            row = cursor.fetchone()
            return row["user_id"] if row else None


# Global instance
history_bank = HistoryBank()
