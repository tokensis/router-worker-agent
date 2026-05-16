"""
Mock tool implementations.

In production, these call your actual backend APIs, databases, or services.
"""

import random
from datetime import datetime, timedelta


# --- Billing Tools ---

def get_invoice(invoice_id: str) -> dict:
    """Retrieve invoice details by ID."""
    # Mock: generate a plausible invoice
    return {
        "invoice_id": invoice_id,
        "amount": 49.00,
        "status": "paid",
        "date": (datetime.now() - timedelta(days=15)).strftime("%Y-%m-%d"),
        "description": "Monthly subscription — Standard Plan",
    }


def apply_credit(amount: float, reason: str) -> dict:
    """Apply a credit to the customer's account."""
    return {
        "status": "applied",
        "credit_amount": amount,
        "reason": reason,
        "reference": f"CR-{random.randint(10000, 99999)}",
        "eta": "1-2 business days",
    }


# --- Support Tools ---

def search_knowledge_base(query: str) -> list[dict]:
    """Search the support knowledge base for relevant articles."""
    # Mock: return canned results
    return [
        {
            "title": f"How to resolve: {query[:40]}",
            "url": "https://support.example.com/article/1234",
            "relevance": 0.91,
        }
    ]


def create_ticket(subject: str, description: str, priority: str = "normal") -> dict:
    """Create a new support ticket."""
    return {
        "ticket_id": f"TKT-{random.randint(100000, 999999)}",
        "subject": subject,
        "priority": priority,
        "status": "open",
        "created_at": datetime.now().isoformat(),
        "eta": "We'll respond within 4 business hours.",
    }


def get_ticket_status(ticket_id: str) -> dict:
    """Get the current status of a support ticket."""
    return {
        "ticket_id": ticket_id,
        "status": "in_progress",
        "last_update": (datetime.now() - timedelta(hours=2)).isoformat(),
        "assigned_to": "Support Team",
    }


# --- Account Tools ---

def get_profile(user_id: str = "current") -> dict:
    """Retrieve account profile information."""
    return {
        "user_id": user_id,
        "name": "Jane Doe",
        "email": "jane.doe@example.com",
        "plan": "Standard",
        "member_since": "2023-04-01",
    }


def update_preferences(preference_key: str, value: str) -> dict:
    """Update a user account preference."""
    return {
        "status": "updated",
        "preference": preference_key,
        "new_value": value,
        "effective": "immediately",
    }
