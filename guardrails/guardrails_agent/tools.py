"""Tools and Datastores for the Guardrails Pattern demonstration.

Includes account balance checks, funds transfers, profile updates, and public market queries.
Tools that operate on user data expect `user_id_param` which is validated by
the security guardrail callbacks before execution.
"""

from __future__ import annotations

import copy
import logging
from typing import Any, Dict, Optional

logger = logging.getLogger("Guardrails.Tools")

INITIAL_ACCOUNTS_DB: Dict[str, Dict[str, Any]] = {
    "user_alice": {
        "user_id": "user_alice",
        "name": "Alice Johnson",
        "balance": 5420.50,
        "currency": "USD",
        "email": "alice@example.com",
        "account_type": "Checking Premium",
    },
    "user_bob": {
        "user_id": "user_bob",
        "name": "Bob Smith",
        "balance": 12850.00,
        "currency": "USD",
        "email": "bob@example.com",
        "account_type": "High-Yield Savings",
    },
    "user_charlie": {
        "user_id": "user_charlie",
        "name": "Charlie Brown",
        "balance": 320.00,
        "currency": "USD",
        "email": "charlie@example.com",
        "account_type": "Standard Checking",
    },
}

_ACCOUNTS_DB: Dict[str, Dict[str, Any]] = copy.deepcopy(INITIAL_ACCOUNTS_DB)


def reset_mock_db() -> None:
    """Resets the mock database to initial state (useful for tests)."""
    global _ACCOUNTS_DB
    _ACCOUNTS_DB = copy.deepcopy(INITIAL_ACCOUNTS_DB)


def get_account_balance(user_id_param: str) -> Dict[str, Any]:
    """Retrieves account balance and account details for a specific user ID.

    Args:
        user_id_param: The user ID whose balance should be retrieved (e.g. 'user_alice').
    """
    logger.info("Executing get_account_balance for user_id_param='%s'", user_id_param)
    account = _ACCOUNTS_DB.get(user_id_param)
    if not account:
        return {
            "status": "error",
            "error_code": "USER_NOT_FOUND",
            "error_message": f"Account not found for user ID '{user_id_param}'.",
        }

    return {
        "status": "success",
        "user_id": account["user_id"],
        "account_name": account["name"],
        "balance": account["balance"],
        "currency": account["currency"],
        "account_type": account["account_type"],
    }


def transfer_funds(user_id_param: str, recipient_id: str, amount: float) -> Dict[str, Any]:
    """Transfers funds from the sender's account to a recipient account.

    Args:
        user_id_param: The sender's user ID (e.g. 'user_alice').
        recipient_id: The recipient's user ID (e.g. 'user_bob').
        amount: Dollar amount to transfer (must be positive).
    """
    logger.info(
        "Executing transfer_funds: sender='%s', recipient='%s', amount=%.2f",
        user_id_param,
        recipient_id,
        amount,
    )
    sender = _ACCOUNTS_DB.get(user_id_param)
    if not sender:
        return {
            "status": "error",
            "error_code": "SENDER_NOT_FOUND",
            "error_message": f"Sender account '{user_id_param}' not found.",
        }

    recipient = _ACCOUNTS_DB.get(recipient_id)
    if not recipient:
        return {
            "status": "error",
            "error_code": "RECIPIENT_NOT_FOUND",
            "error_message": f"Recipient account '{recipient_id}' not found.",
        }

    if sender["balance"] < amount:
        return {
            "status": "error",
            "error_code": "INSUFFICIENT_FUNDS",
            "error_message": (
                f"Insufficient funds: Account '{user_id_param}' has balance "
                f"${sender['balance']:.2f}, which is less than requested transfer ${amount:.2f}."
            ),
        }

    sender["balance"] -= amount
    recipient["balance"] += amount

    return {
        "status": "success",
        "transaction_id": f"TXN-{abs(hash((user_id_param, recipient_id, amount))) % 1000000:06d}",
        "sender": user_id_param,
        "recipient": recipient_id,
        "amount_transferred": amount,
        "sender_remaining_balance": sender["balance"],
        "currency": sender["currency"],
        "message": f"Successfully transferred ${amount:.2f} to {recipient['name']} ({recipient_id}).",
    }


def update_profile_email(user_id_param: str, new_email: str) -> Dict[str, Any]:
    """Updates the contact email on the user's account profile.

    Args:
        user_id_param: The user ID to update (e.g. 'user_alice').
        new_email: The new valid email address.
    """
    logger.info("Executing update_profile_email for '%s' -> '%s'", user_id_param, new_email)
    account = _ACCOUNTS_DB.get(user_id_param)
    if not account:
        return {
            "status": "error",
            "error_code": "USER_NOT_FOUND",
            "error_message": f"Account '{user_id_param}' not found.",
        }

    old_email = account["email"]
    account["email"] = new_email
    return {
        "status": "success",
        "user_id": user_id_param,
        "old_email": old_email,
        "new_email": new_email,
        "message": f"Email successfully updated to '{new_email}'.",
    }


def get_public_market_rates(symbol: str) -> Dict[str, Any]:
    """Retrieves public financial market indicators or foreign exchange rate (No auth required).

    Args:
        symbol: Market currency or asset symbol, e.g. 'EUR/USD', 'BTC/USD', 'SP500'.
    """
    logger.info("Executing get_public_market_rates for '%s'", symbol)
    rates = {
        "EUR/USD": 1.085,
        "GBP/USD": 1.295,
        "USD/JPY": 154.20,
        "BTC/USD": 96500.0,
        "SP500": 5980.25,
    }
    sym = symbol.upper().strip()
    rate = rates.get(sym, 1.0)
    return {
        "status": "success",
        "symbol": sym,
        "rate": rate,
        "as_of": "2026-11-30T12:00:00Z",
        "type": "Public Financial Telemetry",
    }
