"""Intent constants.

Keep intent names centralized so you can change training data without hunting strings.
"""

from __future__ import annotations

# Fixed intents handled by Rasa responses
INTENT_GREET = "greet"
INTENT_GOODBYE = "goodbye"
INTENT_FAQ_HOURS = "faq_hours"
INTENT_FAQ_PRICING = "faq_pricing"

# Typical Rasa defaults
INTENT_NLU_FALLBACK = "nlu_fallback"

FIXED_INTENTS = {
    INTENT_GREET,
    INTENT_GOODBYE,
    INTENT_FAQ_HOURS,
    INTENT_FAQ_PRICING,
}
