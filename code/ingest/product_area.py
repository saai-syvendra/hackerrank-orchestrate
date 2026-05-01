"""Derive a `product_area` slug from each doc's breadcrumbs / path.

The sample CSV uses values like `screen`, `community`, `privacy`, `travel_support`,
`general_support`, `conversation_management`. We map breadcrumbs / paths to a small
set of slugs that will be stable to filter on. The agent later picks one of these
when emitting the output.
"""
from __future__ import annotations

from pathlib import Path

import config


# Aliases: when the breadcrumb (lowercased, slugified) matches a key, output the value.
# Anything not listed here falls through to a slug of the breadcrumb itself.
HACKERRANK_ALIASES = {
    "hackerrank_community": "community",
    "general_help": "general_help",
    "interview_settings": "interviews",
    "interviews": "interviews",
    "screen": "screen",
    "library": "library",
    "engage": "engage",
    "settings": "settings",
    "skillup": "skillup",
    "integrations": "integrations",
    "academy": "academy",
    "chakra": "chakra",
    "release_notes": "release_notes",
    "reports": "reports",
    "billing": "billing",
    "resume_builder": "resume_builder",
    "plagiarism_detection": "plagiarism_detection",
    "frequently_asked_questions": "faq",
    "faqs": "faq",
    "uncategorized": "uncategorized",
}

CLAUDE_ALIASES = {
    "privacy_and_legal": "privacy",
    "conversation_management": "conversation_management",
    "claude_code": "claude_code",
    "claude_for_education": "claude_for_education",
    "claude_for_government": "claude_for_government",
    "claude_for_nonprofits": "claude_for_nonprofits",
    "claude_api_and_console": "claude_api",
    "team_and_enterprise_plans": "team_and_enterprise_plans",
    "pro_and_max_plans": "pro_and_max_plans",
    "amazon_bedrock": "amazon_bedrock",
    "claude_desktop": "claude_desktop",
    "claude_in_chrome": "claude_in_chrome",
    "claude_mobile_apps": "claude_mobile_apps",
    "connectors": "connectors",
    "safeguards": "safeguards",
    "identity_management_(sso,_jit,_scim)": "identity_management",
    "identity_management": "identity_management",
    "billing": "billing",
    "pricing_and_billing": "billing",
    "usage_and_limits": "usage_and_limits",
    "troubleshooting": "troubleshooting",
}

VISA_PATH_MAP = {
    "support/consumer/travel-support": "travel_support",
    "support/consumer": "consumer",
    "support/merchant": "merchant",
    "support/small-business": "small_business",
    "support": "general_support",
}

# The full label set the agent picks from. Anything outside this is allowed
# (the schema validator will slugify), but we use this list in the system prompt
# so the agent biases toward stable labels.
KNOWN_LABELS = sorted(
    set(HACKERRANK_ALIASES.values())
    | set(CLAUDE_ALIASES.values())
    | set(VISA_PATH_MAP.values())
    | {"general"}
)


def _slug(s: str) -> str:
    return s.strip().lower().replace(" ", "_").replace("-", "_").replace("(", "").replace(")", "")


def derive_product_area(company: str, breadcrumbs: list[str], abs_path: Path) -> str:
    """Pick a stable product_area slug for a doc."""
    if company == "Visa":
        try:
            rel = abs_path.relative_to(config.DATA_DIR / "visa")
        except ValueError:
            return "general_support"
        # Match deepest path prefix first.
        parts = rel.parts
        for depth in range(len(parts), 0, -1):
            key = "/".join(parts[:depth]).removesuffix(".md")
            if key in VISA_PATH_MAP:
                return VISA_PATH_MAP[key]
        return "general_support"

    # HR / Claude — use breadcrumbs[0] if present.
    if breadcrumbs:
        slug = _slug(breadcrumbs[0])
        aliases = HACKERRANK_ALIASES if company == "HackerRank" else CLAUDE_ALIASES
        return aliases.get(slug, slug)

    # Fallback: directory name under the company root.
    try:
        rel = abs_path.relative_to(config.COMPANY_DIRS[company])
        if len(rel.parts) >= 2:
            return _slug(rel.parts[0])
    except (ValueError, KeyError):
        pass
    return "general"
