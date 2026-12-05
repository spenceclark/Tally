"""Dependencies shared by every agent.

It doubles as a small "workbench": the extractor stores the validated ledger here, and the
settler reads it back. That way the ledger never has to round-trip through model text (where
numbers could get mangled).
"""

from dataclasses import dataclass

from tally.models import Ledger


@dataclass
class TallyDeps:
    ledger: Ledger | None = None  # set by the extractor's output validator
