"""Durable execution with DBOS (plumbing, done).

The problem: `tally settle` makes several paid model calls in a row. If the process dies
halfway (crash, deploy, laptop lid), a plain rerun pays for all of them again.

DBOS fixes that by writing a journal to a database (here SQLite, so there's no server):
- A function decorated `@DBOS.workflow()` is the unit that survives a crash
  (see `settle_durably` in tally/pipeline.py).
- Each `DBOSDurability()` capability on an agent turns that agent's model requests into DBOS
  *steps*. A finished step's result is stored, so after a restart it's read back, not re-run.
- On restart, DBOS re-runs the workflow function from the top. Finished steps return their
  stored results instantly, and execution carries on from the first unfinished one.

The rule that follows: code *between* steps must be deterministic, because it runs again on
recovery. Agent tools are not steps. Our tools only read `deps`, so that's fine. A tool with a
real side effect (sending a payment request, say) should be its own `@DBOS.step()`.

Not the same as the conversation store (tally/chat.py). That keeps state *between* runs
(a chat you come back to tomorrow). DBOS keeps state *within* one run so it can be resumed.
"""

from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

from dbos import DBOS, DBOSClient, DBOSConfig

from tally.settings import get_settings

# Pinned on purpose. By default DBOS derives the version from a hash of your workflow code
# and only recovers workflows recorded under the *same* version. While you're editing code
# between a crash and a rerun, that would leave the crashed run stuck. In production you'd
# bump this whenever a change would make old journals replay differently.
APPLICATION_VERSION = "tally-1"


def journal_path(data_dir: Path | None = None) -> Path:
    """Where DBOS keeps its journal: one SQLite file under the data dir."""
    directory = data_dir if data_dir is not None else get_settings().data_dir
    return directory / "dbos.sqlite"


def _database_url(journal: Path) -> str:
    journal.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{journal.as_posix()}"


def dbos_config(data_dir: Path | None = None) -> DBOSConfig:
    """The DBOS settings: a local SQLite journal and quiet logs."""
    return {
        "name": "tally",
        "system_database_url": _database_url(journal_path(data_dir)),
        "application_version": APPLICATION_VERSION,
        "log_level": "WARNING",  # INFO would bury the CLI's JSON output
    }


@contextmanager
def dbos_runtime(data_dir: Path | None = None) -> Generator[None]:
    """Start DBOS for the duration of a block, then shut it down.

    Import the module that defines your workflows *before* entering this, because DBOS
    registers workflows at launch. Launching also recovers any workflow a crashed process left
    unfinished, so only commands that mean to run workflows (`tally settle`) should use it.
    """
    DBOS(config=dbos_config(data_dir))
    DBOS.launch()
    try:
        yield
    finally:
        DBOS.destroy()


def dbos_client(data_dir: Path | None = None) -> DBOSClient:
    """Read the journal without launching DBOS (and so without recovering anything).

    Only `DBOS.launch()` creates the journal's tables, so check `journal_path().exists()` first.
    """
    return DBOSClient(system_database_url=_database_url(journal_path(data_dir)))
