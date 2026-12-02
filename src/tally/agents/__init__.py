"""PART 3 - Pydantic AI agents (+ Pydantic AI Harness capabilities).

- extractor.py : free text -> `Ledger`     (structured output, deps, output validator)
- settler.py   : ledger -> `Settlement`    (harness CodeMode: model writes code, Monty runs it)
- assistant.py : chatty front door        (harness SubAgents: delegates to the other two)

`tally.pipeline` chains extractor -> settler in code (programmatic hand-off).
"""
