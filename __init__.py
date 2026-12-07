"""ADAGE - v2 Blueprint-based Evolution Framework.

Provides structure-level evolution by operating on declarative algorithm blueprints
(YAML) rather than raw Python code. The framework consists of:

- Operator Library (lib/): Reusable, standardized operator modules and functions
- Graph Executor (executor/): Parses blueprints and builds/runs computation graphs
- Evaluation (evaluation/): Blueprint-aware evaluation harness
- Runner (runner/): Evolution engine that generates blueprint diffs
"""

__version__ = "2.0.0"
