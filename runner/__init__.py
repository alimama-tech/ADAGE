"""Evolution runner for blueprint-based evolution.

Coordinates the evolution loop:
1. Sample parent blueprints from the database
2. Generate blueprint diffs via LLM
3. Optionally generate new operator code
4. Evaluate mutated blueprints
5. Store results and update the population
"""
