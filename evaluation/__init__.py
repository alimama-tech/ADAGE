"""Evaluation module for blueprint-based models.

Provides a unified evaluation pipeline that:
1. Loads a blueprint YAML
2. Builds a model via GraphExecutor
3. Trains the model using the blueprint's procedure definitions
4. Evaluates on configured AuctionNet offline traffic
5. Reports structured metrics
"""
