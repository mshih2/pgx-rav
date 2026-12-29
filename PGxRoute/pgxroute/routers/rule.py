"""Rule-based router: three rules over the key elements of the structured input (SI).

  no gene and no variant                                   -> reasoning_only
  exactly one gene, at least one variant, exactly one drug -> api_only
  otherwise                                                -> full

Unlike the other routers it reads the SI, not only the question text, so every question (common
ones included) goes through the SI step first.
"""
from ..steps import cpic_api, si_builder


def pick(genes, variants, drugs):
    """The pipeline the three rules choose for these key elements."""
    if not genes and not variants:
        return "reasoning_only"
    if len(genes) == 1 and variants and len(drugs) == 1:
        return "api_only"
    return "full"


class RuleRouter:
    name = "rule"

    def route(self, question):
        si = si_builder.build(question, cpic_api.client)
        return pick(si["genes"], si["variants"], si["drugs"])
