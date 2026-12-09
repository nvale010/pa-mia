"""Evidence-collection probes. Importing this package registers them."""
from pamia._internal import PROBE_REGISTRY  # noqa: F401

from . import boundary_cloze           # noqa: F401  Wikipedia boundary specialist
from . import hackernews_hierarchical  # noqa: F401  HackerNews hierarchy specialist
from . import rl_policy                # noqa: F401  SimMIA evidence + specialist queries
from . import rl_live                  # noqa: F401  PA-MIA (cross-fitted experts + policy)

__all__ = ["PROBE_REGISTRY", "route_probe", "resolve_probe"]


def route_probe(args, instance):
    return getattr(args, "probe", None) or "rl_live"


async def resolve_probe(args, instance):
    return route_probe(args, instance), "static"
