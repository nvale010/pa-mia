"""Agentic sampling dispatchers.

Local Hugging Face models use the normal synchronous SimMIA JobScheduler path.
API models retain the asynchronous dispatcher.
"""

from pamia._internal import SAMPLING_METHODS, ASYNC_SAMPLING_METHODS


@SAMPLING_METHODS.register("agentic_probe")
def agentic_probe_hf(rank, args, model, instance) -> dict:
    """Synchronous local-HF probe dispatch.

    This is intentionally compatible with original SimMIA's multiprocessing
    JobScheduler.  For a forced probe (e.g. --probe rl_policy) no async router
    or thread-pool wrapper is involved.
    """
    from pamia.probes import PROBE_REGISTRY, route_probe

    if getattr(args, "probe", None):
        name, reason = args.probe, "forced"
    else:
        if getattr(args, "route", "static") != "static":
            raise ValueError(
                "Local Hugging Face agentic sampling uses the synchronous SimMIA "
                "path. Use --route static or explicitly pass --probe. Agentic "
                "LLM routing remains available for API-model runs."
            )
        name, reason = route_probe(args, instance), "static"

    probe = PROBE_REGISTRY[name]
    if not hasattr(probe, "sample_hf"):
        raise TypeError(
            f"Probe {name!r} does not expose synchronous sample_hf(); "
            "use its normal SimMIA sampling mode or add a local-HF adapter."
        )
    out = probe.sample_hf(rank=rank, args=args, model=model, instance=instance)
    return {**instance, "probe": name, "route_reason": reason, **out}


@ASYNC_SAMPLING_METHODS.register("agentic_probe")
async def agentic_probe_api(rank, args, model, instance) -> dict:
    from pamia.probes import PROBE_REGISTRY, resolve_probe

    name, reason = await resolve_probe(args, instance)
    out = await PROBE_REGISTRY[name].sample(
        rank=rank, args=args, model=model, instance=instance
    )
    return {**instance, "probe": name, "route_reason": reason, **out}
