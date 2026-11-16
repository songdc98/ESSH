from __future__ import annotations

def rank_is_narrow(rank: int, step: int, period: int) -> bool:
    if period <= 0:
        return False
    return (rank + step) % period == period - 1

def n_full_ranks(world: int, step: int, period: int) -> int:
    return sum((0 if rank_is_narrow(r, step, period) else 1 for r in range(world)))

def check_config(world: int, period: int, full_microbatches: int, budget_per_microbatch: bool, budget_shared_rng: bool, ddp_overlap: bool):
    if period <= 0:
        return
    if period < 2:
        raise SystemExit('--rank-mix-period must be >= 2 (1 - 1/p full share)')
    if not budget_per_microbatch:
        raise SystemExit('--rank-mix-period needs --budget-per-microbatch')
    if budget_shared_rng:
        raise SystemExit('--rank-mix-period needs per-rank budget streams (drop --budget-shared-rng)')
    if full_microbatches:
        raise SystemExit('--rank-mix-period replaces --full-microbatches; pass --full-microbatches 0')
    if ddp_overlap:
        raise SystemExit('--rank-mix-period is incompatible with --ddp-overlap (narrow ranks may leave parameters without a gradient)')
    if world > 1 and world % period:
        raise SystemExit(f'--rank-mix-period {period} must divide the world size {world} for an exact per-step full count')

def step_tiers(step: int, rank: int, accum_eff: int, *, k_max: int, n_full: int, period: int, draw):
    if period > 0:
        if rank_is_narrow(rank, step, period):
            return [draw() for _ in range(accum_eff)]
        return [k_max] * accum_eff
    return [k_max if m < n_full else draw() for m in range(accum_eff)]
