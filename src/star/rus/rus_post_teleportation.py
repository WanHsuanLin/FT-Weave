from .rus_routing import solve_return_move
from src.ds import FactoryPool, TFactoryPool
from src.routing_aware_matching import forward_move_cost, get_return_assignment


def rus_post_teleportation(
    routing_batches: list[list[tuple[int, int, int, int, int, int]]],
    factory_pool: FactoryPool | TFactoryPool,
    trivial_return: bool = False,
    decompose_move: bool = False,
    n_aods: int = 1,
    return_assignment: str | None = None,
) -> list[list[tuple[int, int, int, int, int, int]]]:
    # return factories qubit to empty spot
    replayed = [
        [(-1, x_f, y_f, factory_id, x_q, y_q) for _, x_q, y_q, factory_id, x_f, y_f in batches]
        for batches in routing_batches
    ]
    if trivial_return:
        return_routing_batches = replayed
    elif (return_assignment or get_return_assignment()) == "keep":
        # Same return locations as the forward move; only the batching is redone.
        rebatched = solve_return_move(
            routing_batches, factory_pool, decompose_move=decompose_move, reassign=False
        )
        return_routing_batches = min(
            (rebatched, replayed),
            key=lambda b: forward_move_cost([x for x in b if x], n_aods),
        )
    else:
        # print("Optimize return move.")
        return_routing_batches = solve_return_move(
            routing_batches, factory_pool, decompose_move=decompose_move
        )
    return return_routing_batches
