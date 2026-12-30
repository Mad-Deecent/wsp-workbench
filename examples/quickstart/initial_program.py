# EVOLVE-BLOCK-START
def search_minimum(func, bounds=(-5.0, 5.0), steps=200):
    """Return (x, y) minimizing func(x, y) within bounds."""
    lo, hi = bounds
    best_x, best_y = 0.0, 0.0
    best_val = func(best_x, best_y)
    span = hi - lo
    side = max(2, int(steps ** 0.5))
    for i in range(side):
        for j in range(side):
            x = lo + span * i / (side - 1)
            y = lo + span * j / (side - 1)
            val = func(x, y)
            if val < best_val:
                best_x, best_y, best_val = x, y, val
    return best_x, best_y
# EVOLVE-BLOCK-END
