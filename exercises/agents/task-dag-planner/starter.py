class CycleError(ValueError):
    """Raised for a dependency cycle. `cycle` starts and ends with the same task."""

    def __init__(self, cycle):
        super().__init__("dependency cycle: " + " -> ".join(cycle))
        self.cycle = list(cycle)


def execution_levels(deps):
    """Return [[tasks with no deps], [tasks one step later], ...], each level sorted."""
    raise NotImplementedError


def critical_path(deps, durations):
    """Return (total duration, [first task, ..., last task]) of the longest dependency chain."""
    raise NotImplementedError
