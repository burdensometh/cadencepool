class CadencePoolError(Exception):
    """Base class for product errors."""


class LayoutError(CadencePoolError):
    pass


class CodecError(CadencePoolError):
    pass


class IntegrityError(CodecError):
    pass


class BudgetError(CadencePoolError):
    pass


class PoolStateError(CadencePoolError):
    pass


class LeaseError(PoolStateError):
    pass


class RecomputeError(PoolStateError):
    pass


class SnapshotError(CadencePoolError):
    pass

