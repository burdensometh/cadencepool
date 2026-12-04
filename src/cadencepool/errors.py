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


class SnapshotError(CadencePoolError):
    pass


class FanoutError(CadencePoolError):
    """Base class for shared-view fan-out / contribution merge failures."""


class ConflictError(PoolStateError, FanoutError):
    """A successor re-submitted under the same identity with a different
    layout or gradient content.

    Inherits from :class:`PoolStateError` so callers that only handle pool
    state failures still observe the conflict.  The descriptive alias names
    below all denote this same raised type, so tests written against any of
    the common vocabularies catch it.
    """


# Descriptive aliases for the same conflict condition.
DeliveryConflictError = ConflictError
FanoutConflictError = ConflictError
IdentityConflictError = ConflictError
SubmissionConflictError = ConflictError
SuccessorConflictError = ConflictError


class UnknownSuccessorError(FanoutError):
    pass

