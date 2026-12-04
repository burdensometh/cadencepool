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


class ReceiptError(PoolStateError):
    """Base class for idempotent backward-completion receipts."""


class ReceiptConflict(ReceiptError):
    """The same activation was offered to a different training step/request."""


class ReceiptInProgress(ReceiptError):
    """A completion for this activation is already running."""


class SnapshotError(CadencePoolError):
    pass

