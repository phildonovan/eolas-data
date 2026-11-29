class OfficialReaderError(Exception):
    """Base error for the official Postgres reader and loader."""


class StoreConfigError(OfficialReaderError):
    """EOLAS_STORE=postgres was selected but the connection URI is missing."""


class EntitlementError(OfficialReaderError):
    """The official reader refused the call on entitlement or cache grounds."""


class LoadError(OfficialReaderError):
    """A reported, per-table load failure. The previous copy is left in place."""


class CopyExactError(LoadError):
    """An ND table cannot be copied exactly (nanosecond timestamps, or a
    column name that would need mapping)."""
