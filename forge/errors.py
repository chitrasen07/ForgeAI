class ForgeError(RuntimeError):
    """A user-facing factory failure with a message that can be reported as-is."""


class ConfigError(ForgeError):
    """Invalid or incomplete environment configuration."""


class BudgetExceeded(ForgeError):
    """The configured token budget cannot cover another model call."""


class QuotaExhausted(BudgetExceeded):
    """Every configured model has hit the provider's daily token cap."""
