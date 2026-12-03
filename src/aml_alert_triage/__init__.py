"""aml-alert-triage: rank accounts for financial-crime review.

Features from an earlier window, labels from a later one; evaluated as
precision at the alert capacity a financial-crime unit can actually staff.
"""

from aml_alert_triage.cli import main

__all__ = ["main"]
__version__ = "0.1.0"
