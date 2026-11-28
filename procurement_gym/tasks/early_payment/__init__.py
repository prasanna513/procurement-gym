"""Early-payment discount capture: pick which approved invoices to pay today, under a cash limit,
to maximise discounts taken. Graded against the exact optimum."""

from procurement_gym.tasks.early_payment.generator import GeneratedRun, generate_case
from procurement_gym.tasks.early_payment.grader import Grade, grade
from procurement_gym.tasks.early_payment.solver import eligible_invoices, solve

__all__ = ["GeneratedRun", "Grade", "eligible_invoices", "generate_case", "grade", "solve"]
