import unittest
from types import SimpleNamespace

from src.classifications import Classification
from src.reflection import (
    ReflectionResult, VerificationChecks, _apply_contradiction_safety_guard,
)


def checks():
    return VerificationChecks(
        same_entity=True, same_event_or_topic=True, same_context=True,
        dates_compatible=True, times_compatible=False,
        numerical_values_compatible=True, conditions_compatible=True,
        scope_compatible=True, could_both_be_true=False,
        no_unsupported_inference=True, sufficient_evidence=True,
    )


def result():
    return ReflectionResult(
        original_classification=Classification.CONTRADICTION,
        revised_classification=Classification.CONTRADICTION,
        changed=False, confidence=0.99, reasoning="The times differ.",
        missing_evidence=[], verification_checks=checks(),
    )


def initial(a, b):
    return SimpleNamespace(
        evidence_a=SimpleNamespace(claim=a),
        evidence_b=SimpleNamespace(claim=b),
    )


class ScheduleReflectionGuardTests(unittest.TestCase):
    def test_weekday_vs_saturday_becomes_related(self):
        guarded = _apply_contradiction_safety_guard(
            result(), initial(
                "The library is open Monday to Friday, 9 AM to 5 PM.",
                "On Saturdays, the library operates from 10 AM to 2 PM.",
            )
        )
        self.assertEqual(guarded.revised_classification, Classification.RELATED_BUT_NOT_CONTRADICTORY)
        self.assertTrue(guarded.changed)

    def test_matching_saturday_hours_become_consistent(self):
        guarded = _apply_contradiction_safety_guard(
            result(), initial(
                "On Saturdays, the library operates from 10 AM to 2 PM.",
                "The library is open from 10:00 AM to 2:00 PM on Saturdays.",
            )
        )
        self.assertEqual(guarded.revised_classification, Classification.CONSISTENT)

    def test_matching_sunday_closure_becomes_consistent(self):
        guarded = _apply_contradiction_safety_guard(
            result(), initial(
                "The library is closed on Sundays and public holidays.",
                "The library is closed on Sundays.",
            )
        )
        self.assertEqual(guarded.revised_classification, Classification.CONSISTENT)


if __name__ == "__main__":
    unittest.main()
