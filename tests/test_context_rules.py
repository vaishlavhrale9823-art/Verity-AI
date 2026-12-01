import unittest
from types import SimpleNamespace

from src.context_rules import (
    both_explicitly_closed, same_explicit_schedule,
    schedule_context_compatible, schedule_days,
)


class ScheduleContextTests(unittest.TestCase):
    def test_weekday_range_expands_to_weekdays(self):
        self.assertEqual(
            schedule_days("The library is open Monday to Friday, 9 AM to 5 PM."),
            {"monday", "tuesday", "wednesday", "thursday", "friday"},
        )

    def test_weekday_and_saturday_are_not_comparable(self):
        weekday = "The library is open Monday to Friday, 9 AM to 5 PM."
        saturday = "On Saturdays, the library operates from 10 AM to 2 PM."
        self.assertFalse(schedule_context_compatible(weekday, saturday))

    def test_same_saturday_schedule_is_comparable(self):
        a = "On Saturdays, the library operates from 10 AM to 2 PM."
        b = "The library is open from 10:00 AM to 2:00 PM on Saturdays."
        self.assertTrue(schedule_context_compatible(a, b))
        self.assertTrue(same_explicit_schedule(a, b))

    def test_sunday_and_public_holiday_scope_overlaps(self):
        a = "The library is closed on Sundays and on public holidays."
        b = "The library is closed on Sundays."
        self.assertTrue(schedule_context_compatible(a, b))
        self.assertTrue(both_explicitly_closed(a, b))

    def test_mapping_metadata_is_used(self):
        a = {"claim": "Open 9 AM to 5 PM", "topic": "weekday opening hours"}
        b = {"claim": "Open 10 AM to 2 PM", "topic": "Saturday opening hours"}
        self.assertFalse(schedule_context_compatible(a, b))


if __name__ == "__main__":
    unittest.main()
