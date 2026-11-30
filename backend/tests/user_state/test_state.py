
"""Tests for assembled user-state calculations."""

import unittest

from datetime import datetime, timedelta, timezone

from backend.user_state.state import build_user_state


class UserStateTests(unittest.TestCase):

    def setUp(self):
        self.now = datetime(
            2026, 11, 20, 12, 0, 0,
            tzinfo=timezone.utc,
        )

    def make_event(
        self,
        event_type,
        minutes_ago,
        duration_ms=None,
        classification=None,
        video_id="video-1",
    ):
        event = {
            "event_type": event_type,
            "occurred_at": self.now - timedelta(
                minutes=minutes_ago
            ),
            "video_id": video_id,
            "watch_duration_ms": duration_ms,
            "metadata": {},
        }

        if classification is not None:
            event["metadata"]["skip_classification"] = (
                classification
            )

        return event

    def test_empty_history_returns_zero_state(self):
        result = build_user_state(
            events=[],
            session_watch_ms=0,
            now=self.now,
        )

        self.assertEqual(result["session_watch_ms"], 0)
        self.assertEqual(result["recent_watch_ms"], 0)
        self.assertEqual(result["recent_departures"], [])
        self.assertEqual(result["watch_exposures"], [])
        self.assertEqual(result["current_fatigue"], 0.0)
        self.assertEqual(result["carryover_fatigue"], 0.0)
        self.assertEqual(result["fatigue_risk"], 0.0)
        self.assertEqual(result["recovery_need"], 0.0)

    def test_returns_all_expected_fields(self):
        result = build_user_state(
            events=[],
            session_watch_ms=1000,
            now=self.now,
        )

        expected_fields = {
            "session_watch_ms",
            "recent_watch_ms",
            "recent_departures",
            "watch_exposures",
            "current_fatigue",
            "carryover_fatigue",
            "fatigue_risk",
            "recovery_need",
        }

        self.assertEqual(set(result.keys()), expected_fields)

    def test_recent_watch_is_aggregated(self):
        events = [
            self.make_event("watch", 1, 60000),
            self.make_event("watch", 2, 30000),
            self.make_event("watch", 10, 90000),
        ]

        result = build_user_state(
            events=events,
            session_watch_ms=180000,
            now=self.now,
        )

        self.assertEqual(result["recent_watch_ms"], 90000)

    def test_recent_departures_are_preserved(self):
        events = [
            self.make_event(
                "skip",
                1,
                classification="early",
            ),
            self.make_event(
                "skip",
                2,
                classification="late",
            ),
            self.make_event(
                "skip",
                3,
                classification="mid",
            ),
        ]

        result = build_user_state(
            events=events,
            session_watch_ms=0,
            now=self.now,
        )

        self.assertEqual( result["recent_departures"], ["mid", "late", "early"],)

    def test_current_fatigue_is_calculated(self):
        result = build_user_state(
            events=[],
            session_watch_ms=15 * 60 * 1000,
            now=self.now,
        )

        self.assertEqual(result["current_fatigue"], 0.2)

    def test_carryover_defaults_to_zero(self):
        result = build_user_state(
            events=[],
            session_watch_ms=0,
            now=self.now,
        )

        self.assertEqual(result["carryover_fatigue"], 0.0)

    def test_previous_fatigue_is_decayed(self):
        result = build_user_state(
            events=[],
            session_watch_ms=0,
            now=self.now,
            previous_fatigue=0.8,
            elapsed_since_previous_session=timedelta(
                minutes=30
            ),
        )

        self.assertEqual(result["carryover_fatigue"], 0.4)

    def test_overall_fatigue_includes_carryover(self):
        result = build_user_state(
            events=[],
            session_watch_ms=15 * 60 * 1000,
            now=self.now,
            previous_fatigue=0.8,
            elapsed_since_previous_session=timedelta(
                minutes=30
            ),
        )

        self.assertEqual(result["current_fatigue"], 0.2)
        self.assertEqual(result["carryover_fatigue"], 0.4)
        self.assertEqual(result["fatigue_risk"], 0.24)

    def test_recovery_need_matches_fatigue_risk(self):
        result = build_user_state(
            events=[],
            session_watch_ms=15 * 60 * 1000,
            now=self.now,
        )

        self.assertEqual(
            result["recovery_need"],
            result["fatigue_risk"],
        )

    def test_watch_exposures_preserve_video_ids(self):
        events = [
            self.make_event(
                "watch",
                2,
                12000,
                video_id="video-A",
            ),
            self.make_event(
                "watch",
                4,
                15000,
                video_id="video-B",
            ),
        ]

        result = build_user_state(
            events=events,
            session_watch_ms=27000,
            now=self.now,
        )

        exposure_ids = []

        for exposure in result["watch_exposures"]:
            exposure_ids.append(exposure["video_id"])

        self.assertEqual(
            exposure_ids,
            ["video-B", "video-A"],
        )

    def test_elapsed_time_without_previous_fatigue_is_rejected(self):
        with self.assertRaises(ValueError):
            build_user_state(
                events=[],
                session_watch_ms=0,
                now=self.now,
                elapsed_since_previous_session=timedelta(
                    minutes=10
                ),
            )

    def test_previous_fatigue_without_elapsed_time_is_rejected(self):
        with self.assertRaises(ValueError):
            build_user_state(
                events=[],
                session_watch_ms=0,
                now=self.now,
                previous_fatigue=0.5,
            )

    def test_invalid_elapsed_time_type_is_rejected(self):
        with self.assertRaises(TypeError):
            build_user_state(
                events=[],
                session_watch_ms=0,
                now=self.now,
                previous_fatigue=0.5,
                elapsed_since_previous_session=10,
            )


if __name__ == "__main__":
    unittest.main()
