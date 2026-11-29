"""Director rules: what the engine does with the vision model's scene reading (no model needed)."""
import unittest

from cineforge_engine.vision.director import direction_to_look

DESIGN = "design:test"


def look(direction, ranking=("night", "dusk", "day_soft"), palettes=("complementary", "natural"),
         design=DESIGN, measured=False):
    return direction_to_look(direction, list(ranking), list(palettes), design, measured)


class TestDirector(unittest.TestCase):
    def test_lit_night_gets_the_design_whatever_the_mood(self):
        for mood in ("warm", "calm", "gritty", None):
            d = {"time": "night", "light": "signage", "mood": mood} if mood else {"time": "night", "light": "signage"}
            self.assertEqual(look(d)[1], DESIGN, mood)

    def test_lit_night_without_design_gets_neon(self):
        self.assertEqual(look({"time": "night", "light": "signage", "mood": "warm"}, design=None)[1], "neon")

    def test_lamp_in_a_dark_room_is_not_a_neon_street(self):
        d = {"subject": "object", "time": "day", "light": "practical lamps", "mood": "calm"}
        self.assertNotEqual(look(d, measured=True)[1], DESIGN)

    def test_daylight_scene_never_gets_the_design(self):
        d = {"time": "day", "light": "overcast", "mood": "gritty"}
        self.assertNotEqual(look(d, ranking=("day_soft", "day_hard"))[1], DESIGN)

    def test_camera_data_outranks_the_model_on_tonal_style(self):
        d = {"time": "night", "light": "overcast", "mood": "cold"}
        tonal, *_ = look(d, ranking=("day_soft", "day_hard"), measured=True)
        self.assertIsNone(tonal)                          # engine keeps its own measured choice

    def test_people_under_the_design_are_held_back(self):
        d = {"subject": "people", "time": "night", "light": "mixed", "mood": "tense"}
        self.assertLess(look(d)[2], 1.0)

    def test_answers_off_the_list_change_nothing(self):
        self.assertEqual(look({})[:3], (None, None, 1.0))


if __name__ == "__main__":
    unittest.main()
