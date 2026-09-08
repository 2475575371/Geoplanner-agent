import math
import sys
import unittest
from pathlib import Path

from shapely.geometry import LineString

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geoplanner.export import _road_parts


class RoadPartsTests(unittest.TestCase):
    def test_parts_preserve_bends_and_limit_spacing(self):
        line = LineString([(0, 0), (0.025, 0), (0.025, 0), (0.025, 0.025)])
        parts = list(_road_parts(line, 1000))
        self.assertEqual(len(parts), 6)
        self.assertEqual(parts[0][0], (0, 0))
        self.assertEqual(parts[-1][1], (0.025, 0.025))
        self.assertEqual(parts[2][1], (0.025, 0))
        for start, end in parts:
            self.assertGreater(math.dist(start, end), 0)
            self.assertLessEqual(math.dist(start, end) * 1000, 10)
        for left, right in zip(parts, parts[1:]):
            self.assertEqual(left[1], right[0])


if __name__ == "__main__":
    unittest.main()
