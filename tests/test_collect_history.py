import unittest
from datetime import date
from scripts.collect_history import days, bounds, safe

class CollectorTests(unittest.TestCase):
    def test_exclusive_end(self):
        self.assertEqual(list(days(date(2026,12,1),date(2026,12,3))),[date(2026,12,1),date(2026,12,2)])
    def test_bounds(self):
        a,b=bounds(date(2026,12,1))
        self.assertEqual((b-a).total_seconds(),86400)
        self.assertEqual(a.utcoffset().total_seconds(),0)
    def test_safe(self):
        self.assertEqual(safe('Live 4'),'Live_4')
