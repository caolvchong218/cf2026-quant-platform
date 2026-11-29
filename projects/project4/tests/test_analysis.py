"""Independent arithmetic, convention and sensitivity checks; no network needed."""
import importlib.util
import math
from pathlib import Path
import unittest

spec=importlib.util.spec_from_file_location('project4_analysis',Path(__file__).resolve().parents[1]/'analyze.py')
a=importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)


class AnalysisChecks(unittest.TestCase):
    def test_time_zero_and_one_year_are_distinct(self):
        self.assertEqual(a.present_value([100],.05),100)
        self.assertAlmostEqual(a.present_value([0,100],.05),100/1.05)

    def test_five_year_closed_form(self):
        self.assertAlmostEqual(a.present_value([0,0,0,0,0,100],.03),100/1.03**5)

    def test_zero_and_negative_rates(self):
        self.assertEqual(a.present_value([0,20,80],0),100)
        self.assertAlmostEqual(a.present_value([0,100],-.01),100/.99)

    def test_invalid_rates_and_cashflows(self):
        for rate in [-1,-2,math.nan,math.inf]:
            with self.assertRaises(ValueError):a.present_value([0,100],rate)
        for cf in [[],[0,math.nan],[[0,100]]]:
            with self.assertRaises(ValueError):a.present_value(cf,.05)

    def test_rate_sensitivity_units(self):
        cf=[0,100];k=.05;h=1e-5
        derivative=a.rate_derivative(cf,k)
        self.assertAlmostEqual(derivative,-100/1.05**2)
        approx=(a.present_value(cf,k+h)-a.present_value(cf,k-h))/(2*h)
        self.assertAlmostEqual(derivative,approx,places=6)

    def test_positive_cashflows_decrease_with_rate(self):
        cf=[0,10,20,100]
        self.assertLess(a.rate_derivative(cf,.03),0)
        self.assertGreater(a.present_value(cf,.03),a.present_value(cf,.05))

    def test_event_returns_compound_not_add(self):
        gap=a.fractional_change(125.61,121.36)
        intraday=a.fractional_change(121.36,117.59)
        full=a.fractional_change(125.61,117.59)
        self.assertAlmostEqual((1+gap)*(1+intraday)-1,full)
        self.assertAlmostEqual(full,-8.02/125.61)
        self.assertNotAlmostEqual(gap+intraday,full,places=4)

    def test_later_cashflow_has_more_relative_rate_exposure(self):
        changes=[]
        for t in [1,5]:
            cf=a.terminal_cashflow(100,t)
            changes.append(a.fractional_change(a.present_value(cf,.03),a.present_value(cf,.05)))
        self.assertLess(changes[1],changes[0])


if __name__=='__main__':unittest.main()
