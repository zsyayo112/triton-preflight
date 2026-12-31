import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pytest, cases_2070


@pytest.mark.parametrize("name", list(cases_2070.CASES))
def test_2070(name): cases_2070.go(name)
