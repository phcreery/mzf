import doctest
import unittest

import mzf.mzf


def load_tests(loader, tests, ignore):
    tests.addTests(doctest.DocTestSuite(mzf.mzf))
    return tests


if __name__ == "__main__":
    unittest.main()
