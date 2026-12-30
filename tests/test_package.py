import unittest

from nexarecommend import __version__


class PackageTests(unittest.TestCase):
    def test_package_version_is_defined(self) -> None:
        self.assertEqual(__version__, "0.1.0")


if __name__ == "__main__":
    unittest.main()
