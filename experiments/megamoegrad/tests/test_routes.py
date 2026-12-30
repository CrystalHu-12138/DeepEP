"""Check UDMA route requests against a mocked SHMEM host API."""
import unittest
from unittest.mock import Mock, patch

from experiments.megamoegrad.tests import run_megamoegrad as runner


class TestRoutes(unittest.TestCase):
    def setUp(self):
        self.group = Mock()
        self.group.size.return_value = 2
        self.group.rank.return_value = 0
        self.lib = Mock()
        self.lib.aclshmemx_set_qp_num.return_value = 0
        self.lib.aclshmemx_set_qp_net_layer.return_value = 0

        def read(engine, peer, qp, output):
            self.assertEqual((engine, peer), (8, 1))
            output._obj.value = qp % 2
            return 0

        self.lib.aclshmemx_get_qp_net_layer.side_effect = read

    def configure(self, policy):
        with patch.object(runner.ct, "CDLL", return_value=self.lib):
            return runner.configure_routes(Mock(), 4, policy)

    def test_partial(self):
        self.configure("0xx1")(self.group)
        self.lib.aclshmemx_set_qp_num.assert_called_once_with(8, 4)
        self.assertEqual([c.args for c in self.lib.aclshmemx_set_qp_net_layer.call_args_list],
                         [(8, 0, 0), (8, 3, 1)])
        self.assertEqual(self.lib.aclshmemx_get_qp_net_layer.call_count, 4)

    def test_auto(self):
        self.configure("auto")(self.group)
        self.lib.aclshmemx_set_qp_num.assert_not_called()
        self.lib.aclshmemx_set_qp_net_layer.assert_not_called()

    def test_reject(self):
        for policy in ("01", "0112"):
            with self.assertRaises(ValueError):
                self.configure(policy)
        with self.assertRaises(RuntimeError):
            self.configure("1xxx")(self.group)
        self.lib.aclshmemx_set_qp_net_layer.return_value = -100
        with self.assertRaises(RuntimeError):
            self.configure("0xxx")


if __name__ == "__main__":
    unittest.main()
