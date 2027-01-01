import unittest
from unittest.mock import patch

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from helper_functions import plot_decision_boundary


class DecisionBoundaryTests(unittest.TestCase):
    def test_predictions_follow_output_shape_even_with_two_observed_labels(self):
        points = torch.tensor([[-1., -1.], [1., 1.]])
        labels = torch.tensor([0, 1])

        for logits, expected in (([2., 1.], 0), ([1., 2., 3.], 2), ([2.], 1)):
            with self.subTest(logits=logits):
                # Repeat fixed scores at every point in the plotting grid.
                class FixedScores(torch.nn.Module):
                    def forward(self, x):
                        return torch.tensor(logits).expand(len(x), -1)

                self.addCleanup(plt.close, plt.figure())
                with patch.object(plt, "contourf", wraps=plt.contourf) as contour:
                    plot_decision_boundary(FixedScores(), points, labels)
                grid_x, _, predicted = contour.call_args.args
                self.assertEqual(predicted.shape, grid_x.shape)
                self.assertTrue((predicted == expected).all())
