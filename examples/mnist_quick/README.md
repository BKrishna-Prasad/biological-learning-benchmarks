# Executed comparison

All numbers below come from completed run records.

| Rule | Training examples | Seeds | Test accuracy | Training time |
| --- | ---: | ---: | ---: | ---: |
| backprop | 3000 | 3 | 82.53 ± 0.68% | 3.71 s |
| forward_forward | 3000 | 3 | 47.72 ± 8.42% | 7.50 s |
| predictive_coding | 3000 | 3 | 81.92 ± 0.67% | 9.57 s |

Error bars show sample standard deviation across seeds when available.
Training time excludes validation, test prediction, and representation extraction.
Example presentations measure repeated data exposure, not unique sample efficiency.
Compare explicit unique-data budgets to study sample efficiency.

![Comparison](comparison.png)
