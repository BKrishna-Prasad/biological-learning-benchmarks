# Executed comparison

All numbers below come from completed run records.

| Rule | Training examples | Seeds | Test accuracy | Training time |
| --- | ---: | ---: | ---: | ---: |
| backprop | 3000 | 1 | 18.60% | 2.31 s |
| forward_forward | 3000 | 1 | 10.00% | 4.42 s |
| predictive_coding | 3000 | 1 | 20.10% | 5.28 s |

Error bars show sample standard deviation across seeds when available.
Training time excludes validation, test prediction, and representation extraction.
Example presentations measure repeated data exposure, not unique sample efficiency.
Compare explicit unique-data budgets to study sample efficiency.

![Comparison](comparison.png)
