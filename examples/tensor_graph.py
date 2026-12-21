"""Differentiate a probability head and reuse graphs for changing batch sizes."""
import numpy as np

import nexde as nx


def objective(logits):
    return -logits.log_softmax(axis=1)[:, 0].mean()


def main():
    x = np.array([[3., 1., 2.], [1., 2., 3.]])
    run = nx.compile_value_and_grad(objective, x, dynamic=True, max_graphs=2)
    for batch in (x, x[:1], x):
        value, (gradient,) = run(batch)
        probabilities = np.exp(batch) / np.exp(batch).sum(axis=1, keepdims=True)
        expected = (probabilities - np.array([1., 0., 0.])) / len(batch)
        np.testing.assert_allclose(gradient, expected)
        np.testing.assert_allclose(value, -np.log(probabilities[:, 0]).mean())
    assert run.cache_info().currsize == 2
    logits = nx.Tensor(x)
    # Adding a constant to each row leaves the probabilities unchanged.
    product = nx.hvp(objective(logits), logits, np.ones_like(x))
    np.testing.assert_allclose(product.numpy(), 0., atol=1e-14)
    print(run.backend, run.operation_count, run.cache_info())


if __name__ == "__main__":
    main()
