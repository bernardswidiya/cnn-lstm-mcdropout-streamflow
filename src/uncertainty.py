"""Monte Carlo dropout and empirical prediction intervals."""
import numpy as np

PHYSICAL_MINIMUM = 0.0  # m3/s; discharge cannot be negative


def predictive_draws(model, inputs, variance, seed, passes=1000, chunk_size=64):
    import tensorflow as tf

    @tf.function(reduce_retracing=True)
    def forward(batch):
        return model(batch, training=True)

    rng = np.random.default_rng(seed)
    draws = np.empty((passes, len(inputs)), dtype=np.float32)
    # Bound activation memory while sampling independent masks per example.
    for start in range(0, passes, 4):
        count = min(4, passes - start)
        for offset in range(0, len(inputs), chunk_size):
            chunk = inputs[offset:offset + chunk_size]
            tiled = np.tile(chunk, (count,) + (1,) * (chunk.ndim - 1))
            stochastic = forward(tiled).numpy().reshape(count, len(chunk))
            target = draws[start:start + count, offset:offset + len(chunk)]
            target[:] = stochastic + rng.normal(0, np.sqrt(variance), target.shape)
    assert np.isfinite(draws).all()
    return draws


def ensemble_interval(seed_draws, inverse_transform):
    return ensemble_quantiles(seed_draws, inverse_transform, (2.5, 97.5))


def ensemble_quantiles(seed_draws, inverse_transform, percentiles):
    discharge = inverse_transform(np.concatenate(seed_draws, axis=0))
    return np.percentile(discharge, percentiles, axis=0, overwrite_input=True)


def clip_lower(lower):
    """Cut the lower interval bound at the physical minimum of discharge."""
    return np.maximum(lower, PHYSICAL_MINIMUM)
