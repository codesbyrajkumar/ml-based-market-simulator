
import numpy as np


class PriceProcess:
    def __init__(
        self,
        initial_price: float = 100.0,
        drift: float = 0.0,
        volatility: float = 0.02,
        seed: int | None = 42,
    ):
        if initial_price <= 0:
            raise ValueError("Initial price must be positive.")

        if volatility < 0:
            raise ValueError("Volatility cannot be negative.")

        self.price = initial_price
        self.drift = drift
        self.volatility = volatility
        self.rng = np.random.default_rng(seed)

    def step(self, dt: float = 1 / 252) -> float:
        if dt <= 0:
            raise ValueError("Time step must be positive.")

        shock = self.rng.normal()

        change = (
            self.drift - 0.5 * self.volatility**2
        ) * dt + self.volatility * np.sqrt(dt) * shock

        self.price *= np.exp(change)

        return self.price
