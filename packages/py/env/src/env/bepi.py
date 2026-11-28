from env._base import BaseEnv


class Env(BaseEnv):
    bepi_model: str = "mistral-small-latest"
    bepi_temperature: float = 0.7


env = Env()
