from env_multi_bolas import MultiBolasEnv
import numpy as np

env = MultiBolasEnv(render_mode="human")
observations, infos = env.reset()

print("Estado inicial (observations):", observations)

for step in range(100):
    # Generar acciones para todos los agentes activos
    actions = {agent: env.action_space(agent).sample() for agent in env.agents}
    
    observations, rewards, terminations, truncations, infos = env.step(actions)

    print(f"Step {step+1}")
    print("Obs:", observations)
    print("Rewards:", rewards)
    print("Terminations:", terminations)

    if any(terminations.values()):
        print("Fin del episodio (Atrapado o terminado)")
        break

env.close()
