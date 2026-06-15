from stable_baselines3 import PPO
from src.env import MultiBolasEnv
import supersuit as ss
import os

def train():
    # Carpeta de modelos
    MODEL_DIR = "models"
    MODEL_PATH = os.path.join(MODEL_DIR, "multi_bolas_ppo")
    
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)

    # 1. Crear el entorno
    env = MultiBolasEnv()

    # 2. Envolver el entorno
    env = ss.pettingzoo_env_to_vec_env_v1(env)
    env = ss.concat_vec_envs_v1(env, 1, num_cpus=1, base_class="stable_baselines3")

    # 3. Definir el modelo
    model = PPO(
        "MlpPolicy", 
        env, 
        verbose=1, 
        learning_rate=0.0003,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
    )

    # 4. Entrenar
    print("Iniciando entrenamiento por CLI...")
    model.learn(total_timesteps=50000)

    # 5. Guardar el modelo
    model.save(MODEL_PATH)
    print(f"Entrenamiento completado. Modelo guardado en {MODEL_PATH}.zip")

if __name__ == "__main__":
    train()
