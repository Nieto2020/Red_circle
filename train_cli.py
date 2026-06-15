import os
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from src.env import MultiBolasEnv
import supersuit as ss

def train_fast():
    # 1. Configuración de carpetas
    MODEL_DIR = "models"
    CHECKPOINT_DIR = "models/checkpoints"
    MODEL_PATH = os.path.join(MODEL_DIR, "multi_bolas_ppo")
    
    for d in [MODEL_DIR, CHECKPOINT_DIR]:
        if not os.path.exists(d):
            os.makedirs(d)

    # 2. Crear entornos en paralelo para máxima velocidad
    # num_cpus: cuántos procesos simultáneos usar. Ajusta según tu procesador.
    num_envs = 4 
    
    def make_env():
        return MultiBolasEnv()

    # Envolvemos para que sea compatible y lo paralelizamos
    env = ss.pettingzoo_env_to_vec_env_v1(make_env())
    env = ss.concat_vec_envs_v1(env, num_envs, num_cpus=num_envs, base_class="stable_baselines3")

    # 3. Configurar Checkpoints (Guardado automático cada N pasos)
    checkpoint_callback = CheckpointCallback(
        save_freq=10000, 
        save_path=CHECKPOINT_DIR,
        name_prefix="ppo_bolas_auto"
    )

    # 4. Definir o cargar el modelo
    if os.path.exists(MODEL_PATH + ".zip"):
        print("Cargando modelo previo para continuar entrenamiento...")
        model = PPO.load(MODEL_PATH, env=env)
    else:
        print("Iniciando nuevo entrenamiento intensivo...")
        model = PPO(
            "MlpPolicy", 
            env, 
            verbose=1, 
            learning_rate=0.0007,
            n_steps=1024,
            batch_size=256,
            n_epochs=10,
            gamma=0.99,
            device="auto" # Usará la GPU si tienes CUDA configurado
        )

    # 5. Entrenamiento
    # 500,000 pasos es un buen número para ver una inteligencia sólida
    total_steps = 500000
    print(f"Entrenando durante {total_steps} pasos en {num_envs} hilos...")
    
    try:
        model.learn(
            total_timesteps=total_steps, 
            callback=checkpoint_callback,
            reset_num_timesteps=False
        )
    except KeyboardInterrupt:
        print("\nEntrenamiento interrumpido. Guardando estado actual...")
    finally:
        # Guardar el modelo final
        model.save(MODEL_PATH)
        print(f"Modelo final guardado en {MODEL_PATH}.zip")

if __name__ == "__main__":
    train_fast()
