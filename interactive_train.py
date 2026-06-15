import pygame
import numpy as np
from stable_baselines3 import PPO
from src.env import MultiBolasEnv
from src.callbacks import TrainCallback
import supersuit as ss
import os

def interactive_session():
    # Carpeta de modelos
    MODEL_DIR = "models"
    MODEL_PATH = os.path.join(MODEL_DIR, "multi_bolas_ppo")
    
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)

    # 1. Crear UN SOLO entorno con renderizado habilitado
    raw_env = MultiBolasEnv(render_mode="human")
    
    # 2. Envolverlo para SB3
    env = ss.pettingzoo_env_to_vec_env_v1(raw_env)
    env = ss.concat_vec_envs_v1(env, 1, num_cpus=1, base_class="stable_baselines3")

    # 3. Configurar el modelo
    if os.path.exists(MODEL_PATH + ".zip"):
        try:
            print(f"Cargando modelo desde {MODEL_PATH}...")
            model = PPO.load(MODEL_PATH, env=env)
        except ValueError:
            print("AVISO: El modelo guardado no es compatible con el nuevo espacio de acciones/observaciones.")
            print("Iniciando una nueva inteligencia desde cero...")
            model = PPO(
                "MlpPolicy", 
                env, 
                verbose=0,
                learning_rate=0.001,
                n_steps=512,
                batch_size=128
            )
    else:
        print("Creando nueva inteligencia...")
        model = PPO(
            "MlpPolicy", 
            env, 
            verbose=0,
            learning_rate=0.001,
            n_steps=512,
            batch_size=128
        )

    callback = TrainCallback(raw_env)
    running = True
    
    print("\n--- Control de Inteligencia Artificial ---")
    print("VERDE: Entrenar (Aprendizaje activo)")
    print("ROJO : Parar y Guardar progreso")

    obs = env.reset()

    while running:
        raw_env.render()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            
            if event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:
                    mouse_pos = pygame.mouse.get_pos()
                    
                    if raw_env.btn_start_rect.collidepoint(mouse_pos):
                        print("Aprendiendo... (Pulsa ROJO para guardar)")
                        model.learn(total_timesteps=1000000, callback=callback, reset_num_timesteps=False)
                        model.save(MODEL_PATH)
                        print(f"Progreso guardado en {MODEL_PATH}.zip")

        # Modo Reposo: Usar lo aprendido
        action, _ = model.predict(obs, deterministic=True)
        obs, _, _, _ = env.step(action)

    raw_env.close()

if __name__ == "__main__":
    interactive_session()
