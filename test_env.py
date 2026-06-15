import pygame
import numpy as np
from src.env import MultiBolasEnv

def main():
    # Inicializar el entorno con renderizado
    env = MultiBolasEnv(render_mode="human")
    env.reset()

    running = True
    
    print("\n--- Test Environment Interactivo ---")
    print("El entorno se ejecutará indefinidamente.")
    print("Presiona 'Parar/Guardar' para salir y cerrar.")

    while running:
        # Dibujar el entorno
        env.render()

        # Manejar eventos de Pygame
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            
            if event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1: # Click izquierdo
                    mouse_pos = pygame.mouse.get_pos()
                    
                    # Botón Parar/Guardar (rojo)
                    if env.btn_stop_rect.collidepoint(mouse_pos):
                        print("Deteniendo y cerrando entorno...")
                        running = False

        # Lógica de movimiento aleatorio
        if len(env.agents) > 0:
            actions = {agent: env.action_space(agent).sample() for agent in env.agents}
            env.step(actions)
        else:
            env.reset()

    env.close()

if __name__ == "__main__":
    main()
