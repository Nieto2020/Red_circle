import pygame
from stable_baselines3.common.callbacks import BaseCallback

class TrainCallback(BaseCallback):
    """
    Callback para manejar la interfaz de Pygame durante el entrenamiento.
    Permite detener el entrenamiento al pulsar el botón rojo.
    """
    def __init__(self, visual_env, verbose=0):
        super().__init__(verbose)
        self.visual_env = visual_env

    def _on_step(self) -> bool:
        # Procesar eventos de Pygame para que la ventana no se congele
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:
                    mouse_pos = pygame.mouse.get_pos()
                    # Si pulsan el botón rojo (Parar/Guardar)
                    if self.visual_env.btn_stop_rect.collidepoint(mouse_pos):
                        print("\nDeteniendo entrenamiento por petición del usuario...")
                        return False
        return True
