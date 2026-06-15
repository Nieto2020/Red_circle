# Contexto del Proyecto - Red Circle

## Objetivo
Desarrollar un sistema de persecución multi-agente asimétrico donde una IA (Roja) aprende a capturar a otra (Azul), y la Azul aprende a evadirla.

## Arquitectura Técnica
- **Motor de Entorno**: PettingZoo `ParallelEnv` personalizado (`src/env.py`).
- **Librería de RL**: Stable Baselines3 (PPO).
- **Adaptación Multi-Agente**: Supersuit para vectorización y compatibilidad con SB3.
- **Visualización**: Pygame integrado en el entorno.

## Mecánicas de Juego
- **Acciones**: 5 posibles movimientos (Arriba, Abajo, Izquierda, Derecha, Quieto).
- **Observaciones**: Coordenadas relativas de ambos agentes [x_propio, y_propio, x_rival, y_rival].
- **Recompensas**: Basadas puramente en la distancia euclidiana entre agentes. Se eliminaron penalizaciones por colisión con muros para simplificar el aprendizaje del movimiento básico.

## Flujo de Trabajo
1.  **Entrenamiento Masivo**: Uso de `train_cli.py` para generar datos rápidamente usando múltiples núcleos de CPU.
2.  **Validación e Interacción**: Uso de `interactive_train.py` para supervisar el comportamiento, realizar ajustes finos mediante entrenamiento visual y guardar el progreso final en `models/`.
3.  **Persistencia**: Gestión automática de archivos `.zip` y manejo de errores por incompatibilidad de espacios de acciones.
