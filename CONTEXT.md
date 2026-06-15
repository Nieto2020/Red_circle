# Contexto del Proyecto - Red Circle

## Objetivo
Desarrollar un sistema de persecución multi-agente donde una IA (Roja) aprende a atrapar a otra (Azul), mientras que la Azul aprende (o se mueve) para evitar ser capturada.

## Arquitectura del Código
1.  **Entorno (`src/env.py`)**: Implementación de `ParallelEnv` de PettingZoo. Gestiona la física, las recompensas y la interfaz Pygame con botones interactivos.
2.  **Aprendizaje (`interactive_train.py`)**: Utiliza `Stable Baselines3` con el algoritmo PPO. Implementa una sincronización bidireccional entre el modelo de RL y la visualización.
3.  **Control de Flujo (`src/callbacks.py`)**: Un callback personalizado permite que Pygame siga respondiendo a eventos (como el botón de parada) durante el bucle de entrenamiento de la librería SB3.

## Lógica de Recompensas
- **Roja**: Recompensa = `-distancia`. Se incentiva la reducción de la distancia al objetivo.
- **Azul**: Recompensa = `+distancia`. Se incentiva aumentar la distancia al perseguidor.

## Organización de Archivos
- Core Logic: `src/`
- Model Persistence: `models/` (los archivos .zip se guardan aquí para no ensuciar la raíz).
- Entry Points: Los scripts ejecutables se mantienen en la raíz para facilitar el acceso rápido del usuario.
