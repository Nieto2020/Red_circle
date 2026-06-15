# Red Circle: Multi-Agent RL Project

Este proyecto implementa un entorno de aprendizaje por refuerzo multi-agente utilizando **PettingZoo** y **Stable Baselines3**. El objetivo es que una bola roja persiga a una bola azul en un espacio bidimensional interactivo.

## Estructura del Proyecto

*   `src/`: Núcleo del proyecto.
    *   `env.py`: Entorno PettingZoo con soporte para Pygame y botones interactivos.
    *   `callbacks.py`: Manejador de eventos de UI durante el entrenamiento intensivo.
*   `models/`: Almacenamiento de modelos entrenados (`.zip`) y puntos de control (`checkpoints/`).
*   `interactive_train.py`: **Script principal**. Interfaz visual para entrenar, guardar y ver a los agentes en tiempo real.
*   `train_cli.py`: **Entrenamiento de alta velocidad**. Usa múltiples hilos y no tiene interfaz visual para maximizar el rendimiento.
*   `test_env.py`: Prueba rápida de física y controles con movimientos aleatorios.

## Requisitos

```bash
pip install pettingzoo gymnasium pygame stable-baselines3 supersuit shimmy
```

## Cómo usar

### 1. Entrenamiento Rápido (Consola)
Para que los agentes aprendan lo más rápido posible sin distracciones visuales:
```bash
python train_cli.py
```
*   Usa 4 hilos en paralelo por defecto.
*   Guarda checkpoints automáticos en `models/checkpoints/`.

### 2. Entrenamiento e Interacción Visual
Para ver el progreso o entrenar de forma controlada:
```bash
python interactive_train.py
```
*   **BOTÓN VERDE (Entrenar)**: Inicia el aprendizaje visible.
*   **BOTÓN ROJO (Parar/Guardar)**: Detiene el aprendizaje y guarda el progreso en `models/multi_bolas_ppo.zip`.
*   **MODO REPOSO**: Al no entrenar, la bola roja aplica su inteligencia para perseguir a la azul.

## Detalles del Modelo
*   **Algoritmo**: PPO (Proximal Policy Optimization).
*   **Espacio de Acciones**: Discreto con 5 acciones (0: Arriba, 1: Abajo, 2: Izquierda, 3: Derecha, 4: Quieto).
*   **Lógica de Recompensas**:
    *   **Roja**: Recompensa negativa proporcional a la distancia (objetivo: minimizar distancia).
    *   **Azul**: Recompensa positiva proporcional a la distancia (objetivo: maximizar distancia).
*   **Parameter Sharing**: Ambos agentes comparten el mismo modelo neuronal pero aprenden roles opuestos según su observación y recompensa.
