# Red Circle: Multi-Agent RL Project

Este proyecto implementa un entorno de aprendizaje por refuerzo multi-agente utilizando **PettingZoo** y **Stable Baselines3**. El objetivo es que una bola roja persiga a una bola azul en un espacio bidimensional interactivo.

## Nueva Estructura Organizada

*   `src/`: Núcleo del proyecto.
    *   `env.py`: Entorno PettingZoo con soporte para Pygame y botones.
    *   `callbacks.py`: Lógica para capturar eventos de UI durante el entrenamiento.
*   `models/`: Directorio donde se guardan los pesos entrenados (`.zip`).
*   `interactive_train.py`: **Script principal**. Interfaz visual para entrenar y ver a los agentes.
*   `train_cli.py`: Entrenamiento puro por consola (más rápido, sin ventana).
*   `test_env.py`: Prueba rápida del entorno con movimientos aleatorios.

## Requisitos

```bash
pip install pettingzoo gymnasium pygame stable-baselines3 supersuit shimmy
```

## Cómo usar

### 1. Entrenamiento Interactivo (Recomendado)
Ejecuta el script principal para controlar el aprendizaje visualmente:
```bash
python interactive_train.py
```
*   **BOTÓN VERDE**: Inicia el aprendizaje de los agentes.
*   **BOTÓN ROJO**: Detiene el aprendizaje y guarda el progreso en `models/multi_bolas_ppo.zip`.
*   **MODO REPOSO**: Cuando no entrena, la bola roja usa su inteligencia para perseguir a la azul.

### 2. Entrenamiento por Consola
Para un entrenamiento largo y rápido sin visualización:
```bash
python train_cli.py
```

## Detalles del Modelo
*   **Algoritmo**: PPO (Proximal Policy Optimization).
*   **Recompensa Roja**: Negativa según distancia (busca cercanía).
*   **Recompensa Azul**: Positiva según distancia (busca huir).
