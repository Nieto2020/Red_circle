import numpy as np
import functools
from pettingzoo import ParallelEnv
from gymnasium.spaces import Box, Discrete
import pygame

class MultiBolasEnv(ParallelEnv):
    metadata = {"render_modes": ["human"], "name": "multi_bolas_v0"}

    def __init__(self, size=100, render_mode=None):
        super().__init__()
        self.size = size
        self.render_mode = render_mode
        self.possible_agents = ["red", "blue"]
        self.agents = self.possible_agents[:]

        # Action space: 0: up, 1: down, 2: left, 3: right, 4: stay still
        self.action_spaces = {
            agent: Discrete(5) for agent in self.possible_agents
        }
        
        # Observation space: [x1, y1, x2, y2]
        self.observation_spaces = {
            agent: Box(low=0, high=self.size, shape=(4,), dtype=np.float32)
            for agent in self.possible_agents
        }

        self.window_size = 500
        self.screen = None
        self.clock = None
        
        # Button definitions (x, y, w, h)
        self.btn_start_rect = pygame.Rect(50, 440, 150, 40)
        self.btn_stop_rect = pygame.Rect(300, 440, 150, 40)

        # Initial random positions to prevent AttributeError before reset
        self.red = np.random.uniform(0, self.size, size=(2,)).astype(np.float32)
        self.blue = np.random.uniform(0, self.size, size=(2,)).astype(np.float32)

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent):
        return self.observation_spaces[agent]

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent):
        return self.action_spaces[agent]

    def reset(self, seed=None, options=None):
        self.agents = self.possible_agents[:]
        
        # Posiciones aleatorias en cada reset
        self.red = np.random.uniform(0, self.size, size=(2,)).astype(np.float32)
        self.blue = np.random.uniform(0, self.size, size=(2,)).astype(np.float32)

        observations = {
            "red": np.concatenate([self.red, self.blue]),
            "blue": np.concatenate([self.blue, self.red])
        }
        infos = {agent: {} for agent in self.agents}

        if self.render_mode == "human":
            self.render()

        return observations, infos
    
    def step(self, actions):
        # Red movement
        if "red" in actions:
            action_red = actions["red"]
            if action_red == 0: self.red[1] = max(0, self.red[1] - 1)
            elif action_red == 1: self.red[1] = min(self.size, self.red[1] + 1)
            elif action_red == 2: self.red[0] = max(0, self.red[0] - 1)
            elif action_red == 3: self.red[0] = min(self.size, self.red[0] + 1)

        # Blue movement
        if "blue" in actions:
            action_blue = actions["blue"]
            if action_blue == 0: self.blue[1] = max(0, self.blue[1] - 1)
            elif action_blue == 1: self.blue[1] = min(self.size, self.blue[1] + 1)
            elif action_blue == 2: self.blue[0] = max(0, self.blue[0] - 1)
            elif action_blue == 3: self.blue[0] = min(self.size, self.blue[0] + 1)

        # Calc distance
        distance = np.linalg.norm(self.red - self.blue)

        # rewards
        rewards = {
            "red": -distance,
            "blue": distance
        }

        # terminations
        terminated = distance < 2
        terminations = {agent: terminated for agent in self.agents}
        
        # truncations
        truncations = {agent: False for agent in self.agents}

        # new observation
        observations = {
            "red": np.concatenate([self.red, self.blue]),
            "blue": np.concatenate([self.blue, self.red])
        }
        
        infos = {agent: {} for agent in self.agents}

        if terminated:
            self.agents = []

        if self.render_mode == "human":
            self.render()

        return observations, rewards, terminations, truncations, infos

    def render(self):
        if self.screen is None:
            pygame.init()
            self.screen = pygame.display.set_mode((self.window_size, self.window_size))
            pygame.display.set_caption("MultiBolas RL Control")
            self.font = pygame.font.SysFont("Arial", 24)
        if self.clock is None:
            self.clock = pygame.time.Clock()

        self.screen.fill((255, 255, 255))
        
        scale = self.window_size / self.size
        
        # Draw arena border (400px high)
        pygame.draw.rect(self.screen, (200, 200, 200), (0, 0, 500, 400), 2)

        # Draw red ball
        pygame.draw.circle(
            self.screen, (255, 0, 0), 
            (int(self.red[0] * scale), int(self.red[1] * scale * 0.8)), 10
        )
        
        # Draw blue ball
        pygame.draw.circle(
            self.screen, (0, 0, 255), 
            (int(self.blue[0] * scale), int(self.blue[1] * scale * 0.8)), 10
        )

        # Draw Buttons
        pygame.draw.rect(self.screen, (0, 200, 0), self.btn_start_rect)
        pygame.draw.rect(self.screen, (200, 0, 0), self.btn_stop_rect)

        start_text = self.font.render("Entrenar", True, (255, 255, 255))
        stop_text = self.font.render("Parar/Guardar", True, (255, 255, 255))
        
        self.screen.blit(start_text, (self.btn_start_rect.x + 35, self.btn_start_rect.y + 5))
        self.screen.blit(stop_text, (self.btn_stop_rect.x + 15, self.btn_stop_rect.y + 5))

        pygame.display.flip()
        self.clock.tick(60)

    def close(self):
        if self.screen is not None:
            pygame.quit()
            self.screen = None
