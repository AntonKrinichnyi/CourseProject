import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import matplotlib.pyplot as plt

# 1. Переменные
uncertainty = ctrl.Antecedent(np.arange(0, 10.1, 0.1), "uncertainty")
resources = ctrl.Antecedent(np.arange(0, 10.1, 0.1), "resources")
strategy = ctrl.Consequent(np.arange(0, 101, 1), "strategy")

# 2. Функции принадлежности
uncertainty["low"] = fuzz.trimf(uncertainty.universe, [0, 0, 4])
uncertainty["medium"] = fuzz.trimf(uncertainty.universe, [2, 5, 8])
uncertainty["high"] = fuzz.trimf(uncertainty.universe, [6, 10, 10])

resources["low"] = fuzz.trimf(resources.universe, [0, 0, 4])
resources["medium"] = fuzz.trimf(resources.universe, [2, 5, 8])
resources["high"] = fuzz.trimf(resources.universe, [6, 10, 10])

strategy["conservative"] = fuzz.trimf(strategy.universe, [0, 0, 45])
strategy["balanced"] = fuzz.trimf(strategy.universe, [25, 50, 75])
strategy["aggressive"] = fuzz.trimf(strategy.universe, [55, 100, 100])

# 3. База правил
rules = [
    ctrl.Rule(uncertainty["high"] & resources["low"], strategy["conservative"]),
    ctrl.Rule(uncertainty["low"] & resources["high"], strategy["aggressive"]),
    ctrl.Rule(uncertainty["medium"] & resources["medium"], strategy["balanced"]),
    ctrl.Rule(uncertainty["high"] & resources["medium"], strategy["conservative"]),
    ctrl.Rule(uncertainty["high"] & resources["high"], strategy["balanced"]),
    ctrl.Rule(uncertainty["low"] & resources["medium"], strategy["balanced"]),
    ctrl.Rule(uncertainty["low"] & resources["low"], strategy["conservative"]),
    ctrl.Rule(uncertainty["medium"] & resources["low"], strategy["conservative"]),
    ctrl.Rule(uncertainty["medium"] & resources["high"], strategy["aggressive"]),
]

# 4. Система управления и симуляция
strategy_ctrl = ctrl.ControlSystem(rules)
sim = ctrl.ControlSystemSimulation(strategy_ctrl)

sim.input["uncertainty"] = 3.5
sim.input["resources"] = 7.5
sim.compute()
print(f"Рекомендуемый индекс стратегии: {sim.output['strategy']:.2f}")

# 5. Визуализация 3D-поверхности отклика
grid_u, grid_r = np.meshgrid(np.linspace(0, 10, 25), np.linspace(0, 10, 25))
grid_s = np.zeros_like(grid_u)

for i in range(grid_u.shape[0]):
    for j in range(grid_u.shape[1]):
        s = ctrl.ControlSystemSimulation(strategy_ctrl)
        s.input["uncertainty"] = grid_u[i, j]
        s.input["resources"] = grid_r[i, j]
        s.compute()
        grid_s[i, j] = s.output["strategy"]

fig = plt.figure(figsize=(9, 6))
ax = fig.add_subplot(111, projection="3d")
ax.plot_surface(grid_u, grid_r, grid_s, cmap="viridis")
ax.set_xlabel("Неопределённость")
ax.set_ylabel("Готовность ресурсов")
ax.set_zlabel("Индекс стратегии")
plt.tight_layout()
plt.show()
"жопа"
