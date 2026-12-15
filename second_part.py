import numpy as np
import matplotlib.pyplot as plt


def ahp_weights_and_consistency(matrix, name=""):
    """
    Расчёт вектора приоритетов методом среднего геометрического (как в методичке)
    и проверка согласованности (CI и CR).
    """
    A = np.array(matrix, dtype=float)
    n = A.shape[0]

    # 1. Среднее геометрическое по строкам и нормализация (формулы 2.4 - 2.5)
    geom_mean = np.prod(A, axis=1) ** (1.0 / n)
    weights = geom_mean / np.sum(geom_mean)

    # 2. Оценка согласованности
    Aw = A @ weights
    lambda_max = np.mean(Aw / weights)
    ci = (lambda_max - n) / (n - 1) if n > 1 else 0.0

    # Табличные значения случайного индекса (RI) для n = 1..10
    ri_table = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}
    ri = ri_table[n]
    cr = ci / ri if ri > 0 else 0.0

    print(f"=== {name} ===")
    print("Вектор приоритетов:", np.round(weights, 4))
    print(f"lambda_max = {lambda_max:.4f}, CI = {ci:.4f}, CR = {cr:.4f} ({'Согласовано' if cr < 0.1 else 'Требует пересмотра'})\n")
    return weights, cr


# 1. Матрица попарных сравнений критериев (K1: Затраты, K2: Окупаемость, K3: Гибкость, K4: Риски)
criteria_names = ['Затраты (K1)', 'Окупаемость (K2)', 'Гибкость (K3)', 'Низкие риски (K4)']
criteria_matrix = [
    [1,   1/3, 1/2, 2],    # K1
    [3,   1,   2,   4],    # K2 (Окупаемость важнее затрат и рисков)
    [2,   1/2, 1,   3],    # K3 (Гибкость)
    [1/2, 1/4, 1/3, 1]     # K4 (Риски)
]

w_criteria, _ = ahp_weights_and_consistency(criteria_matrix, "Критерии оценки")

# 2. Матрицы попарных сравнений альтернатив по каждому критерию
# Альтернативы: A1 (Модернизация), A2 (Автоматизация), A3 (Аутсорсинг), A4 (Новая линия)
alt_names = [
    'A1: Модернизация',
    'A2: Автоматизация (4.0)',
    'A3: Аутсорсинг',
    'A4: Новая линия'
]

# По критерию K1 (Затраты: выше балл = дешевле)
m_k1 = [
    [1,   4,   1/3, 2],
    [1/4, 1,   1/7, 1/2],
    [3,   7,   1,   5],
    [1/2, 2,   1/5, 1]
]

# По критерию K2 (Окупаемость и рентабельность)
m_k2 = [
    [1,   1/2, 2,   2],
    [2,   1,   4,   3],
    [1/2, 1/4, 1,   1],
    [1/2, 1/3, 1,   1]
]

# По критерию K3 (Технологическая гибкость)
m_k3 = [
    [1,   1/4, 2,   3],
    [4,   1,   5,   6],
    [1/2, 1/5, 1,   2],
    [1/3, 1/6, 1/2, 1]
]

# По критерию K4 (Низкий уровень рисков: выше балл = безопаснее)
m_k4 = [
    [1,   3,   4,   2],
    [1/3, 1,   2,   1/2],
    [1/4, 1/2, 1,   1/3],
    [1/2, 2,   3,   1]
]

w_k1, _ = ahp_weights_and_consistency(m_k1, "Альтернативы по K1 (Затраты)")
w_k2, _ = ahp_weights_and_consistency(m_k2, "Альтернативы по K2 (Окупаемость)")
w_k3, _ = ahp_weights_and_consistency(m_k3, "Альтернативы по K3 (Гибкость)")
w_k4, _ = ahp_weights_and_consistency(m_k4, "Альтернативы по K4 (Риски)")

# 3. Синтез глобальных приоритетов (перемножение матрицы локальных весов на вектор критериев)
local_weights_matrix = np.column_stack([w_k1, w_k2, w_k3, w_k4])
global_priorities = local_weights_matrix @ w_criteria

print("=== ИТОГОВЫЙ РЕЙТИНГ СТРАТЕГИЙ ===")
for name, score in sorted(zip(alt_names, global_priorities), key=lambda x: x[1], reverse=True):
    print(f"{name}: {score:.4f} ({score*100:.2f}%)")

# 4. Визуализация итоговых приоритетов
plt.figure(figsize=(8, 5))
bars = plt.bar(alt_names, global_priorities, color=['#4C72B0', '#55A868', '#C44E52', '#8172B3'])
plt.ylabel('Глобальный приоритет')
plt.title('Рейтинг производственных стратегий по методу МАИ')
plt.ylim(0, max(global_priorities) + 0.08)
plt.xticks(rotation=15)

for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2.0, yval + 0.01, f"{yval:.3f}", ha='center', va='bottom')

plt.tight_layout()
plt.show()