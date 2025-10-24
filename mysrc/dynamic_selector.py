# coding: utf-8
from dataclasses import dataclass, field
import itertools
import time
from typing import List, Dict, Tuple, Optional
import multiprocessing

import numpy as np
from scipy.spatial.distance import cdist
from tqdm import tqdm


# ==============================================================================
# 1. CONFIGURATION
# ==============================================================================

@dataclass
class Config:
    """Централизованная конфигурация для всего эксперимента."""
    NUM_CORES: int = 16  # <--- КОЛИЧЕСТВО ЯДЕР

    DATABASE_PARAMS: List[Dict] = field(default_factory=lambda: [
        {'r': 28.0001, 'size': 10000}, {'r': 27.9, 'size': 10000},
        {'r': 27.99, 'size': 10000}, {'r': 28.01, 'size': 10000},
        {'r': 27.0, 'size': 10000}, {'r': 30.0, 'size': 10000},
        {'r': 28.1, 'size': 10000}, {'r': 27.8, 'size': 10000},
    ])
    QUERY_R: float = 28.0
    QUERY_SIZE: int = 10000
    QUERY_FRAGMENT_SIZE: int = 1000

    TEMPLATE_LENGTH: int = 4
    TEMPLATE_MAX_SPREAD: int = 10

    SEARCH_GRID: Dict = field(default_factory=lambda: {
        'k': [10000, 20000, 30000],
        'gamma': []
    })

    SUCCESS_CRITERIA_TOP_R: set = field(default_factory=lambda: {27.9, 27.99})
    SUCCESS_CRITERIA_R_RANGE: Tuple[float, float] = (27.5, 28.5)


# ==============================================================================
# 2. CORE: DATA & TEMPLATE GENERATION (Без изменений)
# ==============================================================================
# ... (Вставьте сюда классы Lorentz, TimeSeries, TemplateGenerator из предыдущего ответа)
class Lorentz:
    def __init__(self, s: float = 10.0, b: float = 8.0 / 3.0):
        self.s, self.b = s, b

    def _rk4_step(self, x, y, z, r, dt):
        k1_x = self._x_dot(x, y);
        k1_y = self._y_dot(x, y, z, r);
        k1_z = self._z_dot(x, y, z)
        k2_x = self._x_dot(x + 0.5 * dt * k1_x, y + 0.5 * dt * k1_y);
        k2_y = self._y_dot(x + 0.5 * dt * k1_x, y + 0.5 * dt * k1_y, z + 0.5 * dt * k1_z, r);
        k2_z = self._z_dot(x + 0.5 * dt * k1_x, y + 0.5 * dt * k1_y, z + 0.5 * dt * k1_z)
        k3_x = self._x_dot(x + 0.5 * dt * k2_x, y + 0.5 * dt * k2_y);
        k3_y = self._y_dot(x + 0.5 * dt * k2_x, y + 0.5 * dt * k2_y, z + 0.5 * dt * k2_z, r);
        k3_z = self._z_dot(x + 0.5 * dt * k2_x, y + 0.5 * dt * k2_y, z + 0.5 * dt * k2_z)
        k4_x = self._x_dot(x + dt * k3_x, y + dt * k3_y);
        k4_y = self._y_dot(x + dt * k3_x, y + dt * k3_y, z + dt * k3_z, r);
        k4_z = self._z_dot(x + dt * k3_x, y + dt * k3_y, z + dt * k3_z)
        return x + (dt / 6.0) * (k1_x + 2 * k2_x + 2 * k3_x + k4_x), y + (dt / 6.0) * (
                    k1_y + 2 * k2_y + 2 * k3_y + k4_y), z + (dt / 6.0) * (k1_z + 2 * k2_z + 2 * k3_z + k4_z)

    def _x_dot(self, x, y):
        return self.s * (y - x)

    def _y_dot(self, x, y, z, r):
        return x * (r - z) - y

    def _z_dot(self, x, y, z):
        return x * y - self.b * z

    def generate(self, dt, steps, r, x0=0., y0=1., z0=1.05):
        transient_steps = int(100 / dt)
        for _ in range(transient_steps): x0, y0, z0 = self._rk4_step(x0, y0, z0, r, dt)
        x_list = np.zeros(steps)
        for i in range(steps): x0, y0, z0 = self._rk4_step(x0, y0, z0, r, dt); x_list[i] = x0
        return x_list


class TimeSeries:
    def __init__(self, size, r, dt=0.01, array=None):
        if array is not None:
            self.values = np.copy(array)
        else:
            required_steps = size * int(0.1 / dt)
            raw_values = Lorentz().generate(dt=dt, steps=required_steps, r=r)
            self.values = raw_values[::int(0.1 / dt)]
        min_val, max_val = np.min(self.values), np.max(self.values)
        if max_val > min_val: self.values = (self.values - min_val) / (max_val - min_val)
        self.r = r


class TemplateGenerator:
    def __init__(self, length, max_spread):
        step_options = range(1, max_spread + 1)
        relative_steps = list(itertools.product(step_options, repeat=length - 1))
        self.absolute_offsets = [np.cumsum(steps) for steps in relative_steps]
        self.max_history_required = max(offsets[-1] for offsets in self.absolute_offsets)
        print(
            f"TemplateGenerator: {len(self.absolute_offsets)} templates created, max history = {self.max_history_required}")


# ==============================================================================
# 3. CORE: FAST DYNAMIC SELECTOR (Без изменений)
# ==============================================================================
# ... (Вставьте сюда класс FastDynamicSelector из предыдущего ответа)
class FastDynamicSelector:
    def __init__(self, k, gamma, template_generator):
        self.k, self.gamma, self.template_generator = k, gamma, template_generator
        self.atlas = []

    def _get_landmarks(self, series):
        all_vectors = []
        for offsets in self.template_generator.absolute_offsets:
            max_off = offsets[-1]
            num_vectors = len(series) - max_off
            if num_vectors <= 0: continue
            m = len(offsets) + 1
            vectors = np.zeros((num_vectors, m))
            vectors[:, 0] = series[max_off:]
            for i, offset in enumerate(offsets): vectors[:, i + 1] = series[max_off - offset:len(series) - offset]
            all_vectors.append(vectors)
        if not all_vectors: return np.array([[]])
        full_feature_space = np.vstack(all_vectors)
        if full_feature_space.shape[0] <= self.k: return full_feature_space
        indices = np.random.choice(full_feature_space.shape[0], self.k, replace=False)
        return full_feature_space[indices]

    def _create_atlas(self, database):
        print("Selector: Creating atlas with fast random sampling...")
        self.atlas = [self._get_landmarks(ts.values) for ts in tqdm(database, desc="Building Atlas")]

    @staticmethod
    def _calculate_alignment_score(query_landmarks, db_landmarks, gamma):
        if query_landmarks.shape[0] == 0 or db_landmarks.shape[0] == 0: return 0.0
        dist_matrix = cdist(query_landmarks, db_landmarks, 'sqeuclidean')
        kernel_matrix = np.exp(-gamma * dist_matrix)
        return np.mean(np.mean(kernel_matrix, axis=1))

    def rank_series(self, query_series, database):
        self._create_atlas(database)
        query_landmarks = self._get_landmarks(query_series.values)
        print("Selector: Calculating alignment scores...")
        scores = np.array(
            [self._calculate_alignment_score(query_landmarks, db_landmarks, self.gamma) for db_landmarks in
             tqdm(self.atlas, desc="Scoring")])
        return np.argsort(scores)[::-1].tolist()


# ==============================================================================
# 4. PARALLEL EXECUTION: WORKER FUNCTIONS
# ==============================================================================

# Глобальные переменные для хранения общих данных в каждом рабочем процессе
_database: Optional[List[TimeSeries]] = None
_query_fragment: Optional[TimeSeries] = None
_template_gen: Optional[TemplateGenerator] = None
_config: Optional[Config] = None


def init_worker(database: List[TimeSeries], query_fragment: TimeSeries, template_gen: TemplateGenerator,
                config: Config):
    """Инициализирует глобальные переменные в рабочем процессе."""
    global _database, _query_fragment, _template_gen, _config
    _database = database
    _query_fragment = query_fragment
    _template_gen = template_gen
    _config = config


def evaluate_params_worker(params: Dict) -> Optional[Tuple[List[float], Dict]]:
    """
    Функция, выполняемая в каждом процессе. Получает один набор параметров
    и использует глобальные данные для вычислений.
    """
    global _database, _query_fragment, _template_gen, _config

    selector = FastDynamicSelector(k=params['k'], gamma=params['gamma'], template_generator=_template_gen)

    # ВАЖНО: rank_series теперь использует глобальные _query_fragment и _database
    ranked_indices = selector.rank_series(_query_fragment, _database)

    if len(ranked_indices) < 5: return None

    top_5_r = [_database[idx].r for idx in ranked_indices[:5]]

    top_2_correct = set(top_5_r[:2]) == _config.SUCCESS_CRITERIA_TOP_R
    r_min, r_max = _config.SUCCESS_CRITERIA_R_RANGE
    no_outliers = all(r_min <= r <= r_max for r in top_5_r)

    if top_2_correct and no_outliers:
        return top_5_r, params
    return None


# ==============================================================================
# 5. EXPERIMENT ORCHESTRATOR (Переписан для параллелизма)
# ==============================================================================

class HyperparameterSearch:
    """Оркестрирует двухэтапный поиск оптимальных гиперпараметров."""

    def __init__(self, config: Config, database: List[TimeSeries], query_fragment: TimeSeries):
        self.config = config
        self.database = database
        self.query_fragment = query_fragment
        self.template_gen = TemplateGenerator(config.TEMPLATE_LENGTH, config.TEMPLATE_MAX_SPREAD)

    def _estimate_gamma_range(self, k_sample: int) -> List[float]:
        # ... (без изменений)
        print("Estimating optimal gamma range via median heuristic...")
        selector = FastDynamicSelector(k=k_sample, gamma=1.0, template_generator=self.template_gen)
        sample_landmarks = selector._get_landmarks(self.database[0].values)
        if sample_landmarks.shape[0] < 2: return [1.0, 2.0, 3.0, 4.0, 5.0]
        sq_dists = cdist(sample_landmarks, sample_landmarks, 'sqeuclidean')
        median_sq_dist = np.median(sq_dists[np.triu_indices_from(sq_dists, k=1)])
        gamma_est = 1.0 / (median_sq_dist + 1e-9)
        print(f"  > Median squared distance: {median_sq_dist:.4f} -> Estimated gamma: {gamma_est:.2f}")
        return np.linspace(gamma_est * 0.25, gamma_est * 4.0, 8).tolist()  # Более широкий диапазон

    def _evaluate_params(self, params: Dict) -> Tuple[float, List[float], Dict]:
        """
        Запускает один тест и возвращает ОЦЕНКУ (score), а не бинарный результат.
        Score = 100.0 для идеального результата.
        """
        selector = FastDynamicSelector(k=params['k'], gamma=params['gamma'], template_generator=self.template_gen)
        ranked_indices = selector.rank_series(self.query_fragment, self.database)

        score = 0.0
        if len(ranked_indices) < 5: return score, [], params

        top_5_r = [self.database[idx].r for idx in ranked_indices[:5]]

        # Оценка за правильные топ-2
        if set(top_5_r[:2]) == self.config.SUCCESS_CRITERIA_TOP_R:
            score += 50.0
        elif self.config.SUCCESS_CRITERIA_TOP_R.issubset(set(top_5_r[:3])):
            score += 25.0  # Бонус, если они в топ-3

        # Оценка за отсутствие выбросов
        r_min, r_max = self.config.SUCCESS_CRITERIA_R_RANGE
        num_outliers = sum(1 for r in top_5_r if not (r_min <= r <= r_max))
        score += 50.0 * ((5 - num_outliers) / 5.0)  # 10 очков за каждый "хороший" ряд

        return score, top_5_r, params

    def run(self):
        """Запускает полный цикл поиска гиперпараметров."""
        # --- ЭТАП 1: ГРУБЫЙ ПОИСК ---
        print("\n--- STAGE 1: COARSE HYPERPARAMETER SEARCH ---")
        coarse_gamma_range = self._estimate_gamma_range(k_sample=self.config.SEARCH_GRID['k'][0])

        coarse_grid = {
            'k': self.config.SEARCH_GRID['k'],
            'gamma': coarse_gamma_range
        }
        search_combinations = [dict(zip(coarse_grid.keys(), v)) for v in itertools.product(*coarse_grid.values())]

        print(f"Starting coarse search for {len(search_combinations)} combinations...")
        start_time = time.time()

        all_results = []
        # Здесь можно снова использовать multiprocessing, если комбинаций очень много
        for params in tqdm(search_combinations, desc="Coarse Search"):
            score, top_r, _ = self._evaluate_params(params)
            all_results.append({'score': score, 'top_r': top_r, 'params': params})

        # --- АНАЛИЗ РЕЗУЛЬТАТОВ ГРУБОГО ПОИСКА ---
        if not all_results:
            print("Coarse search yielded no results. Exiting.")
            return

        best_result = max(all_results, key=lambda x: x['score'])
        print("\n--- COARSE SEARCH COMPLETE ---")
        print(f"Best result from coarse search (Score: {best_result['score']:.2f}):")
        print(f"  Params: {best_result['params']}")
        print(f"  Top 5 R-values: {best_result['top_r']}")

        if best_result['score'] >= 100.0:
            self._report_success(best_result['params'], best_result['top_r'], time.time() - start_time)
            return

        # --- ЭТАП 2: ТОЧНЫЙ ПОИСК ---
        print("\n--- STAGE 2: FINE-GRAINED HYPERPARAMETER SEARCH ---")
        best_params = best_result['params']
        fine_grid = {
            'k': np.linspace(best_params['k'] * 0.75, best_params['k'] * 1.25, 3, dtype=int),
            'gamma': np.linspace(best_params['gamma'] * 0.75, best_params['gamma'] * 1.25, 5)
        }
        search_combinations = [dict(zip(fine_grid.keys(), v)) for v in itertools.product(*fine_grid.values())]

        print(f"Starting fine search for {len(search_combinations)} combinations around the best found area...")

        fine_results = []
        for params in tqdm(search_combinations, desc="Fine Search"):
            score, top_r, _ = self._evaluate_params(params)
            fine_results.append({'score': score, 'top_r': top_r, 'params': params})
            if score >= 100.0:
                break  # Ранний выход, если нашли идеальное решение

        final_best_result = max(fine_results, key=lambda x: x['score'])

        if final_best_result['score'] >= 100.0:
            self._report_success(final_best_result['params'], final_best_result['top_r'], time.time() - start_time)
        else:
            self._report_failure(time.time() - start_time, final_best_result)

    # ... (методы _report_success и _report_failure с небольшими изменениями)
    @staticmethod
    def _report_success(params, top_r, duration):
        # ... (без изменений)
        print("\n" + "=" * 60);
        print("           OPTIMAL PARAMETERS FOUND!");
        print("=" * 60)
        print(f"  Execution Time: {duration:.2f} seconds")
        print(f"  Optimal Parameters: k={params['k']}, gamma={params['gamma']:.2f}")
        print("\n  Top 5 Ranked Series (r values):")
        for rank, r_val in enumerate(top_r): print(f"    #{rank + 1}: r={r_val}")
        print("=" * 60)

    @staticmethod
    def _report_failure(duration, best_result):
        print("\n" + "=" * 60);
        print("           SEARCH FINISHED: NO OPTIMAL PARAMETERS FOUND");
        print("=" * 60)
        print(f"  Execution Time: {duration:.2f} seconds")
        print("\nEven after fine-grained search, no perfect solution was found.")
        print(f"The BEST combination found had a score of {best_result['score']:.2f}:")
        print(f"  Params: {best_result['params']}")
        print(f"  Top 5 R-values: {best_result['top_r']}")
        print("=" * 60)


if __name__ == '__main__':
    # --- КОНФИГУРАЦИЯ ---
    # Расширяем сетку для грубого поиска
    config = Config()
    config.SEARCH_GRID = {
        'k': [5000, 10000, 20000, 40000, 60000],  # Широкий диапазон для k
        'gamma': []  # Заполнится автоматически
    }

    # --- ЗАПУСК ---
    # ... (подготовка данных без изменений)
    print("--- 1. Preparing Data ---")
    database = [TimeSeries(p['size'], p['r']) for p in tqdm(config.DATABASE_PARAMS, desc="Generating DB")]
    query_series = TimeSeries(config.QUERY_SIZE, config.QUERY_R)
    query_fragment = TimeSeries(array=query_series.values[:config.QUERY_FRAGMENT_SIZE], r=config.QUERY_R,
                                size=config.QUERY_FRAGMENT_SIZE)
    print("Data preparation complete.")

    print("\n--- 2. Starting Hyperparameter Search ---")
    search = HyperparameterSearch(config, database, query_fragment)
    search.run()