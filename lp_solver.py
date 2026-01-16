from dataclasses import dataclass
from typing import List, Tuple
import sys

EPS = 1e-9

@dataclass
class Constraint:
    coeffs: List[float]
    rel: str
    rhs: float

# ---------- Чтение задачи из файла ----------

def read_lp_from_file(path: str):
    """
    Формат файла:
        max | min
        n m
        c1 c2 ... cn
        a11 a12 ... a1n rel1 b1
        ...
        am1 am2 ... amn relm bm

    rel ∈ {<=, >=, =}
    """

    with open(path, "r", encoding="utf-8") as f:
        lines = [l.strip() for l in f.readlines()
                 if l.strip() and not l.strip().startswith("#")]

    sense = lines[0].lower()
    if sense not in ("max", "min"):
        raise ValueError("Первая строка должна быть 'max' или 'min'")

    n, m = map(int, lines[1].split())
    c = list(map(float, lines[2].split()))
    if len(c) != n:
        raise ValueError("В целевой функции должно быть n коэффициентов")

    constraints: List[Constraint] = []
    for i in range(m):
        tokens = lines[3 + i].split()
        if len(tokens) != n + 2:
            raise ValueError(f"Строка ограничения {i+1} должна содержать {n+2} элементов")
        coeffs = list(map(float, tokens[:n]))
        rel = tokens[-2]
        rhs = float(tokens[-1])
        if rel not in ("<=", ">=", "="):
            raise ValueError("Знак ограничения должен быть <=, >= или =")
        constraints.append(Constraint(coeffs, rel, rhs))

    return build_internal_lp_two_phase(sense, c, constraints)


# ---------- Построение канонической формы (двухэтапный метод) ----------

def build_internal_lp_two_phase(sense: str,
                                c: List[float],
                                constraints: List[Constraint]):
    """
    Строим систему Ax = b с добавлением slack/surplus/artificial-переменных
    и базисом начального опорного плана для 1-й фазы.
    """

    n = len(c)

    # 1. Обеспечиваем b >= 0
    processed: List[Constraint] = []
    for cons in constraints:
        coeffs = cons.coeffs[:]
        rel = cons.rel
        rhs = cons.rhs
        if rhs < 0:
            rhs = -rhs
            coeffs = [-a for a in coeffs]
            if rel == "<=":
                rel = ">="
            elif rel == ">=":
                rel = "<="
        processed.append(Constraint(coeffs, rel, rhs))
    constraints = processed

    # 2. Считаем количество дополнительных переменных
    slack = surplus = artificial = 0
    for cons in constraints:
        if cons.rel == "<=":
            slack += 1
        elif cons.rel == ">=":
            surplus += 1
            artificial += 1
        elif cons.rel == "=":
            artificial += 1

    total_vars = n + slack + surplus + artificial
    base_slack = n
    base_surplus = n + slack
    base_art = n + slack + surplus

    A: List[List[float]] = []
    b: List[float] = []
    basic_vars: List[int] = []
    artificial_vars: List[int] = []

    s_idx = sur_idx = art_idx = 0

    for cons in constraints:
        row = [0.0] * total_vars
        # исходные переменные
        for j, a in enumerate(cons.coeffs):
            row[j] = float(a)

        rhs = float(cons.rhs)

        if cons.rel == "<=":
            # добавляем собственную slack-переменную
            col = base_slack + s_idx
            s_idx += 1
            row[col] = 1.0
            basic = col

        elif cons.rel == ">=":
            # surplus (−1) и искусственная (+1)
            # ВАЖНО: surplus идёт в отдельный блок после всех slack’ов
            col_s = base_surplus + sur_idx
            sur_idx += 1
            row[col_s] = -1.0

            col_a = base_art + art_idx
            art_idx += 1
            row[col_a] = 1.0
            artificial_vars.append(col_a)
            basic = col_a

        elif cons.rel == "=":
            # только искусственная
            col_a = base_art + art_idx
            art_idx += 1
            row[col_a] = 1.0
            artificial_vars.append(col_a)
            basic = col_a

        A.append(row)
        b.append(rhs)
        basic_vars.append(basic)

    return {
        "sense": sense,
        "n_decision": n,
        "c": c,
        "A": A,
        "b": b,
        "basic_vars": basic_vars,
        "artificial_vars": artificial_vars,
        "total_vars": total_vars,
    }


# ---------- Построение симплекс-таблицы ----------

def build_tableau(A: List[List[float]],
                  b: List[float],
                  c: List[float],
                  basic_vars: List[int]) -> List[List[float]]:
    """Строим таблицу для задачи max c^T x при Ax = b, x >= 0."""
    m = len(A)
    n = len(A[0])
    tab = [[0.0] * (n + 1) for _ in range(m + 1)]

    # ограничения
    for i in range(m):
        for j in range(n):
            tab[i][j] = A[i][j]
        tab[i][-1] = b[i]

    # целевая строка: Z - c x = 0  => коэффициенты -c
    for j in range(n):
        tab[-1][j] = -c[j]
    tab[-1][-1] = 0.0

    # приводим к каноническому виду относительно базиса
    for i, bv in enumerate(basic_vars):
        c_b = c[bv]
        if abs(c_b) > EPS:
            for j in range(n + 1):
                tab[-1][j] += c_b * tab[i][j]

    return tab


def pivot(tableau: List[List[float]], row: int, col: int):
    """Поворот вокруг элемента (row, col)."""
    m = len(tableau)
    n = len(tableau[0])
    pivot_val = tableau[row][col]

    # нормируем ведущую строку
    for j in range(n):
        tableau[row][j] /= pivot_val

    # зануляем столбец
    for i in range(m):
        if i == row:
            continue
        factor = tableau[i][col]
        if abs(factor) > EPS:
            for j in range(n):
                tableau[i][j] -= factor * tableau[row][j]


def simplex_max(tableau: List[List[float]],
                basic_vars: List[int]) -> Tuple[List[List[float]], List[int]]:
    """Классический симплекс для задачи максимизации."""
    m = len(basic_vars)
    n = len(tableau[0]) - 1

    while True:
        obj = tableau[-1]

        # выбираем входящую переменную: самый отрицательный коэффициент
        enter = None
        min_val = 0.0
        for j in range(n):
            if obj[j] < min_val - EPS:
                min_val = obj[j]
                enter = j

        # отрицательных нет → оптимум
        if enter is None:
            break

        # правило минимального отношения для выходящей переменной
        leave = None
        min_ratio = None
        for i in range(m):
            a_ij = tableau[i][enter]
            if a_ij > EPS:
                ratio = tableau[i][-1] / a_ij
                if ratio < 0:
                    continue
                if (min_ratio is None or
                        ratio < min_ratio - EPS or
                        (abs(ratio - min_ratio) <= EPS and i < leave)):
                    min_ratio = ratio
                    leave = i

        if leave is None:
            raise RuntimeError("Задача неограничена (целевую функцию можно увеличивать бесконечно).")

        pivot(tableau, leave, enter)
        basic_vars[leave] = enter

    return tableau, basic_vars


# ---------- Двухэтапный симплекс ----------

def solve_two_phase(lp):
    sense = lp["sense"]
    n_dec = lp["n_decision"]
    A = [row[:] for row in lp["A"]]
    b = lp["b"][:]
    total_vars = lp["total_vars"]
    basic_vars = lp["basic_vars"][:]
    artificial_vars = lp["artificial_vars"][:]

    # ----- ФАЗА I: ищем допустимый план -----
    # max  - sum(a_j)   (минимизируем сумму искусственных)
    c1 = [0.0] * total_vars
    for j in artificial_vars:
        c1[j] = -1.0

    tab1 = build_tableau(A, b, c1, basic_vars)
    tab1, basic_vars = simplex_max(tab1, basic_vars)

    m = len(basic_vars)
    n = total_vars

    # извлекаем план
    x = [0.0] * n
    for i in range(m):
        x[basic_vars[i]] = tab1[i][-1]

    sum_art = sum(x[j] for j in artificial_vars)
    if sum_art > 1e-7:
        raise RuntimeError("Система ограничений несовместна (искусственные переменные > 0).")

    # выталкиваем искусственные переменные из базиса
    for i, bv in list(enumerate(basic_vars)):
        if bv in artificial_vars:
            col = None
            for j in range(n):
                if j in artificial_vars:
                    continue
                if abs(tab1[i][j]) > EPS:
                    col = j
                    break
            if col is not None:
                pivot(tab1, i, col)
                basic_vars[i] = col

    # ----- Формируем задачу для фазы II (без искусственных) -----
    non_art_indices = [j for j in range(n) if j not in artificial_vars]
    idx_map = {old: new for new, old in enumerate(non_art_indices)}

    A2 = [[tab1[i][j] for j in non_art_indices] for i in range(m)]
    b2 = [tab1[i][-1] for i in range(m)]

    # оставляем только те строки, где базисная переменная не искусственная
    keep_rows = [i for i, bv in enumerate(basic_vars) if bv in idx_map]
    A2 = [A2[i] for i in keep_rows]
    b2 = [b2[i] for i in keep_rows]
    basic_vars2 = [idx_map[basic_vars[i]] for i in keep_rows]

    total2 = len(non_art_indices)

    # целевая функция фазы II — исходная
    c2 = [0.0] * total2
    for j in range(n_dec):
        if j in idx_map:
            c2[idx_map[j]] = lp["c"][j]

    sign = 1.0
    if sense == "min":
        c2 = [-v for v in c2]
        sign = -1.0

    tab2 = build_tableau(A2, b2, c2, basic_vars2)
    tab2, basic_vars2 = simplex_max(tab2, basic_vars2)

    # итоговый план
    m2 = len(basic_vars2)
    x_all = [0.0] * total2
    for i in range(m2):
        x_all[basic_vars2[i]] = tab2[i][-1]

    # возвращаем только исходные переменные x1..xn
    x_dec = [0.0] * n_dec
    for j in range(n_dec):
        if j in idx_map:
            x_dec[j] = x_all[idx_map[j]]

    z_mod = sum(c2[idx_map[j]] * x_dec[j]
                for j in range(n_dec) if j in idx_map)
    z = sign * z_mod
    return x_dec, z


# ---------- Точка входа ----------

def main():
    if len(sys.argv) < 2:
        print("Использование: python lp_solver.py input.txt")
        return

    lp = read_lp_from_file(sys.argv[1])
    x_opt, z_opt = solve_two_phase(lp)

    print("Тип задачи:", lp["sense"])
    print(f"Оптимальное значение целевой функции: Z = {z_opt}")
    print("Оптимальная точка (x1..xn):")
    for i, val in enumerate(x_opt, start=1):
        print(f"  x{i} = {val:.4f}")


if __name__ == "__main__":
    main()
