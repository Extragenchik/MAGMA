"""Мини-линалgebra на чистом Python (списки списков) для малых матриц.

Достаточно для фундаментальной матрицы абсорбирующей цепи Маркова
(размеры до ~100x100). Метод Гаусса-Жордана с выбором ведущего элемента.
"""
from typing import List

Matrix = List[List[float]]
Vector = List[float]


def eye(n: int) -> Matrix:
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def mat_mul(a: Matrix, b: Matrix) -> Matrix:
    n, m, p = len(a), len(b), len(b[0])
    out = [[0.0] * p for _ in range(n)]
    for i in range(n):
        ai = a[i]
        oi = out[i]
        for k in range(m):
            aik = ai[k]
            if aik == 0.0:
                continue
            bk = b[k]
            for j in range(p):
                oi[j] += aik * bk[j]
    return out


def mat_vec(a: Matrix, v: Vector) -> Vector:
    return [sum(aij * vj for aij, vj in zip(row, v)) for row in a]


def solve(a: Matrix, b: Vector) -> Vector:
    """Решает a x = b методом Гаусса с частичным выбором ведущего элемента."""
    n = len(a)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-14:
            raise ValueError("матрица вырождена (столбец %d)" % col)
        m[col], m[piv] = m[piv], m[col]
        pv = m[col][col]
        m[col] = [x / pv for x in m[col]]
        for r in range(n):
            if r != col and m[r][col] != 0.0:
                f = m[r][col]
                m[r] = [x - f * y for x, y in zip(m[r], m[col])]
    return [m[i][n] for i in range(n)]


def inv(a: Matrix) -> Matrix:
    n = len(a)
    e = eye(n)
    cols = [solve(a, [e[i][j] for i in range(n)]) for j in range(n)]
    return [[cols[j][i] for j in range(n)] for i in range(n)]
