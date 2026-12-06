"""Сложный контролируемый набор заданий live-Т2 (версия hard-v2).

Каждая запись содержит id, family, desc, header, public и hidden. Семейства
не пересекаются между калибровкой, пилотом и итоговой проверкой. Спецификация
полностью определяет граничные случаи. Помимо исходных скрытых примеров добавлены
20 детерминированных проверок на задачу; все ожидаемые значения вычисляются
эталонными реализациями до запуска модели и не включаются в её запрос.
"""
import inspect
import random
import textwrap


def _cases(fn, values, fmt="f(%r)"):
    return [(fmt % v, repr(fn(v))) for v in values]


# ---------------------------------------------------------------- эталоны

def _runs(a):
    out = []
    for x in a:
        if out and out[-1][0] == x:
            out[-1][1] += 1
        else:
            out.append([x, 1])
    return out


def _depth(s):
    bal = 0
    best = 0
    for ch in s:
        if ch == "(":
            bal += 1
            best = max(best, bal)
        elif ch == ")":
            bal -= 1
            if bal < 0:
                return -1
        else:
            return -1
    return best if bal == 0 else -1


def _second_distinct(a):
    s = sorted(set(a))
    return s[-2] if len(s) >= 2 else None


def _interleave(a, b):
    out = []
    for i in range(min(len(a), len(b))):
        out.append(a[i])
        out.append(b[i])
    out.extend(a[min(len(a), len(b)):])
    out.extend(b[min(len(a), len(b)):])
    return out


def _signed_digit_sum(n):
    sign = -1 if n < 0 else 1
    return sign * sum(int(d) for d in str(abs(n)))


def _merge_intervals(iv):
    if not iv:
        return []
    srt = sorted((list(x) for x in iv), key=lambda p: (p[0], p[1]))
    out = [srt[0]]
    for st, en in srt[1:]:
        if st < out[-1][1]:          # строгое перекрытие; касание не объединяем
            out[-1][1] = max(out[-1][1], en)
        else:
            out.append([st, en])
    return out


def _freq_sort(a):
    freq = {}
    first = {}
    for i, x in enumerate(a):
        freq[x] = freq.get(x, 0) + 1
        first.setdefault(x, i)
    return sorted(set(a), key=lambda x: (-freq[x], first[x]))


def _rotate_matrix(m):
    if not m:
        return []
    return [list(row) for row in zip(*m[::-1])]


def _pal_prefix(s):
    for ln in range(len(s), 0, -1):
        if s[:ln] == s[:ln][::-1]:
            return ln
    return 0


def _min_sub(a, t):
    best = None
    for i in range(len(a)):
        s = 0
        for j in range(i, len(a)):
            s += a[j]
            if s >= t and (best is None or j - i + 1 < best):
                best = j - i + 1
    return best or 0


def _longest_paren(s):
    best = 0
    stack = [-1]        # индексы непарных '(' и граница последнего сброса
    for i, ch in enumerate(s):
        if ch == "(":
            stack.append(i)
        else:
            stack.pop()
            if not stack:
                stack.append(i)
            else:
                best = max(best, i - stack[-1])
    return best


def _rle_decode(s):
    out = []
    i = 0
    while i < len(s):
        ch = s[i]
        i += 1
        num = ""
        while i < len(s) and s[i].isdigit():
            num += s[i]
            i += 1
        out.append(ch * int(num))
    return "".join(out)


def _kth_missing(a, k):
    have = set(a)
    n = 0
    x = 0
    while True:
        x += 1
        if x not in have:
            n += 1
            if n == k:
                return x


def _max_subarray(a):
    best = 0
    cur = 0
    for x in a:
        cur = max(0, cur + x)
        best = max(best, cur)
    return best


def _letter_groups(words):
    groups = {}
    for w in words:
        groups.setdefault(w[0], []).append(w)
    return [[ch, sorted(groups[ch])] for ch in sorted(groups)]


# ------------------------------------------------------- генераторы случаев

def _runs_cases(v):
    base = [1, 1, 2, 2, 2, 3, 1, 1]
    if v == 1:
        vals = [[1, 1, 2, 2, 2, 3, 1, 1], [5, 5, 5], [], [7], [0, 1, 0, 0, 1, 1, 1]]
    elif v == 2:
        vals = [[-1, -1, 0, 0, 0, 0, 5], [2, 2, 2, 2], [], [9, 8, 9], [4, 4, 4, 1, 1, 4]]
    elif v == 3:
        vals = [[3, 1, 1, 3, 3, 3, 2], [1], [], [6, 6], [2, 2, 1, 1, 2, 2, 2, 2]]
    elif v == 4:
        vals = [[8, 8, -8, -8, -8, 8], [0, 0, 0, 1], [], [5, 4, 5, 5], [1, 2, 2, 3, 3, 3, 4]]
    elif v == 5:
        vals = [[v, v, v + 1, v + 1, v], [v], [], [v + 1, v], [v, v, v, v, v + 1]]
    else:
        vals = [[x % 3 for x in range(12)], [1, 1, 2], [], [4, 4], [7, 7, 7, 7, 7]]
    return _cases(_runs, vals)


def _depth_cases(v):
    pools = [
        ["((()))", "()()()", "(()(()))", "", "((())", "a(b)"],
        ["(())(())", "(((())))", "()", "", ")(", "(()))("],
        ["()((()))()", "((((()))))", "(())", "", "((", "()())("],
        ["(()())(())", "((()))(())", "()(())", "", "())(", "((())())"],
        ["(" * v + ")" * v, "()" * v, "(())" * v, "", ")" * v + "(" * v, "(" * (v + 1) + ")" * v],
        ["(()((())))", "((()))()", "(())(())(())", "", "(()", "())(()"],
    ]
    return _cases(_depth, pools[v - 1])


def _second_cases(v):
    pools = [
        [[3, 1, 2], [5, 5, 5], [], [1], [4, 4, 2, 2, 9, 9, 9]],
        [[-1, -5, -3], [2, 2], [], [0, 0, 0], [7, 3, 7, 3, 1]],
        [[10, 20, 30], [1, 2], [], [8], [6, 6, 6, 2, 2, 6]],
        [[v, 2 * v, v, 3 * v], [v], [], [v, v], [2 * v, v, 2 * v, v, v]],
        [[0, -1, 1, -2, 2], [-3, -3, -3], [], [4], [9, 1, 9, 5, 5, 5, 9]],
        [[100, 1, 50, 50], [2, 1], [], [5], [3, 3, 8, 8, 8, 3, 1]],
    ]
    return _cases(_second_distinct, pools[v - 1])


def _interleave_cases(v):
    pools = [
        [([1, 2, 3], [4, 5]), ([1], [2, 3, 4]), ([], []), ([1, 2], []), ([], [7, 8])],
        [([1, 3, 5], [2, 4, 6, 8, 10]), ([9, 9], [1]), ([], [1]), ([1, 2, 3], []), ([], [])],
        [([v, v + 1], [v + 2, v + 3, v + 4]), ([v], []), ([], [v]), ([v, v], [v]), ([], [])],
        [([0, 0, 0], [1, 1]), ([2, 2, 2], [3]), ([], []), ([4], [5, 5]), ([6, 6], [])],
        [([1, 2, 3, 4], [10, 20]), ([7, 8], [9, 10, 11]), ([], []), ([1], [2]), ([3, 4], [])],
        [([5, -1, 5], [-1, 5, -1, 5]), ([2, 4], [1, 3, 5, 7]), ([], []), ([8], []), ([], [9])],
    ]
    return [("f(%r, %r)" % (a, b), repr(_interleave(a, b))) for a, b in pools[v - 1]]


def _sds_cases(v):
    pools = [
        [0, 5, -5, 123, -999, 1000000],
        [7, -7, 10, -10, 0, 42],
        [v, -v, 10 * v, -10 * v - 1, 0, 908],
        [-1, 1, -100, 100, 0, 314],
        [2, -3, 4, -5, 0, 6],
        [-9, 90, -900, 9009, 0, 111111],
    ]
    return _cases(_signed_digit_sum, pools[v - 1])


def _merge_cases(v):
    pools = [
        [[[1, 3], [2, 6], [8, 10]], [[1, 2], [2, 3]], [], [[5, 7]], [[1, 4], [4, 5], [2, 3]]],
        [[[0, 5], [1, 2], [6, 9]], [[1, 1], [2, 2]], [[3, 3]], [[7, 8], [1, 2]], [[2, 4], [4, 6]]],
        [[[v, v + 5], [v + 1, v + 2]], [[v, v + 1], [v + 1, v + 2]], [], [[v, v]], [[v + 2, v + 4], [v, v + 3]]],
        [[[10, 20], [1, 5], [15, 25]], [[1, 10], [10, 20]], [[2, 3]], [], [[0, 1], [3, 4], [2, 3]]],
        [[[3, 6], [1, 2], [5, 8], [9, 9]], [[1, 3], [3, 5]], [], [[2, 2]], [[4, 7], [1, 4], [6, 8]]],
        [[[1, 10], [2, 3], [4, 5]], [[2, 2], [3, 3]], [[8, 9], [1, 2]], [], [[5, 6], [6, 7], [1, 2]]],
    ]
    return _cases(_merge_intervals, pools[v - 1])


def _freq_cases(v):
    pools = [
        [[1, 2, 2, 3, 3, 3], [4, 4, 4, 4], [], [7, 8], [2, 1, 2, 1, 3]],
        [[5, 5, 1, 1, 1, 5], [9], [], [0, 0, 1], [3, 3, 2, 2, 1, 1, 3]],
        [[v, v + 1, v, v + 1, v], [v + 2], [], [v, v], [v + 1, v, v + 1]],
        [["b", "a", "b", "a", "c"], ["x", "x"], [], ["y"], ["c", "b", "c", "b", "a"]],
        [[-1, -1, 0, 0, 0, 2], [8, 8, 8, 8], [], [5, 6], [2, 2, 5, 5, 5, 2]],
        [[1, 2, 3, 1, 2, 1], [3, 3, 3, 3, 3], [], [4, 5, 4], [6, 6, 7, 7, 7, 6]],
    ]
    return _cases(_freq_sort, pools[v - 1])


def _rot_cases(v):
    m3 = [[v, v + 1, v + 2], [v + 3, v + 4, v + 5], [v + 6, v + 7, v + 8]]
    pools = [
        [[[1, 2], [3, 4]], [[1]], [], [[1, 2, 3], [4, 5, 6], [7, 8, 9]], [[0, 1], [1, 0]]],
        [[[1, 2, 3], [4, 5, 6], [7, 8, 9]], [[9]], [], [[1, 0], [0, 1]], [[1, 2], [3, 4]]],
        [m3, [[v]], [], [[v, v], [v, v]], [[1, 2, 3], [4, 5, 6], [7, 8, 9]]],
        [[[5, 1, 9], [0, 2, 8], [4, 6, 3]], [[2]], [], [[1, 2], [3, 4]], [[7, 7], [7, 7]]],
        [[[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]], [[1]], [], [[0]], [[1, 2], [3, 4]]],
        [[[2, 0], [1, 3]], [[4]], [], [[1, 2, 3], [4, 5, 6], [7, 8, 9]], [[9, 8], [7, 6]]],
    ]
    return _cases(_rotate_matrix, pools[v - 1])


def _pal_cases(v):
    pools = [
        ["abcbaXYZ", "abc", "aaaa", "", "abacaba"],
        ["levelup", "aaab", "madam", "", "x"],
        ["ab" * v + "c", "aab", "abcba", "", "aa"],
        ["racecar!", "abba", "a" * v, "", "abcabc"],
        [" noon", "anna", "abca", "", "zzzz"],
        [" kayak!", "abcddcba", "ab", "", "a"],
    ]
    return _cases(_pal_prefix, pools[v - 1])


def _minsub_cases(v):
    pools = [
        [([2, 1, 5, 2, 8], 7), ([1, 1, 1], 5), ([], 1), ([3], 3), ([-1, 4, 2], 4)],
        [([1, 4, 4], 8), ([2, 2], 3), ([], 0), ([5, -5, 5], 5), ([1, 2, 3], 0)],
        [([v, v + 1, v + 2], 2 * v + 1), ([v], v + 1), ([], 1), ([-v, v], 0), ([v, v, v], 3 * v)],
        [([3, -1, 2, 1], 3), ([0, 0], 0), ([], 5), ([7], 6), ([-2, -3], -5)],
        [([1, 2, 3, 4, 5], 11), ([4, 4, 4], 12), ([], 2), ([6, 1], 7), ([2, -1, 3], 5)],
        [([5, 1, 3, 5, 10], 15), ([1, 5, 1], 6), ([], 3), ([9, 2], 10), ([-4, 8, 2], 8)],
    ]
    return [("f(%r, %d)" % (a, t), repr(_min_sub(a, t))) for a, t in pools[v - 1]]


def _paren_cases(v):
    pools = [
        ["(()", ")()())", "()(())", "", "((()))"],
        [")(", "(()()))", "(())()", "", "()(()"],
        ["(" * v + ")" * v, "()" * v, ")(" * v, "", "(" * v],
        ["()(())(", "((())())", "()()()", "", ")))((("],
        ["(()(()", "())(()())(", "(())(())", "", "((((("],
        [")()())()(", "(()())", "()(())(())", "", ")("],
    ]
    return _cases(_longest_paren, pools[v - 1])


def _rle_cases(v):
    pools = [
        ["a3b1c2", "x10", "a1", "", "a2b2"],
        ["z5y2", "q1q1q1", "a0b3", "", "m12"],
        ["a%db1" % v, "b2a2", "c1", "", "d3"],
        ["a1b1c1d1", "e9f8", "g0", "", "h2h2"],
        ["a1b3", "k5l1m2", "n1n1", "", "p4q0"],
        ["s3t2u1", "v7", "w1x1y1", "", "z6"],
    ]
    return _cases(_rle_decode, pools[v - 1])


def _kmiss_cases(v):
    pools = [
        [([2, 3, 4], 1), ([1, 2, 3], 2), ([], 1), ([1], 1), ([5, 6], 3)],
        [([1, 2, 3, 4], 1), ([2], 5), ([], 3), ([1, 3, 5], 2), ([7], 1)],
        [([v, v + 1], 1), ([1, 2, 3], v), ([], v), ([v], 2), ([2 * v], v)],
        [([3, 4, 5], 2), ([1, 2, 4], 2), ([], 4), ([9, 10], 1), ([6], 3)],
        [([1, 2, 3, 5], 2), ([4, 5, 6], 3), ([], 2), ([8], 1), ([1, 2], 4)],
        [([2, 4, 6], 1), ([1, 3], 2), ([], 5), ([10, 11], 2), ([5, 7, 9], 3)],
    ]
    return [("f(%r, %d)" % (a, k), repr(_kth_missing(a, k))) for a, k in pools[v - 1]]


def _maxsub_cases(v):
    pools = [
        [[-2, 1, -3, 4, -1, 2, 1, -5, 4], [1, 2, 3], [], [-5, -2, -8], [0, 0]],
        [[8, -19, 5, 6, -1], [-1, -2], [], [3, -1, 3], [0]],
        [[v, -v, v, v, -v], [v], [], [-v, -v], [v, v]],
        [[5, 4, -9, 2, 3], [10, -5, 10], [], [-1], [2, -3, 4, -1, 2]],
        [[-3, 1, 2, -1, 4, -2], [7, 7], [], [-4, -4, -4], [1, -1, 1]],
        [[2, -1, 2, -1, 2], [6, -6, 6], [], [9], [1, 2, -5, 4, 1]],
    ]
    return _cases(_max_subarray, pools[v - 1])


def _lg_cases(v):
    pools = [
        [["яблоко", "арбуз", "груша", "ананас"], ["один"], [], ["б", "а", "б"], ["кот", "киска", "пёс"]],
        [["машина", "дом", "дерево"], ["слово"], [], ["а", "а"], ["лук", "литр", "тигр"]],
        [["v%d" % v, "a", "v%d" % (v + 1)], ["b"], [], ["c", "c"], ["да", "нет", "два"]],
        [["роза", "ромашка", "тюльпан"], ["ра"], [], ["а", "б", "а"], ["север", "юг", "восток"]],
        [["кот", "котлета", "суп"], ["каша"], [], ["м", "м", "н"], ["пирог", "печенье", "блин"]],
        [["один", "одна", "два"], ["три"], [], ["ч", "ч"], ["пять", "пять", "шесть"]],
    ]
    return _cases(_letter_groups, pools[v - 1])


# ------------------------------------------------------------- эталоны проб

# Эталонная реализация по family; используется только для адресных проб
# верификатора/исправителя и никогда не передаётся генератору.
_REFERENCE_IMPL = {
    "runs": _runs,
    "depth": _depth,
    "second": _second_distinct,
    "interleave": _interleave,
    "sdsum": _signed_digit_sum,
    "merge": _merge_intervals,
    "freqsort": _freq_sort,
    "rotmat": _rotate_matrix,
    "palpref": _pal_prefix,
    "minsub": _min_sub,
    "paren": _longest_paren,
    "rle": _rle_decode,
    "kmiss": _kth_missing,
    "maxsub": _max_subarray,
    "lgroups": _letter_groups,
}


def reference_source(task):
    """Самодостаточный эталонный исходник задачи: header + тело эталона.

    Проходит открытые и скрытые тесты задачи, проходит проверки safe_code
    (без импортов и служебных имён). Предназначен только для контрольных проб
    верификатора/исправителя, генератору он недоступен.
    """
    impl = _REFERENCE_IMPL[task["family"]]
    body = "\n".join(textwrap.dedent(inspect.getsource(impl)).splitlines()[1:])
    return task["header"] + "\n" + body.rstrip() + "\n"


# ------------------------------------------------------------- семейства

_HARD_FAMILIES = {
    "calibration": [
        ("runs", "Сгруппируй подряд идущие одинаковые элементы списка a в серии: верни список пар [значение, длина серии] в порядке следования. Пустой список даёт [].", "def f(a):", _runs_cases),
        ("depth", "Для строки s из скобок ( и ) верни максимальную глубину вложенности. Если скобки не сбалансированы или есть иные символы, верни -1. Пустая строка сбалансирована, её глубина 0.", "def f(s):", _depth_cases),
        ("second", "Верни второе по величине различное число списка a. Если различных чисел меньше двух, верни None.", "def f(a):", _second_cases),
        ("interleave", "Чередуй элементы списков a и b (первый элемент из a), затем допиши остаток более длинного списка в исходном порядке.", "def f(a, b):", _interleave_cases),
        ("sdsum", "Верни сумму цифр числа n со знаком самого числа: для отрицательных — отрицательную сумму цифр модуля, для 0 — 0.", "def f(n):", _sds_cases),
    ],
    "test": [
        ("merge", "Объедини перекрывающиеся интервалы [начало, конец]: сортируй по началу и объединяй только при строгом перекрытии (начало меньше текущего конца); касающиеся интервалы [1,2] и [2,3] НЕ объединяй. Пустой вход даёт [].", "def f(iv):", _merge_cases),
        ("freqsort", "Отсортируй различные элементы списка a по убыванию частоты; при равной частоте — в порядке первого вхождения во входной список.", "def f(a):", _freq_cases),
        ("rotmat", "Поверни квадратную матрицу m на 90 градусов по часовой стрелке. Пустая матрица даёт [].", "def f(m):", _rot_cases),
        ("palpref", "Верни длину максимального префикса строки s, являющегося палиндромом. Пустая строка даёт 0.", "def f(s):", _pal_cases),
        ("minsub", "Верни минимальную длину непрерывного подотрезка списка a с суммой не меньше t; если такого нет (в том числе для пустого списка), верни 0. Элементы могут быть любыми целыми, включая отрицательные и ноль; Порог t также может быть любым целым, включая отрицательные и ноль.", "def f(a, t):", _minsub_cases),
    ],
    "pilot": [
        ("paren", "Верни длину самой длинной сбалансированной по скобкам подстроки строки s из символов ( и ). Сбалансированная подстрока не обязана быть префиксом.", "def f(s):", _paren_cases),
        ("rle", "Раскодируй строку s вида <буква><число><буква><число>... в строку, где каждая буква повторяется указанное число раз. Число может быть многозначным; число 0 даёт пустой фрагмент.", "def f(s):", _rle_cases),
        ("kmiss", "Верни k-е по счёту (с 1) натуральное число, отсутствующее в списке a. В списке могут быть любые целые, дубликаты игнорируются.", "def f(a, k):", _kmiss_cases),
        ("maxsub", "Верни максимальную сумму непрерывного подотрезка списка a, разрешая пустой подотрезок: для пустого списка и списков из отрицательных чисел ответ 0.", "def f(a):", _maxsub_cases),
        ("lgroups", "Сгруппируй слова списка words по первой букве (слова непустые, регистр учитывать как есть): верни список пар [буква, отсортированный список слов с этой буквой], пары отсортируй по букве.", "def f(words):", _lg_cases),
    ],
}

def _extra_cases(family, variant, count=20, exclude=()):
    rng = random.Random(20261112 + 1009 * variant + sum(map(ord, family)))

    def ints(maxlen=20, low=-8, high=9):
        return [rng.randint(low, high) for _ in range(rng.randint(0, maxlen))]

    def build():
        if family == "runs":
            values = ints(24, -3, 3)
            return ("f(%r)" % values, repr(_runs(values)))
        if family == "depth":
            value = "".join(rng.choice("()a") for _ in range(rng.randint(0, 20)))
            return ("f(%r)" % value, repr(_depth(value)))
        if family == "second":
            values = ints(22, -8, 8)
            return ("f(%r)" % values, repr(_second_distinct(values)))
        if family == "interleave":
            a, b = ints(12), ints(12)
            return ("f(%r, %r)" % (a, b), repr(_interleave(a, b)))
        if family == "sdsum":
            value = rng.randint(-1000000, 1000000)
            return ("f(%r)" % value, repr(_signed_digit_sum(value)))
        if family == "merge":
            value = []
            for _ in range(rng.randint(0, 9)):
                start = rng.randint(-6, 12)
                value.append([start, start + rng.randint(0, 6)])
            return ("f(%r)" % value, repr(_merge_intervals(value)))
        if family == "freqsort":
            values = ints(26, -4, 4)
            return ("f(%r)" % values, repr(_freq_sort(values)))
        if family == "rotmat":
            n = rng.randint(0, 5)
            value = [[rng.randint(-9, 9) for _ in range(n)] for _ in range(n)]
            return ("f(%r)" % value, repr(_rotate_matrix(value)))
        if family == "palpref":
            value = "".join(rng.choice("abcab ") for _ in range(rng.randint(0, 20)))
            return ("f(%r)" % value, repr(_pal_prefix(value)))
        if family == "minsub":
            a, t = ints(14, -6, 9), rng.randint(-6, 22)
            return ("f(%r, %d)" % (a, t), repr(_min_sub(a, t)))
        if family == "paren":
            value = "".join(rng.choice("()") for _ in range(rng.randint(0, 28)))
            return ("f(%r)" % value, repr(_longest_paren(value)))
        if family == "rle":
            pieces = [rng.choice("abcde") + str(rng.randint(0, 14))
                      for _ in range(rng.randint(0, 6))]
            value = "".join(pieces)
            return ("f(%r)" % value, repr(_rle_decode(value)))
        if family == "kmiss":
            a, k = ints(18, -3, 22), rng.randint(1, 9)
            return ("f(%r, %d)" % (a, k), repr(_kth_missing(a, k)))
        if family == "maxsub":
            values = ints(22, -12, 12)
            return ("f(%r)" % values, repr(_max_subarray(values)))
        if family == "lgroups":
            pool = ["ананас", "арбуз", "банан", "виноград", "груша", "дом",
                    "ель", "ёж", "журнал", "завод", "изба", "йод", "кот",
                    "лимон", "мост", "нота", "окно", "пирог", "роза"]
            values = [rng.choice(pool) for _ in range(rng.randint(0, 16))]
            return ("f(%r)" % values, repr(_letter_groups(values)))
        raise ValueError(family)

    out = []
    seen = set(exclude)
    attempts = 0
    while len(out) < count:
        attempts += 1
        if attempts > count * 1000:
            raise RuntimeError("не удалось сгенерировать %d уникальных случаев "
                               "для %s" % (count, family))
        case = build()
        if case[0] in seen:
            continue
        seen.add(case[0])
        out.append(case)
    return out


_SPLIT_CODE = {"calibration": "К", "test": "П", "pilot": "О"}


def _hard_tasks():
    out = {"calibration": [], "pilot": [], "test": []}
    for split, families in _HARD_FAMILIES.items():
        for family, desc, header, gen in families:
            for variant in range(6):
                tests = gen(variant + 1)
                public = tests[:3]
                hidden_base = tests[3:]
                seen = {expr for expr, _ in public}
                hidden = []
                for case in hidden_base:
                    if case[0] not in seen:
                        seen.add(case[0])
                        hidden.append(case)
                hidden.extend(_extra_cases(family, variant + 1,
                                           count=22 - len(hidden),
                                           exclude=seen))
                assert len(hidden) == 22 and len({c[0] for c in hidden}) == 22
                out[split].append(dict(
                    id="Т2Hv2-%s-%s-%d" % (_SPLIT_CODE[split], family, variant + 1),
                    family=family, desc=desc, header=header,
                    public=public, hidden=hidden))
    return out


CODE_DATA = _hard_tasks()
