import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial import Delaunay
from matplotlib.path import Path


# Площа, кути та центр описаного кола трикутника.
def triangle_properties(p):
    A, B, C = p
    a = np.linalg.norm(B - C)
    b = np.linalg.norm(A - C)
    c = np.linalg.norm(A - B)
    cross = (B[0]-A[0])*(C[1]-A[1]) - (B[1]-A[1])*(C[0]-A[0])
    area = abs(cross) / 2
    if min(a, b, c) < 1e-12 or area < 1e-12:
        return 0.0, area, None
    angles = [
        np.degrees(np.arccos(np.clip((y*y + z*z - x*x) / (2*y*z), -1, 1)))
        for x, y, z in ((a, b, c), (b, a, c), (c, a, b))
    ]
    delta = 2 * cross
    ux = ((A @ A)*(B[1]-C[1]) + (B @ B)*(C[1]-A[1]) + (C @ C)*(A[1]-B[1])) / delta
    uy = ((A @ A)*(C[0]-B[0]) + (B @ B)*(A[0]-C[0]) + (C @ C)*(B[0]-A[0])) / delta
    return min(angles), area, np.array([ux, uy])


# Побудова та уточнення трикутної сітки методом Делоне.
def generate_mesh(polygon, min_angle, max_area, max_iter=500):
    step = 1.5 * np.sqrt(max_area)
    points = []
    for i in range(len(polygon)):
        p1, p2 = polygon[i], polygon[(i + 1) % len(polygon)]
        pieces = max(1, int(np.ceil(np.linalg.norm(p2 - p1) / step)))
        points.extend(p1 + (p2 - p1) * j / pieces for j in range(pieces))
    points = np.array(points)
    polygon_path = Path(polygon)
    for _ in range(max_iter):
        triangles = Delaunay(points).simplices
        inside = polygon_path.contains_points(points[triangles].mean(axis=1), radius=-1e-6)
        triangles = triangles[inside]
        bad = []
        for tri in triangles:
            angle, area, center = triangle_properties(points[tri])
            if center is None or (area <= max_area and angle >= min_angle):
                continue
            score = max(0.0, area - max_area) + max(0.0, min_angle - angle)
            bad.append((score, center, points[tri].mean(axis=0)))
        if not bad:
            break
        added = False
        for _, center, centroid in sorted(bad, reverse=True, key=lambda item: item[0]):
            candidate = center if polygon_path.contains_point(center) else centroid
            if min(np.linalg.norm(points - candidate, axis=1)) > 1e-3:
                points = np.vstack((points, candidate))
                added = True
                break
        if not added:
            break
    triangles = Delaunay(points).simplices
    inside = polygon_path.contains_points(points[triangles].mean(axis=1), radius=-1e-6)
    return points, triangles[inside]


# Локальні K, M, F для одного трикутника.
def local_matrices(coords, a11, a22, d, f):
    x1, y1 = coords[0]
    x2, y2 = coords[1]
    x3, y3 = coords[2]
    area = abs((x2-x1)*(y3-y1) - (x3-x1)*(y2-y1)) / 2
    if area < 1e-12:
        raise ValueError("Знайдено трикутник із нульовою площею")
    b = np.array([y2-y3, y3-y1, y1-y2])
    c = np.array([x3-x2, x1-x3, x2-x1])
    K = (a11 * np.outer(b, b) + a22 * np.outer(c, c)) / (4 * area)
    template = np.array([[2., 1., 1.], [1., 2., 1.], [1., 1., 2.]])
    M = d * area / 12 * template
    F = f * area / 3 * np.ones(3)
    return K, M, F


# Складання локальних внесків у глобальну систему.
def assemble(vertices, triangles, a11, a22, d, f):
    n = len(vertices)
    A = np.zeros((n, n))
    rhs = np.zeros(n)
    for tri in triangles:
        K, M, F = local_matrices(vertices[tri], a11, a22, d, f)
        for i in range(3):
            rhs[tri[i]] += F[i]
            for j in range(3):
                A[tri[i], tri[j]] += K[i, j] + M[i, j]
    return A, rhs


# ЗАВДАННЯ 4: визначаємо ребра, які належать лише одному трикутнику.
def boundary_edges(vertices, triangles):
    edges = {}
    for t, tri in enumerate(triangles):
        for i in range(3):
            edge = tuple(sorted((tri[i], tri[(i + 1) % 3])))
            if edge not in edges:
                edges[edge] = [t]
            else:
                edges[edge].append(t)
    boundary = []
    for (i, j), owners in edges.items():
        if len(owners) != 1:
            continue
        x1, y1 = vertices[i]
        x2, y2 = vertices[j]
        if np.isclose(x1, 1) and np.isclose(x2, 1):
            kind, side = "Діріхле", "Права"
        elif np.isclose(x1, 0) and np.isclose(x2, 0):
            kind, side = "Неймана", "Ліва"
        elif np.isclose(y1, 0) and np.isclose(y2, 0):
            kind, side = "Робіна", "Нижня"
        elif np.isclose(y1, 2) and np.isclose(y2, 2):
            kind, side = "Робіна", "Верхня"
        else:
            raise ValueError("Граничне ребро не належить сторонам прямокутника")
        boundary.append((i, j, owners[0], kind, side))
    return boundary


# Локальна матриця R і вектор P для ребра з умовою Робіна.
def robin_matrices(length, beta, delta, u_c):
    R = delta / beta * length / 6 * np.array([[2., 1.], [1., 2.]])
    P = delta * u_c / beta * length / 2 * np.ones(2)
    return R, P


# Природні умови: Робіна і Неймана.
def apply_natural(A, rhs, vertices, boundary, beta, delta, u_c):
    A, rhs = A.copy(), rhs.copy()
    for i, j, _, kind, _ in boundary:
        if kind == "Робіна":
            length = np.linalg.norm(vertices[i] - vertices[j])
            R, P = robin_matrices(length, beta, delta, u_c)
            nodes = [i, j]
            for k in range(2):
                rhs[nodes[k]] += P[k]
                for l in range(2):
                    A[nodes[k], nodes[l]] += R[k, l]
        # Для Неймана Nu = 0, тому внесок у rhs дорівнює нулю.
    return A, rhs


# Головна умова Діріхле u = 0 на правій стороні.
def apply_dirichlet(A, rhs, vertices):
    A, rhs = A.copy(), rhs.copy()
    nodes = np.where(np.isclose(vertices[:, 0], 1))[0]
    for i in nodes:
        A[i, :] = 0
        A[:, i] = 0
        A[i, i] = 1
        rhs[i] = 0
    return A, rhs, nodes


# Аналітичний розв'язок методом розділення змінних (ряд Фур'є).
# Для прямокутника [0,1] × [0,2] та однакових умов Робіна зверху і знизу.
def analytical_solution(points, a11, a22, d, f, beta, delta, u_c, terms=200):
    x, y = points[:, 0], points[:, 1]
    result = np.zeros(len(points))
    for n in range(terms):
        k = (n + 0.5) * np.pi
        c = 2 * np.sin(k) / k
        q = a11 * k**2 + d
        lam = np.sqrt(q / a22)
        p = f * c / q
        B = delta * (u_c * c - p) / (beta * a22 * lam * np.tanh(lam) + delta)
        # cosh(lam * (y-1)) / cosh(lam), запис без переповнення exp.
        ratio = (np.exp(-lam * y) + np.exp(-lam * (2 - y))) / (1 + np.exp(-2 * lam))
        result += (p + B * ratio) * np.cos(k * x)
    # Точне значення на стороні Діріхле (прибираємо машинне округлення).
    result[np.isclose(x, 1, atol=1e-12, rtol=0)] = 0
    return result


# Перевірка природних умов у серединах граничних ребер.
def boundary_residuals(vertices, triangles, boundary, u, a11, a22, beta, delta, u_c):
    rows = []
    for i, j, t, kind, side in boundary:
        if kind == "Діріхле":
            continue
        tri = triangles[t]
        coords = vertices[tri]
        # На трикутнику u = c0 + cx*x + cy*y, тому cx і cy — похідні.
        C = np.column_stack((np.ones(3), coords))
        _, ux, uy = np.linalg.solve(C, u[tri])
        if side == "Ліва":
            Nu = -a11 * ux
        elif side == "Нижня":
            Nu = -a22 * uy
        else:
            Nu = a22 * uy
        midpoint_u = (u[i] + u[j]) / 2
        residual = Nu if kind == "Неймана" else beta * Nu + delta * (midpoint_u - u_c)
        rows.append([side, kind, i, j, Nu, residual])
    return pd.DataFrame(rows, columns=["Сторона", "Умова", "Вузол 1", "Вузол 2", "Nu", "Нев’язка ГУ"])


# Вихідні дані варіанта 6.
st.set_page_config(page_title="МСЕ — варіант 6", layout="wide")
st.title("МСЕ: граничні умови та розв’язок (варіант 6)")
a11, a22, d, f = 4, 3, 1, 2
beta, delta, u_c = 1, 1, 1
polygon = np.array([[0., 0.], [1., 0.], [1., 2.], [0., 2.]])
st.sidebar.write("a₁₁ = 4, a₂₂ = 3, d = 1, f = 2")
st.sidebar.caption("Для Робіна прийнято β = δ = u_c = 1.")
min_angle = st.sidebar.slider("Мінімальний кут", 0, 33, 20)
max_area = st.sidebar.number_input("Максимальна площа", 0.01, 1.0, 0.25, 0.01)

# Побудова сітки, накладання умов і розв’язання СЛАР.
vertices, triangles = generate_mesh(polygon, min_angle, max_area)
A0, b0 = assemble(vertices, triangles, a11, a22, d, f)
boundary = boundary_edges(vertices, triangles)
A1, b1 = apply_natural(A0, b0, vertices, boundary, beta, delta, u_c)
A, rhs, dirichlet_nodes = apply_dirichlet(A1, b1, vertices)
u = np.linalg.solve(A, rhs)
u_exact = analytical_solution(vertices, a11, a22, d, f, beta, delta, u_c)
errors = np.abs(u - u_exact)

tab1, tab2, tab3, tab4 = st.tabs(["Сітка", "Матриці", "Граничні умови", "Розв’язок"])
with tab1:
    fig, ax = plt.subplots(figsize=(4, 5))
    ax.triplot(vertices[:, 0], vertices[:, 1], triangles, "ko-", markersize=3, linewidth=0.7)
    colors = {"Діріхле": "royalblue", "Неймана": "green", "Робіна": "darkorange"}
    for i, j, _, kind, _ in boundary:
        ax.plot(vertices[[i, j], 0], vertices[[i, j], 1], color=colors[kind], linewidth=2.5)
    for kind, color in colors.items():
        ax.plot([], [], color=color, label=kind)
    for i, (x, y) in enumerate(vertices):
        ax.text(x, y+0.025, str(i), fontsize=8, color="darkred", ha="center")
    ax.set_aspect("equal")
    ax.legend()
    st.pyplot(fig, width=370)
    plt.close(fig)
    properties = [triangle_properties(vertices[tri]) for tri in triangles]
    table = pd.DataFrame(triangles, columns=["Вузол 1", "Вузол 2", "Вузол 3"])
    table["Кут"] = [p[0] for p in properties]
    table["Площа"] = [p[1] for p in properties]
    st.write(f"Вузлів: {len(vertices)}, трикутників: {len(triangles)}")
    if table["Кут"].min() < min_angle - 1e-6 or table["Площа"].max() > max_area + 1e-6:
        st.warning("Сітка не досягла заданих обмежень.")
    st.dataframe(table.round(4))
    st.dataframe(pd.DataFrame(vertices, columns=["X", "Y"]).round(4))

with tab2:
    t = st.selectbox("Трикутник", range(len(triangles)))
    K, M, F = local_matrices(vertices[triangles[t]], a11, a22, d, f)
    c1, c2, c3 = st.columns(3)
    c1.write("K")
    c1.dataframe(K.round(4))
    c2.write("M")
    c2.dataframe(M.round(4))
    c3.write("F")
    c3.dataframe(F.round(4))
    stage = st.selectbox("Глобальна система", ["Без умов", "Після природних умов", "Після всіх умов"], index=2)
    matrix, vector = {"Без умов": (A0, b0), "Після природних умов": (A1, b1), "Після всіх умов": (A, rhs)}[stage]
    c1, c2 = st.columns([3, 1])
    c1.write("Матриця A")
    c1.dataframe(matrix.round(4))
    c2.write("Вектор b")
    c2.dataframe(vector.round(4))

with tab3:
    st.write("Права: u = 0 (Діріхле, головна). Ліва: Nu = 0 (Нейман, природна).")
    st.write("Верхня та нижня: Nu + u − 1 = 0 (Робін, природна).")
    st.dataframe(pd.DataFrame(boundary, columns=["Вузол 1", "Вузол 2", "Трикутник", "Умова", "Сторона"]))
    st.write("Вузли Діріхле:", dirichlet_nodes.tolist())
    robin_edges = [(i, j) for i, j, _, kind, _ in boundary if kind == "Робіна"]
    i, j = st.selectbox("Ребро Робіна", robin_edges)
    R, P = robin_matrices(np.linalg.norm(vertices[i] - vertices[j]), beta, delta, u_c)
    c1, c2 = st.columns(2)
    c1.write("R")
    c1.dataframe(R.round(4))
    c2.write("P")
    c2.dataframe(P.round(4))

with tab4:
    fig, ax = plt.subplots(figsize=(4, 5))
    field = ax.tripcolor(vertices[:, 0], vertices[:, 1], triangles, u, shading="gouraud")
    ax.set_aspect("equal")
    ax.set_title("Наближений розв’язок МСЕ")
    fig.colorbar(field, ax=ax, label="u")
    st.pyplot(fig, width=370)
    plt.close(fig)
    st.write(f"Мінімум u: {u.min():.6f}; максимум u: {u.max():.6f}")
    st.write(f"Нев’язка СЛАР: {np.max(np.abs(A @ u - rhs)):.2e}")
    st.write(f"Максимальна вузлова похибка: {errors.max():.6f}")
    st.caption("Аналітичний розв’язок обчислено за 200 членами ряду Фур’є.")
    st.dataframe(pd.DataFrame({"X": vertices[:, 0], "Y": vertices[:, 1], "u МСЕ": u,
                               "u аналітичне": u_exact, "Абс. похибка": errors}).round(6))
    st.write(f"Діріхле: max |u| = {np.max(np.abs(u[dirichlet_nodes])):.2e}")
    st.dataframe(boundary_residuals(vertices, triangles, boundary, u, a11, a22,
                                    beta, delta, u_c).round(6))
    st.caption("Нейман та Робін враховані у слабкій формі; точкова нев’язка може бути ненульовою.")
