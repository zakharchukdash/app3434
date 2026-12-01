import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial import Delaunay
from matplotlib.path import Path


st.set_page_config(page_title="МСЕ — варіант 6", layout="wide")
st.title("МСЕ: граничні умови та розв’язок задачі (варіант 6)")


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
        rows.append([side, kind, i, j, midpoint_u, Nu, residual])
    return pd.DataFrame(rows, columns=["Сторона", "Умова", "Вузол 1", "Вузол 2", "u в середині", "Nu", "Нев'язка ГУ"])


# Панель параметрів і результатів.
left, right = st.columns([1, 2])
with left:
    st.subheader("Параметри (варіант 6)")
    p1, p2 = st.columns(2)
    a11 = p1.number_input("a₁₁", min_value=0.01, value=4.0)
    a22 = p2.number_input("a₂₂", min_value=0.01, value=3.0)
    d = p1.number_input("d", min_value=0.0, value=1.0)
    f = p2.number_input("f", value=2.0)
    st.caption("a₁₂ = a₂₁ = 0")
    st.subheader("Граничні умови")
    st.write("Права: u = 0 (Діріхле)")
    st.write("Ліва: Nu = 0 (Неймана)")
    st.write("Нижня та верхня: βNu + δ(u − u_c) = 0 (Робіна)")
    beta = st.number_input("β", min_value=0.01, value=1.0)
    delta = st.number_input("δ", min_value=0.0, value=1.0)
    u_c = st.number_input("u_c", value=1.0)
    st.caption("β, δ та u_c вибрані для числової демонстрації.")
    st.subheader("Триангуляція")
    min_angle = st.slider("Мінімальний кут", 0, 33, 20)
    max_area = st.number_input("Максимальна площа елемента", min_value=0.01,
                               max_value=1.0, value=0.25, step=0.01)
    show_labels = st.checkbox("Показувати номери вузлів і трикутників", True)
    st.subheader("Контур варіанта 6")
    polygon = np.array([[0., 0.], [1., 0.], [1., 2.], [0., 2.]])
    st.dataframe(pd.DataFrame(polygon, columns=["X", "Y"]), hide_index=True)

with right:
    try:
        vertices, triangles = generate_mesh(polygon, min_angle, max_area)
        if len(triangles) == 0:
            raise ValueError("Не вдалося створити трикутники")
        angles = [triangle_properties(vertices[tri])[0] for tri in triangles]
        areas = [triangle_properties(vertices[tri])[1] for tri in triangles]
        A0, b0 = assemble(vertices, triangles, a11, a22, d, f)
        boundary = boundary_edges(vertices, triangles)
        A1, b1 = apply_natural(A0, b0, vertices, boundary, beta, delta, u_c)
        A, rhs, dirichlet_nodes = apply_dirichlet(A1, b1, vertices)
        # Розв'язання СЛАР A*u = b.
        u = np.linalg.solve(A, rhs)
        u_exact = analytical_solution(vertices, a11, a22, d, f, beta, delta, u_c)
        errors = np.abs(u - u_exact)
        residual = np.max(np.abs(A @ u - rhs))

        tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
            "Сітка", "Вузли та топологія", "Локальні матриці", "Глобальні матриці",
            "Граничні умови", "Розв’язок та перевірка"
        ])
        with tab1:
            fig, ax = plt.subplots(figsize=(4.2, 5.2), dpi=100)
            ax.triplot(vertices[:, 0], vertices[:, 1], triangles, color="black",
                       linewidth=0.8, marker="o", markersize=3)
            if show_labels:
                for i, p in enumerate(vertices):
                    ax.text(p[0], p[1]+0.03, str(i), color="darkred", fontsize=8, ha="center")
                for i, tri in enumerate(triangles):
                    center = vertices[tri].mean(axis=0)
                    ax.text(center[0], center[1], str(i), color="blue", fontsize=8, ha="center")
            colors = {"Діріхле": "royalblue", "Неймана": "green", "Робіна": "darkorange"}
            for i, j, _, kind, _ in boundary:
                ax.plot(vertices[[i, j], 0], vertices[[i, j], 1], color=colors[kind], linewidth=2.5)
            for kind, color in colors.items():
                ax.plot([], [], color=color, linewidth=2, label=kind)
            ax.set_aspect("equal")
            ax.set_xlim(-0.12, 1.12)
            ax.set_ylim(-0.16, 2.16)
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.grid(alpha=0.3)
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=8)
            fig.tight_layout(pad=0.5)
            st.pyplot(fig, width=380)
            plt.close(fig)

        with tab2:
            st.write(f"Вузлів: **{len(vertices)}**, трикутників: **{len(triangles)}**")
            st.write(f"Мінімальний кут: **{min(angles):.2f}°**; найбільша площа: **{max(areas):.4f}**")
            if min(angles) + 1e-6 < min_angle or max(areas) > max_area + 1e-6:
                st.warning("Генератор сітки не досяг заданих обмежень.")
            table = pd.DataFrame(triangles, columns=["Вузол 1", "Вузол 2", "Вузол 3"])
            table["Мін. кут"] = np.round(angles, 2)
            table["Площа"] = np.round(areas, 4)
            st.dataframe(table, use_container_width=True)
            st.subheader("Координати вузлів")
            st.dataframe(pd.DataFrame(vertices, columns=["X", "Y"]), use_container_width=True)

        with tab3:
            for i, tri in enumerate(triangles):
                with st.expander(f"Трикутник {i}, вузли {tri.tolist()}", expanded=(i == 0)):
                    K, M, F = local_matrices(vertices[tri], a11, a22, d, f)
                    c1, c2, c3 = st.columns([2, 2, 1])
                    c1.write("Матриця K")
                    c1.dataframe(np.round(K, 4))
                    c2.write("Матриця M")
                    c2.dataframe(np.round(M, 4))
                    c3.write("Вектор F")
                    c3.dataframe(np.round(F, 4))

        with tab4:
            stage = st.radio("Етап формування системи", ["Без граничних умов",
                             "Після природних умов", "Після всіх граничних умов"], index=2)
            if stage == "Без граничних умов":
                matrix, vector = A0, b0
            elif stage == "Після природних умов":
                matrix, vector = A1, b1
            else:
                matrix, vector = A, rhs
            labels = [f"u{i}" for i in range(len(vertices))]
            c1, c2 = st.columns([3, 1])
            c1.write(f"Глобальна матриця A ({len(vertices)} × {len(vertices)})")
            c1.dataframe(pd.DataFrame(np.round(matrix, 4), index=labels, columns=labels), use_container_width=True)
            c2.write("Глобальний вектор b")
            c2.dataframe(pd.DataFrame(np.round(vector, 4), index=labels, columns=["b"]), use_container_width=True)
            st.caption("Остаточна система після всіх граничних умов використовується для розв’язання СЛАР.")

        with tab5:
            st.subheader("Граничні ребра")
            rows = []
            for i, j, _, kind, side in boundary:
                length = np.linalg.norm(vertices[i] - vertices[j])
                rows.append([i, j, side, kind, length])
            st.dataframe(pd.DataFrame(rows, columns=["Вузол 1", "Вузол 2", "Сторона", "Умова", "Довжина"]).round(4), use_container_width=True)
            st.subheader("Умови Робіна")
            for i, j, _, kind, side in boundary:
                if kind == "Робіна":
                    with st.expander(f"{side} сторона, ребро {i}–{j}"):
                        R, P = robin_matrices(np.linalg.norm(vertices[i] - vertices[j]), beta, delta, u_c)
                        c1, c2 = st.columns(2)
                        c1.write("Матриця R")
                        c1.dataframe(np.round(R, 4))
                        c2.write("Вектор P")
                        c2.dataframe(np.round(P, 4))
            st.write("Нейман: Nu = 0, тому додатковий внесок у вектор b відсутній.")
            st.write("Діріхле: u = 0 у вузлах", dirichlet_nodes.tolist())

        with tab6:
            st.subheader("Розв’язок СЛАР")
            c1, c2, c3 = st.columns(3)
            c1.metric("Мінімум u", f"{u.min():.5f}")
            c2.metric("Максимум u", f"{u.max():.5f}")
            c3.metric("Нев’язка СЛАР", f"{residual:.2e}")
            fig, ax = plt.subplots(figsize=(5, 4.6))
            field = ax.tripcolor(vertices[:, 0], vertices[:, 1], triangles, u, shading="gouraud", cmap="viridis")
            ax.triplot(vertices[:, 0], vertices[:, 1], triangles, color="black", linewidth=0.35, alpha=0.5)
            ax.set_aspect("equal")
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.set_title("Наближений розв’язок МСЕ")
            fig.colorbar(field, ax=ax, label="u")
            fig.tight_layout()
            st.pyplot(fig, width=410)
            plt.close(fig)
            fig = plt.figure(figsize=(6, 4.5))
            ax = fig.add_subplot(111, projection="3d")
            ax.plot_trisurf(vertices[:, 0], vertices[:, 1], u, triangles=triangles, cmap="viridis", edgecolor="gray", linewidth=0.3)
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.set_zlabel("u")
            ax.set_title("Поверхня розв’язку")
            fig.tight_layout()
            st.pyplot(fig, width=490)
            plt.close(fig)

            st.subheader("Порівняння з аналітичним розв’язком")
            c1, c2 = st.columns(2)
            c1.metric("Макс. вузлова похибка", f"{errors.max():.6f}")
            c2.metric("Середньоквадратична вузлова похибка", f"{np.sqrt(np.mean(errors**2)):.6f}")
            st.caption("Аналітичний розв’язок обчислено за 200 членами ряду Фур’є; похибка визначена у вузлах сітки.")
            table = pd.DataFrame({"X": vertices[:, 0], "Y": vertices[:, 1], "u МСЕ": u,
                                  "u аналітичне": u_exact, "Абс. похибка": errors})
            st.dataframe(table.round(6), use_container_width=True)
            # Графік уздовж горизонтального перерізу y = 1.
            import matplotlib.tri as mtri
            x = np.linspace(0, 1, 201)
            y = np.ones_like(x)
            interp = mtri.LinearTriInterpolator(mtri.Triangulation(vertices[:, 0], vertices[:, 1], triangles), u)
            u_line = interp(x, y)
            exact_line = analytical_solution(np.column_stack((x, y)), a11, a22, d, f, beta, delta, u_c)
            fig, ax = plt.subplots(figsize=(6, 3.5))
            ax.plot(x, exact_line, label="Аналітичний", color="black")
            ax.plot(x, u_line, "--", label="МСЕ", color="royalblue")
            ax.set_xlabel("x")
            ax.set_ylabel("u(x, 1)")
            ax.set_title("Переріз при y = 1")
            ax.legend()
            ax.grid(alpha=0.3)
            fig.tight_layout()
            st.pyplot(fig, width=530)
            plt.close(fig)

            st.subheader("Перевірка граничних умов")
            st.write(f"Діріхле: максимальне |u| на правій межі = {np.max(np.abs(u[dirichlet_nodes])):.2e}")
            checks = boundary_residuals(vertices, triangles, boundary, u, a11, a22, beta, delta, u_c)
            st.dataframe(checks.round(6), use_container_width=True)
            st.caption("Нейман і Робін задовольняються у слабкій формі. Точкова нев’язка на ребрах не обов’язково нульова для лінійного МСЕ; вона залежить від сітки.")
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        st.error(f"Помилка під час обчислення: {exc}")
