import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial import Delaunay
from matplotlib.path import Path


st.set_page_config(page_title="МСЕ — варіант 6", layout="wide")
st.title("МСЕ: триангуляція та формування матриць (варіант 6)")


# Площа, кути та центр описаного кола трикутника.
def triangle_properties(p):
    A, B, C = p
    a = np.linalg.norm(B - C)
    b = np.linalg.norm(A - C)
    c = np.linalg.norm(A - B)
    sides = (a, b, c)
    cross = (B[0]-A[0])*(C[1]-A[1]) - (B[1]-A[1])*(C[0]-A[0])
    area = abs(cross) / 2

    if min(sides) < 1e-12 or area < 1e-12:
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
    # Площа за координатами трьох вершин.
    area = abs((x2-x1)*(y3-y1) - (x3-x1)*(y2-y1)) / 2
    if area < 1e-12:
        raise ValueError("Знайдено трикутник із нульовою площею")

    # Коефіцієнти для похідних функцій форми.
    b = np.array([y2-y3, y3-y1, y1-y2])
    c = np.array([x3-x2, x1-x3, x2-x1])

    # Матриця жорсткості K.
    K = (a11 * np.outer(b, b) + a22 * np.outer(c, c)) / (4 * area)
    template = np.array([[2., 1., 1.], [1., 2., 1.], [1., 1., 2.]])
    # Матриця мас M.
    M = d * area / 12 * template
    # Вектор правої частини F.
    F = f * area / 3 * np.ones(3)
    return K, M, F


# Складання локальних внесків у глобальні A
def assemble(vertices, triangles, a11, a22, d, f):
    n = len(vertices)
    A = np.zeros((n, n))
    rhs = np.zeros(n)

    # Проходимо всі трикутники сітки.
    for tri in triangles:
        K, M, F = local_matrices(vertices[tri], a11, a22, d, f)
        for i in range(3):
            # Додаємо внесок у глобальний вектор.
            rhs[tri[i]] += F[i]
            for j in range(3):
                # Додаємо K + M за глобальними номерами вузлів.
                A[tri[i], tri[j]] += K[i, j] + M[i, j]

    return A, rhs


# ЗАВДАННЯ 4: визначаємо ребра, які належать лише одному трикутнику.
def boundary_edges(vertices, triangles):
    edges = {}
    for t, tri in enumerate(triangles):
        for i in range(3):
            edge = tuple(sorted((int(tri[i]), int(tri[(i + 1) % 3]))))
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


# Панель параметрів і панель результатів.
left, right = st.columns([1, 2])
with left:
    # Коефіцієнти варіанта 6.
    st.subheader("Параметри (варіант 6)")
    p1, p2 = st.columns(2)
    a11 = p1.number_input("a₁₁", value=4.0)
    a22 = p2.number_input("a₂₂", value=3.0)
    d = p1.number_input("d", value=1.0)
    f = p2.number_input("f", value=2.0)
    st.caption("a₁₂ = a₂₁ = 0")

    # Обмеження на якість трикутників.
    st.subheader("Триангуляція")
    min_angle = st.slider("Мінімальний кут", 0, 33, 20)
    max_area = st.number_input("Максимальна площа елемента", min_value=0.01,
                               max_value=1.0, value=0.25, step=0.01)
    show_labels = st.checkbox("Показувати номери вузлів і трикутників", True)

    st.subheader("Контур")
    # Початкова область: прямокутник 1 × 2.
    default_polygon = pd.DataFrame({"X": [0., 1., 1., 0.], "Y": [0., 0., 2., 2.]})
    polygon_table = st.data_editor(default_polygon, num_rows="dynamic", hide_index=True)
    polygon = polygon_table[["X", "Y"]].dropna().to_numpy(dtype=float)


with right:
    if len(polygon) < 3:
        st.warning("Для області потрібно щонайменше три точки.")
        st.stop()

    try:
        # Генеруємо сітку та обчислюємо глобальну систему.
        vertices, triangles = generate_mesh(polygon, min_angle, max_area)
        if len(triangles) == 0:
            raise ValueError("Не вдалося створити трикутники")
        angles = [triangle_properties(vertices[tri])[0] for tri in triangles]
        areas = [triangle_properties(vertices[tri])[1] for tri in triangles]
        A, rhs = assemble(vertices, triangles, a11, a22, d, f)

        # Завдання 4: граничні умови та аналітичний розв'язок для області варіанта 6.
        beta, delta, u_c = 1., 1., 1.
        task4_error = None
        if not np.array_equal(polygon, default_polygon.to_numpy()):
            task4_error = "Для завдання 4 поверніть початковий контур варіанта 6."
        elif a11 <= 0 or a22 <= 0 or d < 0:
            task4_error = "Для розв'язку задайте a₁₁ > 0, a₂₂ > 0 та d ≥ 0."
        else:
            try:
                boundary = boundary_edges(vertices, triangles)
                A1, b1 = apply_natural(A, rhs, vertices, boundary, beta, delta, u_c)
                A2, b2, dirichlet_nodes = apply_dirichlet(A1, b1, vertices)
                u = np.linalg.solve(A2, b2)
                u_exact = analytical_solution(vertices, a11, a22, d, f, beta, delta, u_c)
                errors = np.abs(u - u_exact)
            except (ValueError, np.linalg.LinAlgError) as exc:
                task4_error = f"Не вдалося знайти розв'язок: {exc}"

        tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
            "Сітка", "Вузли та топологія", "Локальні матриці", "Глобальні матриці",
            "Граничні умови", "Розв’язок"
        ])
        # Відображення трикутної сітки.
        with tab1:
            fig, ax = plt.subplots(figsize=(3.8, 5.2), dpi=100)
            ax.triplot(vertices[:, 0], vertices[:, 1], triangles, color="black",
                       linewidth=0.8, marker="o", markersize=3)
            if show_labels:
                for i, p in enumerate(vertices):
                    ax.text(p[0], p[1]+0.03, str(i), color="darkred", fontsize=8,
                            ha="center")
                for i, tri in enumerate(triangles):
                    center = vertices[tri].mean(axis=0)
                    ax.text(center[0], center[1], str(i), color="blue", fontsize=8,
                            ha="center")
            contour = np.vstack((polygon, polygon[0]))
            ax.plot(contour[:, 0], contour[:, 1], "g--", linewidth=1.5)
            ax.set_aspect("equal")
            xmin, xmax = polygon[:, 0].min(), polygon[:, 0].max()
            ymin, ymax = polygon[:, 1].min(), polygon[:, 1].max()
            dx, dy = max(xmax - xmin, 0.1), max(ymax - ymin, 0.1)
            ax.set_xlim(xmin - 0.12 * dx, xmax + 0.12 * dx)
            ax.set_ylim(ymin - 0.08 * dy, ymax + 0.08 * dy)
            ax.grid(alpha=0.3)
            fig.tight_layout(pad=0.5)
            st.pyplot(fig, width=330)
            plt.close(fig)

        # Таблиця вузлів і характеристик трикутників.
        with tab2:
            st.write(f"Вузлів: **{len(vertices)}**, трикутників: **{len(triangles)}**")
            st.write(f"Мінімальний кут: **{min(angles):.2f}°**; "
                     f"найбільша площа: **{max(areas):.4f}**")
            if min(angles) + 1e-6 < min_angle or max(areas) > max_area + 1e-6:
                st.warning("Генератор сітки не досяг заданих обмежень. "
                           "Спробуйте інші параметри.")
            table = pd.DataFrame(triangles, columns=["Вузол 1", "Вузол 2", "Вузол 3"])
            table["Мін. кут"] = np.round(angles, 2)
            table["Площа"] = np.round(areas, 4)
            st.dataframe(table, use_container_width=True)

            st.subheader("Координати вузлів")
            st.dataframe(pd.DataFrame(vertices, columns=["X", "Y"]),
                         use_container_width=True)

        # Локальні матриці кожного трикутника.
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

        # Глобальна матриця A та вектор rhs.
        with tab4:
            labels = [f"u{i}" for i in range(len(vertices))]
            # Можна переглянути систему до та після врахування умов.
            stage = "Без граничних умов"
            matrix, vector = A, rhs
            if task4_error is None:
                stage = st.selectbox("Етап формування системи", [
                    "Без граничних умов", "Після природних умов", "Після всіх умов"
                ])
                if stage == "Після природних умов":
                    matrix, vector = A1, b1
                elif stage == "Після всіх умов":
                    matrix, vector = A2, b2
            c1, c2 = st.columns([3, 1])
            with c1:
                st.write(f"Глобальна матриця A ({len(vertices)} × {len(vertices)})")
                st.dataframe(pd.DataFrame(np.round(matrix, 4), index=labels,
                                          columns=labels), use_container_width=True)
            with c2:
                st.write("Глобальний вектор b")
                st.dataframe(pd.DataFrame(np.round(vector, 4), index=labels,
                                          columns=["b"]), use_container_width=True)
            if stage == "Без граничних умов":
                st.caption("Система сформована з локальних K, M, F без накладання граничних умов.")
            elif stage == "Після природних умов":
                st.caption("Додано внески Робіна. Нульова умова Неймана не змінює систему.")
            else:
                st.caption("Враховано всі граничні умови, система готова до розв'язання.")

        # Завдання 4: граничні умови.
        with tab5:
            if task4_error is not None:
                st.warning(task4_error)
            else:
                st.write("Права сторона: u = 0 (Діріхле, головна умова).")
                st.write("Ліва сторона: Nu = 0 (Нейман, природна умова).")
                st.write("Верхня та нижня: Nu + u − 1 = 0 (Робін, природна умова).")
                st.caption("Для Робіна прийнято β = δ = u_c = 1, як у попередньому звіті.")
                st.dataframe(pd.DataFrame(boundary, columns=["Вузол 1", "Вузол 2",
                             "Трикутник", "Умова", "Сторона"]), use_container_width=True)
                st.write("Вузли Діріхле:", dirichlet_nodes.tolist())
                robin_edges = [(i, j) for i, j, _, kind, _ in boundary if kind == "Робіна"]
                i, j = st.selectbox("Ребро Робіна", robin_edges)
                R, P = robin_matrices(np.linalg.norm(vertices[i] - vertices[j]), beta, delta, u_c)
                c1, c2 = st.columns(2)
                c1.write("Матриця R")
                c1.dataframe(np.round(R, 4))
                c2.write("Вектор P")
                c2.dataframe(np.round(P, 4))

        # Завдання 4: візуалізація та перевірка розв'язку.
        with tab6:
            if task4_error is not None:
                st.warning(task4_error)
            else:
                fig, ax = plt.subplots(figsize=(3.8, 5.2), dpi=100)
                field = ax.tripcolor(vertices[:, 0], vertices[:, 1], triangles, u,
                                     shading="gouraud")
                ax.set_aspect("equal")
                ax.set_title("Наближений розв’язок МСЕ")
                fig.colorbar(field, ax=ax, label="u")
                fig.tight_layout(pad=0.5)
                st.pyplot(fig, width=330)
                plt.close(fig)

                # Просторова поверхня розв’язку.
                fig = plt.figure(figsize=(6, 4.5))
                ax = fig.add_subplot(111, projection="3d")
                ax.plot_trisurf(vertices[:, 0], vertices[:, 1], u, triangles=triangles,
                                cmap="viridis", edgecolor="gray", linewidth=0.3)
                ax.set_xlabel("x")
                ax.set_ylabel("y")
                ax.set_zlabel("u")
                ax.set_title("Поверхня розв’язку")
                fig.tight_layout()
                st.pyplot(fig, width=490)
                plt.close(fig)

                st.write(f"Мінімум u: {u.min():.6f}; максимум u: {u.max():.6f}")
                st.write(f"Нев’язка СЛАР: {np.max(np.abs(A2 @ u - b2)):.2e}")
                st.write(f"Максимальна вузлова похибка: {errors.max():.6f}")
                st.caption("Аналітичний розв’язок обчислено за 200 членами ряду Фур’є.")
                st.dataframe(pd.DataFrame({"X": vertices[:, 0], "Y": vertices[:, 1],
                             "u МСЕ": u, "u аналітичне": u_exact,
                             "Абс. похибка": errors}).round(6), use_container_width=True)
                st.write(f"Діріхле: max |u| = {np.max(np.abs(u[dirichlet_nodes])):.2e}")
                st.dataframe(boundary_residuals(vertices, triangles, boundary, u, a11, a22,
                                                beta, delta, u_c).round(6), use_container_width=True)
                st.caption("Нейман та Робін враховані у слабкій формі; точкова нев’язка може бути ненульовою.")
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        st.error(f"Помилка під час обчислення: {exc}")
