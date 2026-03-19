import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Numerical Methods Visualizer", layout="wide")

st.title("Numerical Methods Visualizer")

# -------------------
# METHOD SELECTION
# -------------------
method = st.selectbox(
    "Select Method",
    ["Jacobi", "Gauss-Seidel", "LU Decomposition", "Eigen (Power Method)", "Eigen (Rayleigh)"]
)

# -------------------
# USER INPUTS
# -------------------
n = st.number_input("Number of variables", min_value=2, max_value=5, value=3)

st.subheader("Matrix A (row-wise)")
A = []
for i in range(n):
    row = st.text_input(f"Row {i+1}", "0 " * n)
    A.append(list(map(float, row.strip().split())))
A = np.array(A)

# Only needed for some methods
if method in ["Jacobi", "Gauss-Seidel", "LU Decomposition"]:
    b_input = st.text_input("Vector b", "0 " * n)
    b = np.array(list(map(float, b_input.strip().split())))

# Iterative settings
if method in ["Jacobi", "Gauss-Seidel", "Eigen (Power Method)", "Eigen (Rayleigh)"]:
    tolerance = st.number_input("Tolerance", value=0.0001)
    max_iterations = st.number_input("Max Iterations", value=100)

# -------------------
# FUNCTIONS
# -------------------

def jacobi(A, b, tol, max_iter):
    n = len(A)
    x = np.zeros(n)
    steps, errors = [], []

    for _ in range(max_iter):
        x_new = np.zeros(n)
        for i in range(n):
            s = sum(A[i][j] * x[j] for j in range(n) if j != i)
            x_new[i] = (b[i] - s) / A[i][i]

        error = np.linalg.norm(x_new - x)
        steps.append(x_new.copy())
        errors.append(error)
        x = x_new

        if error < tol:
            break

    return x, errors, steps


def gauss_seidel(A, b, tol, max_iter):
    n = len(A)
    x = np.zeros(n)
    steps, errors = [], []

    for _ in range(max_iter):
        x_old = x.copy()
        for i in range(n):
            s1 = sum(A[i][j] * x[j] for j in range(i))
            s2 = sum(A[i][j] * x_old[j] for j in range(i+1, n))
            x[i] = (b[i] - s1 - s2) / A[i][i]

        error = np.linalg.norm(x - x_old)
        steps.append(x.copy())
        errors.append(error)

        if error < tol:
            break

    return x, errors, steps


def lu_decomposition(A):
    n = len(A)
    L = np.zeros((n,n))
    U = np.zeros((n,n))

    for i in range(n):
        L[i][i] = 1

        for j in range(i, n):
            U[i][j] = A[i][j] - sum(L[i][k]*U[k][j] for k in range(i))

        for j in range(i+1, n):
            L[j][i] = (A[j][i] - sum(L[j][k]*U[k][i] for k in range(i))) / U[i][i]

    return L, U


def power_method(A, tol, max_iter):
    n = len(A)
    x = np.ones(n)

    for _ in range(max_iter):
        x_new = np.dot(A, x)
        x_new = x_new / np.linalg.norm(x_new)

        if np.linalg.norm(x_new - x) < tol:
            break
        x = x_new

    eigenvalue = np.dot(x.T, np.dot(A, x))
    return eigenvalue, x


def rayleigh_method(A, tol, max_iter):
    n = len(A)
    x = np.ones(n)

    for _ in range(max_iter):
        mu = np.dot(x.T, np.dot(A, x)) / np.dot(x.T, x)
        try:
            y = np.linalg.solve(A - mu*np.eye(n), x)
        except:
            break

        x_new = y / np.linalg.norm(y)

        if np.linalg.norm(x_new - x) < tol:
            break
        x = x_new

    eigenvalue = np.dot(x.T, np.dot(A, x))
    return eigenvalue, x


# -------------------
# SOLVE
# -------------------
if st.button("Solve"):

    if method == "Jacobi":
        sol, errors, steps = jacobi(A, b, tolerance, max_iterations)
        st.write("Solution:", np.round(sol, 4))

    elif method == "Gauss-Seidel":
        sol, errors, steps = gauss_seidel(A, b, tolerance, max_iterations)
        st.write("Solution:", np.round(sol, 4))

    elif method == "LU Decomposition":
        L, U = lu_decomposition(A)
        st.write("L:", L)
        st.write("U:", U)

        y = np.linalg.solve(L, b)
        x = np.linalg.solve(U, y)
        st.write("Solution:", np.round(x, 4))

    elif method == "Eigen (Power Method)":
        val, vec = power_method(A, tolerance, max_iterations)
        st.write("Eigenvalue:", round(val, 4))
        st.write("Eigenvector:", np.round(vec, 4))

    elif method == "Eigen (Rayleigh)":
        val, vec = rayleigh_method(A, tolerance, max_iterations)
        st.write("Eigenvalue:", round(val, 4))
        st.write("Eigenvector:", np.round(vec, 4))

    # -------------------
    # PLOTS (ONLY FOR ITERATIVE)
    # -------------------
    if method in ["Jacobi", "Gauss-Seidel"]:
        st.subheader("Error Convergence")
        fig, ax = plt.subplots()
        ax.plot(errors, marker='o')
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Error")
        ax.grid(True)
        st.pyplot(fig)