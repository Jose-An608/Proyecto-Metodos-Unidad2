import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import sympy as sp
from sympy import symbols, lambdify, sympify
from sympy.parsing.sympy_parser import parse_expr
from scipy.optimize import fsolve


# ========== CONFIGURACIÓN DE LA PÁGINA ==========
st.set_page_config(
    page_title="Métodos Numéricos",
    page_icon="",
    layout="wide"
)

# ========== FUNCIONES AUXILIARES ==========

# Diccionario de funciones seguras para eval
safe_funcs = {
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "exp": np.exp,
    "log": np.log,
    "log10": np.log10,
    "sqrt": np.sqrt,
    "abs": np.abs,
    "pi": np.pi,
    "e": np.e
}

user_funcs = safe_funcs.copy()

def limpiar_input(texto):
    """Convierte ^ a ** para potencias"""
    return texto.replace("^", "**")

# ===================================
# FUNCIONES PARA SISTEMAS NO LINEALES
# ===================================

def metodo_biseccion_ui():
    st.subheader(" Método de Bisección")
    
    st.markdown("""
    **Descripción:** Encuentra la raíz de una ecuación en un intervalo [a,b] donde f(a) y f(b) tienen signos opuestos.
    
    **Fórmula:** $c = \\frac{a + b}{2}$
    """)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        ecuacion = st.text_input(
            "Ingrese la función en x:",
            value="x**3 - x - 2",
            help="Ejemplos: x**3 - x - 2, sin(x) - x/2, exp(x) - 3*x"
        )
    
    with col2:
        tol = st.number_input("Tolerancia:", value=0.0001, format="%.6f")
    
    col_a, col_b = st.columns(2)
    with col_a:
        a = st.number_input("Límite inferior (a):", value=1.0)
    with col_b:
        b = st.number_input("Límite superior (b):", value=2.0)
    
    if st.button(" Calcular Bisección", type="primary"):
        try:
            x = symbols('x')
            f = sympify(ecuacion)
            f_lambda = lambdify(x, f, 'numpy')
            
            if f_lambda(a) * f_lambda(b) > 0:
                st.error(" No hay cambio de signo en el intervalo [a,b]. Intenta otros valores.")
                return
            
            iteraciones = []
            a_original, b_original = a, b
            iteracion = 0
            c = None
            
            while abs(b - a) > tol:
                iteracion += 1
                c = (a + b) / 2
                fc = f_lambda(c)
                
                iteraciones.append({
                    "Iteración": iteracion,
                    "a": round(a, 8),
                    "b": round(b, 8),
                    "c": round(c, 8),
                    "f(c)": round(fc, 8),
                    "Error": round(abs(b - a), 8)
                })
                
                if f_lambda(a) * fc < 0:
                    b = c
                else:
                    a = c
                
                if abs(fc) < tol:
                    break
            
            # Mostrar resultados
            col_m1, col_m2, col_m3 = st.columns(3)
            with col_m1:
                st.metric(" Raíz aproximada", f"{c:.8f}")
            with col_m2:
                st.metric(" Iteraciones", iteracion)
            with col_m3:
                st.metric(" Tolerancia", f"{tol:.6f}")
            
            # Gráfica y tabla en columnas
            col_graf, col_tab = st.columns([1.5, 1])
            
            with col_graf:
                st.subheader(" Gráfica de la función")
                X = np.linspace(a_original - 1, b_original + 1, 400)
                Y = f_lambda(X)
                
                fig, ax = plt.subplots(figsize=(10, 6))
                ax.axhline(0, color='black', lw=0.8, linestyle='--')
                ax.axvline(0, color='black', lw=0.8, linestyle='--')
                ax.plot(X, Y, 'b-', linewidth=2, label=f"f(x) = {ecuacion}")
                ax.scatter(c, f_lambda(c), color='red', s=150, zorder=5, label=f"Raíz ≈ {c:.4f}")
                ax.grid(True, alpha=0.3)
                ax.legend(fontsize=10)
                ax.set_xlabel("x", fontsize=12)
                ax.set_ylabel("f(x)", fontsize=12)
                ax.set_title("Método de Bisección", fontsize=14)
                st.pyplot(fig)
            
            with col_tab:
                st.subheader(" Tabla de iteraciones")
                df = pd.DataFrame(iteraciones)
                st.dataframe(df, use_container_width=True, height=400)
                
                csv = df.to_csv(index=False)
                st.download_button(
                    label="️ Descargar CSV",
                    data=csv,
                    file_name="biseccion_resultados.csv",
                    mime="text/csv"
                )
        
        except Exception as e:
            st.error(f" Error: {str(e)}")


def metodo_secante_ui():
    st.subheader(" Método de la Secante")
    
    st.markdown("""
    **Descripción:** Similar a Newton-Raphson pero no requiere la derivada. Usa dos puntos iniciales.
    
    **Fórmula:** $x_{n+1} = x_n - f(x_n) \\cdot \\frac{x_n - x_{n-1}}{f(x_n) - f(x_{n-1})}$
    """)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        ecuacion = st.text_input(
            "Ingrese la función en x:",
            value="x**3 - x - 2",
            key="secante_ec"
        )
    
    with col2:
        tol = st.number_input("Tolerancia:", value=0.0001, format="%.6f", key="secante_tol")
    
    col_x0, col_x1, col_max = st.columns(3)
    with col_x0:
        x0 = st.number_input("Primer valor inicial (x₀):", value=1.0)
    with col_x1:
        x1 = st.number_input("Segundo valor inicial (x₁):", value=2.0)
    with col_max:
        max_iter = st.number_input("Máximo de iteraciones:", value=100, min_value=1, step=1)
    
    if st.button(" Calcular Secante", type="primary"):
        try:
            x = symbols('x')
            f = sympify(ecuacion)
            f_lambda = lambdify(x, f, 'numpy')
            
            iteraciones = []
            iteracion = 0
            error = abs(x1 - x0)
            x2 = x1
            
            while error > tol and iteracion < max_iter:
                iteracion += 1
                f0 = f_lambda(x0)
                f1 = f_lambda(x1)
                
                if abs(f1 - f0) < 1e-12:
                    st.error(" División por cero detectada. El método falla.")
                    return
                
                x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
                error = abs(x2 - x1)
                
                iteraciones.append({
                    "Iteración": iteracion,
                    "x₀": round(x0, 8),
                    "x₁": round(x1, 8),
                    "f(x₁)": round(f1, 8),
                    "x₂": round(x2, 8),
                    "Error": round(error, 8)
                })
                
                x0, x1 = x1, x2
            
            # Resultados
            col_m1, col_m2, col_m3 = st.columns(3)
            with col_m1:
                st.metric(" Raíz aproximada", f"{x2:.8f}")
            with col_m2:
                st.metric(" Iteraciones", iteracion)
            with col_m3:
                estado = " Convergió" if error < tol else "️ No convergió"
                st.metric("Estado", estado)
            
            # Gráfica y tabla
            col_graf, col_tab = st.columns([1.5, 1])
            
            with col_graf:
                st.subheader(" Gráfica de la función")
                X = np.linspace(x2 - 3, x2 + 3, 400)
                Y = f_lambda(X)
                
                fig, ax = plt.subplots(figsize=(10, 6))
                ax.axhline(0, color='black', lw=0.8, linestyle='--')
                ax.plot(X, Y, 'b-', linewidth=2, label=f"f(x) = {ecuacion}")
                ax.scatter(x2, f_lambda(x2), color='red', s=150, zorder=5, label=f"Raíz ≈ {x2:.4f}")
                ax.grid(True, alpha=0.3)
                ax.legend()
                ax.set_xlabel("x")
                ax.set_ylabel("f(x)")
                ax.set_title("Método de la Secante")
                st.pyplot(fig)
            
            with col_tab:
                st.subheader(" Tabla de iteraciones")
                df = pd.DataFrame(iteraciones)
                st.dataframe(df, use_container_width=True, height=400)
                
                csv = df.to_csv(index=False)
                st.download_button(
                    label="️ Descargar CSV",
                    data=csv,
                    file_name="secante_resultados.csv",
                    mime="text/csv"
                )
        
        except Exception as e:
            st.error(f" Error: {str(e)}")


def newton_raphson_2v_ui():
    st.subheader(" Newton-Raphson (2 variables)")
    
    st.markdown("""
    **Descripción:** Resuelve sistemas de 2 ecuaciones no lineales con 2 incógnitas.
    
    Ejemplo de sistema:
    - f₁(x,y) = x² + y² - 4
    - f₂(x,y) = x - y - 1
    """)
    
    col1, col2 = st.columns(2)
    with col1:
        f1_str = st.text_input("f₁(x,y) =", value="x**2 + y**2 - 4", help="Primera ecuación")
    with col2:
        f2_str = st.text_input("f₂(x,y) =", value="x - y - 1", help="Segunda ecuación")
    
    col_x, col_y = st.columns(2)
    with col_x:
        x0_init = st.number_input("Valor inicial x₀:", value=1.0)
    with col_y:
        y0_init = st.number_input("Valor inicial y₀:", value=1.0)
    
    if st.button(" Calcular Newton-Raphson 2V", type="primary"):
        try:
            x, y = sp.symbols("x y")
            
            f1_expr = parse_expr(f1_str, {"x": x, "y": y, **user_funcs})
            f2_expr = parse_expr(f2_str, {"x": x, "y": y, **user_funcs})
            
            f1 = lambdify((x, y), f1_expr, "numpy")
            f2 = lambdify((x, y), f2_expr, "numpy")
            
            def sistema(vars):
                return [f1(vars[0], vars[1]), f2(vars[0], vars[1])]
            
            guess = [x0_init, y0_init]
            sol = fsolve(sistema, guess)
            
            st.success(f" Solución encontrada: x = {sol[0]:.6f}, y = {sol[1]:.6f}")
            
            col_m1, col_m2 = st.columns(2)
            with col_m1:
                st.metric("x", f"{sol[0]:.8f}")
            with col_m2:
                st.metric("y", f"{sol[1]:.8f}")
            
            # Gráfica
            st.subheader(" Curvas de nivel f₁=0 y f₂=0")
            
            x_vals = np.linspace(sol[0] - 3, sol[0] + 3, 200)
            y_vals = np.linspace(sol[1] - 3, sol[1] + 3, 200)
            X, Y = np.meshgrid(x_vals, y_vals)
            Z1 = f1(X, Y)
            Z2 = f2(X, Y)
            
            fig, ax = plt.subplots(figsize=(10, 7))
            ax.contour(X, Y, Z1, levels=[0], colors='blue', linewidths=2, label='f₁=0')
            ax.contour(X, Y, Z2, levels=[0], colors='red', linewidths=2, label='f₂=0')
            ax.scatter(sol[0], sol[1], color='black', s=150, zorder=5, label='Solución')
            ax.scatter(x0_init, y0_init, color='green', s=100, marker='x', label='Punto inicial')
            ax.grid(True, alpha=0.3)
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.legend()
            ax.set_title("Newton-Raphson (2 variables)")
            st.pyplot(fig)
            
        except Exception as e:
            st.error(f" Error: {str(e)}")


def newton_raphson_3v_ui():
    st.subheader(" Newton-Raphson (3 variables)")
    
    st.markdown("""
    **Descripción:** Resuelve sistemas de 3 ecuaciones no lineales con 3 incógnitas.
    """)
    
    f1_str = st.text_input("f₁(x,y,z) =", value="x**2 + y**2 + z**2 - 9")
    f2_str = st.text_input("f₂(x,y,z) =", value="x + y - z - 1")
    f3_str = st.text_input("f₃(x,y,z) =", value="x - y + z - 1")
    
    col_x, col_y, col_z = st.columns(3)
    with col_x:
        x0_init = st.number_input("x₀:", value=1.0)
    with col_y:
        y0_init = st.number_input("y₀:", value=1.0)
    with col_z:
        z0_init = st.number_input("z₀:", value=1.0)
    
    if st.button(" Calcular Newton-Raphson 3V", type="primary"):
        try:
            x, y, z = sp.symbols("x y z")
            
            f1_expr = parse_expr(f1_str, {"x":x, "y":y, "z":z, **user_funcs})
            f2_expr = parse_expr(f2_str, {"x":x, "y":y, "z":z, **user_funcs})
            f3_expr = parse_expr(f3_str, {"x":x, "y":y, "z":z, **user_funcs})
            
            f1 = lambdify((x,y,z), f1_expr, "numpy")
            f2 = lambdify((x,y,z), f2_expr, "numpy")
            f3 = lambdify((x,y,z), f3_expr, "numpy")
            
            def sistema(vars):
                return [f1(vars[0],vars[1],vars[2]), 
                        f2(vars[0],vars[1],vars[2]), 
                        f3(vars[0],vars[1],vars[2])]
            
            guess = [x0_init, y0_init, z0_init]
            sol = fsolve(sistema, guess)
            
            st.success(f" Solución: x={sol[0]:.6f}, y={sol[1]:.6f}, z={sol[2]:.6f}")
            
            col_m1, col_m2, col_m3 = st.columns(3)
            with col_m1:
                st.metric("x", f"{sol[0]:.8f}")
            with col_m2:
                st.metric("y", f"{sol[1]:.8f}")
            with col_m3:
                st.metric("z", f"{sol[2]:.8f}")
            
            # Gráfica 3D de trayectoria
            st.subheader(" Trayectoria de convergencia")
            
            from mpl_toolkits.mplot3d import Axes3D
            pts = [guess]
            v = np.array(guess)
            for _ in range(8):
                v = v + 0.5 * (np.array(sol) - v)
                pts.append(v.copy())
            pts = np.array(pts)
            
            fig = plt.figure(figsize=(10, 7))
            ax = fig.add_subplot(111, projection='3d')
            ax.plot(pts[:,0], pts[:,1], pts[:,2], marker='o', linewidth=2, markersize=6)
            ax.scatter(sol[0], sol[1], sol[2], color='red', s=150, label='Solución')
            ax.scatter(guess[0], guess[1], guess[2], color='green', s=100, marker='x', label='Inicial')
            ax.set_xlabel('x')
            ax.set_ylabel('y')
            ax.set_zlabel('z')
            ax.set_title('Newton-Raphson (3 variables)')
            ax.legend()
            st.pyplot(fig)
            
        except Exception as e:
            st.error(f" Error: {str(e)}")

def newton_modificado_2v_ui():
    st.subheader(" Newton-Raphson Modificado (2 variables)")
    
    st.markdown("""
    **Descripción:** Versión modificada de Newton-Raphson que calcula explícitamente la matriz Jacobiana.
    
    Usa la fórmula: $X_{n+1} = X_n - J^{-1}(X_n) \\cdot F(X_n)$
    """)
    
    col1, col2 = st.columns(2)
    with col1:
        f1_str = st.text_input("f₁(x,y) =", value="x**2 + y**2 - 4", key="nm2v_f1")
    with col2:
        f2_str = st.text_input("f₂(x,y) =", value="x - y - 1", key="nm2v_f2")
    
    col_x, col_y = st.columns(2)
    with col_x:
        x0_init = st.number_input("Valor inicial x₀:", value=1.0, key="nm2v_x0")
    with col_y:
        y0_init = st.number_input("Valor inicial y₀:", value=1.0, key="nm2v_y0")
    
    col_tol, col_max = st.columns(2)
    with col_tol:
        tol = st.number_input("Tolerancia:", value=1e-6, format="%.2e", key="nm2v_tol")
    with col_max:
        max_iter = st.number_input("Máximo iteraciones:", value=100, min_value=1, step=1, key="nm2v_max")
    
    if st.button(" Calcular Newton Modificado 2V", type="primary"):
        try:
            x, y = sp.symbols("x y")
            
            # Limpiar entrada
            f1_str_clean = limpiar_input(f1_str)
            f2_str_clean = limpiar_input(f2_str)
            
            # Parsear expresiones
            f1 = parse_expr(f1_str_clean, {"x": x, "y": y, **user_funcs})
            f2 = parse_expr(f2_str_clean, {"x": x, "y": y, **user_funcs})
            
            # Crear vector F y calcular Jacobiano
            Fx = sp.Matrix([f1, f2])
            vars_vec = sp.Matrix([x, y])
            J = Fx.jacobian(vars_vec)
            
            # Lambdify para evaluación numérica
            f_lamb = sp.lambdify((x, y), Fx, "numpy")
            J_lamb = sp.lambdify((x, y), J, "numpy")
            
            # Inicializar
            x0, y0 = x0_init, y0_init
            datos = []
            
            # Iteraciones
            for i in range(int(max_iter)):
                Fv = np.array(f_lamb(x0, y0), dtype=float).reshape(2, 1)
                Jv = np.array(J_lamb(x0, y0), dtype=float)
                
                try:
                    delta = np.linalg.solve(Jv, -Fv)
                except np.linalg.LinAlgError:
                    st.error(" Error: matriz Jacobiana singular.")
                    return
                
                x1, y1 = (np.array([x0, y0]) + delta.flatten())
                error = np.linalg.norm(delta)
                
                datos.append({
                    "Iteración": i + 1,
                    "x₀": round(x0, 8),
                    "y₀": round(y0, 8),
                    "x₁": round(x1, 8),
                    "y₁": round(y1, 8),
                    "Error": round(error, 10)
                })
                
                if error < tol:
                    x0, y0 = x1, y1
                    break
                
                x0, y0 = x1, y1
            
            # Mostrar resultados
            if error < tol:
                st.success(f" Convergió en {i+1} iteraciones")
            else:
                st.warning(f"️ No convergió completamente en {max_iter} iteraciones")
            
            col_m1, col_m2, col_m3 = st.columns(3)
            with col_m1:
                st.metric("x", f"{x0:.8f}")
            with col_m2:
                st.metric("y", f"{y0:.8f}")
            with col_m3:
                st.metric("Iteraciones", i+1)
            
            # Gráfica y tabla
            col_graf, col_tab = st.columns([1.5, 1])
            
            with col_graf:
                st.subheader(" Curvas de nivel")
                
                try:
                    x_vals = np.linspace(x0 - 3, x0 + 3, 200)
                    y_vals = np.linspace(y0 - 3, y0 + 3, 200)
                    X, Y = np.meshgrid(x_vals, y_vals)
                    Z1 = np.vectorize(lambda x, y: eval(f1_str_clean, {"x": x, "y": y, **safe_funcs}))(X, Y)
                    Z2 = np.vectorize(lambda x, y: eval(f2_str_clean, {"x": x, "y": y, **safe_funcs}))(X, Y)
                    
                    fig, ax = plt.subplots(figsize=(10, 7))
                    ax.contour(X, Y, Z1, levels=[0], colors='blue', linewidths=2, label='f₁=0')
                    ax.contour(X, Y, Z2, levels=[0], colors='red', linewidths=2, label='f₂=0')
                    ax.scatter(x0, y0, color='black', s=150, zorder=5, label='Solución')
                    ax.scatter(x0_init, y0_init, color='green', s=100, marker='x', label='Inicial')
                    ax.grid(True, alpha=0.3)
                    ax.set_xlabel("x")
                    ax.set_ylabel("y")
                    ax.legend()
                    ax.set_title("Newton-Raphson Modificado (2V)")
                    st.pyplot(fig)
                except Exception as e:
                    st.warning(f" No se pudo graficar: {str(e)}")
            
            with col_tab:
                st.subheader(" Tabla de iteraciones")
                df = pd.DataFrame(datos)
                st.dataframe(df, use_container_width=True, height=400)
                
                csv = df.to_csv(index=False)
                st.download_button(
                    label="️ Descargar CSV",
                    data=csv,
                    file_name="newton_modificado_2v.csv",
                    mime="text/csv"
                )
        
        except Exception as e:
            st.error(f" Error: {str(e)}")

def newton_modificado_3v_ui():
    st.subheader(" Newton-Raphson Modificado (3 variables)")
    
    st.markdown("""
    **Descripción:** Versión modificada de Newton-Raphson para 3 variables con cálculo explícito del Jacobiano.
    """)
    
    f1_str = st.text_input("f₁(x,y,z) =", value="x**2 + y**2 + z**2 - 9", key="nm3v_f1")
    f2_str = st.text_input("f₂(x,y,z) =", value="x + y - z - 1", key="nm3v_f2")
    f3_str = st.text_input("f₃(x,y,z) =", value="x - y + z - 1", key="nm3v_f3")
    
    col_x, col_y, col_z = st.columns(3)
    with col_x:
        x0_init = st.number_input("x₀:", value=1.0, key="nm3v_x0")
    with col_y:
        y0_init = st.number_input("y₀:", value=1.0, key="nm3v_y0")
    with col_z:
        z0_init = st.number_input("z₀:", value=1.0, key="nm3v_z0")
    
    col_tol, col_max = st.columns(2)
    with col_tol:
        tol = st.number_input("Tolerancia:", value=1e-6, format="%.2e", key="nm3v_tol")
    with col_max:
        max_iter = st.number_input("Máximo iteraciones:", value=100, min_value=1, step=1, key="nm3v_max")
    
    if st.button(" Calcular Newton Modificado 3V", type="primary"):
        try:
            x, y, z = sp.symbols("x y z")
            
            # Limpiar entrada
            f1_str_clean = limpiar_input(f1_str)
            f2_str_clean = limpiar_input(f2_str)
            f3_str_clean = limpiar_input(f3_str)
            
            # Parsear expresiones
            f1 = parse_expr(f1_str_clean, {"x": x, "y": y, "z": z, **user_funcs})
            f2 = parse_expr(f2_str_clean, {"x": x, "y": y, "z": z, **user_funcs})
            f3 = parse_expr(f3_str_clean, {"x": x, "y": y, "z": z, **user_funcs})
            
            # Crear vector F y calcular Jacobiano
            Fx = sp.Matrix([f1, f2, f3])
            vars_vec = sp.Matrix([x, y, z])
            J = Fx.jacobian(vars_vec)
            
            # Lambdify para evaluación numérica
            f_lamb = sp.lambdify((x, y, z), Fx, "numpy")
            J_lamb = sp.lambdify((x, y, z), J, "numpy")
            
            # Inicializar
            x0, y0, z0 = x0_init, y0_init, z0_init
            datos = []
            pts = [[x0, y0, z0]]
            
            # Iteraciones
            for i in range(int(max_iter)):
                Fv = np.array(f_lamb(x0, y0, z0), dtype=float).reshape(3, 1)
                Jv = np.array(J_lamb(x0, y0, z0), dtype=float)
                
                try:
                    delta = np.linalg.solve(Jv, -Fv)
                except np.linalg.LinAlgError:
                    st.error(" Error: matriz Jacobiana singular.")
                    return
                
                x1, y1, z1 = (np.array([x0, y0, z0]) + delta.flatten())
                error = np.linalg.norm(delta)
                
                datos.append({
                    "Iteración": i + 1,
                    "x₀": round(x0, 8),
                    "y₀": round(y0, 8),
                    "z₀": round(z0, 8),
                    "x₁": round(x1, 8),
                    "y₁": round(y1, 8),
                    "z₁": round(z1, 8),
                    "Error": round(error, 10)
                })
                
                pts.append([x1, y1, z1])
                
                if error < tol:
                    x0, y0, z0 = x1, y1, z1
                    break
                
                x0, y0, z0 = x1, y1, z1
            
            # Mostrar resultados
            if error < tol:
                st.success(f" Convergió en {i+1} iteraciones")
            else:
                st.warning(f"️ No convergió completamente en {max_iter} iteraciones")
            
            col_m1, col_m2, col_m3, col_m4 = st.columns(4)
            with col_m1:
                st.metric("x", f"{x0:.8f}")
            with col_m2:
                st.metric("y", f"{y0:.8f}")
            with col_m3:
                st.metric("z", f"{z0:.8f}")
            with col_m4:
                st.metric("Iteraciones", i+1)
            
            # Gráfica y tabla
            col_graf, col_tab = st.columns([1.5, 1])
            
            with col_graf:
                st.subheader(" Trayectoria 3D")
                
                try:
                    from mpl_toolkits.mplot3d import Axes3D
                    pts = np.array(pts)
                    
                    fig = plt.figure(figsize=(10, 7))
                    ax = fig.add_subplot(111, projection='3d')
                    ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], marker='o', color='blue', linewidth=2, markersize=6, label="Trayectoria")
                    ax.scatter(x0, y0, z0, color='red', s=150, label='Solución')
                    ax.scatter(x0_init, y0_init, z0_init, color='green', s=100, marker='x', label='Inicial')
                    ax.set_xlabel("x")
                    ax.set_ylabel("y")
                    ax.set_zlabel("z")
                    ax.set_title("Newton-Raphson Modificado (3V)")
                    ax.legend()
                    st.pyplot(fig)
                except Exception as e:
                    st.warning(f" No se pudo graficar: {str(e)}")
            
            with col_tab:
                st.subheader(" Tabla de iteraciones")
                df = pd.DataFrame(datos)
                st.dataframe(df, use_container_width=True, height=400)
                
                csv = df.to_csv(index=False)
                st.download_button(
                    label="️ Descargar CSV",
                    data=csv,
                    file_name="newton_modificado_3v.csv",
                    mime="text/csv"
                )
        
        except Exception as e:
            st.error(f" Error: {str(e)}")

def punto_fijo_2v_ui():
    st.subheader(" Punto Fijo (2 variables)")
    
    st.markdown("""
    **Descripción:** Método iterativo donde x = g₁(x,y) y y = g₂(x,y).
    
    **Fórmula:** $X_{n+1} = G(X_n)$ donde $G = [g_1(x,y), g_2(x,y)]^T$
    """)
    
    st.info("Ingresa las funciones de iteración (no las ecuaciones originales)")
    
    col1, col2 = st.columns(2)
    with col1:
        fx = st.text_input("x = g₁(x,y)", value="(4 - y**2) / 2", help="Función de iteración para x", key="pf2_fx")
    with col2:
        fy = st.text_input("y = g₂(x,y)", value="(x + 1)", help="Función de iteración para y", key="pf2_fy")
    
    col_x, col_y = st.columns(2)
    with col_x:
        x0 = st.number_input("Valor inicial x₀:", value=1.0, key="pf2_x0")
    with col_y:
        y0 = st.number_input("Valor inicial y₀:", value=1.0, key="pf2_y0")
    
    col_tol, col_max = st.columns(2)
    with col_tol:
        tol = st.number_input("Tolerancia:", value=1e-6, format="%.2e", key="pf2_tol")
    with col_max:
        max_iter = st.number_input("Máximo iteraciones:", value=100, min_value=1, step=1, key="pf2_max")
    
    if st.button(" Calcular Punto Fijo 2V", type="primary"):
        try:
            # Limpiar entrada
            fx_clean = limpiar_input(fx)
            fy_clean = limpiar_input(fy)
            
            # Función de iteración
            def g(v):
                x, y = v
                locals_dict = {"x": x, "y": y, **safe_funcs}
                return np.array([
                    eval(fx_clean, {"__builtins__": None}, locals_dict),
                    eval(fy_clean, {"__builtins__": None}, locals_dict)
                ])
            
            # Iteraciones
            datos = []
            v = np.array([x0, y0])
            convergio = False
            
            for i in range(int(max_iter)):
                try:
                    nuevo = g(v)
                    error = np.linalg.norm(nuevo - v)
                    
                    datos.append({
                        "Iteración": i + 1,
                        "x₀": round(v[0], 8),
                        "y₀": round(v[1], 8),
                        "x₁": round(nuevo[0], 8),
                        "y₁": round(nuevo[1], 8),
                        "Error": round(error, 10)
                    })
                    
                    if error < tol:
                        v = nuevo
                        convergio = True
                        break
                    
                    v = nuevo
                    
                except Exception as e:
                    st.error(f" Error en iteración {i+1}: {str(e)}")
                    break
            
            # Mostrar resultados
            if convergio:
                st.success(f" Convergió en {i+1} iteraciones")
            else:
                st.warning(f"️ No alcanzó la tolerancia en {max_iter} iteraciones")
            
            col_m1, col_m2, col_m3 = st.columns(3)
            with col_m1:
                st.metric("x", f"{v[0]:.8f}")
            with col_m2:
                st.metric("y", f"{v[1]:.8f}")
            with col_m3:
                st.metric("Iteraciones", len(datos))
            
            # Gráfica y tabla
            col_graf, col_tab = st.columns([1.5, 1])
            
            with col_graf:
                st.subheader(" Curvas x = g₁(x,y) y y = g₂(x,y)")
                
                try:
                    x_vals = np.linspace(v[0] - 3, v[0] + 3, 200)
                    y_vals = np.linspace(v[1] - 3, v[1] + 3, 200)
                    X, Y = np.meshgrid(x_vals, y_vals)
                    
                    # Calcular g₁(x,y) - x y g₂(x,y) - y para graficar donde son cero
                    Z1 = np.vectorize(lambda x, y: eval(fx_clean, {"__builtins__": None, "x": x, "y": y, **safe_funcs}))(X, Y) - X
                    Z2 = np.vectorize(lambda x, y: eval(fy_clean, {"__builtins__": None, "x": x, "y": y, **safe_funcs}))(X, Y) - Y
                    
                    fig, ax = plt.subplots(figsize=(10, 7))
                    ax.contour(X, Y, Z1, levels=[0], colors='blue', linewidths=2, label='x = g₁(x,y)')
                    ax.contour(X, Y, Z2, levels=[0], colors='red', linewidths=2, label='y = g₂(x,y)')
                    ax.scatter(v[0], v[1], color='black', s=150, zorder=5, label='Punto fijo')
                    ax.scatter(x0, y0, color='green', s=100, marker='x', label='Inicial')
                    ax.grid(True, alpha=0.3)
                    ax.set_xlabel("x")
                    ax.set_ylabel("y")
                    ax.legend()
                    ax.set_title("Método de Punto Fijo (2V)")
                    st.pyplot(fig)
                except Exception as e:
                    st.warning(f" No se pudo graficar: {str(e)}")
            
            with col_tab:
                st.subheader(" Tabla de iteraciones")
                df = pd.DataFrame(datos)
                st.dataframe(df, use_container_width=True, height=400)
                
                csv = df.to_csv(index=False)
                st.download_button(
                    label="️ Descargar CSV",
                    data=csv,
                    file_name="punto_fijo_2v.csv",
                    mime="text/csv"
                )
        
        except Exception as e:
            st.error(f" Error: {str(e)}")


def punto_fijo_3v_ui():
    st.subheader(" Punto Fijo (3 variables)")
    
    st.markdown("""
    **Descripción:** Método iterativo para 3 variables donde x = g₁(x,y,z), y = g₂(x,y,z), z = g₃(x,y,z).
    """)
    
    st.info("Ingresa las funciones de iteración")
    
    fx = st.text_input("x = g₁(x,y,z)", value="(9 - y**2 - z**2) / 3", key="pf3_fx")
    fy = st.text_input("y = g₂(x,y,z)", value="(1 + x - z) / 2", key="pf3_fy")
    fz = st.text_input("z = g₃(x,y,z)", value="(1 + x - y) / 2", key="pf3_fz")
    
    col_x, col_y, col_z = st.columns(3)
    with col_x:
        x0 = st.number_input("x₀:", value=1.0, key="pf3_x0")
    with col_y:
        y0 = st.number_input("y₀:", value=1.0, key="pf3_y0")
    with col_z:
        z0 = st.number_input("z₀:", value=1.0, key="pf3_z0")
    
    col_tol, col_max = st.columns(2)
    with col_tol:
        tol = st.number_input("Tolerancia:", value=1e-6, format="%.2e", key="pf3_tol")
    with col_max:
        max_iter = st.number_input("Máximo iteraciones:", value=100, min_value=1, step=1, key="pf3_max")
    
    if st.button(" Calcular Punto Fijo 3V", type="primary"):
        try:
            # Limpiar entrada
            fx_clean = limpiar_input(fx)
            fy_clean = limpiar_input(fy)
            fz_clean = limpiar_input(fz)
            
            # Función de iteración
            def g(v):
                x, y, z = v
                locals_dict = {"x": x, "y": y, "z": z, **safe_funcs}
                return np.array([
                    eval(fx_clean, {"__builtins__": None}, locals_dict),
                    eval(fy_clean, {"__builtins__": None}, locals_dict),
                    eval(fz_clean, {"__builtins__": None}, locals_dict)
                ])
            
            # Iteraciones
            datos = []
            v = np.array([x0, y0, z0])
            pts = [v.copy()]
            convergio = False
            
            for i in range(int(max_iter)):
                try:
                    nuevo = g(v)
                    error = np.linalg.norm(nuevo - v)
                    
                    datos.append({
                        "Iteración": i + 1,
                        "x₀": round(v[0], 8),
                        "y₀": round(v[1], 8),
                        "z₀": round(v[2], 8),
                        "x₁": round(nuevo[0], 8),
                        "y₁": round(nuevo[1], 8),
                        "z₁": round(nuevo[2], 8),
                        "Error": round(error, 10)
                    })
                    
                    v = nuevo
                    pts.append(v.copy())
                    
                    if error < tol:
                        convergio = True
                        break
                    
                except Exception as e:
                    st.error(f" Error en iteración {i+1}: {str(e)}")
                    break
            
            # Mostrar resultados
            if convergio:
                st.success(f" Convergió en {i+1} iteraciones")
            else:
                st.warning(f"️ No alcanzó la tolerancia en {max_iter} iteraciones")
            
            col_m1, col_m2, col_m3, col_m4 = st.columns(4)
            with col_m1:
                st.metric("x", f"{v[0]:.8f}")
            with col_m2:
                st.metric("y", f"{v[1]:.8f}")
            with col_m3:
                st.metric("z", f"{v[2]:.8f}")
            with col_m4:
                st.metric("Iteraciones", len(datos))
            
            # Gráfica y tabla
            col_graf, col_tab = st.columns([1.5, 1])
            
            with col_graf:
                st.subheader(" Trayectoria de convergencia 3D")
                
                try:
                    from mpl_toolkits.mplot3d import Axes3D
                    pts = np.array(pts)
                    
                    fig = plt.figure(figsize=(10, 7))
                    ax = fig.add_subplot(111, projection='3d')
                    ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], marker='o', color='blue', linewidth=2, markersize=6, label="Trayectoria")
                    ax.scatter(pts[-1, 0], pts[-1, 1], pts[-1, 2], color='red', s=150, label='Punto fijo')
                    ax.scatter(x0, y0, z0, color='green', s=100, marker='x', label='Inicial')
                    ax.set_xlabel("x")
                    ax.set_ylabel("y")
                    ax.set_zlabel("z")
                    ax.set_title("Método de Punto Fijo (3V)")
                    ax.legend()
                    st.pyplot(fig)
                except Exception as e:
                    st.warning(f" No se pudo graficar: {str(e)}")
            
            with col_tab:
                st.subheader(" Tabla de iteraciones")
                df = pd.DataFrame(datos)
                st.dataframe(df, use_container_width=True, height=400)
                
                csv = df.to_csv(index=False)
                st.download_button(
                    label="️ Descargar CSV",
                    data=csv,
                    file_name="punto_fijo_3v.csv",
                    mime="text/csv"
                )
        
        except Exception as e:
            st.error(f" Error: {str(e)}")

# ======================
# SISTEMAS DE ECUACIONES
# ======================

def sistemas_lineales_ui():
    st.subheader(" Sistemas de Ecuaciones Lineales")
    
    st.markdown("""
    **Resuelve sistemas de la forma Ax = b**
    
    Puedes elegir entre métodos directos e iterativos.
    """)
    
    metodo = st.selectbox(
        "Selecciona el método:",
        ["Método de la Inversa", "Eliminación de Gauss", "Gauss-Jordan", 
         "Jacobi (iterativo)", "Gauss-Seidel (iterativo)"]
    )
    
    st.info(" Ingresa la matriz A y el vector b del sistema Ax = b")
    
    n = st.number_input("Tamaño del sistema (n×n):", min_value=2, max_value=10, value=3, step=1)
    
    st.write("**Matriz A:**")
    cols_A = st.columns(int(n))
    A = []
    for i in range(int(n)):
        fila = []
        for j in range(int(n)):
            with cols_A[j]:
                val = st.number_input(f"A[{i+1},{j+1}]", value=1.0 if i==j else 0.0, key=f"a_{i}_{j}", format="%.4f")
                fila.append(val)
        A.append(fila)
    
    A = np.array(A)
    
    st.write("**Vector b:**")
    cols_b = st.columns(int(n))
    b = []
    for i in range(int(n)):
        with cols_b[i]:
            val = st.number_input(f"b[{i+1}]", value=1.0, key=f"b_{i}", format="%.4f")
            b.append(val)
    
    b = np.array(b)
    
    # Parámetros para métodos iterativos
    if metodo in ["Jacobi (iterativo)", "Gauss-Seidel (iterativo)"]:
        col_tol, col_max = st.columns(2)
        with col_tol:
            tol = st.number_input("Tolerancia:", value=1e-6, format="%.2e")
        with col_max:
            max_iter = st.number_input("Máximo iteraciones:", value=100, min_value=1, step=1)
    
    if st.button(" Resolver Sistema", type="primary"):
        try:
            if metodo == "Método de la Inversa":
                det = np.linalg.det(A)
                if abs(det) < 1e-10:
                    st.error(" El sistema no tiene solución única (det(A) ≈ 0)")
                    return
                
                A_inv = np.linalg.inv(A)
                x = np.dot(A_inv, b)
                
                st.success(" Sistema resuelto usando A⁻¹")
                
                col1, col2 = st.columns(2)
                with col1:
                    st.write("**Inversa de A:**")
                    st.dataframe(pd.DataFrame(A_inv), use_container_width=True)
                
                with col2:
                    st.write("**Solución x:**")
                    sol_df = pd.DataFrame({"Variable": [f"x{i+1}" for i in range(len(x))],
                                          "Valor": x})
                    st.dataframe(sol_df, use_container_width=True)
            
            elif metodo == "Eliminación de Gauss":
                n_size = len(b)
                M = np.hstack([A.astype(float), b.reshape(-1,1)])
                
                for k in range(n_size):
                    max_row = np.argmax(abs(M[k:,k])) + k
                    M[[k, max_row]] = M[[max_row, k]]
                    for i in range(k+1, n_size):
                        if abs(M[k][k]) < 1e-10:
                            st.error(" División por cero en eliminación")
                            return
                        factor = M[i][k] / M[k][k]
                        M[i] = M[i] - factor * M[k]
                
                x = np.zeros(n_size)
                for i in range(n_size-1, -1, -1):
                    x[i] = (M[i, -1] - np.dot(M[i,i+1:n_size], x[i+1:n_size])) / M[i,i]
                
                st.success(" Sistema resuelto usando Eliminación de Gauss")
                
                col1, col2 = st.columns(2)
                with col1:
                    st.write("**Matriz aumentada final:**")
                    st.dataframe(pd.DataFrame(M), use_container_width=True)
                
                with col2:
                    st.write("**Solución x:**")
                    sol_df = pd.DataFrame({"Variable": [f"x{i+1}" for i in range(len(x))],
                                          "Valor": x})
                    st.dataframe(sol_df, use_container_width=True)
            
            elif metodo == "Gauss-Jordan":
                n_size = len(b)
                M = np.hstack([A.astype(float), b.reshape(-1,1)])
                
                for k in range(n_size):
                    if abs(M[k][k]) < 1e-10:
                        st.error(" Pivote cero en Gauss-Jordan")
                        return
                    M[k] = M[k] / M[k][k]
                    for i in range(n_size):
                        if i != k:
                            M[i] = M[i] - M[i][k] * M[k]
                
                x = M[:, -1]
                
                st.success(" Sistema resuelto usando Gauss-Jordan")
                
                col1, col2 = st.columns(2)
                with col1:
                    st.write("**Matriz en forma identidad:**")
                    st.dataframe(pd.DataFrame(M), use_container_width=True)
                
                with col2:
                    st.write("**Solución x:**")
                    sol_df = pd.DataFrame({"Variable": [f"x{i+1}" for i in range(len(x))],
                                          "Valor": x})
                    st.dataframe(sol_df, use_container_width=True)
            
            elif metodo == "Jacobi (iterativo)":
                n_size = len(b)
                x = np.zeros(n_size)
                historial = []
                
                for it in range(int(max_iter)):
                    x_new = np.zeros(n_size)
                    for i in range(n_size):
                        if abs(A[i][i]) < 1e-10:
                            st.error(" Diagonal con cero en Jacobi")
                            return
                        s = sum(A[i][j] * x[j] for j in range(n_size) if j != i)
                        x_new[i] = (b[i] - s) / A[i][i]
                    
                    historial.append([it+1] + list(x_new))
                    
                    if np.linalg.norm(x_new - x, ord=np.inf) < tol:
                        st.success(f" Convergió en {it+1} iteraciones")
                        df = pd.DataFrame(historial, columns=["Iteración"] + [f"x{i+1}" for i in range(n_size)])
                        
                        col_res, col_tab = st.columns([1, 2])
                        with col_res:
                            st.write("**Solución final:**")
                            sol_df = pd.DataFrame({"Variable": [f"x{i+1}" for i in range(n_size)],
                                                  "Valor": x_new})
                            st.dataframe(sol_df, use_container_width=True)
                        
                        with col_tab:
                            st.write("**Historial de iteraciones:**")
                            st.dataframe(df, use_container_width=True, height=400)
                        return
                    
                    x = x_new
                
                st.warning(f"️ No convergió en {max_iter} iteraciones")
                df = pd.DataFrame(historial, columns=["Iteración"] + [f"x{i+1}" for i in range(n_size)])
                st.dataframe(df, use_container_width=True, height=400)

            elif metodo == "Gauss-Seidel (iterativo)":
                n_size = len(b)
                x = np.zeros(n_size)
                historial = []
                
                for it in range(int(max_iter)):
                    x_new = np.copy(x)
                    for i in range(n_size):
                        if abs(A[i][i]) < 1e-10:
                            st.error(" Diagonal con cero en Gauss-Seidel")
                            return
                        s = sum(A[i][j] * x_new[j] for j in range(n_size) if j != i)
                        x_new[i] = (b[i] - s) / A[i][i]
                    
                    historial.append([it+1] + list(x_new))
                    
                    if np.linalg.norm(x_new - x, ord=np.inf) < tol:
                        st.success(f" Convergió en {it+1} iteraciones")
                        df = pd.DataFrame(historial, columns=["Iteración"] + [f"x{i+1}" for i in range(n_size)])
                        
                        col_res, col_tab = st.columns([1, 2])
                        with col_res:
                            st.write("**Solución final:**")
                            sol_df = pd.DataFrame({"Variable": [f"x{i+1}" for i in range(n_size)],
                                                "Valor": x_new})
                            st.dataframe(sol_df, use_container_width=True)
                        
                        with col_tab:
                            st.write("**Historial de iteraciones:**")
                            st.dataframe(df, use_container_width=True, height=400)
                        return
                    
                    x = x_new
                
                st.warning(f" No convergió en {max_iter} iteraciones")
                df = pd.DataFrame(historial, columns=["Iteración"] + [f"x{i+1}" for i in range(n_size)])
                st.dataframe(df, use_container_width=True, height=400)

        except Exception as e:
            st.error(f" Error al resolver el sistema: {str(e)}")


# =================
# ALGEBRA MATRICIAL
# =================

def algebra_matricial_ui():
    st.subheader(" Operaciones con Matrices")
    
    operacion = st.selectbox(
        "Selecciona la operación:",
        ["Suma de matrices", "Multiplicación de matrices", "Determinante", "Inversa de matriz"]
    )
    
    if operacion == "Suma de matrices":
        st.info(" Suma dos matrices del mismo tamaño")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Matriz A:**")
            filas_a = st.number_input("Filas de A:", min_value=1, max_value=10, value=2, step=1, key="filas_a")
            cols_a = st.number_input("Columnas de A:", min_value=1, max_value=10, value=2, step=1, key="cols_a")
            
            A = []
            for i in range(int(filas_a)):
                fila = []
                cols_input = st.columns(int(cols_a))
                for j in range(int(cols_a)):
                    with cols_input[j]:
                        val = st.number_input(f"A[{i+1},{j+1}]", value=0.0, key=f"suma_a_{i}_{j}", format="%.2f")
                        fila.append(val)
                A.append(fila)
            A = np.array(A)
        
        with col2:
            st.write("**Matriz B:**")
            st.write(f"Tamaño: {int(filas_a)}×{int(cols_a)}")
            
            B = []
            for i in range(int(filas_a)):
                fila = []
                cols_input = st.columns(int(cols_a))
                for j in range(int(cols_a)):
                    with cols_input[j]:
                        val = st.number_input(f"B[{i+1},{j+1}]", value=0.0, key=f"suma_b_{i}_{j}", format="%.2f")
                        fila.append(val)
                B.append(fila)
            B = np.array(B)
        
        if st.button(" Calcular Suma", type="primary"):
            resultado = A + B
            st.success(" Suma calculada")
            st.write("**Resultado: A + B =**")
            st.dataframe(pd.DataFrame(resultado), use_container_width=True)
    
    elif operacion == "Multiplicación de matrices":
        st.info("️ Multiplica dos matrices (columnas de A = filas de B)")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Matriz A:**")
            filas_a = st.number_input("Filas de A:", min_value=1, max_value=10, value=2, step=1, key="mult_filas_a")
            cols_a = st.number_input("Columnas de A:", min_value=1, max_value=10, value=3, step=1, key="mult_cols_a")
            
            A = []
            for i in range(int(filas_a)):
                fila = []
                cols_input = st.columns(int(cols_a))
                for j in range(int(cols_a)):
                    with cols_input[j]:
                        val = st.number_input(f"A[{i+1},{j+1}]", value=1.0, key=f"mult_a_{i}_{j}", format="%.2f")
                        fila.append(val)
                A.append(fila)
            A = np.array(A)
        
        with col2:
            st.write("**Matriz B:**")
            filas_b = int(cols_a)  # Debe coincidir con columnas de A
            st.write(f"Filas de B: {filas_b} (fijo)")
            cols_b = st.number_input("Columnas de B:", min_value=1, max_value=10, value=2, step=1, key="mult_cols_b")
            
            B = []
            for i in range(filas_b):
                fila = []
                cols_input = st.columns(int(cols_b))
                for j in range(int(cols_b)):
                    with cols_input[j]:
                        val = st.number_input(f"B[{i+1},{j+1}]", value=1.0, key=f"mult_b_{i}_{j}", format="%.2f")
                        fila.append(val)
                B.append(fila)
            B = np.array(B)
        
        if st.button("️ Calcular Multiplicación", type="primary"):
            resultado = np.dot(A, B)
            st.success(f" Multiplicación calculada (resultado: {resultado.shape[0]}×{resultado.shape[1]})")
            st.write("**Resultado: A × B =**")
            st.dataframe(pd.DataFrame(resultado), use_container_width=True)
    
    elif operacion == "Determinante":
        st.info(" Calcula el determinante de una matriz cuadrada")
        
        n = st.number_input("Tamaño de la matriz (n×n):", min_value=2, max_value=10, value=3, step=1, key="det_n")
        
        st.write("**Matriz A:**")
        A = []
        for i in range(int(n)):
            fila = []
            cols_input = st.columns(int(n))
            for j in range(int(n)):
                with cols_input[j]:
                    val = st.number_input(f"A[{i+1},{j+1}]", value=1.0 if i==j else 0.0, key=f"det_a_{i}_{j}", format="%.2f")
                    fila.append(val)
            A.append(fila)
        A = np.array(A)
        
        if st.button(" Calcular Determinante", type="primary"):
            det = np.linalg.det(A)
            st.success(" Determinante calculado")
            st.metric("Determinante de A", f"{det:.6f}")
            
            if abs(det) < 1e-10:
                st.warning("️ La matriz es singular (no invertible)")
            else:
                st.info(" La matriz es invertible")
    
    elif operacion == "Inversa de matriz":
        st.info(" Calcula la matriz inversa de una matriz cuadrada")
        
        n = st.number_input("Tamaño de la matriz (n×n):", min_value=2, max_value=10, value=3, step=1, key="inv_n")
        
        st.write("**Matriz A:**")
        A = []
        for i in range(int(n)):
            fila = []
            cols_input = st.columns(int(n))
            for j in range(int(n)):
                with cols_input[j]:
                    val = st.number_input(f"A[{i+1},{j+1}]", value=1.0 if i==j else 0.0, key=f"inv_a_{i}_{j}", format="%.2f")
                    fila.append(val)
            A.append(fila)
        A = np.array(A)
        
        if st.button(" Calcular Inversa", type="primary"):
            try:
                det = np.linalg.det(A)
                if abs(det) < 1e-10:
                    st.error("️ La matriz no es invertible (determinante ≈ 0)")
                else:
                    inv = np.linalg.inv(A)
                    st.success(" Inversa calculada")
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.write("**Matriz original A:**")
                        st.dataframe(pd.DataFrame(A), use_container_width=True)
                    
                    with col2:
                        st.write("**Inversa A⁻¹:**")
                        st.dataframe(pd.DataFrame(inv), use_container_width=True)
                    
                    # Verificación
                    producto = np.dot(A, inv)
                    st.write("**Verificación: A × A⁻¹ ≈ I**")
                    st.dataframe(pd.DataFrame(producto), use_container_width=True)
            
            except np.linalg.LinAlgError:
                st.error(" Error: La matriz no es invertible")


def polinomio_lagrange_ui():

    # Inicializamos una variable de estado para recordar si ya se calculó
    if "lagrange_calculado" not in st.session_state:
        st.session_state.lagrange_calculado = False
        st.session_state.P = None
        st.session_state.puntos = None

    st.markdown("<h2 style='text-align:center;'>Polinomio de Lagrange</h2>", unsafe_allow_html=True)
    st.markdown("---")

    n = st.number_input("Número de puntos:", min_value=2, max_value=20, value=3)

    puntos = []
    st.subheader("Ingresa los puntos (x, y):")

    for i in range(n):
        col1, col2 = st.columns(2)
        with col1:
            xi = st.number_input(f"x{i}", key=f"x_lagr_{i}")
        with col2:
            yi = st.number_input(f"y{i}", key=f"y_lagr_{i}")
        puntos.append((xi, yi))

    # Botón para calcular
    if st.button("Calcular Polinomio"):
        x = sp.Symbol('x')
        P = 0

        for i in range(n):
            xi, yi = puntos[i]
            Li = 1
            for j in range(n):
                if i != j:
                    xj, _ = puntos[j]
                    Li *= (x - xj) / (xi - xj)
            P += yi * Li

        P_simplificado = sp.expand(P)

        # Guardamos el estado
        st.session_state.lagrange_calculado = True
        st.session_state.P = P_simplificado
        st.session_state.puntos = puntos

    # Mostrar resultados si ya se calculó
    if st.session_state.lagrange_calculado:

        P_simplificado = st.session_state.P
        puntos = st.session_state.puntos

        st.subheader("📌 Polinomio de Lagrange obtenido:")
        st.latex(sp.latex(P_simplificado))

        # Evaluar el polinomio
        st.markdown("### Evaluar el polinomio en un punto (opcional):")
        eval_flag = st.checkbox("¿Deseas evaluar el polinomio para un valor de x?")

        if eval_flag:
            x_val = st.number_input("Ingresa el valor de x para evaluar:", key="x_eval_lagr")
            x = sp.Symbol('x')
            resultado = P_simplificado.subs(x, x_val)
            st.success(f"P({x_val}) = {resultado}")

        # Gráfico
        st.subheader("📈 Gráfica del Polinomio de Lagrange")

        xs = np.linspace(
            min([p[0] for p in puntos]) - 1,
            max([p[0] for p in puntos]) + 1,
            400
        )

        x = sp.Symbol('x')
        f = sp.lambdify(x, P_simplificado, "numpy")
        ys = f(xs)

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(xs, ys, label="Polinomio de Lagrange")
        ax.scatter(
            [p[0] for p in puntos],
            [p[1] for p in puntos],
            color="red",
            label="Puntos dados"
        )
        ax.axhline(0, color="black", linewidth=0.5)
        ax.axvline(0, color="black", linewidth=0.5)
        ax.grid(True)
        ax.legend()

        st.pyplot(fig)

def newton_diferencias_divididas_ui():

    # Estado persistente
    if "newton_calculado" not in st.session_state:
        st.session_state.newton_calculado = False
        st.session_state.P_newton = None
        st.session_state.tabla = None
        st.session_state.x_vals = None
        st.session_state.y_vals = None

    st.markdown("<h2 style='text-align:center;'>Interpolación de Newton – Diferencias Divididas</h2>", unsafe_allow_html=True)
    st.markdown("---")

    # Función
    st.subheader("Ingresa la función f(x):")
    funcion_str = st.text_input("Ejemplo: sin(x) + x**2", key="func_newton")

    # Número de puntos
    n = st.number_input("Número de puntos:", min_value=2, max_value=20, value=3)

    # Valores de x
    st.subheader("Ingresa los valores de x:")
    x_vals = []
    for i in range(n):
        xi = st.number_input(f"x{i}", key=f"x_newton_{i}")
        x_vals.append(xi)

    # Botón calcular
    if st.button("Calcular Interpolación Newton"):
        try:
            x = sp.Symbol("x")
            f = sp.sympify(funcion_str)

            # Calculamos y_i
            y_vals = [f.subs(x, xi) for xi in x_vals]

            # Construir tabla de diferencias divididas
            tabla = np.zeros((n, n))
            tabla[:, 0] = y_vals

            for j in range(1, n):
                for i in range(n - j):
                    tabla[i][j] = (tabla[i+1][j-1] - tabla[i][j-1]) / (x_vals[i+j] - x_vals[i])

            # Construimos el polinomio interpolante
            P = tabla[0][0]
            for k in range(1, n):
                termino = tabla[0][k]
                for j in range(k):
                    termino *= (x - x_vals[j])
                P += termino

            P_simpl = sp.expand(P)

            # Guardar en estado
            st.session_state.newton_calculado = True
            st.session_state.P_newton = P_simpl
            st.session_state.tabla = tabla
            st.session_state.x_vals = x_vals
            st.session_state.y_vals = y_vals

        except:
            st.error("Error al procesar la función. Verifica la sintaxis.")

    # Mostrar resultados si ya se calculó
    if st.session_state.newton_calculado:

        x_vals = st.session_state.x_vals
        y_vals = st.session_state.y_vals
        tabla = st.session_state.tabla
        P_simpl = st.session_state.P_newton

        st.subheader("📌 Valores calculados de y = f(x):")
        for xi, yi in zip(x_vals, y_vals):
            st.write(f"f({xi}) = {yi}")

        # Tabla de diferencias divididas
        st.subheader("📋 Tabla de Diferencias Divididas")
        df = pd.DataFrame(tabla)
        st.dataframe(df)

        # Polinomio interpolante
        st.subheader("📌 Polinomio Interpolante de Newton")
        st.latex(sp.latex(P_simpl))

        # Evaluación opcional
        eval_flag = st.checkbox("¿Evaluar el polinomio en un valor de x?")
        if eval_flag:
            x_eval = st.number_input("Valor de x a evaluar:", key="newton_eval")
            x = sp.Symbol("x")
            resultado = P_simpl.subs(x, x_eval)
            st.success(f"P({x_eval}) = {resultado}")

        # Gráfica
        st.subheader("📈 Gráfica del Polinomio Interpolante")

        xs = np.linspace(min(x_vals) - 1, max(x_vals) + 1, 400)
        x = sp.Symbol('x')
        f_interp = sp.lambdify(x, P_simpl, "numpy")
        ys = f_interp(xs)

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(xs, ys, label="Polinomio Interpolante (Newton)")
        ax.scatter(x_vals, y_vals, color="red", label="Puntos dados")
        ax.axhline(0, color="black", linewidth=0.5)
        ax.axvline(0, color="black", linewidth=0.5)
        ax.grid(True)
        ax.legend()

        st.pyplot(fig)

def minimos_cuadrados_ui():

    if "minimos_calc" not in st.session_state:
        st.session_state.minimos_calc = False

    st.markdown("<h2 style='text-align:center;'>Ajuste por Mínimos Cuadrados</h2>", unsafe_allow_html=True)
    st.markdown("---")

    # Selección del tipo de ajuste
    tipo = st.selectbox("Selecciona el tipo de ajuste:", 
                        ["Ajuste Lineal (grado 1)", "Ajuste Cuadrático (grado 2)"])

    # Número de datos
    n = st.number_input("Número de puntos:", min_value=2, max_value=50, value=4)

    # Ingreso de datos
    st.subheader("Ingresa los valores de x y y:")
    x_vals = []
    y_vals = []

    for i in range(n):
        col1, col2 = st.columns(2)
        with col1:
            xi = st.number_input(f"x{i}", key=f"x_ls_{i}")
        with col2:
            yi = st.number_input(f"y{i}", key=f"y_ls_{i}")
        x_vals.append(xi)
        y_vals.append(yi)

    # Botón calcular
    if st.button("Calcular Ajuste"):
        x_vals = np.array(x_vals)
        y_vals = np.array(y_vals)

        x = sp.Symbol("x")

        # --- AJUSTE LINEAL ---
        if tipo == "Ajuste Lineal (grado 1)":
            coef = np.polyfit(x_vals, y_vals, 1)
            a, b = coef  # ax + b
            P = a*x + b

        # --- AJUSTE CUADRÁTICO ---
        else:
            coef = np.polyfit(x_vals, y_vals, 2)
            a, b, c = coef  # ax^2 + bx + c
            P = a*x**2 + b*x + c

        P_simpl = sp.expand(P)

        # Valores estimados
        f_num = sp.lambdify(x, P_simpl, "numpy")
        y_calc = f_num(x_vals)

        # Error cuadrático por punto
        errores = (y_vals - y_calc)**2
        ECM = np.mean(errores)

        # Guardamos en sesión
        st.session_state.minimos_calc = True
        st.session_state.P_ls = P_simpl
        st.session_state.x_vals_ls = x_vals
        st.session_state.y_vals_ls = y_vals
        st.session_state.y_calc_ls = y_calc
        st.session_state.err_ls = errores
        st.session_state.ECM_ls = ECM

    # Mostrar resultados
    if st.session_state.minimos_calc:

        x_vals = st.session_state.x_vals_ls
        y_vals = st.session_state.y_vals_ls
        y_calc = st.session_state.y_calc_ls
        errores = st.session_state.err_ls
        ECM = st.session_state.ECM_ls
        P = st.session_state.P_ls

        st.subheader("📋 Tabla de Resultados")

        df = pd.DataFrame({
            "x": x_vals,
            "y real": y_vals,
            "y ajustado": y_calc,
            "Error (y - ŷ)^2": errores
        })

        st.dataframe(df)

        st.subheader("📌 Error Cuadrático Medio (ECM)")
        st.success(f"{ECM}")

        st.subheader("📌 Polinomio Ajustado")
        st.latex(sp.latex(P))

        # Evaluación opcional
        eval_flag = st.checkbox("¿Evaluar el ajuste en un valor de x?")
        if eval_flag:
            x_eval = st.number_input("Ingresa el valor de x:", key="eval_ls")
            resultado = P.subs(sp.Symbol("x"), x_eval)
            st.success(f"P({x_eval}) = {resultado}")

        # Gráfica
        st.subheader("📈 Gráfica del Ajuste por Mínimos Cuadrados")

        xs = np.linspace(min(x_vals) - 1, max(x_vals) + 1, 400)
        f_interp = sp.lambdify(sp.Symbol("x"), P, "numpy")
        ys = f_interp(xs)

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(x_vals, y_vals, color="red", label="Datos reales")
        ax.plot(xs, ys, label="Ajuste por mínimos cuadrados")
        ax.grid(True)
        ax.axhline(0, color="black", linewidth=0.5)
        ax.axvline(0, color="black", linewidth=0.5)
        ax.legend()

        st.pyplot(fig)

def integracion_trapecio_ui():

    if "trap_calc" not in st.session_state:
        st.session_state.trap_calc = False

    st.markdown("<h2 style='text-align:center;'>Método del Trapecio</h2>", unsafe_allow_html=True)
    st.markdown("---")

    st.markdown("### Ingresa la función a integrar:")
    funcion = st.text_input("f(x) =", "sin(x)")

    a = st.number_input("Límite inferior (a):", value=0.0)
    b = st.number_input("Límite superior (b):", value=3.14)
    n = st.number_input("Número de subintervalos (n):", min_value=1, value=4)

    calcular = st.button("Calcular Integral")

    if calcular:

        x = sp.Symbol("x")
        try:
            f = sp.sympify(funcion)
        except:
            st.error("❌ Error: la función ingresada no es válida.")
            return

        # Convertimos a función numérica
        f_num = sp.lambdify(x, f, "numpy")

        # Puntos de integración
        xs = np.linspace(a, b, n+1)
        ys = f_num(xs)

        # Método del Trapecio Compuesto
        h = (b - a) / n
        integral = (h/2) * (ys[0] + 2*np.sum(ys[1:-1]) + ys[-1])

        # ================
        # Cálculo del error teórico (Trapecio Compuesto)
        # ================
        try:
            f2 = sp.diff(f, (x, 2))              # segunda derivada
            f2_num = sp.lambdify(x, f2, "numpy")

            # buscar máximo de |f''(x)| en [a, b]
            xx_err = np.linspace(a, b, 400)
            yy_err = np.abs(f2_num(xx_err))
            M = np.max(yy_err)

            error_teorico = ((b - a)**3 / (12 * n**2)) * M

        except:
            f2 = None
            M = None
            error_teorico = None

        # Guardamos
        st.session_state.trap_calc = True
        st.session_state.trap_x = xs
        st.session_state.trap_y = ys
        st.session_state.trap_val = integral
        st.session_state.f2 = f2
        st.session_state.M = M
        st.session_state.error_teorico = error_teorico
        st.session_state.funcion_trap = f
        st.session_state.funcion_trap_num = f_num

    # Mostrar resultados
    if st.session_state.trap_calc:

        xs = st.session_state.trap_x
        ys = st.session_state.trap_y
        integral = st.session_state.trap_val
        f = st.session_state.funcion_trap
        f_num = st.session_state.funcion_trap_num
        f2 = st.session_state.f2
        M = st.session_state.M
        error_teorico = st.session_state.error_teorico

        st.subheader("📌 Resultado del Método del Trapecio:")
        st.success(f"Integral ≈ {integral}")

        # ===========================
        # Mostrar error teórico
        # ===========================
        st.subheader("📘 Error Teórico del Trapecio Compuesto")

        if error_teorico is not None:
            st.error(f"📌 Error teórico estimado ≈ {error_teorico}")
        else:
            st.error("❌ No se pudo calcular el error teórico.")

        # Gráfica del área (trapecios)
        st.subheader("📈 Gráfica del área integrada (Trapecios)")

        Xfine = np.linspace(xs[0], xs[-1], 400)
        Yfine = f_num(Xfine)

        fig, ax = plt.subplots(figsize=(7, 4))

        # Curva de la función
        ax.plot(Xfine, Yfine, label="f(x)")

        # Dibujar trapecios
        for i in range(len(xs)-1):
            xx = [xs[i], xs[i], xs[i+1], xs[i+1]]
            yy = [0, ys[i], ys[i+1], 0]
            ax.fill(xx, yy, alpha=0.3)

        ax.scatter(xs, ys, color="red")
        ax.grid(True)
        ax.axhline(0, color="black", linewidth=0.5)
        ax.axvline(0, color="black", linewidth=0.5)
        ax.legend()

        st.pyplot(fig)

def simpson_13_ui():

    st.markdown("<h2 style='text-align:center;'>Método de Simpson 1/3</h2>", unsafe_allow_html=True)
    st.markdown("---")

    funcion = st.text_input("f(x) =", "sin(x)")
    a = st.number_input("Límite inferior (a):", value=0.0)
    b = st.number_input("Límite superior (b):", value=3.14)
    n = st.number_input("Número de subintervalos (n, debe ser par):", min_value=2, value=4, step=2)

    if st.button("Calcular Integral"):

        x = sp.Symbol("x")

        try:
            f = sp.sympify(funcion)
        except:
            st.error("❌ Error: función inválida")
            return

        f_num = sp.lambdify(x, f, "numpy")

        if n % 2 != 0:
            st.error("❌ Simpson 1/3 requiere que n sea PAR.")
            return

        h = (b - a) / n
        xs = np.linspace(a, b, n + 1)
        ys = f_num(xs)

        suma_impares = np.sum(ys[1:-1:2])
        suma_pares = np.sum(ys[2:-1:2])

        integral = (h / 3) * (ys[0] + 4 * suma_impares + 2 * suma_pares + ys[-1])

        st.success(f"Integral ≈ {integral}")

        # Gráfica
        fig, ax = plt.subplots(figsize=(7, 4))
        Xfine = np.linspace(a, b, 400)
        ax.plot(Xfine, f_num(Xfine), label="f(x)")
        ax.fill_between(Xfine, f_num(Xfine), alpha=0.3)
        ax.grid(True)
        ax.legend()

        st.pyplot(fig)

def simpson_38_ui():

    st.markdown("<h2 style='text-align:center;'>Método de Simpson 3/8</h2>", unsafe_allow_html=True)
    st.markdown("---")

    funcion = st.text_input("f(x) =", "sin(x)")
    a = st.number_input("Límite inferior (a):", value=0.0)
    b = st.number_input("Límite superior (b):", value=3.14)
    n = st.number_input("Número de subintervalos (n, múltiplo de 3):", min_value=3, value=3, step=3)

    if st.button("Calcular Integral"):

        x = sp.Symbol("x")

        try:
            f = sp.sympify(funcion)
        except:
            st.error("❌ Función inválida")
            return

        f_num = sp.lambdify(x, f, "numpy")

        if n % 3 != 0:
            st.error("❌ Simpson 3/8 requiere que n sea múltiplo de 3.")
            return

        h = (b - a) / n
        xs = np.linspace(a, b, n + 1)
        ys = f_num(xs)

        suma_3m = np.sum(ys[1:-1][np.arange(1, n) % 3 != 0])
        suma_multiples3 = np.sum(ys[3:-1:3])

        integral = (3 * h / 8) * (ys[0] + 3 * suma_3m + 2 * suma_multiples3 + ys[-1])

        st.success(f"Integral ≈ {integral}")

        # Gráfica
        fig, ax = plt.subplots(figsize=(7, 4))
        Xfine = np.linspace(a, b, 400)
        ax.plot(Xfine, f_num(Xfine), label="f(x)")
        ax.fill_between(Xfine, f_num(Xfine), alpha=0.3)
        ax.grid(True)
        ax.legend()

        st.pyplot(fig)
def euler_ui():
    st.subheader("Método de Euler")

    f_str = st.text_input("Ingresa f(x,y) =", "x + y")
    x0 = st.number_input("x0:", value=0.0)
    y0 = st.number_input("y0:", value=1.0)
    h = st.number_input("Paso h:", value=0.1)
    xn = st.number_input("Calcular hasta x =", value=1.0)

    if st.button("Calcular Euler"):
        x = sp.Symbol("x")
        y = sp.Symbol("y")
        f = sp.sympify(f_str)
        f_num = sp.lambdify((x, y), f, "numpy")

        xs = [x0]
        ys = [y0]

        while xs[-1] < xn:
            x_i = xs[-1]
            y_i = ys[-1]
            y_next = y_i + h * f_num(x_i, y_i)
            xs.append(x_i + h)
            ys.append(y_next)

        st.success("Cálculo completado.")
        st.line_chart({"y(x)": ys})
        st.write("Tabla de valores:")
        st.dataframe({"x": xs, "y": ys})

def taylor_ui():
    st.subheader("Método de Taylor de Orden 2")

    f_str = st.text_input("Ingresa f(x,y) =", "x + y")
    x0 = st.number_input("x0:", value=0.0)
    y0 = st.number_input("y0:", value=1.0)
    h = st.number_input("Paso h:", value=0.1)
    xn = st.number_input("Calcular hasta x =", value=1.0)

    if st.button("Calcular Taylor Orden 2"):
        x, y = sp.symbols("x y")
        f = sp.sympify(f_str)

        fx = sp.diff(f, x)
        fy = sp.diff(f, y)

        f_num = sp.lambdify((x, y), f, "numpy")
        fx_num = sp.lambdify((x, y), fx, "numpy")
        fy_num = sp.lambdify((x, y), fy, "numpy")

        xs = [x0]
        ys = [y0]

        while xs[-1] < xn:
            x_i = xs[-1]
            y_i = ys[-1]

            f0 = f_num(x_i, y_i)
            t2 = fx_num(x_i, y_i) + fy_num(x_i, y_i) * f0

            y_next = y_i + h*f0 + (h**2)/2 * t2
            xs.append(x_i + h)
            ys.append(y_next)

        st.success("Cálculo completado.")
        st.line_chart({"y(x)": ys})
        st.write("Tabla de valores:")
        st.dataframe({"x": xs, "y": ys})

def rk4_ui():
    st.subheader("Método de Runge-Kutta 4")

    f_str = st.text_input("Ingresa f(x,y) =", "x + y")
    x0 = st.number_input("x0:", value=0.0)
    y0 = st.number_input("y0:", value=1.0)
    h = st.number_input("Paso h:", value=0.1)
    xn = st.number_input("Calcular hasta x =", value=1.0)

    if st.button("Calcular RK4"):
        x, y = sp.symbols("x y")
        f = sp.sympify(f_str)
        f_num = sp.lambdify((x, y), f, "numpy")

        xs = [x0]
        ys = [y0]

        while xs[-1] < xn:
            xi = xs[-1]
            yi = ys[-1]

            k1 = f_num(xi, yi)
            k2 = f_num(xi + h/2, yi + h*k1/2)
            k3 = f_num(xi + h/2, yi + h*k2/2)
            k4 = f_num(xi + h, yi + h*k3)

            y_next = yi + h*(k1 + 2*k2 + 2*k3 + k4)/6

            xs.append(xi + h)
            ys.append(y_next)

        st.success("Cálculo completado.")
        st.line_chart({"y(x)": ys})
        st.write("Tabla de valores:")
        st.dataframe({"x": xs, "y": ys})

# ==========
# MENÚ PRINCIPAL
# ==========

def main():
    st.markdown("""
    <div style="background-color:#f2f2f2; padding:15px; border-radius:10px; text-align:center;">
        <h1 style="color:#2E86C1;">Calculadora de Métodos Numéricos</h1>
        <h3 style="color:#5D6D7E;">Proyecto de Modelado Computacional</h3>
    </div>
    <hr>
    """, unsafe_allow_html=True)
    # Sidebar para navegación
    st.sidebar.header("️ Menú de Métodos")
    
    categoria = st.sidebar.radio(
    "Selecciona la categoría:",
    [" Inicio", " Sistemas No Lineales", " Sistemas de Ecuaciones Lineales",
     " Álgebra Matricial", " Interpolación", " Integración",
     " Ecuaciones Diferenciales"]
)



    if categoria == " Inicio":
        st.header(" Bienvenido")
        
        st.markdown("""
        Esta aplicación web implementa diversos **métodos numéricos** estudiados en el curso de Modelado Computacional.
        
        ###  Contenido disponible:
        
        #### 1- **Sistemas No Lineales**
        -  Método de Bisección
        -  Método de la Secante
        -  Newton-Raphson (2 variables)
        -  Newton-Raphson (3 variables)
        -  Newton-Raphson Modificado (2 variables)
        -  Newton-Raphson Modificado (3 variables)
        -  Método de Punto Fijo (2 variables)
        -  Método de Punto Fijo (3 variables)
        
        #### 2- **Sistemas de Ecuaciones Lineales**
        
        **Métodos Directos:**
        -  Método de la Inversa
        -  Eliminación de Gauss
        -  Gauss-Jordan
        
        **Métodos Iterativos:**
        -  Jacobi
        -  Gauss-Seidel
        
        #### 3- **Álgebra Matricial**
        -  Suma de matrices
        - ️ Multiplicación de matrices
        -  Determinante
        -  Inversa de matriz
        
        ---
        
        ###  ¿Cómo usar esta aplicación?
        
        1. Selecciona una categoría en el menú lateral
        2. Elige el método específico que quieres usar
        3. Ingresa los parámetros requeridos
        4. Presiona el botón "Calcular"
        5. Visualiza los resultados, gráficas y tablas
        6. Descarga los datos en formato CSV si lo necesitas
        
        ---
        
        ###  Notas importantes:
        
        - Las funciones se ingresan usando notación Python: `**` para potencias, `sin(x)`, `cos(x)`, `exp(x)`, `log(x)`, etc.
        - Los métodos iterativos muestran el historial completo de iteraciones
        - Todas las gráficas son interactivas y puedes descargarlas
        - Los resultados se muestran con alta precisión (8 decimales)
        
        ---
        
        ###  Ejemplos:
        """)
        
        # Ejemplos rápidos
        with st.expander(" Ejemplos de funciones que puedes usar"):
            st.code("""
# Polinomiales
x**3 - x - 2
x**4 - x - 10
x**2 - 4

# Exponenciales
exp(x) - 3*x
2**x - x - 3

# Trigonométricas
sin(x) - x/2
cos(x) - x
tan(x) - x

# Logarítmicas
log(x) - 1/x
x*log(x) - 1

# Mixtas
exp(x) - 3*x**2 + 2*sin(x)
x**3 - cos(x) - 1
log(x+1) + x**2 - 3
            """, language="python")
    
    elif categoria == " Sistemas No Lineales":
        st.markdown("<h2 style='text-align:center;'>Sistemas No Lineales</h2>", unsafe_allow_html=True)
        st.markdown("---")

        metodo_nl = st.selectbox(
            "Selecciona un método:",
            ["Bisección", "Secante", "Newton-Raphson (2V)", "Newton-Raphson (3V)",
            "Newton Modificado (2V)", "Newton Modificado (3V)",
            "Punto Fijo (2V)", "Punto Fijo (3V)"]
        )
        
        if metodo_nl == "Bisección":
            metodo_biseccion_ui()
        elif metodo_nl == "Secante":
            metodo_secante_ui()
        elif metodo_nl == "Newton-Raphson (2V)":
            newton_raphson_2v_ui()
        elif metodo_nl == "Newton-Raphson (3V)":
            newton_raphson_3v_ui()
        elif metodo_nl == "Newton Modificado (2V)":
            newton_modificado_2v_ui()
        elif metodo_nl == "Newton Modificado (3V)":
            newton_modificado_3v_ui()
        elif metodo_nl == "Punto Fijo (2V)":
            punto_fijo_2v_ui()
        elif metodo_nl == "Punto Fijo (3V)":
            punto_fijo_3v_ui()
    
    elif categoria == " Sistemas de Ecuaciones Lineales":
        sistemas_lineales_ui()
    
    elif categoria == " Álgebra Matricial":
        algebra_matricial_ui()
    
    elif categoria == " Interpolación":
        st.markdown("<h2 style='text-align:center;'>Unidad 2</h2>", unsafe_allow_html=True)
        st.markdown("---")

        metodo_u2 = st.selectbox(
            "Selecciona un método:",
            ["Polinomio de Lagrange", 
            "Newton por Diferencias Divididas",
            "Ajuste por Mínimos Cuadrados"]
        )

        if metodo_u2 == "Polinomio de Lagrange":
            polinomio_lagrange_ui()

        elif metodo_u2 == "Newton por Diferencias Divididas":
            newton_diferencias_divididas_ui()

        elif metodo_u2 == "Ajuste por Mínimos Cuadrados":
            minimos_cuadrados_ui()

    elif categoria == " Integración":
        st.markdown("<h2 style='text-align:center;'>Unidad 3: Integración</h2>", unsafe_allow_html=True)
        st.markdown("---")

        metodo_int = st.selectbox(
        "Selecciona un método:",
        ["Método del Trapecio", "Simpson 1/3", "Simpson 3/8"]
)
        if metodo_int == "Método del Trapecio":
            integracion_trapecio_ui()
        elif metodo_int == "Simpson 1/3":
            simpson_13_ui()
        elif metodo_int == "Simpson 3/8":
            simpson_38_ui()

    elif categoria == " Ecuaciones Diferenciales":
        st.markdown("<h2 style='text-align:center;'>Unidad 4: Ecuaciones Diferenciales</h2>", unsafe_allow_html=True)
        st.markdown("---")

        metodo_ed = st.selectbox(
            "Selecciona un método:",
            ["Método de Euler", "Método de Taylor (Orden 2)", "Runge-Kutta 4"]
        )

        if metodo_ed == "Método de Euler":
            euler_ui()
        elif metodo_ed == "Método de Taylor (Orden 2)":
            taylor_ui()
        elif metodo_ed == "Runge-Kutta 4":
            rk4_ui()


    # Footer
    st.sidebar.markdown("---")
    st.sidebar.markdown("###  Información")
    st.sidebar.info("""
    **Proyecto:** Métodos Numéricos
    
    **Curso:** Modelado Computacional
    
    **INTEGRANTES:**
    - Jose Antonio Vilcanqui
    - Alexander Chicalla Garcia
    - Dante Alvarez Tapia
    - Jhonel Apaza Pacompia
    - Brayhan Quispe Cama
    """)
    
    ##st.sidebar.success(" Aplicación lista para usar")


# Ejecutar la aplicación
if __name__ == "__main__":
    main()

