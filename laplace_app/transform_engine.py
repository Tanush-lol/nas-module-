import re
import threading
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import sympy
from sympy import (
    S, Symbol, symbols, sympify, latex,
    laplace_transform, inverse_laplace_transform,
    fraction, solve, roots, expand,
    Heaviside, DiracDelta, Piecewise, Abs,
    sin, cos, tan, exp, log, sqrt, pi, E,
    sinh, cosh, tanh, asin, acos, atan, sign,
    oo,
)
from sympy.integrals.transforms import LaplaceTransform, InverseLaplaceTransform

t = Symbol('t', positive=True)
s = Symbol('s')

SAFE_NAMESPACE = {
    't': t, 's': s,
    'sin': sin, 'cos': cos, 'tan': tan,
    'exp': exp, 'log': log, 'ln': log,
    'sqrt': sqrt, 'pi': pi, 'e': E, 'E': E,
    'Heaviside': Heaviside, 'u': Heaviside,
    'DiracDelta': DiracDelta, 'delta': DiracDelta,
    'Piecewise': Piecewise,
    'abs': Abs, 'sign': sign,
    'sinh': sinh, 'cosh': cosh, 'tanh': tanh,
    'atan': atan, 'asin': asin, 'acos': acos,
    'oo': oo,
}


@dataclass
class TransformResult:
    success: bool
    original_expr: Optional[sympy.Expr] = None
    transformed_expr: Optional[sympy.Expr] = None
    latex_original: str = ""
    latex_transformed: str = ""
    error_message: str = ""
    poles: list = field(default_factory=list)
    zeros: list = field(default_factory=list)
    pole_multiplicities: dict = field(default_factory=dict)


def parse_expression(user_input: str, variable: str = 't') -> sympy.Expr:
    text = user_input.strip()
    if not text:
        raise ValueError("Empty expression.")

    # Replace ^ with ** for exponentiation
    text = text.replace('^', '**')

    try:
        expr = sympify(text, locals=SAFE_NAMESPACE)
    except Exception as e:
        raise ValueError(
            f"Could not parse expression: {e}\n"
            "Use * for multiplication, ** or ^ for powers."
        )

    allowed = {Symbol('t', positive=True), s} if variable == 't' else {s, Symbol('t', positive=True)}
    free = expr.free_symbols
    expected = {t} if variable == 't' else {s}

    extra = free - {t, s}
    if extra:
        raise ValueError(
            f"Unknown symbol(s): {', '.join(str(x) for x in extra)}. "
            f"Use '{variable}' as the variable."
        )

    return expr


def forward_laplace(f_t: sympy.Expr) -> TransformResult:
    try:
        result = laplace_transform(f_t, t, s, noconds=True)
    except Exception as e:
        return TransformResult(
            success=False,
            original_expr=f_t,
            latex_original=latex(f_t),
            error_message=f"Transform failed: {e}",
        )

    if isinstance(result, LaplaceTransform) or result.has(LaplaceTransform):
        return TransformResult(
            success=False,
            original_expr=f_t,
            latex_original=latex(f_t),
            error_message="SymPy cannot compute this transform analytically. Try simplifying.",
        )

    poles, zeros, mults = _extract_poles_zeros(result)

    return TransformResult(
        success=True,
        original_expr=f_t,
        transformed_expr=result,
        latex_original=latex(f_t),
        latex_transformed=latex(result),
        poles=poles,
        zeros=zeros,
        pole_multiplicities=mults,
    )


def inverse_laplace(F_s: sympy.Expr) -> TransformResult:
    poles, zeros, mults = _extract_poles_zeros(F_s)

    try:
        result = inverse_laplace_transform(F_s, s, t)
    except Exception as e:
        return TransformResult(
            success=False,
            original_expr=F_s,
            latex_original=latex(F_s),
            error_message=f"Inverse transform failed: {e}",
            poles=poles,
            zeros=zeros,
            pole_multiplicities=mults,
        )

    if isinstance(result, InverseLaplaceTransform) or result.has(InverseLaplaceTransform):
        return TransformResult(
            success=False,
            original_expr=F_s,
            latex_original=latex(F_s),
            error_message="SymPy cannot compute this inverse transform analytically.",
            poles=poles,
            zeros=zeros,
            pole_multiplicities=mults,
        )

    return TransformResult(
        success=True,
        original_expr=F_s,
        transformed_expr=result,
        latex_original=latex(F_s),
        latex_transformed=latex(result),
        poles=poles,
        zeros=zeros,
        pole_multiplicities=mults,
    )


def _extract_poles_zeros(F_s_expr):
    poles_list = []
    zeros_list = []
    mults = {}
    try:
        numer, denom = fraction(F_s_expr)
        denom_expanded = expand(denom)
        numer_expanded = expand(numer)

        if denom_expanded.has(s):
            pole_dict = roots(denom_expanded, s)
            for pole, mult in pole_dict.items():
                try:
                    val = complex(pole)
                    poles_list.append(val)
                    mults[val] = int(mult)
                except (TypeError, ValueError):
                    pass

        if numer_expanded.has(s):
            zero_solutions = solve(numer_expanded, s)
            for z in zero_solutions:
                try:
                    zeros_list.append(complex(z))
                except (TypeError, ValueError):
                    pass
    except Exception:
        pass

    return poles_list, zeros_list, mults


def evaluate_time_domain(expr, t_start=0, t_end=10, num_points=1000):
    has_delta = expr.has(DiracDelta)

    delta_info = []
    plot_expr = expr
    if has_delta:
        plot_expr, delta_info = _separate_dirac(expr)

    def _heaviside(*args):
        if len(args) == 1:
            return np.heaviside(args[0], 0.5)
        return np.heaviside(args[0], args[1])

    custom_modules = [
        {'Heaviside': _heaviside},
        'numpy',
    ]

    try:
        f_num = sympy.lambdify(t, plot_expr, modules=custom_modules)
    except Exception:
        f_num = sympy.lambdify(t, plot_expr, modules='numpy')

    t_vals = np.linspace(max(t_start, 1e-9), t_end, num_points)

    try:
        y_vals = np.array(f_num(t_vals), dtype=float)
    except Exception:
        y_vals = np.array([float(plot_expr.subs('t', tv)) for tv in t_vals])

    # Clean up infinities and NaN
    y_vals = np.where(np.isfinite(y_vals), y_vals, np.nan)

    return t_vals, y_vals, delta_info


def _separate_dirac(expr):
    delta_info = []
    terms = sympy.Add.make_args(expr)
    non_delta_terms = []

    for term in terms:
        if term.has(DiracDelta):
            # Extract coefficient and location
            coeff = S.One
            loc = S.Zero
            atoms = term.atoms(DiracDelta)
            for d in atoms:
                arg = d.args[0]
                # DiracDelta(t - a) -> location = a
                loc_solutions = solve(arg, t)
                if loc_solutions:
                    loc = loc_solutions[0]
                coeff = term / d
            try:
                delta_info.append((float(loc), float(coeff.subs(t, loc))))
            except (TypeError, ValueError):
                delta_info.append((0.0, 1.0))
        else:
            non_delta_terms.append(term)

    remainder = sympy.Add(*non_delta_terms) if non_delta_terms else S.Zero
    return remainder, delta_info


def evaluate_frequency_response(F_s_expr, omega_start=0.01, omega_end=100, num_points=500):
    try:
        F_num = sympy.lambdify(s, F_s_expr, modules='numpy')
    except Exception:
        F_num = sympy.lambdify(s, F_s_expr, modules='sympy')

    omega = np.logspace(np.log10(omega_start), np.log10(omega_end), num_points)
    s_vals = 1j * omega

    try:
        response = np.array(F_num(s_vals), dtype=complex)
    except Exception:
        response = np.array([complex(F_s_expr.subs(s, sv)) for sv in s_vals])

    magnitude = np.abs(response)
    magnitude = np.where(np.isfinite(magnitude), magnitude, np.nan)

    # Clip extreme values
    valid = magnitude[np.isfinite(magnitude)]
    if len(valid) > 0:
        median_val = np.nanmedian(valid)
        if median_val > 0:
            magnitude = np.clip(magnitude, 0, 1000 * median_val)

    return omega, magnitude


def auto_time_range(expr):
    t_end = 10.0

    # Look for exponential decay constants
    for atom in sympy.preorder_traversal(expr):
        if isinstance(atom, exp):
            arg = atom.args[0]
            coeffs = arg.as_coefficients_dict()
            if t in coeffs:
                coeff = float(coeffs[t])
                if coeff < 0:
                    tau = -1.0 / coeff
                    t_end = max(t_end, 5 * tau)

    # Look for Heaviside shifts
    for atom in sympy.preorder_traversal(expr):
        if isinstance(atom, Heaviside):
            arg = atom.args[0]
            shifts = solve(arg, t)
            for sh in shifts:
                try:
                    t_end = max(t_end, float(sh) + 5)
                except (TypeError, ValueError):
                    pass

    return 0, min(t_end, 50)


def sanitize_latex(latex_str: str) -> str:
    # Replace \operatorname{Heaviside} with \theta (step function)
    latex_str = re.sub(r'\\operatorname\{Heaviside\}', r'\\theta', latex_str)
    # Replace other \operatorname{X} with just X
    latex_str = re.sub(r'\\operatorname\{(\w+)\}', r'\\mathrm{\1}', latex_str)
    # Remove \displaystyle (not supported by mathtext)
    latex_str = latex_str.replace(r'\displaystyle', '')
    # Replace \left. and \right. (bare delimiters) which can cause issues
    latex_str = latex_str.replace(r'\left.', '')
    latex_str = latex_str.replace(r'\right.', '')
    return latex_str.strip()


def compute_with_timeout(func, args, timeout=15):
    result = [None]
    exception = [None]

    def target():
        try:
            result[0] = func(*args)
        except Exception as e:
            exception[0] = e

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(timeout=timeout)

    if thread.is_alive():
        raise TimeoutError("Computation timed out. Try a simpler expression.")
    if exception[0]:
        raise exception[0]
    return result[0]
