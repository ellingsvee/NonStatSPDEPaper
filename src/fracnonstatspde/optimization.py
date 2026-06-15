from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, replace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import Array
from jax.flatten_util import ravel_pytree
from scipy import optimize
from sparsejax import SparseMatrix

from tqdm.auto import tqdm

from fracnonstatspde.inference import log_likelihood
from fracnonstatspde.matrices import FemBase, RationalCoeffs
from fracnonstatspde.mesh import Mesh
from fracnonstatspde.parameters import Parameters


@dataclass
class FitResult:
    iterations: int
    final_loss: float
    converged: bool
    grad_norm: float
    params: Parameters

    def __repr__(self) -> str:
        return (
            f"FitResult(iterations={self.iterations}, "
            f"final_loss={self.final_loss:.4f}, "
            f"converged={self.converged}, "
            f"grad_norm={self.grad_norm:.2e})"
        )


@dataclass
class FitStage:
    name: str
    params: Parameters | None = None
    rational: RationalCoeffs | None = None
    fixed_nu: bool = False
    adam_iter: int = 100
    lbfgs_iter: int = 100
    lr: float = 0.05
    run_adam: bool = True
    run_lbfgs: bool = True


@dataclass
class StagedFitResult:
    stages: list[tuple[str, FitResult]]

    @property
    def params(self) -> Parameters:
        return self.stages[-1][1].params

    @property
    def final_loss(self) -> float:
        return self.stages[-1][1].final_loss

    @property
    def converged(self) -> bool:
        return self.stages[-1][1].converged


class LoopState(NamedTuple):
    it: int
    params: Parameters
    opt_state: optax.OptState
    prev_loss: Array
    last_grad_norm: Array
    ftol_count: Array
    converged: bool


def _grad_norm(grad: Parameters) -> Array:
    leaves = jax.tree_util.tree_leaves(grad)
    if not leaves:
        return jnp.array(0.0)
    total = sum(jnp.sum(g**2) for g in leaves)
    return jnp.sqrt(total)


def _mask_grad(grad: Parameters, fix_nu: bool) -> Parameters:
    if fix_nu:
        return replace(grad, lognu=jnp.zeros_like(grad.lognu))
    return grad


def _loss_and_grad(
    params: Parameters,
    value_and_grad,
    *,
    fixed_nu: bool,
) -> tuple[Array, Parameters, Array]:
    loss, grad = value_and_grad(params)
    grad = _mask_grad(grad, fix_nu=fixed_nu)
    return loss, grad, _grad_norm(grad)


def _flat_freeze_mask(p: Parameters, *, fixed_nu: bool) -> np.ndarray:
    ones = jax.tree_util.tree_map(lambda x: jnp.ones_like(x), p)
    if fixed_nu:
        ones = replace(ones, lognu=jnp.zeros_like(ones.lognu))
    flat, _ = ravel_pytree(ones)
    return np.asarray(flat, dtype=np.float64)


def _copy_prefix(target: Array, source: Array) -> Array:
    n = min(int(target.size), int(source.size))
    if n == 0:
        return target
    return target.at[:n].set(source[:n])


def warm_start_params(target: Parameters, source: Parameters) -> Parameters:
    return replace(
        target,
        lognu=source.lognu,
        logsigmae=source.logsigmae,
        theta_logkappa=_copy_prefix(target.theta_logkappa, source.theta_logkappa),
        theta_logsigma=_copy_prefix(target.theta_logsigma, source.theta_logsigma),
        theta_vx=_copy_prefix(target.theta_vx, source.theta_vx),
        theta_vy=_copy_prefix(target.theta_vy, source.theta_vy),
    )


def fit(
    p: Parameters,
    Y: Array,
    A: SparseMatrix,
    mesh: Mesh,
    fem: FemBase,
    rational: RationalCoeffs | None = None,
    *,
    X: SparseMatrix | None = None,
    fixed_nu: bool = False,
    lr: float = 0.1,
    max_iter: int = 100,
    ftol_rel: float = 1e-4,
    ftol_patience: int = 5,
    min_iter: int = 10,
    gtol: float = 1e-4,
    grad_clip_norm: float | None = 10.0,
    log_every: int = 10,
    trace_dir: str | None = None,
    create_perfetto_link: bool = False,
    profile_steps: int | None = None,
    form: str | None = None,
) -> FitResult:
    transforms: list[optax.GradientTransformation] = []
    if grad_clip_norm is not None:
        transforms.append(optax.clip_by_global_norm(grad_clip_norm))
    transforms.append(optax.adam(lr))
    optimizer = optax.chain(*transforms)

    fit_form = form or "marginal"

    def loss_fn(params: Parameters) -> Array:
        return -log_likelihood(Y, A, params, mesh, fem, rational, X=X, form=fit_form)

    value_and_grad = jax.value_and_grad(loss_fn)

    @jax.jit
    def step_fn(state: LoopState) -> LoopState:
        loss, grad, gnorm = _loss_and_grad(
            state.params, value_and_grad, fixed_nu=fixed_nu
        )

        # Handle non-finite loss/grads by zeroing out the update
        is_valid = jnp.isfinite(loss) & jnp.isfinite(gnorm)
        clean_grad = jax.tree_util.tree_map(
            lambda g: jnp.where(is_valid, g, jnp.zeros_like(g)), grad
        )

        updates, new_opt_state = optimizer.update(
            clean_grad, state.opt_state, state.params
        )
        new_params = optax.apply_updates(state.params, updates)

        # Convergence Checks
        # 1. Gradient Norm
        g_converged = gnorm < gtol

        # 2. Relative Loss Change
        denom = jnp.maximum(jnp.abs(loss), 1e-12)
        rel_loss_change = jnp.abs(loss - state.prev_loss) / denom
        l_stalled = rel_loss_change < ftol_rel
        ftol_count = jnp.where(l_stalled & is_valid, state.ftol_count + 1, 0)
        l_converged = ftol_count >= ftol_patience

        enough_iters = state.it + 1 >= min_iter
        currently_converged = (g_converged | l_converged) & is_valid & enough_iters

        return LoopState(
            it=state.it + 1,
            params=new_params,
            opt_state=new_opt_state,
            prev_loss=jnp.where(is_valid, loss, state.prev_loss),
            last_grad_norm=jnp.where(is_valid, gnorm, state.last_grad_norm),
            ftol_count=ftol_count,
            converged=currently_converged,
        )

    # Initial State
    state = LoopState(
        it=0,
        params=p,
        opt_state=optimizer.init(p),
        prev_loss=jnp.array(float("inf")),
        last_grad_norm=jnp.array(float("inf")),
        ftol_count=jnp.array(0),
        converged=False,
    )

    # Warm up JIT compilation BEFORE starting the profiler trace
    if trace_dir is not None:
        state = step_fn(state)
        jax.block_until_ready(state)

    profiler_context = (
        jax.profiler.trace(trace_dir, create_perfetto_link=create_perfetto_link)
        if trace_dir is not None
        else nullcontext()
    )

    # When profiling, optionally limit the number of profiled steps to keep
    # traces small and analysis fast.
    end_iter = max_iter
    if trace_dir is not None and profile_steps is not None:
        end_iter = min(max_iter, int(state.it) + profile_steps)

    with profiler_context:
        with tqdm(range(state.it, end_iter), desc="Fitting SPDE") as pbar:
            for _ in pbar:
                with jax.profiler.TraceAnnotation("fit_step"):
                    state = step_fn(state)

                pbar.set_postfix(
                    {
                        "loss": f"{float(state.prev_loss):.4f}",
                        "gnorm": f"{float(state.last_grad_norm):.2e}",
                    },
                    refresh=(state.it % log_every == 0) or bool(state.converged),
                )

                if state.converged:
                    break

        jax.block_until_ready(state)

    final_loss = float(state.prev_loss)
    final_gnorm = float(state.last_grad_norm)
    final_converged = bool(state.converged) or final_gnorm < gtol

    return FitResult(
        iterations=int(state.it),
        final_loss=final_loss,
        converged=final_converged,
        grad_norm=final_gnorm,
        params=state.params,
    )


def fit_lbfgs(
    p: Parameters,
    Y: Array,
    A: SparseMatrix,
    mesh: Mesh,
    fem: FemBase,
    rational: RationalCoeffs | None = None,
    *,
    X: SparseMatrix | None = None,
    fixed_nu: bool = False,
    max_iter: int = 100,
    ftol: float = 1e-9,
    gtol: float = 1e-5,
    max_line_search: int = 20,
    log_progress: bool = False,
    form: str | None = None,
) -> FitResult:
    flat0, unravel = ravel_pytree(p)
    flat0_np = np.asarray(flat0, dtype=np.float64)
    freeze_mask = _flat_freeze_mask(p, fixed_nu=fixed_nu)

    fit_form = form or "marginal"

    def loss_from_flat(flat_params: Array) -> Array:
        params = unravel(flat_params)
        return -log_likelihood(Y, A, params, mesh, fem, rational, X=X, form=fit_form)

    value_and_grad = jax.jit(jax.value_and_grad(loss_from_flat))
    initial_loss, initial_grad = value_and_grad(flat0)
    initial_loss, initial_grad = jax.block_until_ready((initial_loss, initial_grad))
    initial_grad_np = np.asarray(initial_grad, dtype=np.float64) * freeze_mask
    if not np.isfinite(float(initial_loss)) or not np.all(np.isfinite(initial_grad_np)):
        return FitResult(
            iterations=0,
            final_loss=float("inf"),
            converged=False,
            grad_norm=float("inf"),
            params=p,
        )

    last_good = {
        "x": flat0_np.copy(),
        "loss": float(initial_loss),
        "grad": initial_grad_np.copy(),
    }

    def scipy_value_and_grad(x_np: np.ndarray) -> tuple[float, np.ndarray]:
        x = jnp.asarray(x_np, dtype=flat0.dtype)
        try:
            loss, grad = value_and_grad(x)
            loss, grad = jax.block_until_ready((loss, grad))
            loss_f = float(loss)
            grad_np = np.asarray(grad, dtype=np.float64) * freeze_mask
        except Exception:
            delta = (x_np - last_good["x"]) * freeze_mask
            return last_good["loss"] + 0.5 * float(delta @ delta), delta

        if not np.isfinite(loss_f) or not np.all(np.isfinite(grad_np)):
            delta = (x_np - last_good["x"]) * freeze_mask
            return last_good["loss"] + 0.5 * float(delta @ delta), delta

        last_good["x"] = x_np.copy()
        last_good["loss"] = loss_f
        last_good["grad"] = grad_np.copy()
        return loss_f, grad_np

    callback = None
    if log_progress:
        iteration = {"i": 0}

        def callback(xk):
            iteration["i"] += 1
            loss, grad = scipy_value_and_grad(xk)
            print(
                f"L-BFGS iter={iteration['i']} loss={loss:.6g} "
                f"gnorm={np.linalg.norm(grad):.3e}"
            )

    result = optimize.minimize(
        fun=scipy_value_and_grad,
        x0=flat0_np,
        jac=True,
        method="L-BFGS-B",
        callback=callback,
        options={
            "maxiter": int(max_iter),
            "ftol": float(ftol),
            "gtol": float(gtol),
            "maxls": int(max_line_search),
        },
    )

    candidate_loss, candidate_grad = scipy_value_and_grad(
        np.asarray(result.x, dtype=np.float64)
    )
    if np.isfinite(candidate_loss) and np.all(np.isfinite(candidate_grad)):
        final_x = np.asarray(result.x, dtype=np.float64)
        final_loss = float(candidate_loss)
        final_grad = candidate_grad
    else:
        final_x = last_good["x"]
        final_loss = float(last_good["loss"])
        final_grad = last_good["grad"]

    final_params = unravel(jnp.asarray(final_x, dtype=flat0.dtype))
    if fixed_nu:
        final_params = replace(final_params, lognu=p.lognu)
    final_grad_norm = float(np.linalg.norm(final_grad))
    converged = bool(
        result.success and np.isfinite(final_loss) and final_grad_norm <= gtol
    )

    return FitResult(
        iterations=int(result.nit),
        final_loss=float(final_loss),
        converged=converged,
        grad_norm=final_grad_norm,
        params=final_params,
    )


def fit_adam_lbfgs(
    p: Parameters,
    Y: Array,
    A: SparseMatrix,
    mesh: Mesh,
    fem: FemBase,
    rational: RationalCoeffs | None = None,
    *,
    X: SparseMatrix | None = None,
    fixed_nu: bool = False,
    adam_iter: int = 100,
    lbfgs_iter: int = 100,
    lr: float = 0.05,
    ftol_rel: float = 1e-4,
    gtol: float = 1e-5,
    log_every: int = 10,
    form: str | None = None,
) -> FitResult:
    adam_result = fit(
        p,
        Y,
        A,
        mesh,
        fem,
        rational,
        X=X,
        fixed_nu=fixed_nu,
        lr=lr,
        max_iter=adam_iter,
        ftol_rel=ftol_rel,
        gtol=gtol,
        log_every=log_every,
        form=form,
    )
    if lbfgs_iter <= 0:
        return adam_result
    lbfgs_result = fit_lbfgs(
        adam_result.params,
        Y,
        A,
        mesh,
        fem,
        rational,
        X=X,
        fixed_nu=fixed_nu,
        max_iter=lbfgs_iter,
        gtol=gtol,
        form=form,
    )
    return FitResult(
        iterations=adam_result.iterations + lbfgs_result.iterations,
        final_loss=lbfgs_result.final_loss,
        converged=lbfgs_result.converged,
        grad_norm=lbfgs_result.grad_norm,
        params=lbfgs_result.params,
    )


def fit_staged(
    stages: list[FitStage],
    Y: Array,
    A: SparseMatrix,
    mesh: Mesh,
    fem: FemBase,
    rational: RationalCoeffs | None = None,
    *,
    X: SparseMatrix | None = None,
    ftol_rel: float = 1e-4,
    gtol: float = 1e-5,
    log_every: int = 10,
) -> StagedFitResult:
    if not stages:
        raise ValueError("fit_staged requires at least one stage.")

    results: list[tuple[str, FitResult]] = []
    current_params: Parameters | None = None

    for stage in stages:
        if stage.params is None:
            if current_params is None:
                raise ValueError("The first fit stage must provide params.")
            stage_params = current_params
        elif current_params is None:
            stage_params = stage.params
        else:
            stage_params = warm_start_params(stage.params, current_params)

        stage_rational = stage.rational if stage.rational is not None else rational

        if stage.run_adam:
            result = fit(
                stage_params,
                Y,
                A,
                mesh,
                fem,
                stage_rational,
                X=X,
                fixed_nu=stage.fixed_nu,
                lr=stage.lr,
                max_iter=stage.adam_iter,
                ftol_rel=ftol_rel,
                gtol=gtol,
                log_every=log_every,
            )
            stage_params = result.params
        else:
            result = FitResult(
                iterations=0,
                final_loss=float(
                    -log_likelihood(Y, A, stage_params, mesh, fem, stage_rational, X=X)
                ),
                converged=False,
                grad_norm=float("nan"),
                params=stage_params,
            )

        if stage.run_lbfgs:
            result = fit_lbfgs(
                stage_params,
                Y,
                A,
                mesh,
                fem,
                stage_rational,
                X=X,
                fixed_nu=stage.fixed_nu,
                max_iter=stage.lbfgs_iter,
                gtol=gtol,
            )

        current_params = result.params
        results.append((stage.name, result))

    return StagedFitResult(stages=results)
