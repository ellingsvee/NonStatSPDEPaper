suppressPackageStartupMessages({
  library(Matrix)
  library(rSPDE)
})

parse_args <- function() {
  args <- commandArgs(trailingOnly = TRUE)
  out <- list()
  i <- 1
  while (i <= length(args)) {
    key <- sub("^--", "", args[[i]])
    if (i == length(args) || grepl("^--", args[[i + 1]])) {
      out[[key]] <- TRUE
      i <- i + 1
    } else {
      out[[key]] <- args[[i + 1]]
      i <- i + 2
    }
  }
  out
}

central_grad <- function(fn, theta, eps = 1e-5) {
  grad <- numeric(length(theta))
  for (i in seq_along(theta)) {
    step <- rep(0, length(theta))
    step[[i]] <- eps
    grad[[i]] <- (fn(theta + step) - fn(theta - step)) / (2 * eps)
  }
  grad
}

time_call <- function(thunk, iters) {
  thunk()
  t0 <- proc.time()[["elapsed"]]
  value <- NULL
  for (i in seq_len(iters)) {
    value <- thunk()
  }
  elapsed <- proc.time()[["elapsed"]] - t0
  list(ms = 1000 * elapsed / iters, value = value)
}

append_rows <- function(path, rows) {
  write_header <- !file.exists(path)
  utils::write.table(
    rows,
    file = path,
    sep = ",",
    row.names = FALSE,
    col.names = write_header,
    append = !write_header
  )
}

args <- parse_args()
input_dir <- args[["input-dir"]]
csv_path <- args[["csv"]]
n_params_values <- as.integer(strsplit(args[["params"]], ",", fixed = TRUE)[[1]])
m <- as.integer(args[["m"]])
nu <- as.numeric(args[["nu"]])
sigmae <- as.numeric(args[["sigmae"]])
iters <- as.integer(args[["iters"]])

C <- Matrix::readMM(file.path(input_dir, "C.mtx"))
G <- Matrix::readMM(file.path(input_dir, "G.mtx"))
A <- Matrix::readMM(file.path(input_dir, "A.mtx"))
Y <- as.matrix(utils::read.csv(file.path(input_dir, "Y.csv"), header = FALSE))
if (ncol(Y) == 1 && nrow(Y) == 1) {
  Y <- matrix(as.numeric(Y), ncol = 1)
}
n_vertices <- nrow(C)
n_obs <- nrow(Y)

rows <- list()
for (n_params in n_params_values) {
  B_range <- as.matrix(utils::read.csv(
    file.path(input_dir, sprintf("B_range_%d.csv", n_params)),
    header = FALSE
  ))
  B_sigma <- as.matrix(utils::read.csv(
    file.path(input_dir, sprintf("B_sigma_%d.csv", n_params)),
    header = FALSE
  ))
  theta <- rep(0, n_params)

  make_op <- function(theta_value) {
    spde.matern.operators(
      theta = theta_value,
      C = C,
      G = G,
      d = 2,
      nu = nu,
      B.sigma = B_sigma,
      B.range = B_range,
      parameterization = "matern",
      m = m,
      type = "operator"
    )
  }
  fn <- function(theta_value) {
    -rSPDE.loglike(make_op(theta_value), Y, A, sigma.e = sigmae)
  }

  t0 <- proc.time()[["elapsed"]]
  val <- fn(theta)
  grad <- central_grad(fn, theta)
  warmup_iteration_ms <- 1000 * (proc.time()[["elapsed"]] - t0)

  eval_t <- time_call(function() fn(theta), iters)
  grad_t <- time_call(function() central_grad(fn, theta), iters)

  rows[[length(rows) + 1]] <- data.frame(
    framework = "rSPDE",
    device_kind = "CPU",
    n_params = n_params,
    mesh_n = "",
    n_vertices = n_vertices,
    n_obs = n_obs,
    rational_order = m,
    iteration_ms = eval_t$ms + grad_t$ms,
    eval_ms = eval_t$ms,
    grad_ms = grad_t$ms,
    warmup_iteration_ms = warmup_iteration_ms,
    n_iters = iters,
    notes = "central finite differences; eval_ms + grad_ms"
  )
}

append_rows(csv_path, do.call(rbind, rows))
