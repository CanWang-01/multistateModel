# Objective: Simulate 5-state health data with informative visit intensities
# AND asymmetric misclassification (true 3 may be observed as 1; true 4 may be
# observed as 2). Estimate parameters using Bayesian MCMC (Stan).

# Preparation ----
rm(list = ls())

library(cmdstanr)
library(expm)
library(magrittr)
library(parallel)
library(posterior)
library(stringr)
library(tidyverse)



# Environment ----环境配置重新自己弄
print(getwd())
env <- ifelse(str_detect(getwd(), '/home/users/nus'), 1,
              ifelse(str_detect(getwd(), 'aic|AMR'), 2, 3))
cat('Environment: ', env, '\n')
ifelse(
  env == 1,
  setwd('multistateModel/informativeObs'),
  ifelse(env == 2, setwd('/home/lowell_aic/cuhk_aic_collaboration'),
         setwd('D:/NUS Dropbox/Xiangyuan Huang/github/multistateModel/informativeObs')))
cat("WD =", getwd(), "\n")

nCores <- detectCores()

# install_cmdstan(
#   dir = "cmdstan", 
#   version = "2.37.0",
#   cores = nCores
# )


#这里 Q_base 是 disease process。
#lambda_base 是 observation process。
#e3 和 e4 是 misclassification process。
#这三个过程合在一起，就是当前模型的核心。
# Functions ----
simulate_subject_cov <- function(
    Q_base,            # base transition intensity基础状态转移强度矩阵
    lambda_base,       # state-specific observation intensity各状态下的基础观察强度/visit intensity
    age,               # age of the subject
    sex,               # sex of the subject
    beta_age_12,       # effect of age on 1->2 transition||age 对 1 -> 2 转移强度的影响
    beta_sex_l3,       # effect of sex on observation intensity in state 3||sex 对 state 3 观察强度的影响
    e3,                # P(observe 1 | true 3)真实 state 3 被观察成 state 1 的概率
    e4,                # P(observe 2 | true 4)真实 state 4 被观察成 state 2 的概率
    max_follow = 3650  #最大随访时间，默认 3650 天，大约 10 年
) {
  # Misclassification: only true 3 -> obs 1 and true 4 -> obs 2.只有2种情况会出现误读
  # True 1, 2 and death (5) always observed correctly.
  observe <- function(s) {
    if (s == 3 && runif(1) < e3) return(1)
    if (s == 4 && runif(1) < e4) return(2)
    return(s)
  }

  current  <- sample(1:4, 1)
  last_obs <- observe(current)        # observed state at t=0
  t <- 0
  last_t <- 0
  records <- list()

  repeat {
    # Subject-specific Q
    Q <- Q_base
    Q[1, 2] <- Q_base[1, 2] * exp(beta_age_12 * age)
    Q[1, 1] <- -sum(Q[1, -1])

    # Subject-specific lambda
    lambda    <- lambda_base
    lambda[3] <- lambda_base[3] * exp(beta_sex_l3 * sex)

    q_out <- -Q[current, current]
    total <- q_out + lambda[current]

    if (total <= 0 || current == 5 || t >= max_follow) break

    dt     <- rexp(1, total)
    t_next <- t + dt

    # Right censoring
    if (t_next >= max_follow) {
      records[[length(records) + 1]] <-
        list(dt = max_follow - last_t, s0 = last_obs, s1 = last_obs,
             event_type = 3)
      break
    }

    if (runif(1) < lambda[current] / total) {
      # Visit -- record OBSERVED state, possibly misclassified
      obs <- observe(current)
      records[[length(records) + 1]] <-
        list(dt = t_next - last_t, s0 = last_obs, s1 = obs, event_type = 1)
      last_obs <- obs
      last_t   <- t_next
      t        <- t_next
    } else {
      # Hidden transition
      p          <- Q[current, ]
      p[current] <- 0
      p          <- p / sum(p)
      new        <- sample(1:5, 1, prob = p)
      t          <- t_next

      if (new == 5) {
        # Death observed perfectly
        records[[length(records) + 1]] <-
          list(dt = t - last_t, s0 = last_obs, s1 = 5, event_type = 2)
        break
      } else {
        current <- new
      }
    }
  }

  if (length(records) == 0)
    records[[1]] <- list(dt = max_follow, s0 = last_obs, s1 = last_obs,
                         event_type = 3)

  return(records)
}



# Data simulation ----
#### Data parameters ####
N <- 50000
print(paste0('N = ', N))

age <- scale(rnorm(N, 70, 10))
sex <- rbinom(N, 1, 0.45)

Q_base <- matrix(0, 5, 5)
Q_base[1, 2] <- exp(-6.0); Q_base[1, 3] <- exp(-6.5); Q_base[1, 5] <- exp(-8.5)
Q_base[2, 1] <- exp(-5.5); Q_base[2, 4] <- exp(-6.0); Q_base[2, 5] <- exp(-8.0)
Q_base[3, 1] <- exp(-7.0); Q_base[3, 4] <- exp(-5.0); Q_base[3, 5] <- exp(-4.0)
Q_base[4, 2] <- exp(-6.5); Q_base[4, 3] <- exp(-7.0); Q_base[4, 5] <- exp(-7.5)
diag(Q_base) <- -rowSums(Q_base)

lambda_base <- c(exp(-8.5), exp(-5), exp(-5), exp(-5), 0)

beta_age_12 <- 0.50
beta_sex_l3 <- 0.60

# misclassification probabilities
e3_true <- 0.10   # P(observe 1 | true 3)
e4_true <- 0.10   # P(observe 2 | true 4)



#### Data generation ####
t0 <- Sys.time()
df <- mclapply(1:N, function(i) {
  recs <- simulate_subject_cov(
    Q_base, lambda_base, age[i], sex[i],
    beta_age_12, beta_sex_l3, e3_true, e4_true)
  do.call(rbind, lapply(
    recs,
    function(r) data.frame(dt = r$dt, s0 = r$s0, s1 = r$s1,
                           event_type = r$event_type,
                           age = age[i], sex = sex[i],
                           subject_id = i)))
}, mc.cores = nCores - 2)
df <- do.call(rbind, df)

dim(df)
head(df)

write.csv(df, 'simData.csv', row.names = FALSE)
# df <- read.csv('simData.csv')
t1 <- Sys.time()
message('Data generation time: ', round(t1 - t0, 2), units(difftime(t0, t1)))



# Formatting data into a list for CmdStan ----
# Subjects are already contiguous and in order in df.
subj_counts <- as.integer(table(df$subject_id))
subj_end    <- cumsum(subj_counts)
subj_start  <- c(1L, head(subj_end, -1) + 1L)

stan_data <- list(
  K          = nrow(df),
  N_subj     = length(subj_counts),
  subj_start = subj_start,
  subj_end   = as.integer(subj_end),
  s0         = df$s0,
  s1         = df$s1,
  event_type = df$event_type,
  dt         = df$dt,
  age        = df$age,
  sex        = df$sex
)



# Model loading ----
cmdstanPath <- 'cmdstan/cmdstan-2.37.0'
cmdstanr::set_cmdstan_path(cmdstanPath)
cmdstanr::cmdstan_path()
mod <- cmdstan_model("msmReduce.stan", cpp_options = list(stan_threads = TRUE))
Sys.setenv(STAN_NUM_THREADS = nCores - 2)



# Execute multistate model ----
t0 <- Sys.time()

# Initials preparation
init_fun <- function() {
  list(
    log_q      = rep(-8, 12),
    log_lambda = rep(-8, 4),
    bT_age     = rep(0,  12),   # neutral start (was -5; tail of N(0,1) prior)
    bO_sex     = rep(0,  4),    # length 4, matches param block
    e3         = 0.05,
    e4         = 0.05
  )
}

# MSM model execution
fit <- mod$sample(
  data              = stan_data,
  iter_warmup       = 500,
  iter_sampling     = 1000,
  chains            = 1,
  threads_per_chain = nCores - 2,
  init              = init_fun
)
t1 <- Sys.time()
message('Model time consumption: ', round(t1 - t0, 2), units(difftime(t0, t1)))


draws    <- fit$draws()
df_draws <- as_draws_df(draws)
head(df_draws)
write.csv(df_draws, 'drawschain.csv', row.names = FALSE)

# Quick recovery check on misclassification probabilities
print(fit$summary(variables = c('e3', 'e4')))

q()
