library(cmdstanr)
library(expm)
library(tidyverse)
library(magrittr)
library(posterior)


# setwd('D:/NUS Dropbox/Xiangyuan Huang/github/')
if (getwd() != 'D:/NUS Dropbox/Xiangyuan Huang/github/multistateModel/rstan') {
  setwd('multistateModel/funcTest/rstan_infoOb')
}
cat("wd =", getwd(), "\n")

if(TRUE){
  simulate_subject_ctmc <- function(Q, lambda, max_follow = 3650) {
    # Q: 5x5 generator, states 1..4 alive, 5 = death (absorbing)
    # lambda: length-5 vector, lambda[1:4] > 0, lambda[5] = 0
    # max_follow: administrative censoring time (days)
    
    # Initial state (alive)
    current_state <- sample(1:4, 1)
    t <- 0.0
    
    # For panel data, we track the last *recorded* state and time
    last_record_time <- 0.0
    last_record_state <- current_state
    rank <- 1L
    
    records <- list()
    
    while (t < max_follow && current_state != 5) {
      # Total hazard out of current_state:
      #  - transitions (including death) from Q
      #  - observation with rate lambda[current_state]
      q_out <- -Q[current_state, current_state]  # > 0 if any transitions
      total_rate <- q_out + lambda[current_state]
      
      # If no events possible, just censor at max_follow
      if (total_rate <= 0) {
        records[[length(records) + 1]] <- list(
          dt         = max_follow - last_record_time,
          s0         = last_record_state,
          s1         = last_record_state,
          event_type = 3L,
          rank       = rank
        )
        break
      }
      
      # Time to next event (transition OR observation)
      dt_event <- rexp(1, rate = total_rate)
      t_event  <- t + dt_event
      
      # Administrative censoring
      if (t_event >= max_follow) {
        records[[length(records) + 1]] <- list(
          dt         = max_follow - last_record_time,
          s0         = last_record_state,
          s1         = last_record_state,
          event_type = 3L,
          rank       = rank
        )
        break
      }
      
      # Decide if event is observation or transition
      if (runif(1) < lambda[current_state] / total_rate) {
        # ------------------------
        # Observation (visit)
        # ------------------------
        # State does NOT change at observation
        dt_interval <- t_event - last_record_time
        
        records[[length(records) + 1]] <- list(
          dt         = dt_interval,
          s0         = last_record_state,  # state at START of interval
          s1         = current_state,      # state at visit time
          event_type = 1L,
          rank       = rank
        )
        
        rank <- rank + 1L
        t <- t_event
        last_record_time  <- t_event
        last_record_state <- current_state
        
        # current_state unchanged
      } else {
        # ------------------------
        # Transition in CTMC
        # ------------------------
        probs <- Q[current_state, ]
        probs[current_state] <- 0
        probs <- probs / sum(probs)
        
        new_state <- sample(1:5, 1, prob = probs)
        t <- t_event
        
        if (new_state == 5L) {
          # Death: this is observed at the transition time
          dt_interval <- t - last_record_time
          
          records[[length(records) + 1]] <- list(
            dt         = dt_interval,
            s0         = last_record_state,  # last observed state
            s1         = 5L,                 # death
            event_type = 2L,
            rank       = rank
          )
          
          rank <- rank + 1L
          current_state <- 5L
          break
        } else {
          # Silent transition: no record, just update latent state
          current_state <- new_state
        }
      }
    }
    
    # Safety: if no record was ever created (very degenerate case)
    if (length(records) == 0) {
      records[[1]] <- list(
        dt         = max_follow,
        s0         = current_state,
        s1         = current_state,
        event_type = 3L,
        rank       = 1L
      )
    }
    
    records
  }
  
  generate_data_subjects <- function(K, Q, lambda, max_follow = 3650) {
    out <- lapply(1:K, function(id) simulate_subject_ctmc(Q, lambda, max_follow))
    
    df <- do.call(rbind, lapply(seq_along(out), function(id) {
      recs <- out[[id]]
      do.call(rbind, lapply(recs, function(r) {
        data.frame(
          id         = id,
          dt         = r$dt,
          s0         = r$s0,
          s1         = r$s1,
          event_type = r$event_type,
          rank       = r$rank
        )
      }))
    }))
    
    rownames(df) <- NULL
    df
  }
  
  
  ### Example parameters --------------------------------------
  
  Q <- matrix(0, 5, 5)
  Q[1,2] <- exp(-6.0);  Q[1,3] <- exp(-6.5); Q[1,5] <- exp(-8.5)
  Q[2,1] <- exp(-5.5);  Q[2,4] <- exp(-6.0); Q[2,5] <- exp(-8.0)
  Q[3,1] <- exp(-7.0);  Q[3,4] <- exp(-5.0); Q[3,5] <- exp(-4.0)
  Q[4,2] <- exp(-6.5);  Q[4,3] <- exp(-7.0); Q[4,5] <- exp(-7.5)
  for (i in 1:4) Q[i,i] <- -sum(Q[i,])
  
  lambda <- c(exp(-8.5), exp(-5.0), exp(-5.0), exp(-5.0))   # length 4
  
  df <- generate_data_subjects(K = 200000, Q = Q, lambda = lambda)
  head(df)
  
  dfG <- df %>% group_by(dt)
  dfG$group_id = group_indices(dfG)
  dfG %<>% arrange(group_id, s0, s1, event_type) %>%
    group_by(group_id, s0, s1, event_type) %>%
    mutate(count = n()) %>%
    distinct(group_id, s0, s1, event_type, .keep_all = T)
  head(dfG)
  write.csv(dfG, 'groupData.csv', row.names = F)
}
# dfG <- read.csv('groupDataM.csv')
dim(dfG)


# Stan data preparation ----
stan_data <- list(
  K          = nrow(dfG),
  s0         = dfG$s0,
  s1         = dfG$s1,
  event_type = dfG$event_type,
  dt         = dfG$dt,
  count      = dfG$count,
  group_id   = dfG$group_id
)



# Model loading ----
# cmdstanr::set_cmdstan_path("/home/users/nus/huangxy/multistateModel/funcTest/rstan_infoOb/cmdstan/cmdstan-2.37.0")
cmdstanr::set_cmdstan_path("/home/users/nus/huangxy/multistateModel/funcTest/rstan_infoOb/cmdstan/cmdstan-2.37.0")
cmdstanr::cmdstan_path()
mod <- cmdstan_model("msmReduce.stan", cpp_options = list(stan_threads = TRUE))
Sys.setenv(STAN_NUM_THREADS = 100)



# Multistate model ----
t0 <- Sys.time()
init_fun <- function() {
  list(
    log_q      = rep(-8, 12),   # small transition rates
    log_lambda = rep(-8, 4)     # small visit rates
  )
}

fit <- mod$sample(
  data = stan_data,
  iter_warmup = 300,
  iter_sampling = 600,
  chains = 1,
  threads_per_chain = 100,
  init = init_fun
)
t1 <- Sys.time()
t1 - t0


draws <- fit$draws()
df_draws <- as_draws_df(draws)
head(df_draws)
write.csv(df_draws, 'drawschain2.csv', row.names = F)
q()



# Preparation ----
library(cmdstanr)
library(dplyr)
library(expm)
library(posterior)

set.seed(2025)
# setwd('D:/NUS Dropbox/Xiangyuan Huang/github/')
setwd('multistateModel/funcTest/rstan_infoOb')



# Data generation parameters ----
# Transition matrix
Q <- matrix(0, 5, 5)
Q[1,2] <- exp(-4.1); Q[1,3] <- exp(-5.6); Q[1,5] <- exp(-9.8)
Q[2,1] <- exp(-3.1); Q[2,4] <- exp(-4.0); Q[2,5] <- exp(-6.9)
Q[3,1] <- exp(-5.1); Q[3,4] <- exp(-2.2); Q[3,5] <- exp(-8.6)
Q[4,1] <- exp(-4.0); Q[4,2] <- exp(-7.1); Q[4,5] <- exp(-7.8) 
diag(Q) <- -rowSums(Q)

# Observation probability
lambda_true <- c(exp(-5.0), exp(-5.0), exp(-5.0), exp(-5.0), 0) # State 5 will be observed on same day

safe_rexp <- function(n, rate) ifelse(rate > 0 & !is.na(rate), rexp(n, rate), Inf)



# Data generation ----
K <- 1000000
s0 <- integer(K)
s1 <- integer(K)
dt <- numeric(K)
event_type <- integer(K)
group_id <- integer(K)

A <- Q - diag(lambda_true)   # killed generator

for (k in seq_len(K)) {
  i <- sample(1:4, 1)           # start state in 1..4
  s0[k] <- i
  group_id[k] <- i
  
  q_out  <- -Q[i,i]             # > 0 for rows 1..4
  t_trans <- safe_rexp(1, q_out)
  t_obs   <- safe_rexp(1, lambda_true[i])
  
  if (is.infinite(t_obs) && is.infinite(t_trans)) {
    dt[k] <- 0
    s1[k] <- i
    event_type[k] <- 3L
    next
  }
  
  if (t_obs < t_trans) {   # Observed visit first
    dt[k] <- t_obs
    S <- expm(A * dt[k])               # S(t) = exp((Q - Λ) t)
    rowP <- S[i, ]
    w <- rowP[1:4] * lambda_true[1:4]  # obs density weights
    s1[k] <- sample(1:4, 1, prob = w / sum(w))
    event_type[k] <- 1L
  } else {   # True transition first
    dt[k] <- t_trans
    probs <- Q[i, ]
    probs[i] <- 0
    probs <- probs / sum(probs)
    j <- sample(1:5, 1, prob = probs)
    
    if (j == 5) {
      s1[k] <- 5L
      event_type[k] <- 2L  # death before observation
    } else {
      s1[k] <- 1L
      event_type[k] <- 3L  # unobserved transition -> censor
    }
  }
}


dat <- list(
  K = K,
  s0 = s0,
  s1 = s1,
  dt = dt,
  event_type = event_type,
  group_id = group_id,
  Ngroup = length(unique(group_id)),
  count = rep(1.0, K)  # include if msmReduce.stan expects it
)
print('ready')


# -----------------------------
# Fit with cmdstanr
# -----------------------------


fit <- mod$sample(
  data = dat,
  iter_warmup = 20,
  iter_sampling = 20,
  chains = 1,
  parallel_chains = 1,
  threads_per_chain = 16,
  seed = 2025
)

# -----------------------------
# Summaries vs truth
# -----------------------------
draws <- as_draws_df(fit$draws())
draws
# write.csv(draws, file = "draws_output.csv", row.names = FALSE)


q()

# Order of log_q parameters must match q_true_log order above
sum_q <- summarise_draws(fit$draws("log_q")) %>%
  mutate(
    param = paste0("log_q[", seq_along(q_true_log), "]"),
    true_log = q_true_log,
    true = exp(q_true_log),
    mean_est_log = mean,
    mean_est = exp(mean),
    diff_log = mean - true_log,
    diff = exp(mean) - exp(true_log)
  )

# lambdas: model has log_lambda[1:4] for alive states
sum_lam <- summarise_draws(fit$draws("log_lambda")) %>%
  mutate(
    param = paste0("log_lambda[", seq_along(lambda_true_log), "]"),
    true_log = lambda_true_log,
    true = exp(true_log),
    mean_est_log = mean,
    mean_est = exp(mean),
    diff_log = mean - true_log,
    diff = exp(mean) - exp(true_log)
  )

# Save if desired
# write.csv(draws, "draws_output.csv", row.names = FALSE)
# write.csv(sum_q, "summary_q_vs_true.csv", row.names = FALSE)
# write.csv(sum_lam, "summary_lambda_vs_true.csv", row.names = FALSE)

print(head(sum_q, 6))
print(sum_lam)
