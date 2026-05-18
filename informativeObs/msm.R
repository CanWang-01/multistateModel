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
  #🌺误分类机制：observe()
  #如果真实状态是 3：
  #以 e3 的概率观察成 1
  #否则观察成 3；//
  #如果真实状态是 4：
  #以 e4 的概率观察成 2
  #否则观察成 4；//
  #如果真实状态是 1、2、5：
  #总是正确观察
  observe <- function(s) { 
    if (s == 3 && runif(1) < e3) return(1)
    if (s == 4 && runif(1) < e4) return(2)
    return(s)
  }

  
  #🌺初始状态和初始观察
  #current  = 当前真实状态
  #last_obs = 上一次观察到的状态
  #t        = 当前真实时间
  #last_t   = 上一次被记录的时间
  #records  = 存储这个人的观察记录
  current  <- sample(1:4, 1)#初始状态只从1到4里随机选,不包括death state5
  last_obs <- observe(current)#observed state at t=0||t = 0 时就有一个初始观察状态，但这个初始状态也可能被误分类。
  t <- 0
  last_t <- 0
  records <- list()

  #🌺每个个体的模拟循环
  #每一轮循环的目标是决定：
  #下一个发生的事情是 visit，还是 hidden transition？//
  #这个模型里有两种 competing events：
  #1. 观察事件 visit
  #2. 真实健康状态转移 hidden transition
  #谁先发生，由两个 rate 竞争决定。
  repeat {
    # Subject-specific Q
    Q <- Q_base
    Q[1, 2] <- Q_base[1, 2] * exp(beta_age_12 * age)
    Q[1, 1] <- -sum(Q[1, -1])#这是 continuous-time Markov chain的标准写法；
    #⬆️每一行对角线元素等于该状态所有离开强度之和的负数：
    #⬆️总体讲解：这说明年龄只影响一个转移：state 1 -> state 2
    #具体形式是：q_12(i) = q_12_base × exp(beta_age_12 × age_i)（典型的log-linear covariate effect）
    #如果 beta_age_12 > 0，年龄越大，1→2 的转移越快。
    
    
    # Subject-specific lambda 个体特异性的观察强度 lambda
    lambda    <- lambda_base
    lambda[3] <- lambda_base[3] * exp(beta_sex_l3 * sex)
    #⬆️性别只影响 state 3 的观察强度。
    #如果 sex = 1，且 beta_sex_l3 > 0，那么这个人在 state 3 时更容易被观察到。
    #所以 sex 对 observation process 有正向影响。
    
    #在当前真实状态 current 下，下一个发生的事情要等多久？
    #以及这个等待时间由哪些风险共同决定？
    #q_out          当前真实状态离开的总转移强度
    #lambda[current] 当前真实状态下发生 visit 的强度
    #total          下一个事件发生的总强度
    q_out <- -Q[current, current]
    total <- q_out + lambda[current]#total = 真实状态转移的总速率 + 观察事件的速率

    if (total <= 0 || current == 5 || t >= max_follow) break#这行是在检查是否还应该继续模拟。

    dt     <- rexp(1, total)#生成 1 个 exponential(rate = total) 的随机数=从当前时间 t 到下一个事件发生的等待时间
    t_next <- t + dt#更新下一个事件发生的时间

    # Right censoring右删失
    if (t_next >= max_follow) {
      records[[length(records) + 1]] <-
        list(dt = max_follow - last_t, s0 = last_obs, s1 = last_obs,
             event_type = 3)#event_type = 3表示 right censoring。
      break
    }
    #⬆️如果下一个事件会发生在最大随访时间之后，就不再继续模拟，而是记录一个 censored interval。
    #dt = max_follow - last_t, s0 = last_obs, s1 = last_obs,
    #也就是说，从上一次观察到随访结束，没有观察到新的状态改变，最后以删失结束。

    #🌹判断下一个事件是 visit 还是 hidden transition
    #因为当前有两个 competing risks：
    
    #visit rate = lambda[current]
    #transition rate = q_out
    #total = lambda[current] + q_out
    
    #所以：
    #P(next event is visit) = lambda[current] / total
    #P(next event is hidden transition) = q_out / total
    if (runif(1) < lambda[current] / total) { #如果下一个事件是 visit
      # Visit -- record OBSERVED state, possibly misclassified
      obs <- observe(current)
      records[[length(records) + 1]] <-
        list(dt = t_next - last_t, s0 = last_obs, s1 = obs, event_type = 1)
      last_obs <- obs
      last_t   <- t_next
      t        <- t_next
      #⬆️当前真实状态没有改变，只是来了一次观察 visit
      #⬆️观察到的状态 obs可能被误分类；记录从上一次观察 last_obs 到这一次观察 obs 的时间间隔
    } else {
      # Hidden transition 如果下一个事件是 hidden transition
      p          <- Q[current, ]
      p[current] <- 0
      p          <- p / sum(p)
      new        <- sample(1:5, 1, prob = p)
      t          <- t_next 
      #⬆️这表示真实健康状态发生了改变，但不一定被观察到
      
      if (new == 5) { #⬅️如果新状态是 death：则死亡被完美观察，并且终止随访。
        # Death observed perfectly
        records[[length(records) + 1]] <-
          list(dt = t - last_t, s0 = last_obs, s1 = 5, event_type = 2)
        break
      } else {
        current <- new
      }
    }
  }

  if (length(records) == 0) #⬅️如果一个人完全没有记录
    records[[1]] <- list(dt = max_follow, s0 = last_obs, s1 = last_obs,
                         event_type = 3)
  #⬆️这是一种保险机制。如果某个个体在循环中没有产生任何 visit/death/censoring 记录，
  #就给他一条从开始到结束的 censored record。
  return(records)
}



# Data simulation ----模拟数据参数
#### Data parameters ####
N <- 50000
print(paste0('N = ', N))

age <- scale(rnorm(N, 70, 10))#原始 age ~ Normal(70, 10)然后 scale 标准化
sex <- rbinom(N, 1, 0.45)#也就是大约 45% 的人 sex = 1。
#基础转移强度矩阵 Q_base⬇️一共有 12 个非零转移强度。
Q_base <- matrix(0, 5, 5)
Q_base[1, 2] <- exp(-6.0); Q_base[1, 3] <- exp(-6.5); Q_base[1, 5] <- exp(-8.5)
Q_base[2, 1] <- exp(-5.5); Q_base[2, 4] <- exp(-6.0); Q_base[2, 5] <- exp(-8.0)
Q_base[3, 1] <- exp(-7.0); Q_base[3, 4] <- exp(-5.0); Q_base[3, 5] <- exp(-4.0)
Q_base[4, 2] <- exp(-6.5); Q_base[4, 3] <- exp(-7.0); Q_base[4, 5] <- exp(-7.5)
diag(Q_base) <- -rowSums(Q_base)

lambda_base <- c(exp(-8.5), exp(-5), exp(-5), exp(-5), 0)#基础观察强度 lambda_base
#⬆️这表示每个真实状态下的 visit rate：
#state 1: exp(-8.5)
#state 2: exp(-5)
#state 3: exp(-5)
#state 4: exp(-5)
#state 5: 0 死亡状态没有 visit rate。这里 state 1 的观察强度明显比 state 2/3/4 低。
#所以如果一个人处于 state 1，他更不容易被观察到。这就是 informative observation 的基础设定之一。

#真值参数
beta_age_12 <- 0.50#年龄对 1->2 转移强度有正影响
beta_sex_l3 <- 0.60#sex 对 state 3 的观察强度有正影响

# misclassification probabilities
e3_true <- 0.10   # P(observe 1 | true 3)真实 state 3 有 10% 概率被观察成 state 1
e4_true <- 0.10   # P(observe 2 | true 4)真实 state 4 有 10% 概率被观察成 state 2



#### Data generation ####并行模拟所有个体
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
#⬆️这段对 50,000 个个体分别模拟记录，并合并成一个大数据框。
#⬆️每一行代表一个 interval 或 event record：
#dt          从上一次记录到这次记录的时间长度
#s0          interval 开始时观察到的状态
#s1          interval 结束时观察到的状态
#event_type  事件类型
#age         个体年龄协变量
#sex         个体性别协变量
#subject_id  个体 ID

#event_type 很关键：
#1 = visit observation
#2 = death
#3 = right censoring
dim(df)
head(df)

write.csv(df, 'simData.csv', row.names = FALSE)#保存为csv文件
# df <- read.csv('simData.csv')
t1 <- Sys.time()
message('Data generation time: ', round(t1 - t0, 2), units(difftime(t0, t1)))



# Formatting data into a list for CmdStan ----整理 Stan 输入数据
# Subjects are already contiguous and in order in df.
subj_counts <- as.integer(table(df$subject_id))
subj_end    <- cumsum(subj_counts)
subj_start  <- c(1L, head(subj_end, -1) + 1L)
#⬆️这段是在为 Stan 创建每个 subject 的开始行和结束行。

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
#⬆️
#传给 Stan 的数据包括：
#K           总记录数
#N_subj      个体数
#subj_start  每个个体记录起点
#subj_end    每个个体记录终点
#s0          interval 起始观察状态
#s1          interval 结束观察状态
#event_type  visit/death/censoring
#dt          interval 长度
#age         age covariate
#sex         sex covariate
#这部分说明 Stan 文件 msmReduce.stan 不是直接看原始 subject trajectory，而是用整理好的 interval data 做 likelihood。


# Model loading ----加载 CmdStan 和 Stan 模型
cmdstanPath <- 'cmdstan/cmdstan-2.37.0'
cmdstanr::set_cmdstan_path(cmdstanPath)
cmdstanr::cmdstan_path()
mod <- cmdstan_model("msmReduce.stan", cpp_options = list(stan_threads = TRUE))
Sys.setenv(STAN_NUM_THREADS = nCores - 2)
#这段做三件事
#1. 设置 CmdStan 路径
#2. 编译 msmReduce.stan
#3. 开启 Stan threading
#这里需要注意：
#cmdstanPath <- 'cmdstan/cmdstan-2.37.0' 是相对于当前 working directory 的路径。
#如果你本地没有这个路径，运行会报错。
#你后面可能需要先安装 CmdStan，或者把路径改成你自己的 CmdStan 路径。

# Execute multistate model ----执行多状态模型
t0 <- Sys.time()

# Initials preparation 初始值 init_fun
init_fun <- function() {
  list(
    log_q      = rep(-8, 12),
    log_lambda = rep(-8, 4),
    bT_age     = rep(0,  12),   # neutral start (was -5; tail of N(0,1) prior)之前可能用过 -5，但后来改成 0，因为 0 是更中性的初始点。
    bO_sex     = rep(0,  4),    # length 4, matches param block
    e3         = 0.05,
    e4         = 0.05
  )
}
#⬆️
#log_q       12 条状态转移强度的 log 初始值
#log_lambda  4 个非死亡状态的 observation intensity 的 log 初始值
#bT_age      age 对 12 条转移强度的协变量效应
#bO_sex      sex 对 4 个观察强度的协变量效应
#e3          true 3 -> obs 1 误分类概率
#e4          true 4 -> obs 2 误分类概率

# MSM model execution. 运行 Stan 采样
fit <- mod$sample(
  data              = stan_data,
  iter_warmup       = 500,
  iter_sampling     = 1000,
  chains            = 1, #只跑 1 条链，不足以正式判断 MCMC 收敛。对测试或开发来说可以，但如果要写论文或汇报正式结果，通常至少需要 4 条链，然后看：
  threads_per_chain = nCores - 2,
  init              = init_fun
)
t1 <- Sys.time()
message('Model time consumption: ', round(t1 - t0, 2), units(difftime(t0, t1)))

#保存 posterior draws
draws    <- fit$draws()
df_draws <- as_draws_df(draws)
head(df_draws)
write.csv(df_draws, 'drawschain.csv', row.names = FALSE)

# Quick recovery check on misclassification probabilities快速检查误分类参数恢复
print(fit$summary(variables = c('e3', 'e4')))
#因为模拟数据时真值是：e3_true = 0.10；e4_true = 0.10
#这也是 simulation study 常见逻辑：先知道真值 → 模拟数据 → 拟合模型 → 看 posterior 是否恢复真值


q()
