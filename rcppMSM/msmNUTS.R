### msm NUTS ####
# Preparation ----
rm(list = ls())
# setwd('D:/NUS Dropbox/Xiangyuan Huang/github/')
if(getwd() != 'D:/NUS Dropbox/Xiangyuan Huang/github/multistateModel/rstan'){
  setwd('multistateModel/rstan')
}
print(getwd())



# Library ----
library(cowplot)
library(expm)
library(magrittr)
library(tidyverse)
library(tidyr)
library(dplyr)
library(msm)
library(rstan)
library(Rcpp)



# Data Loading ----
follow <- read.csv('store/hkd.csv') %>%
  arrange(id, day) 

followRS <- follow %>%
  mutate(day0 = day - 1) %>%
  rename(day1 = day, state1 = stateNew) %>%
  dplyr::select(id, age, sex, day0, day1, state0, state1) %>%
  filter(id < 100000) %>% filter(state0 != 5)
table(followRS$state0, followRS$state1)


# Rcpp ----
sourceCpp('msmNUTS.cpp')
attach(followRS)



# Test function ----
logpara <- rep(-10, 12)
sum_loglik(logpara, state0, state1, 1)

#### Compare with R ####
tmat <- c(-3*exp(-10), exp(-10), exp(-10), 0, exp(-10),
          exp(-10), -3*exp(-10), 0, exp(-10), exp(-10),
          exp(-10), 0, -3*exp(-10), exp(-10), exp(-10),
          0, exp(-10), exp(-10), -3*exp(-10), exp(-10),
          0, 0, 0, 0, 0)
tmat <- matrix(tmat, nrow = 5, byrow = T)
Ptrans <- expm(tmat)
logm(Ptrans)
log(Ptrans[state0[1], state1[1]])

P <- numeric()
for(i in 1:length(state0)){
  P[i] <- Ptrans[state0[i], state1[i]]
}
logP <- log(P)
sum(logP)



# Execution ----
nPar <- 12
nIter <- 100
stepSize <- 0.011
maxDepth <- 8

theta0 <- rep(0, 12)
# theta0 <- c(-6.844532, -5.78226, -5.819827,
#             -4.60378, -2.529336, -5.766414,
#             -6.187376, -4.822872, -5.279245,
#             -4.553475, -3.903754, -3.007339)
theta0 <- c(-6.863703, -5.811595, -5.811437,
            -4.616491, -2.519990, -5.786250,
            -6.140259, -4.827236, -5.281708,
            -4.594878, -3.904841, -2.967904)
start <- Sys.time()
samples <- nuts_sampler(theta0, nIter, state0, state1, stepSize, maxDepth)
end <- Sys.time()
end - start

print(samples)
df <- data.frame(samples)
write.csv(samples, 'samplesH.csv', row.names = F)



q()


# Delete ----
post1 <- read.csv('samples1.csv')
post2 <- read.csv('samples2.csv')

post1$chain <- 'a'
post1$index <- 1:nrow(post1)
post2$chain <- 'b'
post2$index <- 1:nrow(post2)


post <- rbind(post1, post2)
post <- read.csv('samplesA.csv') %>% mutate(chain = 'c', index = 1:100)
post <- read.csv('samplesB.csv') %>% mutate(chain = 'c', index = 101:200) %>%
  rbind(post)
post <- read.csv('samplesC.csv') %>% mutate(chain = 'c', index = 201:300) %>%
  rbind(post)

post <- read.csv('samplesF.csv') %>% mutate(chain = 'c', index = 1:1000)
post <- read.csv('samplesG.csv') %>% mutate(chain = 'c', index = 1001:2000) %>%
  rbind(post)
post <- read.csv('samplesI.csv') %>% mutate(chain = 'd', index = 1:2000) %>%
  rbind(post)



# Convergence plot ----
ref <- c(1*10^-3, 3*10^-3, 3*10^-3, 1*10^-2, 8*10^-2, 3*10^-3,
         2*10^-3, 8*10^-3, 5*10^-3, 1*10^-2, 2*10^-2, 5*10^-2)
ref <- log(ref)
warmup <- 300

# Data value
x <- table(followRS$state0, followRS$state1)
y <- x
y[1,] <- y[1,]/sum(x[1,])
y[2,] <- y[2,]/sum(x[2,])
y[3,] <- y[3,]/sum(x[3,])
y[4,] <- y[4,]/sum(x[4,])
y <- rbind(y, c(0, 0, 0, 0, 1))
y <- logm(y)
y <- log(y)
refD <- c(y[1,2], y[1,3], y[1,5],
          y[2,1], y[2,4], y[2,5],
          y[3,1], y[3,4], y[3,5],
          y[4,2], y[4,3], y[4,5])



for (i in 1:12){
  print(i)
  g <- post %>% rename(esti = paste0('V', i))
  ggplot(data = g, aes(x = index, y = esti, group = chain)) +   
    geom_line(aes(col = chain)) + 
    geom_hline(aes(yintercept = ref[i]), col = 'blue')
  ggsave(paste0('convergence/esti', i, 'a.tiff'), dpi = 300, width = 12, height = 8)
  
  
  g %<>% filter(index > warmup)
  ggplot(data = g, aes(x = index, y = esti, group = chain)) +
    geom_line(aes(col = chain)) + 
    geom_hline(aes(yintercept = ref[i]), col = 'blue')
  ggsave(paste0('convergence/esti', i, 'b.tiff'), dpi = 300, width = 12, height = 8)
}

est <- post %>% filter(index >300) %>%
  pivot_longer()


#### 12 plots ####
for (i in 1:12){
  print(i)
  g <- post %>% rename(esti = paste0('V', i)) %>% filter(index > 300) %>% 
    mutate(hori = ref[i], horiD = refD[i])
  temp <- ggplot(data = g, aes(x = index, y = esti, group = chain)) +   
    geom_line(aes(col = chain)) + 
    geom_line(aes(x = index, y = hori), col = 'blue') +
    geom_hline(aes(yintercept = horiD[i]), col = 'gold') +
    labs(x = 'iteration', y = 'estimation')
  assign(paste0('p', i), temp)
}
plot_grid(p1, p2, p3, p4, p5, p6, 
          p7, p8, p9, p10, p11, p12, nrow = 3, byrow = FALSE, 
          labels = c('a12', 'a13', 'a15', 'a21', 'a24', 'a25',
                     'a31', 'a34', 'a45', 'a42', 'a43', 'a45'))
ggsave(paste0('convergence/p12.tiff'), dpi = 300, width = 16, height = 12)
ggsave(paste0('D:/p12.tiff'), dpi = 300, width = 16, height = 12)




#### Rhat ####
library(posterior)
for (i in 1:12){
  print(i)
  draws <- post %>% rename(esti = paste0('V', i))
  draws %<>% dplyr::select(chain, index, esti)
  draws %<>% pivot_wider(id_cols = index, values_from = esti,
                         names_from = chain) %>%
    dplyr::select(!index) %>%
    as.matrix
  print(rhat(draws))
  print(ess_basic(draws))
  ess_tail(draws) %>% print
}



#### Estimate ####
est <- post %>%
  pivot_longer(cols = c(V1, V2, V3, V4, V5, V6, V7, V8, V9, V10, V11, V12)) %>%
  group_by(chain, name) %>%
  summarise(mean = mean(value)) %>%
  mutate(intTran = exp(mean))




# Delete ----
i <- i + 1
g <- post %>% rename(esti = paste0('V', i)) %>% filter(index > 300)
ggplot(data = g, aes(x = index, y = esti, group = chain)) +   
  geom_line(aes(col = chain)) + 
  geom_hline(aes(yintercept = ref[i]), col = 'blue')+ 
  geom_hline(aes(yintercept = refD[i]), col = 'gold')
print(i)



post2 <- read.csv('samples1.csv') %>% mutate(chain = 'd', index = 1:2000) %>%
  filter(index > 1800) %>% mutate(index = index - 1800)
g2 <- post2 %>% rename(esti = paste0('V', i))
ggplot(data = g2, aes(x = index, y = esti, group = chain)) +   
  geom_line(aes(col = chain)) + 
  geom_hline(aes(yintercept = ref[i]), col = 'blue')
