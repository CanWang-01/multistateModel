# Check convergence
# Preparation ----
rm(list = ls())

library(cowplot)
library(dplyr)
library(ggplot2)
library(magrittr)
library(posterior)
library(tidyverse)

# setwd('D:/NUS Dropbox/Xiangyuan Huang/github')
if (getwd() != 'NUS Dropbox/Xiangyuan Huang/github/multistateModel/rstan') {
  setwd('multistateModel/funcTest/rstan_infoOb')
}



# Data loading ----
res <- read.csv('drawschain.csv')
res2 <- read.csv('drawschain2.csv')
res2$.chain <- 2
res <- rbind(res, res2)

res %<>% dplyr::select(starts_with('log'), starts_with('beta'), 
                       starts_with('bT'), starts_with('bO'),
                       .chain, .iteration) %>%
  rename(chain = .chain, iteration = .iteration) %>%
  mutate(chain = letters[chain])
names(res)[1:32] <- paste0('v', 1:32)


# Convergence plot ----
trueV <- c(c(-6.0, -6.5, -8.5, -5.5, -6.0, -8.0, 
           -7.0, -5.0, -4.0, -6.5, -7.0, -7.5), 
           c(-8.5, -5.0, -5.0, -5.0), 
           c(0.5, 0, 0, 0, 0, 0,
             0, 0, 0, 0, 0, 0),
           c(0, 0, 0.6, 0))
i <- 1

g <- res %>% rename(esti = paste0('v', i)) %>% filter(iteration > 100)
ggplot(data = g, aes(x = iteration, y = esti, group = chain)) +   
  geom_line(aes(col = chain)) +
  geom_hline(aes(yintercept = trueV[i]), col = 'blue')
print(i)
i <- i + 1


for (i in 1:32){
  print(i)
  g <- res %>% rename(esti = paste0('v', i)) %>% filter(iteration > 0) %>% 
    mutate(hori = trueV[i])
  temp <- ggplot(data = g, aes(x = iteration, y = esti, group = chain)) +   
    geom_line(aes(col = chain)) + 
    geom_line(aes(x = iteration, y = hori), col = 'blue') +
    labs(x = 'iteration', y = 'estimation')
  assign(paste0('p', i), temp)
}


# All para together
plot_grid(p1, p2, p3, p4, p5, p6, 
          p7, p8, p9, p10, p11, p12, 
          p13, p14, p15, p16, p17, p18,
          nrow = 4, byrow = FALSE, 
          labels = c('a12', 'a13', 'a15', 'a21', 'a24', 'a25',
                     'a31', 'a34', 'a45', 'a42', 'a43', 'a45',
                     'lambda1', 'lambda2', 'lambda3', 'lambda4',
                     'beta1', 'beta2'))
ggsave(paste0('converg/p18.tiff'), dpi = 300, width = 30, height = 20)

setwd('D:/NUS Dropbox/Xiangyuan Huang/github/multistateModel/funcTest/rstan_infoOb')
# Just transition intensity
plot_grid(p1, p2, p3, p4, p5, p6, 
          p7, p8, p9, p10, p11, p12, 
          nrow = 3, byrow = FALSE, 
          labels = c('a12', 'a13', 'a15', 'a21', 'a24', 'a25',
                     'a31', 'a34', 'a45', 'a42', 'a43', 'a45'))
ggsave(paste0('converg/Transition.tiff'), dpi = 300, width = 25, height = 15)



# Just lambdas
plot_grid(p13, p14, p15, p16, 
          nrow = 2, byrow = FALSE, 
          labels = c('lambda1', 'lambda2', 'lambda3', 'lambda4'))
ggsave(paste0('converg/lambda.tiff'), dpi = 300, width = 25, height = 15)

plot_grid(p17, p18, p19, p20, p21, p22, 
          p23, p24, p25, p26, p27, p28,
          nrow = 3, byrow = FALSE, 
          labels = c('beta12', 'beta13', 'beta15', 'beta21', 'beta24', 'beta25',
                        'beta31', 'beta34', 'beta45', 'beta42', 'beta43', 'beta45'))
ggsave(paste0('converg/betaTrans.tiff'), dpi = 300, width = 25, height = 15)


plot_grid(p29, p30, p31, p32, 
          nrow = 2, byrow = FALSE, 
          labels = c('betaL1', 'betaL2', 'betaL3', 'betaL4'))
ggsave(paste0('converg/betaLambda.tiff'), dpi = 300, width = 25, height = 15)



# Rhat ----
for (i in 1:32){
  print(i)
  draws <- res %>% rename(esti = paste0('v', i)) %>% filter(chain == 'b')
  draws %<>% dplyr::select(chain, iteration, esti)
  draws %<>% pivot_wider(id_cols = iteration, values_from = esti,
                         names_from = chain) %>%
    dplyr::select(!iteration) %>%
    as.matrix
  print(rhat(draws))
  print(ess_basic(draws))
  ess_tail(draws) %>% print
}
