functions {
  real partial_sum(array[] int y_slice,
                   int start, int end,
                   matrix X,
                   vector beta) {
    real lp = 0;
    for (i in start:end) {
      lp += bernoulli_logit_lpmf(y_slice[i] | X[i] * beta);
    }
    return lp;
  }
}

data {
  int<lower=1> N;
  int<lower=1> K;
  matrix[N, K] X;
  array[N] int<lower=0,upper=1> y;
}

parameters {
  vector[K] beta;
}

model {
  int grainsize = 1000;
  target += reduce_sum(partial_sum, y, grainsize, X, beta);
}
