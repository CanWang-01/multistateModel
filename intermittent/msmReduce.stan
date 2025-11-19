functions {
  real partial_sum(array[] int s0_slice,
                   int start, int end,
                   array[] int s1,
                   array[] int event_type,
                   vector dt,
                   vector count,
                   array[] int group_id,
                   matrix A,
                   matrix Q,
                   vector lambda) {

    real lp = 0;
    matrix[5,5] P;
    int prev_group = -1;

    for (k in start:end) {

      if (group_id[k] != prev_group) {
        P = matrix_exp(A * dt[k]);
        prev_group = group_id[k];
      }

      row_vector[5] rowP = P[s0_slice[k - start + 1]];
      real contrib;

      // VISIT
      if (event_type[k] == 1) {
        contrib = log(fmax(rowP[s1[k]], 1e-16))
        + log(fmax(lambda[s1[k]], 1e-16));
      }

      // DEATH
      else if (event_type[k] == 2) {
        real death_mass = 0;
        for (j in 1:4)
          death_mass += rowP[j] * Q[j,5];
        contrib = log(fmax(death_mass, 1e-16));
      }

      // CENSOR
      else {
        real surv_mass = rowP[1] + rowP[2] + rowP[3] + rowP[4];
        contrib = log(fmax(surv_mass, 1e-16));
      }

      lp += count[k] * contrib;
    }

    return lp;
  }
}


data {
  int<lower=1> K;
  array[K] int<lower=1,upper=5> s0;
  array[K] int<lower=1,upper=5> s1;
  array[K] int<lower=1,upper=3> event_type;  // 1=visit, 2=death, 3=censor
  vector<lower=0>[K] dt;
  vector<lower=1>[K] count;
  array[K] int<lower=1> group_id;            // shared group ID for caching expm
}

parameters {
  vector<lower=-12,upper=4>[12] log_q;
  vector<lower=-10,upper=3>[4] log_lambda;  // lambda[5] = 0
}

transformed parameters {
  matrix[5,5] Q = rep_matrix(0.0,5,5);
  vector[5] lambda;
  matrix[5,5] A;
  vector[12] q;
  
  q = exp(log_q);

  Q[1,2] = q[1]; Q[1,3] = q[2]; Q[1,5] = q[3];
  Q[2,1] = q[4]; Q[2,4] = q[5]; Q[2,5] = q[6];
  Q[3,1] = q[7]; Q[3,4] = q[8]; Q[3,5] = q[9];
  Q[4,2] = q[10]; Q[4,3] = q[11]; Q[4,5] = q[12];
  for (i in 1:5) Q[i,i] = -sum(Q[i,]);
  for (i in 1:4) lambda[i] = exp(log_lambda[i]);
  lambda[5] = 0;

  A = Q;
  for (i in 1:4) A[i,i] -= lambda[i];
}

model {
  // Priors
  log_q ~ normal(-5, 1);
  log_lambda ~ normal(-4, 1);
  
  // --------------------------------------------
  // Parallelized log-likelihood with reduce_sum
  // --------------------------------------------
  target += reduce_sum(
    partial_sum,
    s0,
    1,
    s1, event_type, dt, count, group_id, A, Q, lambda
    );
}
