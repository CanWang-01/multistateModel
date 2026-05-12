// Five-state multi-state model with informative observation AND
// asymmetric misclassification:
//   true 3 may be observed as 1 (with probability e3)
//   true 4 may be observed as 2 (with probability e4)
//   true 1, 2 always observed correctly
//   death (5) observed perfectly
//
// Misclassification matrix E[true, observed]:
//        O=1     O=2    O=3    O=4   O=5
//  X=1 [  1       0      0      0     0 ]
//  X=2 [  0       1      0      0     0 ]
//  X=3 [  e3      0    1-e3     0     0 ]
//  X=4 [  0       e4     0    1-e4    0 ]
//  X=5 [  0       0      0      0     1 ]
//
// Because s0 of every interval is now an OBSERVATION (not the true state),
// the row-wise factorization no longer holds. We run a forward algorithm
// per subject, carrying log_alpha[s] = log P(observations so far, alive,
// X(t) = s) over the four alive true states.

functions {
  real partial_sum(array[] int subj_dummy,    // = 1:N_subj, used only for slicing
                   int start, int end,
                   array[] int subj_start_arr,
                   array[] int subj_end_arr,
                   array[] int s0,
                   array[] int s1,
                   array[] int event_type,
                   vector dt,
                   vector age,
                   array[] int sex,
                   vector log_q,
                   vector bT_age,
                   vector log_lambda,
                   vector bO_sex,
                   real e3,
                   real e4) {

    real lp = 0;

    for (n in start:end) {
      int first = subj_start_arr[n];
      int last  = subj_end_arr[n];

      // age and sex are constant within subject
      real a = age[first];
      int  b = sex[first];

      // --- subject-specific Q_k and lambda_k ---
      matrix[5, 5] Q_k     = rep_matrix(0.0, 5, 5);
      vector[5]    lambda_k = rep_vector(0.0, 5);

      Q_k[1, 2] = exp(log_q[1]  + bT_age[1]  * a);
      Q_k[1, 3] = exp(log_q[2]  + bT_age[2]  * a);
      Q_k[1, 5] = exp(log_q[3]  + bT_age[3]  * a);
      Q_k[2, 1] = exp(log_q[4]  + bT_age[4]  * a);
      Q_k[2, 4] = exp(log_q[5]  + bT_age[5]  * a);
      Q_k[2, 5] = exp(log_q[6]  + bT_age[6]  * a);
      Q_k[3, 1] = exp(log_q[7]  + bT_age[7]  * a);
      Q_k[3, 4] = exp(log_q[8]  + bT_age[8]  * a);
      Q_k[3, 5] = exp(log_q[9]  + bT_age[9]  * a);
      Q_k[4, 2] = exp(log_q[10] + bT_age[10] * a);
      Q_k[4, 3] = exp(log_q[11] + bT_age[11] * a);
      Q_k[4, 5] = exp(log_q[12] + bT_age[12] * a);

      Q_k[1, 1] = - (Q_k[1, 2] + Q_k[1, 3] + Q_k[1, 5]);
      Q_k[2, 2] = - (Q_k[2, 1] + Q_k[2, 4] + Q_k[2, 5]);
      Q_k[3, 3] = - (Q_k[3, 1] + Q_k[3, 4] + Q_k[3, 5]);
      Q_k[4, 4] = - (Q_k[4, 2] + Q_k[4, 3] + Q_k[4, 5]);

      lambda_k[1] = exp(log_lambda[1] + bO_sex[1] * b);
      lambda_k[2] = exp(log_lambda[2] + bO_sex[2] * b);
      lambda_k[3] = exp(log_lambda[3] + bO_sex[3] * b);
      lambda_k[4] = exp(log_lambda[4] + bO_sex[4] * b);

      // killed generator on alive states
      matrix[5, 5] A_k = Q_k;
      for (i in 1:4) A_k[i, i] -= lambda_k[i];

      // --- initialise log_alpha from first observation s0[first] ---
      // uniform prior P(X(0) = s) = 0.25 over alive states 1..4
      vector[4] log_alpha;
      int o_first = s0[first];
      for (s in 1:4) {
        real e_val;
        if (s == 1)      e_val = (o_first == 1) ? 1.0 : 0.0;
        else if (s == 2) e_val = (o_first == 2) ? 1.0 : 0.0;
        else if (s == 3) {
          if      (o_first == 1) e_val = e3;
          else if (o_first == 3) e_val = 1 - e3;
          else                   e_val = 0.0;
        } else {  // s == 4
          if      (o_first == 2) e_val = e4;
          else if (o_first == 4) e_val = 1 - e4;
          else                   e_val = 0.0;
        }
        log_alpha[s] = log(0.25) + log(fmax(e_val, 1e-32));
      }

      // --- forward sweep over this subject's events ---
      for (k in first:last) {
        matrix[5, 5] P_k = matrix_exp(A_k * dt[k]);

        // VISIT
        if (event_type[k] == 1) {
          int obs = s1[k];
          vector[4] new_log_alpha;
          for (s_new in 1:4) {
            real e_val;
            if (s_new == 1)      e_val = (obs == 1) ? 1.0 : 0.0;
            else if (s_new == 2) e_val = (obs == 2) ? 1.0 : 0.0;
            else if (s_new == 3) {
              if      (obs == 1) e_val = e3;
              else if (obs == 3) e_val = 1 - e3;
              else               e_val = 0.0;
            } else {
              if      (obs == 2) e_val = e4;
              else if (obs == 4) e_val = 1 - e4;
              else               e_val = 0.0;
            }

            if (e_val < 1e-32) {
              new_log_alpha[s_new] = negative_infinity();
            } else {
              vector[4] tmp;
              for (s_old in 1:4)
                tmp[s_old] = log_alpha[s_old]
                           + log(fmax(P_k[s_old, s_new], 1e-32));
              new_log_alpha[s_new] = log_sum_exp(tmp)
                                   + log(fmax(lambda_k[s_new], 1e-32))
                                   + log(e_val);
            }
          }
          log_alpha = new_log_alpha;
        }
        // DEATH (observed perfectly)
        else if (event_type[k] == 2) {
          vector[4] tmp;
          for (s_old in 1:4) {
            real death_mass = 0;
            for (j in 1:4) death_mass += P_k[s_old, j] * Q_k[j, 5];
            tmp[s_old] = log_alpha[s_old] + log(fmax(death_mass, 1e-32));
          }
          lp += log_sum_exp(tmp);
          break;
        }
        // CENSOR
        else {
          vector[4] tmp;
          for (s_old in 1:4) {
            real surv = P_k[s_old, 1] + P_k[s_old, 2]
                      + P_k[s_old, 3] + P_k[s_old, 4];
            tmp[s_old] = log_alpha[s_old] + log(fmax(surv, 1e-32));
          }
          lp += log_sum_exp(tmp);
          break;
        }
      }
    }

    return lp;
  }
}

data {
  int<lower = 1> K;
  int<lower = 1> N_subj;
  array[N_subj] int<lower = 1, upper = K> subj_start;
  array[N_subj] int<lower = 1, upper = K> subj_end;

  array[K] int<lower = 1, upper = 5> s0;          // observed start
  array[K] int<lower = 1, upper = 5> s1;          // observed end (or 5 for death)
  array[K] int<lower = 1, upper = 3> event_type;  // 1=visit, 2=death, 3=censor
  vector<lower = 0>[K] dt;

  vector[K] age;
  array[K] int<lower = 0, upper = 1> sex;
}

parameters {
  vector<lower = -12, upper = 4>[12] log_q;
  vector<lower = -10, upper = 3>[4]  log_lambda;

  vector[12] bT_age;
  vector[4]  bO_sex;

  real<lower = 0, upper = 1> e3;   // P(obs 1 | true 3)
  real<lower = 0, upper = 1> e4;   // P(obs 2 | true 4)
}

transformed parameters {
  matrix[5, 5] Q_base = rep_matrix(0.0, 5, 5);
  vector[5]    lambda_base;
  vector[12]   q = exp(log_q);

  Q_base[1, 2] = q[1];  Q_base[1, 3] = q[2];  Q_base[1, 5] = q[3];
  Q_base[2, 1] = q[4];  Q_base[2, 4] = q[5];  Q_base[2, 5] = q[6];
  Q_base[3, 1] = q[7];  Q_base[3, 4] = q[8];  Q_base[3, 5] = q[9];
  Q_base[4, 2] = q[10]; Q_base[4, 3] = q[11]; Q_base[4, 5] = q[12];
  for (i in 1:5) Q_base[i, i] = -sum(Q_base[i, ]);

  for (i in 1:4) lambda_base[i] = exp(log_lambda[i]);
  lambda_base[5] = 0;
}

model {
  // Priors
  log_q      ~ normal(-5, 1);
  log_lambda ~ normal(-4, 1);
  bT_age     ~ normal(0, 1);
  bO_sex     ~ normal(0, 1);

  // Misclassification priors: mean 0.10, mass concentrated below 0.3.
  // Tighten these (e.g. beta(1, 19)) if you observe weak identifiability.
  e3 ~ beta(2, 18);
  e4 ~ beta(2, 18);

  // reduce_sum slices by subject (1..N_subj), not by row.
  array[N_subj] int subj_idx;
  for (i in 1:N_subj) subj_idx[i] = i;

  target += reduce_sum(
    partial_sum,
    subj_idx,
    1,
    subj_start, subj_end,
    s0, s1, event_type, dt,
    age, sex,
    log_q, bT_age,
    log_lambda, bO_sex,
    e3, e4);
}
