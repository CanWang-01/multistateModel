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
// log_alpha 是模型对“这个人现在真实处在哪个 alive state”的不确定性记录。

functions {
  real partial_sum(array[] int subj_dummy,    // = 1:N_subj, used only for slicing
                   int start, int end,
                   array[] int subj_start_arr, //每个 subject 在长数据中的开始行
                   array[] int subj_end_arr, //每个 subject 在长数据中的结束行
                   array[] int s0, //interval 开始时观察到的状态
                   array[] int s1, //interval 结束时观察到的状态
                   array[] int event_type, //1=visit, 2=death, 3=censor
                   vector dt, //interval 长度
                   vector age, //年龄协变量
                   array[] int sex, //性别协变量
                   vector log_q, // 12 个状态转移强度的 log 值
                   vector bT_age, //age 对 12 条状态转移强度的影响
                   vector log_lambda,//4 个观察强度的 log 值
                   vector bO_sex, //sex 对 4 个观察强度的影响
                   real e3, //true 3 -> observed 1 的概率
                   real e4) {

    real lp = 0;
//按 subject 循环
    for (n in start:end) {
      int first = subj_start_arr[n];
      int last  = subj_end_arr[n];

      // age and sex are constant within subject 取出 subject 的协变量
      real a = age[first];//因为同一个 subject 的 age 和 sex 在所有行都一样，所以取第一行即可。
      int  b = sex[first];

      // --- subject-specific Q_k and lambda_k ---构造 subject-specific transition matrix Q_k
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
      //这表示每一条转移都有自己的 baseline rate 和 age effect：这比 msm.R 的模拟模型更宽松。
      //在模拟数据时，只有：age 影响 1 -> 2;但是在 Stan 拟合模型里：age 被允许影响所有 12 条转移
      //也就是说，拟合模型比数据生成模型更 flexible。

      Q_k[1, 1] = - (Q_k[1, 2] + Q_k[1, 3] + Q_k[1, 5]);
      Q_k[2, 2] = - (Q_k[2, 1] + Q_k[2, 4] + Q_k[2, 5]);
      Q_k[3, 3] = - (Q_k[3, 1] + Q_k[3, 4] + Q_k[3, 5]);
      Q_k[4, 4] = - (Q_k[4, 2] + Q_k[4, 3] + Q_k[4, 5]);
     //设置 Q_k 对角线;这是 continuous-time Markov chain 的标准 generator matrix。
     
     //lambda_k[s] 是当前 subject 在真实状态 s 下的 visit intensity。
      lambda_k[1] = exp(log_lambda[1] + bO_sex[1] * b);
      lambda_k[2] = exp(log_lambda[2] + bO_sex[2] * b);
      lambda_k[3] = exp(log_lambda[3] + bO_sex[3] * b);
      lambda_k[4] = exp(log_lambda[4] + bO_sex[4] * b);
    //同样，这也比模拟模型更宽松。在 msm.R 里，sex 只影响：state 3 的观察强度 lambda[3]
    //但 Stan 模型允许 sex 影响：state 1、2、3、4 的观察强度.这说明模型设计更一般化。
    
      //A_k = Q_k，然后减去 lambda_k
      // killed generator on alive states
      matrix[5, 5] A_k = Q_k;
      for (i in 1:4) A_k[i, i] -= lambda_k[i];
      //Q_k 描述真实状态转移;但是在两个观察时间之间，模型需要计算：
      //从上一次观察后，到下一次事件前，没有 visit 发生，同时真实状态可能隐藏转移。
      //所以要把 observation event 当作一种“会终止当前无观察区间”的风险。
      //这个 A_k 叫 killed generator。它不是单纯的疾病转移 generator，而是：
      //在还没有 visit 的条件下，真实状态在 alive states 之间演化的 sub-generator。
      
      // --- initialise log_alpha from first observation s0[first] ---初始化 log_alpha
      // uniform prior P(X(0) = s) = 0.25 over alive states 1..4
      vector[4] log_alpha; //初始 observation likelihood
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
      } //⬆️初始 observation likelihood

      // --- forward sweep over this subject's events ---逐条处理这个 subject 的记录
      for (k in first:last) {
        matrix[5, 5] P_k = matrix_exp(A_k * dt[k]);

        // VISIT 情况一：event_type == 1，visit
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
        //⬆️这是普通 visit interval。
        
        // DEATH (observed perfectly) 情况二：event_type == 2，death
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
        //⬆️在 dt[k] 结束时观察到 death；死亡是完美观察的，而且 death 之后 subject 结束，所以处理完就 break。
        
        // CENSOR 情况三：event_type == 3，right censoring删失
        //删失：从上一次观察到随访结束，没有再观察到 visit，也没有观察到 death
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

//==========data block============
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

//==========parameters block模型估计的参数是============
parameters {
  vector<lower = -12, upper = 4>[12] log_q;// 12条状态转移强度的log baseline
  vector<lower = -10, upper = 3>[4]  log_lambda; //4个observation intensity的log baseline

  vector[12] bT_age; //age对12条转移强度的影响
  vector[4]  bO_sex; //sex对4个observation intensity的影响

  real<lower = 0, upper = 1> e3;   // P(obs 1 | true 3)
  real<lower = 0, upper = 1> e4;   // P(obs 2 | true 4)
}

//======transformed parameters======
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

//==model block
model {
  // Priors：先验
  log_q      ~ normal(-5, 1);
  log_lambda ~ normal(-4, 1);
  bT_age     ~ normal(0, 1);
  bO_sex     ~ normal(0, 1);

  // Misclassification priors: mean 0.10, mass concentrated below 0.3.
  // Tighten these (e.g. beta(1, 19)) if you observe weak identifiability.
  e3 ~ beta(2, 18);
  e4 ~ beta(2, 18);

  //reduce_sum slices by subject (1..N_subj), not by row.
  //reduce_sum 并行 likelihood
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
//这部分把所有 subject 的 log-likelihood 加进 target。
//target 是 Stan 里的 log posterior 累积器。
//结构是：
//target = log prior + log likelihood
//其中 log prior 来自前面的：
//log_q ~ normal(...)
//...
//log likelihood 来自：
//reduce_sum(partial_sum, ...)
//reduce_sum 的好处是可以并行。
//因为每个 subject 的 likelihood 条件独立，所以可以按 subject 分块计算。

//目前最需要真正理解的三件事
//第一，Q_k 是疾病过程：真实健康状态如何转移
//第二，lambda_k 是观察过程：人在某个真实状态下多快会被观察到
//第三，log_alpha 是隐藏状态概率：因为 observed state 不等于 true state，所以模型必须一路追踪真实状态的不确定性
//这三个合起来，就是当前模型的核心。